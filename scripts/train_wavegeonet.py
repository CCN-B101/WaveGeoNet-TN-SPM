import argparse
import csv
import math
import random
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.append(str(Path(__file__).resolve().parents[1]))
from configs.paths import PROJECT_ROOT
from datasets.crack_dataset import CrackGeoDataset
from models.wavegeonet import WaveGeoNet


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def lovasz_grad(gt_sorted):
    p = len(gt_sorted)
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.float().cumsum(0)
    union = gts + (1.0 - gt_sorted).float().cumsum(0)
    jaccard = 1.0 - intersection / union
    if p > 1:
        jaccard[1:p] = jaccard[1:p] - jaccard[0:-1]
    return jaccard


def lovasz_hinge_loss(logits, labels):
    """直接优化 IoU 的 Lovasz-Hinge 损失（按图平均，梯度平稳）"""
    losses = []
    for logit, label in zip(logits, labels):
        l_flat = logit.reshape(-1)
        y_flat = label.reshape(-1)
        signs = 2.0 * y_flat - 1.0
        errors = 1.0 - l_flat * signs
        errors_sorted, perm = torch.sort(errors, dim=0, descending=True)
        gt_sorted = y_flat[perm]
        grad = lovasz_grad(gt_sorted)
        losses.append(torch.dot(F.relu(errors_sorted), grad))
    return torch.stack(losses).mean()


def boundary_bce_dice_loss(logits, mask_gt, edge_weight=3.0):
    dil = F.max_pool2d(mask_gt, kernel_size=3, stride=1, padding=1)
    ero = -F.max_pool2d(-mask_gt, kernel_size=3, stride=1, padding=1)
    edge = (dil - ero).clamp(0.0, 1.0)
    pix_w = 1.0 + (edge_weight - 1.0) * edge
    bce = F.binary_cross_entropy_with_logits(logits, mask_gt, weight=pix_w)
    prob = torch.sigmoid(logits)
    dice = 1.0 - (2.0 * (prob * mask_gt).sum() + 1.0) / (prob.sum() + mask_gt.sum() + 1.0)
    return bce + dice


def compute_loss(out, mask_gt, w_lovasz=0.5, w_inr=0.3):
    seg_logits = out["seg_logits"].float()
    mask_gt = mask_gt.float()

    # 1. 主分割损失: 边界加权 BCE + Dice + Lovasz-IoU
    l_main = boundary_bce_dice_loss(seg_logits, mask_gt, edge_weight=3.0)
    l_lovasz = lovasz_hinge_loss(seg_logits, mask_gt)

    # 2. 多尺度深监督
    l_aux = 0.0
    if "aux_logits" in out:
        for aux_logit, w in zip(out["aux_logits"], (0.2, 0.15, 0.1)):
            aux_up = F.interpolate(aux_logit.float(), size=mask_gt.shape[2:], mode="bilinear", align_corners=False)
            l_aux = l_aux + w * boundary_bce_dice_loss(aux_up, mask_gt, edge_weight=2.0)

    # 3. Head C 边界隐式点监督
    l_inr = 0.0
    if "inr_logits" in out and out["inr_logits"] is not None:
        inr_logits = out["inr_logits"].float()
        inr_coords = out["inr_coords"].float()
        grid = inr_coords.unsqueeze(2)
        gt_pts = F.grid_sample(mask_gt, grid, mode="bilinear", align_corners=True).squeeze(-1)
        gt_bin = (gt_pts > 0.5).float()
        p_inr = torch.sigmoid(inr_logits)
        l_inr_bce = F.binary_cross_entropy_with_logits(inr_logits, gt_bin)
        l_inr_dice = 1.0 - (2.0 * (p_inr * gt_bin).sum() + 1.0) / (p_inr.sum() + gt_bin.sum() + 1.0)
        l_inr = 0.5 * (l_inr_bce + l_inr_dice)

    return l_main + w_lovasz * l_lovasz + l_aux + w_inr * l_inr


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    tp = fp = fn = tn = 0.0
    for imgs, msks, _ in loader:
        imgs = imgs.to(device, non_blocking=True)
        msks = msks.to(device, non_blocking=True)
        with torch.amp.autocast("cuda"):
            out = model(imgs)
        logits = out.get("refined_logits", out["seg_logits"]).float()
        preds = (torch.sigmoid(logits) >= 0.5).float()
        tp += (preds * msks).sum().item()
        fp += (preds * (1.0 - msks)).sum().item()
        fn += ((1.0 - preds) * msks).sum().item()
        tn += ((1.0 - preds) * (1.0 - msks)).sum().item()

    iou_bg = tn / (tn + fp + fn + 1e-8)
    iou_fg = tp / (tp + fp + fn + 1e-8)
    miou = 0.5 * (iou_bg + iou_fg) * 100.0
    crack_iou = iou_fg * 100.0
    f1 = (2.0 * tp / (2.0 * tp + fp + fn + 1e-8)) * 100.0
    return miou, crack_iou, f1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="Crack500", choices=["CTC", "Crack500", "DeepCrack", "CrackSeg9k"])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--backbone_mult", type=float, default=0.2)
    parser.add_argument("--wd", type=float, default=1e-2)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--no_scale_crop", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no_wt", action="store_true")
    parser.add_argument("--no_dma", action="store_true")
    parser.add_argument("--no_inr", action="store_true")
    parser.add_argument("--tag", type=str, default="")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = CrackGeoDataset(args.dataset, split="train", augment=True, scale_crop=not args.no_scale_crop)
    val_ds = CrackGeoDataset(args.dataset, split="val", augment=False)
    test_ds = CrackGeoDataset(args.dataset, split="test", augment=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=6, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    model = WaveGeoNet(
        base_ch=32, pretrained=True,
        use_wt=not args.no_wt, use_dma=not args.no_dma, use_inr=not args.no_inr,
    ).to(device)
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"=== Start Training WaveGeoNet v3 ({params_m:.2f}M) on [{args.dataset}] | Seed={args.seed} | Epochs={args.epochs} ===")

    bb_decay = [p for p in model.backbone_parameters() if p.requires_grad and p.ndim >= 2]
    bb_nodecay = [p for p in model.backbone_parameters() if p.requires_grad and p.ndim < 2]
    hd_decay = [p for p in model.head_parameters() if p.requires_grad and p.ndim >= 2]
    hd_nodecay = [p for p in model.head_parameters() if p.requires_grad and p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": bb_decay, "lr": args.lr * args.backbone_mult, "weight_decay": args.wd},
            {"params": bb_nodecay, "lr": args.lr * args.backbone_mult, "weight_decay": 0.0},
            {"params": hd_decay, "lr": args.lr, "weight_decay": args.wd},
            {"params": hd_nodecay, "lr": args.lr, "weight_decay": 0.0},
        ]
    )

    def lr_lambda(epoch):
        if epoch < args.warmup:
            return float(epoch + 1) / max(args.warmup, 1)
        progress = float(epoch - args.warmup) / max(args.epochs - args.warmup, 1)
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    scaler = torch.amp.GradScaler("cuda")

    tag = args.tag
    if not tag and (args.no_wt or args.no_dma or args.no_inr):
        parts = []
        if args.no_wt: parts.append("noWT")
        if args.no_dma: parts.append("noDMA")
        if args.no_inr: parts.append("noINR")
        tag = "_".join(parts)
    suffix = f"_{tag}" if tag else ""
    ckpt_path = PROJECT_ROOT / "checkpoints" / f"{args.dataset}{suffix}_seed{args.seed}_best.pth"
    log_path = PROJECT_ROOT / "logs" / f"{args.dataset}{suffix}_seed{args.seed}.csv"

    best_miou = 0.0
    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_mIoU", "val_CrackIoU", "val_CrackF1", "time_s"])

        for epoch in range(1, args.epochs + 1):
            t0 = time.perf_counter()
            model.train()
            loss_sum = 0.0

            for imgs, msks, _ in train_loader:
                imgs = imgs.to(device, non_blocking=True)
                msks = msks.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda"):
                    out = model(imgs)
                loss = compute_loss(out, msks)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                loss_sum += loss.item()

            scheduler.step()
            train_loss = loss_sum / len(train_loader)
            val_miou, val_ciou, val_f1 = evaluate(model, val_loader, device)
            dt = time.perf_counter() - t0

            mark = ""
            if val_miou > best_miou:
                best_miou = val_miou
                torch.save(model.state_dict(), ckpt_path)
                mark = " *BEST*"

            print(
                f"Epoch {epoch:02d}/{args.epochs} | Loss: {train_loss:.4f} | "
                f"Val mIoU: {val_miou:.2f}% | CrackIoU: {val_ciou:.2f}% | "
                f"CrackF1: {val_f1:.2f}% | {dt:.1f}s{mark}"
            )
            writer.writerow([epoch, f"{train_loss:.4f}", f"{val_miou:.2f}", f"{val_ciou:.2f}", f"{val_f1:.2f}", f"{dt:.1f}"])
            f.flush()

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    test_miou, test_ciou, test_f1 = evaluate(model, test_loader, device)
    print(f"\n================ [{args.dataset} v3 TEST RESULT (Seed {args.seed})] ================")
    print(f"Test mIoU: {test_miou:.2f}% | Crack IoU: {test_ciou:.2f}% | Crack F1: {test_f1:.2f}%")
    print(f"Best weights saved to: {ckpt_path}")


if __name__ == "__main__":
    main()
