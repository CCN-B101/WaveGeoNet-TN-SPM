import argparse
import csv
import math
import sys
import time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs.paths import PROJECT_ROOT
from datasets.crack_dataset import CrackGeoDataset
from models.wavegeonet import WaveGeoNet, CG_DMA_Block
from scripts.train_wavegeonet import set_seed, compute_loss, evaluate


class CG_DMA_Dissect(CG_DMA_Block):
    """Dissectable CG-DMA block for internal geometric ablation (curvature / normal contrast / radius)."""
    def __init__(self, ch, radius=2, use_curv=True, use_normal=True):
        super().__init__(ch, radius=radius)
        self.use_curv = use_curv
        self.use_normal = use_normal

    def forward(self, x):
        B, C, H, W = x.shape
        geo = self.geo_pred(x)
        theta = math.pi * torch.tanh(geo[:, 0:1])
        if self.use_curv:
            curv_x = 0.5 * torch.tanh(geo[:, 1:2])
            curv_y = 0.5 * torch.tanh(geo[:, 2:3])
        else:
            curv_x = torch.zeros_like(theta)
            curv_y = torch.zeros_like(theta)

        cos_t, sin_t = torch.cos(theta), torch.sin(theta)
        yy, xx = torch.meshgrid(
            torch.arange(H, device=x.device, dtype=x.dtype),
            torch.arange(W, device=x.device, dtype=x.dtype),
            indexing="ij",
        )
        xx = xx.unsqueeze(0).unsqueeze(0).expand(B, 1, H, W)
        yy = yy.unsqueeze(0).unsqueeze(0).expand(B, 1, H, W)

        tan_feats = []
        for t in range(-self.radius, self.radius + 1):
            if t == 0:
                tan_feats.append(x)
                continue
            px = xx + t * cos_t + (t ** 2) * curv_x
            py = yy + t * sin_t + (t ** 2) * curv_y
            gx = 2.0 * px / max(W - 1, 1) - 1.0
            gy = 2.0 * py / max(H - 1, 1) - 1.0
            grid = torch.stack([gx.squeeze(1), gy.squeeze(1)], dim=-1)
            tan_feats.append(F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True))
        f_tan = self.tan_fuse(torch.cat(tan_feats, dim=1))

        if self.use_normal:
            norm_feats = []
            for s in (-1.0, 1.0):
                nx = xx + s * (-sin_t)
                ny = yy + s * cos_t
                gx = 2.0 * nx / max(W - 1, 1) - 1.0
                gy = 2.0 * ny / max(H - 1, 1) - 1.0
                grid = torch.stack([gx.squeeze(1), gy.squeeze(1)], dim=-1)
                norm_feats.append(F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True))
            f_contrast = torch.abs(x - 0.5 * (norm_feats[0] + norm_feats[1]))
        else:
            f_contrast = torch.zeros_like(x)

        f_out = self.norm_fuse(torch.cat([f_tan, f_contrast], dim=1))
        return x + self.out_proj(f_out)


def build_dissected_wavegeonet(radius=2, use_curv=True, use_normal=True, pretrained=True):
    model = WaveGeoNet(base_ch=32, pretrained=pretrained, use_wt=True, use_dma=True, use_inr=True)
    model.dma3 = CG_DMA_Dissect(192, radius=radius, use_curv=use_curv, use_normal=use_normal)
    model.dma4 = CG_DMA_Dissect(384, radius=radius, use_curv=use_curv, use_normal=use_normal)
    model.dma5 = CG_DMA_Dissect(256, radius=radius, use_curv=use_curv, use_normal=use_normal)
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="DeepCrack")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--backbone_mult", type=float, default=0.2)
    parser.add_argument("--wd", type=float, default=1e-2)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dma_radius", type=int, default=2)
    parser.add_argument("--no_curv", action="store_true")
    parser.add_argument("--no_normal", action="store_true")
    parser.add_argument("--tag", type=str, required=True)
    args = parser.parse_args()

    ckpt_path = PROJECT_ROOT / "checkpoints" / f"{args.dataset}_{args.tag}_seed{args.seed}_best.pth"
    if ckpt_path.exists():
        print(f"[SKIP] Already exists: {ckpt_path}")
        return

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds = CrackGeoDataset(args.dataset, split="train", augment=True, scale_crop=True)
    val_ds = CrackGeoDataset(args.dataset, split="val", augment=False)
    test_ds = CrackGeoDataset(args.dataset, split="test", augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=6, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    model = build_dissected_wavegeonet(
        radius=args.dma_radius, use_curv=not args.no_curv, use_normal=not args.no_normal, pretrained=True
    ).to(device)
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"=== Start CG-DMA Dissection [{args.tag}] ({params_m:.2f}M) on [{args.dataset}] | Seed={args.seed} ===", flush=True)

    bb_decay = [p for p in model.backbone_parameters() if p.requires_grad and p.ndim >= 2]
    bb_nodecay = [p for p in model.backbone_parameters() if p.requires_grad and p.ndim < 2]
    hd_decay = [p for p in model.head_parameters() if p.requires_grad and p.ndim >= 2]
    hd_nodecay = [p for p in model.head_parameters() if p.requires_grad and p.ndim < 2]
    optimizer = torch.optim.AdamW([
        {"params": bb_decay, "lr": args.lr * args.backbone_mult, "weight_decay": args.wd},
        {"params": bb_nodecay, "lr": args.lr * args.backbone_mult, "weight_decay": 0.0},
        {"params": hd_decay, "lr": args.lr, "weight_decay": args.wd},
        {"params": hd_nodecay, "lr": args.lr, "weight_decay": 0.0},
    ])
    def lr_lambda(epoch):
        if epoch < args.warmup:
            return float(epoch + 1) / max(args.warmup, 1)
        progress = float(epoch - args.warmup) / max(args.epochs - args.warmup, 1)
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    scaler = torch.amp.GradScaler("cuda")
    log_path = PROJECT_ROOT / "logs" / f"{args.dataset}_{args.tag}_seed{args.seed}.csv"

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
            writer.writerow([epoch, f"{train_loss:.4f}", f"{val_miou:.2f}", f"{val_ciou:.2f}", f"{val_f1:.2f}", f"{dt:.1f}"])
            f.flush()
            if epoch % 10 == 0 or mark:
                print(f"  Ep {epoch:02d}/{args.epochs} | Loss={train_loss:.4f} | Val mIoU={val_miou:.2f}% | {dt:.1f}s{mark}", flush=True)

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    t_miou, t_ciou, t_f1 = evaluate(model, test_loader, device)
    print(f"=== [{args.dataset} | {args.tag} | Seed {args.seed}] Test mIoU={t_miou:.2f}% CrackIoU={t_ciou:.2f}% F1={t_f1:.2f}% ===", flush=True)


if __name__ == "__main__":
    main()
