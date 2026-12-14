import argparse
import csv
import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt, binary_erosion
from scipy.stats import t as student_t
from skimage.morphology import skeletonize
import torch
from torch.utils.data import DataLoader

sys.path.append(str(Path(__file__).resolve().parents[1]))
from configs.paths import PROJECT_ROOT
from datasets.crack_dataset import CrackGeoDataset
from models.wavegeonet import WaveGeoNet

METRICS = ["mIoU", "CrackIoU", "Precision", "Recall", "F1", "Accuracy", "clDice", "HD95"]


def per_image_macro_metrics(pred: np.ndarray, gt: np.ndarray):
    """与 Measurement 开源 test.py 严格一致的逐图两类宏平均指标"""
    eps = 1e-8
    precs, recs, f1s = [], [], []
    for c in (0, 1):
        tp = float(((pred == c) & (gt == c)).sum())
        fp = float(((pred == c) & (gt != c)).sum())
        fn = float(((pred != c) & (gt == c)).sum())
        p = tp / (tp + fp + eps)
        r = tp / (tp + fn + eps)
        f1 = 2.0 * p * r / (p + r + eps)
        precs.append(p)
        recs.append(r)
        f1s.append(f1)
    acc = float((pred == gt).mean())
    return float(np.mean(precs)), float(np.mean(recs)), float(np.mean(f1s)), acc


def compute_cldice(pred: np.ndarray, gt: np.ndarray):
    """计算拓扑连通性 clDice"""
    p_bin = pred > 0
    g_bin = gt > 0
    if not g_bin.any() and not p_bin.any():
        return 1.0
    if not g_bin.any() or not p_bin.any():
        return 0.0
    skel_p = skeletonize(p_bin)
    skel_g = skeletonize(g_bin)
    tprec = float((skel_p & g_bin).sum()) / (float(skel_p.sum()) + 1e-8)
    tsens = float((skel_g & p_bin).sum()) / (float(skel_g.sum()) + 1e-8)
    return 2.0 * tprec * tsens / (tprec + tsens + 1e-8)


def compute_hd95(pred: np.ndarray, gt: np.ndarray):
    """计算 95% 豪斯多夫距离 (像素，越小边界越精准)"""
    p_bin = pred > 0
    g_bin = gt > 0
    if not g_bin.any() or not p_bin.any():
        return None
    p_edge = p_bin ^ binary_erosion(p_bin)
    g_edge = g_bin ^ binary_erosion(g_bin)
    if not p_edge.any():
        p_edge = p_bin
    if not g_edge.any():
        g_edge = g_bin
    dt_g = distance_transform_edt(~g_edge)
    dt_p = distance_transform_edt(~p_edge)
    dists = np.concatenate([dt_g[p_edge], dt_p[g_edge]])
    return float(np.percentile(dists, 95))


@torch.no_grad()
def evaluate_one_seed(model, loader, device):
    model.eval()
    tp = fp = fn = tn = 0.0
    prec_sum = rec_sum = f1_sum = acc_sum = cldice_sum = 0.0
    hd95_list = []
    count = 0

    for imgs, msks, _ in loader:
        imgs = imgs.to(device, non_blocking=True)
        with torch.amp.autocast("cuda"):
            out = model(imgs)
        pred = (torch.sigmoid(out.get("refined_logits", out["seg_logits"]).float()) >= 0.5).squeeze().cpu().numpy().astype(np.uint8)
        gt = (msks.squeeze().numpy() > 0.5).astype(np.uint8)

        # 全局混淆矩阵累加 (计算 mIoU)
        tp += float(((pred == 1) & (gt == 1)).sum())
        fp += float(((pred == 1) & (gt == 0)).sum())
        fn += float(((pred == 0) & (gt == 1)).sum())
        tn += float(((pred == 0) & (gt == 0)).sum())

        # 逐图指标
        p, r, f1, acc = per_image_macro_metrics(pred, gt)
        prec_sum += p
        rec_sum += r
        f1_sum += f1
        acc_sum += acc
        cldice_sum += compute_cldice(pred, gt)

        hd = compute_hd95(pred, gt)
        if hd is not None:
            hd95_list.append(hd)
        count += 1

    iou_bg = tn / (tn + fp + fn + 1e-8)
    iou_fg = tp / (tp + fp + fn + 1e-8)
    return {
        "mIoU": 0.5 * (iou_bg + iou_fg) * 100.0,
        "CrackIoU": iou_fg * 100.0,
        "Precision": (prec_sum / count) * 100.0,
        "Recall": (rec_sum / count) * 100.0,
        "F1": (f1_sum / count) * 100.0,
        "Accuracy": (acc_sum / count) * 100.0,
        "clDice": (cldice_sum / count) * 100.0,
        "HD95": float(np.mean(hd95_list)) if hd95_list else 0.0,
    }


def summarize(values):
    arr = np.asarray(values, dtype=float)
    mean = float(np.mean(arr))
    if arr.size < 2:
        return mean, 0.0, mean, mean
    sd = float(np.std(arr, ddof=1))
    t_crit = float(student_t.ppf(0.975, df=arr.size - 1))
    margin = t_crit * sd / np.sqrt(arr.size)
    return mean, sd, mean - margin, mean + margin


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, choices=["CTC", "Crack500", "DeepCrack", "CrackSeg9k"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_ds = CrackGeoDataset(args.dataset, split="test", augment=False)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)

    out_dir = PROJECT_ROOT / "logs" / "eval" / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)

    all_runs = []
    for seed in args.seeds:
        ckpt = PROJECT_ROOT / "checkpoints" / f"{args.dataset}_seed{seed}_best.pth"
        if not ckpt.exists():
            raise FileNotFoundError(f"未找到权重文件: {ckpt}")
        model = WaveGeoNet(base_ch=32, pretrained=False).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        res = evaluate_one_seed(model, test_loader, device)
        all_runs.append({"Seed": seed, **res})
        print(
            f"[{args.dataset} | Seed {seed}] "
            f"mIoU={res['mIoU']:.2f}% | CrackIoU={res['CrackIoU']:.2f}% | "
            f"Pre={res['Precision']:.2f}% | Rec={res['Recall']:.2f}% | "
            f"F1={res['F1']:.2f}% | Acc={res['Accuracy']:.2f}% | "
            f"clDice={res['clDice']:.2f}% | HD95={res['HD95']:.2f}px"
        )

    # 保存明细与统计汇总
    with open(out_dir / "runs_detail.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["Seed"] + METRICS)
        writer.writeheader()
        writer.writerows(all_runs)

    if len(all_runs) >= 2:
        print(f"\n================ [{args.dataset} {len(all_runs)}-Seed Statistical Summary] ================")
        with open(out_dir / "statistical_summary.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Metric", "Mean", "SD", "CI95_Lower", "CI95_Upper"])
            for m in METRICS:
                mean, sd, lo, hi = summarize([r[m] for r in all_runs])
                unit = "px" if m == "HD95" else "%"
                print(f"  {m:10s}: {mean:.2f} ± {sd:.2f}{unit} (95% CI: [{lo:.2f}, {hi:.2f}]{unit})")
                writer.writerow([m, f"{mean:.4f}", f"{sd:.4f}", f"{lo:.4f}", f"{hi:.4f}"])


if __name__ == "__main__":
    main()
