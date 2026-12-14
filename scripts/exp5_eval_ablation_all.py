import csv
import sys
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs.paths import PROJECT_ROOT
from datasets.crack_dataset import CrackGeoDataset
from models.wavegeonet import WaveGeoNet
from scripts.eval_wavegeonet import per_image_macro_metrics, compute_cldice, compute_hd95
from scripts.exp5_train_cgdma_dissect import build_dissected_wavegeonet

try:
    from thop import profile as thop_profile
except Exception:
    thop_profile = None


def compute_boundary_iou(pred: np.ndarray, gt: np.ndarray, d: int = 2) -> float:
    p = (pred > 0).astype(np.uint8)
    g = (gt > 0).astype(np.uint8)
    if not g.any() and not p.any(): return 1.0
    if not g.any() or not p.any(): return 0.0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1))
    pb = p - cv2.erode(p, k)
    gb = g - cv2.erode(g, k)
    return float((pb & gb).sum()) / (float((pb | gb).sum()) + 1e-8)


@torch.no_grad()
def profile_efficiency(model, device):
    model = model.to(device).eval()
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    x = torch.randn(1, 3, 448, 448, device=device)
    gflops = float("nan")
    if thop_profile is not None:
        try:
            macs, _ = thop_profile(model, inputs=(x,), verbose=False)
            gflops = (macs * 2.0) / 1e9
        except Exception:
            pass
    for _ in range(30):
        _ = model(x)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(100):
        _ = model(x)
    torch.cuda.synchronize()
    lat_ms = (time.perf_counter() - t0) / 100.0 * 1000.0
    return params_m, gflops, lat_ms, 1000.0 / lat_ms


@torch.no_grad()
def eval_model_on_ds(model, ckpt_path: Path, loader, device):
    model = model.to(device)
    model.load_state_dict(torch.load(str(ckpt_path), map_location=device, weights_only=True))
    model.eval()
    tp = fp = fn = tn = 0.0
    p_s = r_s = f1_s = acc_s = cl_s = biou_s = 0.0
    hds = []
    n = 0
    for imgs, msks, _ in loader:
        imgs = imgs.to(device, non_blocking=True)
        with torch.amp.autocast("cuda"):
            out = model(imgs)
        pred = (torch.sigmoid(out.get("refined_logits", out["seg_logits"]).float()) >= 0.5).squeeze().cpu().numpy().astype(np.uint8)
        gt = (msks.squeeze().numpy() > 0.5).astype(np.uint8)
        tp += float(((pred == 1) & (gt == 1)).sum())
        fp += float(((pred == 1) & (gt == 0)).sum())
        fn += float(((pred == 0) & (gt == 1)).sum())
        tn += float(((pred == 0) & (gt == 0)).sum())
        p, r, f1, acc = per_image_macro_metrics(pred, gt)
        p_s += p; r_s += r; f1_s += f1; acc_s += acc
        cl_s += compute_cldice(pred, gt)
        biou_s += compute_boundary_iou(pred, gt, d=2)
        hd = compute_hd95(pred, gt)
        if hd is not None: hds.append(hd)
        n += 1
    iou_bg = tn / (tn + fp + fn + 1e-8)
    iou_fg = tp / (tp + fp + fn + 1e-8)
    return {
        "mIoU": 0.5 * (iou_bg + iou_fg) * 100.0,
        "CrackIoU": iou_fg * 100.0,
        "GlobalF1": (2.0 * tp / (2.0 * tp + fp + fn + 1e-8)) * 100.0,
        "MacroF1": (f1_s / n) * 100.0,
        "clDice": (cl_s / n) * 100.0,
        "HD95": float(np.mean(hds)) if hds else float("nan"),
        "BIoU": (biou_s / n) * 100.0,
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = PROJECT_ROOT / "logs" / "eval" / "exp5_ablation"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Efficiency profile for A0..A3
    print("=== [Exp 5-Eff] Ablation Variants Efficiency Profile (448x448, FP32, Batch=1) ===")
    eff_variants = [
        ("A0_Base", dict(use_wt=False, use_dma=False, use_inr=False)),
        ("A1_WT", dict(use_wt=True, use_dma=False, use_inr=False)),
        ("A2_WTDMA", dict(use_wt=True, use_dma=True, use_inr=False)),
        ("A3_Full", dict(use_wt=True, use_dma=True, use_inr=True)),
    ]
    eff_rows = []
    for name, kw in eff_variants:
        m = WaveGeoNet(base_ch=32, pretrained=False, **kw)
        pm, gf, lat, fps = profile_efficiency(m, device)
        eff_rows.append({"Variant": name, "Params_M": pm, "FLOPs_G": gf, "Latency_ms": lat, "FPS": fps})
        print(f"  {name:10s} | Params={pm:6.2f}M | FLOPs={gf:6.2f}G | Latency={lat:5.2f}ms | FPS={fps:5.2f}")
    with open(out_dir / "ablation_efficiency.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(eff_rows[0].keys())); w.writeheader(); w.writerows(eff_rows)

    # 2. Main incremental ablation on Crack500 and DeepCrack (Seeds 0, 1, 2)
    for ds_name in ["DeepCrack", "Crack500"]:
        ds = CrackGeoDataset(ds_name, split="test", img_size=448, augment=False)
        loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=2)
        print(f"\n=== [Exp 5-Main] {ds_name} Incremental Ablation (Available Seeds in 0..2) ===")
        detail_rows, sum_rows = [], []
        for name, kw in eff_variants:
            runs = []
            for seed in [0, 1, 2]:
                ckpt = PROJECT_ROOT / "checkpoints" / (f"{ds_name}_seed{seed}_best.pth" if name == "A3_Full" else f"{ds_name}_{name}_seed{seed}_best.pth")
                if not ckpt.exists():
                    continue
                m = WaveGeoNet(base_ch=32, pretrained=False, **kw)
                res = eval_model_on_ds(m, ckpt, loader, device)
                runs.append(res)
                detail_rows.append({"Dataset": ds_name, "Variant": name, "Seed": seed, **res})
            if not runs:
                continue
            row_s = {"Variant": name, "N_Seeds": len(runs)}
            parts = []
            for k in ["mIoU", "CrackIoU", "GlobalF1", "clDice", "HD95", "BIoU"]:
                vals = [r[k] for r in runs]
                mu = float(np.mean(vals))
                sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                row_s[f"{k}_mean"] = mu; row_s[f"{k}_sd"] = sd
                parts.append(f"{k}={mu:.2f}±{sd:.2f}")
            sum_rows.append(row_s)
            print(f"  {name:10s} (n={len(runs)}) | " + " | ".join(parts))
        if detail_rows:
            with open(out_dir / f"{ds_name}_ablation_detail.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(detail_rows[0].keys())); w.writeheader(); w.writerows(detail_rows)
            with open(out_dir / f"{ds_name}_ablation_summary.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(sum_rows[0].keys())); w.writeheader(); w.writerows(sum_rows)

    # 3. CG-DMA internal geometric dissection on DeepCrack
    ds_dc = CrackGeoDataset("DeepCrack", split="test", img_size=448, augment=False)
    loader_dc = DataLoader(ds_dc, batch_size=1, shuffle=False, num_workers=2)
    print("\n=== [Exp 5-CGDMA] DeepCrack CG-DMA Internal Geometric Dissection ===")
    dissect_specs = [
        ("DMA_Linear",  [0, 1, 2], dict(radius=2, use_curv=False, use_normal=True)),
        ("DMA_TanOnly", [0, 1, 2], dict(radius=2, use_curv=True,  use_normal=False)),
        ("DMA_r1",      [0],       dict(radius=1, use_curv=True,  use_normal=True)),
        ("DMA_r3",      [0],       dict(radius=3, use_curv=True,  use_normal=True)),
        ("Full_CGDMA_r2",[0, 1, 2], dict(radius=2, use_curv=True, use_normal=True)),
    ]
    d_rows = []
    for tag, seeds, kw in dissect_specs:
        runs = []
        for s in seeds:
            ckpt = PROJECT_ROOT / "checkpoints" / (f"DeepCrack_seed{s}_best.pth" if tag == "Full_CGDMA_r2" else f"DeepCrack_{tag}_seed{s}_best.pth")
            if not ckpt.exists():
                continue
            m = WaveGeoNet(base_ch=32, pretrained=False) if tag == "Full_CGDMA_r2" else build_dissected_wavegeonet(pretrained=False, **kw)
            res = eval_model_on_ds(m, ckpt, loader_dc, device)
            runs.append(res)
            d_rows.append({"Variant": tag, "Seed": s, **res})
        if runs:
            parts = []
            for k in ["mIoU", "CrackIoU", "clDice", "HD95", "BIoU"]:
                vals = [r[k] for r in runs]
                mu = float(np.mean(vals)); sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                parts.append(f"{k}={mu:.2f}±{sd:.2f}")
            print(f"  {tag:14s} (n={len(runs)}) | " + " | ".join(parts))
    if d_rows:
        with open(out_dir / "DeepCrack_cgdma_dissection.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(d_rows[0].keys())); w.writeheader(); w.writerows(d_rows)
    print(f"\n[DONE] Saved Exp 5 summaries to {out_dir}")


if __name__ == "__main__":
    main()
