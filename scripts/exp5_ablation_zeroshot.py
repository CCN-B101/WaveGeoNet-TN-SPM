import csv, sys, time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs.paths import PROJECT_ROOT
from datasets.crack_dataset import CrackGeoDataset
from models.wavegeonet import WaveGeoNet
from scripts.exp5_eval_ablation_all import eval_model_on_ds

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = PROJECT_ROOT / "logs" / "eval" / "exp5_ablation"
    variants = [
        ("A0_Base",  dict(use_wt=False, use_dma=False, use_inr=False)),
        ("A1_WT",    dict(use_wt=True,  use_dma=False, use_inr=False)),
        ("A2_WTDMA", dict(use_wt=True,  use_dma=True,  use_inr=False)),
        ("A3_Full",  dict(use_wt=True,  use_dma=True,  use_inr=True)),
    ]
    all_rows = []
    for src, tgt in [("Crack500", "DeepCrack"), ("DeepCrack", "Crack500")]:
        ds = CrackGeoDataset(tgt, split="test", img_size=448, augment=False)
        loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=2)
        print(f"\n=== [Exp 5-ZeroShot Ablation] {src} -> {tgt} (3 Seeds) ===")
        for name, kw in variants:
            runs = []
            for seed in [0, 1, 2]:
                ckpt = PROJECT_ROOT / "checkpoints" / (f"{src}_seed{seed}_best.pth" if name == "A3_Full" else f"{src}_{name}_seed{seed}_best.pth")
                if not ckpt.exists():
                    continue
                m = WaveGeoNet(base_ch=32, pretrained=False, **kw)
                runs.append(eval_model_on_ds(m, ckpt, loader, device))
            parts = []
            row = {"Transfer": f"{src}->{tgt}", "Variant": name, "N": len(runs)}
            for k in ["mIoU", "CrackIoU", "clDice", "HD95", "BIoU"]:
                vals = [r[k] for r in runs]
                mu, sd = float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                row[f"{k}_mean"] = mu; row[f"{k}_sd"] = sd
                parts.append(f"{k}={mu:.2f}±{sd:.2f}")
            all_rows.append(row)
            print(f"  {name:10s} (n={len(runs)}) | " + " | ".join(parts))
    with open(out_dir / "ablation_zeroshot_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys())); w.writeheader(); w.writerows(all_rows)
    print(f"\n[DONE] Saved to {out_dir / 'ablation_zeroshot_summary.csv'}")

if __name__ == "__main__":
    main()
