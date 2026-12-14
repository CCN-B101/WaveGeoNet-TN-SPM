import sys, time, csv
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

sys.path.append(str(Path(__file__).resolve().parents[1]))
from configs.paths import PROJECT_ROOT
from datasets.crack_dataset import CrackGeoDataset
from models.wavegeonet import WaveGeoNet
from utils.physical_width import measure_crack_geometry

CALIB_CTC_UM = 37.8
KERNEL_3X3 = np.ones((3, 3), dtype=np.uint8)


def load_gray_448(img_path, img_size=448):
    img = Image.open(img_path).convert("L").resize((img_size, img_size), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0


@torch.no_grad()
def eval_dataset(ds_name: str, device: torch.device, out_dir: Path):
    ckpt_path = PROJECT_ROOT / "checkpoints" / f"{ds_name}_seed0_best.pth"
    model = WaveGeoNet(base_ch=32).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()

    ds = CrackGeoDataset(ds_name, split="test", img_size=448, augment=False)
    loader = DataLoader(ds, batch_size=8, shuffle=False, num_workers=4)

    rows = []
    idx_global = 0
    for imgs, _, _ in loader:
        imgs = imgs.to(device)
        preds = (torch.sigmoid(model(imgs)["seg_logits"]) >= 0.5).cpu().numpy()

        for b in range(preds.shape[0]):
            pair = ds.pairs[idx_global]
            img_path = pair[0] if isinstance(pair, (tuple, list)) else pair
            idx_global += 1

            pred_bin = preds[b, 0].astype(np.uint8)
            gray = load_gray_448(img_path, 448)

            t0 = time.perf_counter()
            res0 = measure_crack_geometry(pred_bin, gray)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if res0 is None:
                continue

            pred_dil = cv2.dilate(pred_bin, KERNEL_3X3, iterations=1)
            pred_ero = cv2.erode(pred_bin, KERNEL_3X3, iterations=1)
            res_dil = measure_crack_geometry(pred_dil, gray)
            res_ero = measure_crack_geometry(pred_ero, gray)

            rows.append({
                "image": Path(img_path).name,
                "length_px": res0["length_px"],
                "n_sections": res0["n_sections"],
                "dtm_median": res0["dtm_median"],
                "dtm_p95": res0["dtm_p95"],
                "phys_median": res0["phys_median"],
                "phys_mean": res0["phys_mean"],
                "phys_p95": res0["phys_p95"],
                "dtm_drift_plus1": abs(res_dil["dtm_median"] - res0["dtm_median"]) if res_dil else np.nan,
                "phys_drift_plus1": abs(res_dil["phys_median"] - res0["phys_median"]) if res_dil else np.nan,
                "dtm_drift_minus1": abs(res_ero["dtm_median"] - res0["dtm_median"]) if res_ero else np.nan,
                "phys_drift_minus1": abs(res_ero["phys_median"] - res0["phys_median"]) if res_ero else np.nan,
                "time_ms": dt_ms,
            })

    with open(out_dir / f"{ds_name}_per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    arr = lambda k: np.array([r[k] for r in rows], dtype=np.float64)
    return {
        "dataset": ds_name,
        "valid_n": len(rows),
        "total_n": len(ds),
        "len_mean": float(np.mean(arr("length_px"))),
        "len_std": float(np.std(arr("length_px"))),
        "dtm_med_mean": float(np.mean(arr("dtm_median"))),
        "dtm_med_std": float(np.std(arr("dtm_median"))),
        "dtm_p95_mean": float(np.mean(arr("dtm_p95"))),
        "phys_med_mean": float(np.mean(arr("phys_median"))),
        "phys_med_std": float(np.std(arr("phys_median"))),
        "phys_p95_mean": float(np.mean(arr("phys_p95"))),
        "dtm_drift_p1": float(np.nanmean(arr("dtm_drift_plus1"))),
        "phys_drift_p1": float(np.nanmean(arr("phys_drift_plus1"))),
        "dtm_drift_m1": float(np.nanmean(arr("dtm_drift_minus1"))),
        "phys_drift_m1": float(np.nanmean(arr("phys_drift_minus1"))),
        "valid_ero_n": int(np.sum(~np.isnan(arr("phys_drift_minus1")))),
        "time_ms_mean": float(np.mean(arr("time_ms"))),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = PROJECT_ROOT / "logs" / "eval" / "path2_v22"
    out_dir.mkdir(parents=True, exist_ok=True)

    summaries = [eval_dataset(d, device, out_dir) for d in ["DeepCrack", "CTC", "Crack500"]]
    with open(out_dir / "summary_all3.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
        w.writeheader()
        w.writerows(summaries)

    print("\n=== Path 2 (v2.2 Fast) 3-Dataset Summary (WaveGeoNet seed0 pred masks) ===")
    print("| Dataset | Valid/Total | Length (px) | DTM Med (px) | Path2 Med (px) | Path2 P95 (px) | DTM +1px Drift | Path2 +1px Drift | DTM -1px Drift | Path2 -1px Drift (N_ero) | Time (ms/img) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s in summaries:
        print(
            f"| {s['dataset']} | {s['valid_n']}/{s['total_n']} | "
            f"{s['len_mean']:.1f}±{s['len_std']:.1f} | "
            f"{s['dtm_med_mean']:.2f}±{s['dtm_med_std']:.2f} | "
            f"{s['phys_med_mean']:.2f}±{s['phys_med_std']:.2f} | "
            f"{s['phys_p95_mean']:.2f} | "
            f"{s['dtm_drift_p1']:.3f} | {s['phys_drift_p1']:.3f} | "
            f"{s['dtm_drift_m1']:.3f} | {s['phys_drift_m1']:.3f} ({s['valid_ero_n']}) | "
            f"{s['time_ms_mean']:.1f} |"
        )
        if s["dataset"] == "CTC":
            print(
                f"  -> CTC Physical (37.8 um/px): Length={s['len_mean']*CALIB_CTC_UM/1000:.2f}±{s['len_std']*CALIB_CTC_UM/1000:.2f} mm | "
                f"DTM Med={s['dtm_med_mean']*CALIB_CTC_UM:.1f}±{s['dtm_med_std']*CALIB_CTC_UM:.1f} um | "
                f"Path2 Med={s['phys_med_mean']*CALIB_CTC_UM:.1f}±{s['phys_med_std']*CALIB_CTC_UM:.1f} um | "
                f"Path2 P95={s['phys_p95_mean']*CALIB_CTC_UM:.1f} um | "
                f"+1px Drift: DTM={s['dtm_drift_p1']*CALIB_CTC_UM:.1f} um vs Path2={s['phys_drift_p1']*CALIB_CTC_UM:.1f} um"
            )
    print(f"\nSaved to: {out_dir}")


if __name__ == "__main__":
    main()
