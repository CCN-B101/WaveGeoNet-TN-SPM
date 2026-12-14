import csv
import math
import sys
import time
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates, gaussian_filter1d, spline_filter
from scipy.special import erf
from skimage.morphology import skeletonize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs.paths import PROJECT_ROOT
from datasets.crack_dataset import CrackGeoDataset
from utils.physical_width import measure_crack_geometry, prune_skeleton, _find_wall_first_shoulder


def collect_real_concrete_backgrounds(n_bg: int = 16, size: int = 256):
    """Extract real concrete background texture stats/patches from CTC test images (crack-free regions)."""
    ds = CrackGeoDataset("CTC", split="test", img_size=448, augment=False)
    bgs = []
    rng = np.random.default_rng(2026)
    for idx in range(len(ds)):
        img_p, msk_p = ds.pairs[idx]
        gray = np.asarray(Image.open(img_p).convert("L").resize((448, 448), Image.BILINEAR), dtype=np.float32) / 255.0
        msk = (np.asarray(Image.open(msk_p).convert("L").resize((448, 448), Image.NEAREST)) >= 128)
        # Inpaint crack region smoothly with median background + local texture residual so background is 100% realistic concrete
        if msk.mean() > 0.15:
            continue
        dil = cv2.dilate(msk.astype(np.uint8), np.ones((15, 15), np.uint8), iterations=1)
        clean = cv2.inpaint((gray * 255).astype(np.uint8), dil * 255, 7, cv2.INPAINT_TELEA).astype(np.float32) / 255.0
        # Crop central 256x256 with mild random offset
        y0 = int(rng.integers(40, 448 - size - 40))
        x0 = int(rng.integers(40, 448 - size - 40))
        patch = clean[y0:y0 + size, x0:x0 + size]
        if patch.mean() > 0.45:
            bgs.append(patch)
        if len(bgs) >= n_bg:
            break
    return bgs


def synthesize_crack(bg: np.ndarray, w_true: float, sigma_blur: float, noise_std: float,
                     mask_bias_px: float, contrast: float, angle_deg: float, rng: np.random.Generator):
    """
    Exact optical PSF analytical sub-pixel curved crack rendering on a real concrete background patch.
    mask_bias_px: half-width shift applied to binary mask (+1 px => +2 px total mask width).
    """
    H, W = bg.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    cx, cy = W / 2.0, H / 2.0
    th = math.radians(angle_deg)
    # Local crack frame: u along crack, v perpendicular
    u = (xx - cx) * math.cos(th) + (yy - cy) * math.sin(th)
    v = -(xx - cx) * math.sin(th) + (yy - cy) * math.cos(th)

    # Gentle sinusoidal curvature (realistic concrete crack trajectory)
    amp = float(rng.uniform(4.0, 10.0))
    freq = 2.0 * math.pi / 220.0
    phase = float(rng.uniform(0, 2 * math.pi))
    vc = amp * np.sin(freq * u + phase)
    dv_du = amp * freq * np.cos(freq * u + phase)
    dist_perp = np.abs(v - vc) / np.sqrt(1.0 + dv_du ** 2)

    # Closed-form Gaussian PSF convolution of an ideal bar crack of exact width w_true
    denom = math.sqrt(2.0) * max(sigma_blur, 0.05)
    profile = 0.5 * (erf((dist_perp + w_true / 2.0) / denom) - erf((dist_perp - w_true / 2.0) / denom))

    # Mild illumination gradient + real concrete texture + sensor noise
    grad_x = float(rng.uniform(-0.04, 0.04)) * (xx / W - 0.5)
    grad_y = float(rng.uniform(-0.04, 0.04)) * (yy / H - 0.5)
    noise = rng.normal(0.0, noise_std, size=(H, W)).astype(np.float32)
    img = np.clip(bg + grad_x + grad_y - contrast * profile + noise, 0.0, 1.0).astype(np.float32)

    # Biased binary mask (keep inside valid image window and min half-width >= 1.0 so skeleton exists)
    eff_half = max(1.0, w_true / 2.0 + mask_bias_px)
    mask = ((dist_perp <= eff_half) & (np.abs(u) <= H * 0.42)).astype(np.uint8)
    return img, mask


def measure_custom_tnspm(mask_bin: np.ndarray, gray: np.ndarray,
                         shoulder_ratio: float = 0.45, sigma_px: float = 0.20,
                         spline_order: int = 3, band_half: int = 2,
                         trim_iters: int = 4, use_first_shoulder: bool = True, max_pts: int = 40):
    """Configurable TN-SPM variant for internal ablation & sensitivity analysis."""
    mask_u8 = (mask_bin > 0).astype(np.uint8)
    if mask_u8.sum() < 30:
        return None
    dist = cv2.distanceTransform(mask_u8, cv2.DIST_L2, 5)
    skel_full = skeletonize(mask_u8 > 0).astype(np.uint8)
    skel_clean = prune_skeleton(skel_full, trim_iters=trim_iters)
    ys, xs = np.where(skel_clean)
    H, W = gray.shape
    valid = (ys >= 18) & (ys < H - 18) & (xs >= 18) & (xs < W - 18)
    ys, xs = ys[valid], xs[valid]
    if len(ys) < 8:
        return None

    coords = np.stack([xs, ys], axis=1).astype(np.float32)
    step = max(1, len(coords) // max_pts)
    s = np.arange(-12.0, 12.0 + 1e-6, 0.1, dtype=np.float32)
    t_offsets = np.arange(-band_half, band_half + 1, 1.0, dtype=np.float32)
    if spline_order == 3:
        gray_src = spline_filter(gray.astype(np.float32), order=3, mode="nearest")
        pref = False
    else:
        gray_src = gray.astype(np.float32)
        pref = False

    dtm_ws, phys_ws = [], []
    for idx in range(0, len(coords), step):
        x0, y0 = coords[idx]
        d_local = float(dist[int(y0), int(x0)])
        if d_local < 0.8:
            continue
        nbr = coords[(np.abs(coords[:, 0] - x0) <= 6) & (np.abs(coords[:, 1] - y0) <= 6)]
        if len(nbr) < 5:
            continue
        _, _, vt = np.linalg.svd(nbr - nbr.mean(axis=0), full_matrices=False)
        tx, ty = vt[0]
        nx, ny = -ty, tx

        Y_g = y0 + t_offsets[:, None] * ty + s[None, :] * ny
        X_g = x0 + t_offsets[:, None] * tx + s[None, :] * nx
        profs = map_coordinates(gray_src, [Y_g, X_g], order=spline_order, mode="nearest", prefilter=pref)
        prof_s = gaussian_filter1d(profs.mean(axis=0), sigma=max(sigma_px * 10.0, 0.1))

        c_win = np.abs(s) <= 3.5
        c_idx = np.where(c_win)[0][np.argmin(prof_s[c_win])]
        s_min = s[c_idx]
        bg_L_mask = (s >= s_min - 11.0) & (s <= s_min - 4.0)
        bg_R_mask = (s >= s_min + 4.0) & (s <= s_min + 11.0)
        if not bg_L_mask.any() or not bg_R_mask.any():
            continue
        bg_L = float(np.percentile(prof_s[bg_L_mask], 75))
        bg_R = float(np.percentile(prof_s[bg_R_mask], 75))

        if use_first_shoulder:
            s_L = _find_wall_first_shoulder(s, prof_s, c_idx, "L", bg_L, shoulder_ratio=shoulder_ratio)
            s_R = _find_wall_first_shoulder(s, prof_s, c_idx, "R", bg_R, shoulder_ratio=shoulder_ratio)
        else:
            # Naive Global FWHM ablation (no first-shoulder peak detection; directly cross 50% of far-field bg)
            I_min = float(prof_s[c_idx])
            s_L = s_R = None
            for side, bg_val in (("L", bg_L), ("R", bg_R)):
                if bg_val - I_min < 0.04:
                    continue
                thr = I_min + 0.5 * (bg_val - I_min)
                ids = np.where((s < s_min) & (s >= s_min - 9.0))[0][::-1] if side == "L" else np.where((s > s_min) & (s <= s_min + 9.0))[0]
                for j in range(1, len(ids)):
                    k0, k1 = ids[j - 1], ids[j]
                    if prof_s[k1] >= thr:
                        al = np.clip((thr - prof_s[k0]) / ((prof_s[k1] - prof_s[k0]) + 1e-8), 0.0, 1.0)
                        val = float(s[k0] + al * (s[k1] - s[k0]))
                        if side == "L": s_L = val
                        else: s_R = val
                        break
        if s_L is None or s_R is None:
            continue
        w_phys = s_R - s_L
        if 0.8 <= w_phys <= 20.0:
            dtm_ws.append(2.0 * d_local)
            phys_ws.append(w_phys)

    if len(phys_ws) < 5:
        return None
    return float(np.median(dtm_ws)), float(np.median(phys_ws))


def stats(yt, yp):
    yt, yp = np.asarray(yt, dtype=np.float64), np.asarray(yp, dtype=np.float64)
    err = yp - yt
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mre = float(np.mean(np.abs(err) / np.maximum(yt, 1e-6)) * 100.0)
    bias = float(np.mean(err))
    r2 = 1.0 - float(np.sum(err ** 2)) / (float(np.sum((yt - yt.mean()) ** 2)) + 1e-12)
    return mae, rmse, mre, bias, r2


def main():
    t0 = time.perf_counter()
    out_dir = PROJECT_ROOT / "logs" / "eval" / "exp3_phantom"
    out_dir.mkdir(parents=True, exist_ok=True)
    bgs = collect_real_concrete_backgrounds(n_bg=16, size=256)
    print(f"Collected {len(bgs)} real concrete background patches (256x256) from CTC.")
    rng = np.random.default_rng(202612)

    # ------------------------------------------------------------------
    # Part A1: Absolute Sub-Pixel Accuracy across Widths & Mask Biases
    # ------------------------------------------------------------------
    widths = [1.5, 2.5, 3.5, 5.0, 7.0, 9.0, 11.0]
    biases = [-1.0, 0.0, +1.0, +2.0]  # half-width shift (-2, 0, +2, +4 px total mask width shift!)
    records = []

    for w_true in widths:
        for b_px in biases:
            for rep in range(6):
                bg = bgs[(rep + int(w_true * 3)) % len(bgs)]
                angle = float(rng.uniform(-75.0, 75.0))
                contrast = float(rng.uniform(0.32, 0.50))
                img, mask = synthesize_crack(bg, w_true, sigma_blur=0.8, noise_std=0.02,
                                             mask_bias_px=b_px, contrast=contrast, angle_deg=angle, rng=rng)
                res_tn = measure_crack_geometry(mask, img)
                res_naive = measure_custom_tnspm(mask, img, use_first_shoulder=False)
                if res_tn is None or res_naive is None:
                    continue
                records.append({
                    "w_true": w_true, "mask_bias_half_px": b_px,
                    "w_dtm": res_tn["dtm_median"],
                    "w_naive_fwhm": res_naive[1],
                    "w_tnspm": res_tn["phys_median"],
                })

    with open(out_dir / "phantom_width_bias_detail.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        w.writeheader(); w.writerows(records)

    print("\n=== [Exp 3A-1] Overall Synthetic Phantom Accuracy (w in [1.5, 9.0] px, mask half-bias in {-1, 0, +1, +2} px) ===")
    core = [r for r in records if r["w_true"] <= 9.0]
    for label, key in [("Mask DTM (2xEDT)", "w_dtm"), ("Naive Global FWHM (w/o Shoulder)", "w_naive_fwhm"), ("TN-SPM (Ours)", "w_tnspm")]:
        mae, rmse, mre, bias, r2 = stats([r["w_true"] for r in core], [r[key] for r in core])
        print(f"  {label:34s} | MAE={mae:.3f}px | RMSE={rmse:.3f}px | MRE={mre:5.2f}% | Bias={bias:+.3f}px | R2={r2:.4f}")

    print("\n=== [Exp 3A-2] Accuracy Stratified by Ground-Truth Width (Averaged over Mask Bias {-1,0,+1,+2} px) ===")
    print(f"{'w_true':>6s} | {'DTM_MAE':>8s} | {'DTM_Bias':>8s} | {'NaiveMAE':>8s} | {'TN_MAE':>8s} | {'TN_Bias':>8s} | {'TN_MRE%':>8s}")
    width_rows = []
    for wt in widths:
        sub = [r for r in records if abs(r["w_true"] - wt) < 1e-6]
        d_mae, _, _, d_bias, _ = stats([r["w_true"] for r in sub], [r["w_dtm"] for r in sub])
        n_mae, _, _, _, _ = stats([r["w_true"] for r in sub], [r["w_naive_fwhm"] for r in sub])
        t_mae, _, t_mre, t_bias, _ = stats([r["w_true"] for r in sub], [r["w_tnspm"] for r in sub])
        print(f"{wt:6.1f} | {d_mae:8.3f} | {d_bias:+8.3f} | {n_mae:8.3f} | {t_mae:8.3f} | {t_bias:+8.3f} | {t_mre:7.2f}%")
        width_rows.append({"w_true": wt, "DTM_MAE": d_mae, "DTM_Bias": d_bias, "Naive_MAE": n_mae, "TN_MAE": t_mae, "TN_Bias": t_bias, "TN_MRE": t_mre})
    with open(out_dir / "phantom_by_width.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(width_rows[0].keys())); w.writeheader(); w.writerows(width_rows)

    print("\n=== [Exp 3A-3] Accuracy Stratified by Mask Boundary Bias (w in [1.5, 9.0] px) ===")
    print(f"{'HalfBias':>8s} | {'DTM_MAE':>8s} | {'DTM_Bias':>8s} | {'TN_MAE':>8s} | {'TN_Bias':>8s} | {'MAE_Red%':>8s}")
    bias_rows = []
    for bp in biases:
        sub = [r for r in core if abs(r["mask_bias_half_px"] - bp) < 1e-6]
        d_mae, _, _, d_bias, _ = stats([r["w_true"] for r in sub], [r["w_dtm"] for r in sub])
        t_mae, _, _, t_bias, _ = stats([r["w_true"] for r in sub], [r["w_tnspm"] for r in sub])
        red = (1.0 - t_mae / (d_mae + 1e-8)) * 100.0
        print(f"{bp:+8.1f} | {d_mae:8.3f} | {d_bias:+8.3f} | {t_mae:8.3f} | {t_bias:+8.3f} | {red:7.1f}%")
        bias_rows.append({"mask_bias_half_px": bp, "DTM_MAE": d_mae, "DTM_Bias": d_bias, "TN_MAE": t_mae, "TN_Bias": t_bias, "MAE_Red_pct": red})
    with open(out_dir / "phantom_by_bias.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(bias_rows[0].keys())); w.writeheader(); w.writerows(bias_rows)

    # ------------------------------------------------------------------
    # Part A2: Robustness to Optical PSF Blur & Sensor Noise (mask_bias=+1 px)
    # ------------------------------------------------------------------
    print("\n=== [Exp 3A-4] Optical Blur & Sensor Noise Robustness (w in [2.5, 7.0] px, +1px half-bias) ===")
    rob_rows = []
    for blur in [0.5, 1.0, 1.5]:
        for nstd in [0.01, 0.03, 0.05]:
            yt, yd, yt_tn = [], [], []
            for wt in [2.5, 4.0, 6.0]:
                for rep in range(6):
                    bg = bgs[(rep + int(wt * 2)) % len(bgs)]
                    img, mask = synthesize_crack(bg, wt, sigma_blur=blur, noise_std=nstd,
                                                 mask_bias_px=+1.0, contrast=0.40, angle_deg=float(rng.uniform(-70, 70)), rng=rng)
                    res = measure_crack_geometry(mask, img)
                    if res is not None:
                        yt.append(wt); yd.append(res["dtm_median"]); yt_tn.append(res["phys_median"])
            d_mae, _, _, _, _ = stats(yt, yd)
            t_mae, t_rmse, t_mre, t_bias, _ = stats(yt, yt_tn)
            print(f"  PSF sigma={blur:.1f}px | Noise={nstd:.2f} | DTM_MAE={d_mae:.3f}px | TN_MAE={t_mae:.3f}px | TN_Bias={t_bias:+.3f}px | MRE={t_mre:5.2f}%")
            rob_rows.append({"blur_sigma": blur, "noise_std": nstd, "DTM_MAE": d_mae, "TN_MAE": t_mae, "TN_Bias": t_bias, "TN_MRE": t_mre})
    with open(out_dir / "phantom_blur_noise.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rob_rows[0].keys())); w.writeheader(); w.writerows(rob_rows)

    # ------------------------------------------------------------------
    # Part B: TN-SPM Hyperparameter & Component Sensitivity Analysis
    # ------------------------------------------------------------------
    print("\n=== [Exp 3B] TN-SPM Hyperparameter & Component Sensitivity (Synthetic Core, N=60) ===")
    test_cases = []
    for wt in [2.0, 3.5, 5.5, 7.5]:
        for rep in range(15):
            bg = bgs[rep % len(bgs)]
            img, mask = synthesize_crack(bg, wt, sigma_blur=0.8, noise_std=0.025,
                                         mask_bias_px=+1.0, contrast=0.40, angle_deg=float(rng.uniform(-75, 75)), rng=rng)
            test_cases.append((wt, img, mask))

    configs = [
        ("Default (rho=0.45, sig=0.20, ord=3, 5-line, trim=4)", dict(shoulder_ratio=0.45, sigma_px=0.20, spline_order=3, band_half=2, trim_iters=4, use_first_shoulder=True)),
        ("rho = 0.30", dict(shoulder_ratio=0.30, sigma_px=0.20, spline_order=3, band_half=2, trim_iters=4, use_first_shoulder=True)),
        ("rho = 0.35", dict(shoulder_ratio=0.35, sigma_px=0.20, spline_order=3, band_half=2, trim_iters=4, use_first_shoulder=True)),
        ("rho = 0.55", dict(shoulder_ratio=0.55, sigma_px=0.20, spline_order=3, band_half=2, trim_iters=4, use_first_shoulder=True)),
        ("rho = 0.65", dict(shoulder_ratio=0.65, sigma_px=0.20, spline_order=3, band_half=2, trim_iters=4, use_first_shoulder=True)),
        ("sigma = 0.10 px", dict(shoulder_ratio=0.45, sigma_px=0.10, spline_order=3, band_half=2, trim_iters=4, use_first_shoulder=True)),
        ("sigma = 0.35 px", dict(shoulder_ratio=0.45, sigma_px=0.35, spline_order=3, band_half=2, trim_iters=4, use_first_shoulder=True)),
        ("sigma = 0.50 px", dict(shoulder_ratio=0.45, sigma_px=0.50, spline_order=3, band_half=2, trim_iters=4, use_first_shoulder=True)),
        ("Interp: Bilinear (order=1)", dict(shoulder_ratio=0.45, sigma_px=0.20, spline_order=1, band_half=2, trim_iters=4, use_first_shoulder=True)),
        ("Band: 1-line (t=0 only)", dict(shoulder_ratio=0.45, sigma_px=0.20, spline_order=3, band_half=0, trim_iters=4, use_first_shoulder=True)),
        ("Band: 3-line (t in [-1,1])", dict(shoulder_ratio=0.45, sigma_px=0.20, spline_order=3, band_half=1, trim_iters=4, use_first_shoulder=True)),
        ("w/o First-Shoulder (Naive FWHM)", dict(shoulder_ratio=0.45, sigma_px=0.20, spline_order=3, band_half=2, trim_iters=4, use_first_shoulder=False)),
    ]
    sens_rows = []
    for name, kw in configs:
        yt, yp = [], []
        for wt, img, mask in test_cases:
            out = measure_custom_tnspm(mask, img, **kw)
            if out is not None:
                yt.append(wt); yp.append(out[1])
        mae, rmse, mre, bias, r2 = stats(yt, yp)
        print(f"  {name:52s} | Valid={len(yt):2d}/60 | MAE={mae:.3f}px | Bias={bias:+.3f}px | R2={r2:.4f}")
        sens_rows.append({"Config": name, "Valid": len(yt), "MAE": mae, "RMSE": rmse, "MRE": mre, "Bias": bias, "R2": r2})
    with open(out_dir / "tnspm_sensitivity.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sens_rows[0].keys())); w.writeheader(); w.writerows(sens_rows)

    print(f"\n[DONE] Exp 3 saved to {out_dir} in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
