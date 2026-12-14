"""
Physical-Domain Sub-Pixel Crack Width & Length Measurement (Path 2, v2.2 Fast).
Decouples width quantification from annotation polygon boundaries via
band-averaged normal intensity profiles and first-valid-shoulder FWHM.
"""
import cv2
import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter1d, convolve, spline_filter
from skimage.morphology import skeletonize


def prune_skeleton(skel: np.ndarray, trim_iters: int = 4) -> np.ndarray:
    """Iteratively prune skeleton endpoints and remove branch junctions (keep degree == 2)."""
    sk = skel.astype(np.uint8).copy()
    nb_kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    for _ in range(trim_iters):
        deg = convolve(sk, nb_kernel, mode="constant", cval=0)
        sk[(sk == 1) & (deg <= 1)] = 0
    deg = convolve(sk, nb_kernel, mode="constant", cval=0)
    return (sk == 1) & (deg == 2)


def skeleton_arc_length(skel_bin: np.ndarray) -> float:
    """Estimate crack skeleton length in pixels using 8-connected step weighting without L-corner double counting."""
    sk = (skel_bin > 0).astype(np.uint8)
    if sk.sum() == 0:
        return 0.0
    hv = int(np.sum(sk[:, :-1] & sk[:, 1:]) + np.sum(sk[:-1, :] & sk[1:, :]))
    d1 = sk[:-1, :-1] & sk[1:, 1:] & (~sk[:-1, 1:]) & (~sk[1:, :-1])
    d2 = sk[:-1, 1:] & sk[1:, :-1] & (~sk[:-1, :-1]) & (~sk[1:, 1:])
    diag = int(np.sum(d1) + np.sum(d2))
    return float(hv + diag * np.sqrt(2.0))


def _find_wall_first_shoulder(s, prof_s, c_idx, side, I_bg_far, shoulder_ratio=0.45):
    I_min = prof_s[c_idx]
    c_ref = I_bg_far - I_min
    if c_ref < 0.04:
        return None
    if side == "L":
        ids = np.where((s < s[c_idx]) & (s >= s[c_idx] - 9.0))[0][::-1]
    else:
        ids = np.where((s > s[c_idx]) & (s <= s[c_idx] + 9.0))[0]
    if len(ids) < 5:
        return None

    shoulder_pos = None
    for j in range(2, len(ids) - 1):
        k = ids[j]
        if prof_s[k] >= prof_s[ids[j - 1]] and prof_s[k] >= prof_s[ids[j + 1]]:
            if (prof_s[k] - I_min) >= shoulder_ratio * c_ref:
                shoulder_pos = j
                break

    if shoulder_pos is not None:
        I_shoulder = min(float(prof_s[ids[shoulder_pos]]), float(I_bg_far))
        scan_ids = ids[:shoulder_pos + 1]
    else:
        I_shoulder = float(I_bg_far)
        scan_ids = ids

    thr = I_min + 0.5 * (I_shoulder - I_min)
    for j in range(1, len(scan_ids)):
        k0, k1 = scan_ids[j - 1], scan_ids[j]
        if prof_s[k1] >= thr:
            alpha = np.clip((thr - prof_s[k0]) / ((prof_s[k1] - prof_s[k0]) + 1e-8), 0.0, 1.0)
            return float(s[k0] + alpha * (s[k1] - s[k0]))
    return None


def measure_crack_geometry(
    mask_bin: np.ndarray,
    gray: np.ndarray,
    sigma_px: float = 0.20,
    max_pts: int = 40,
    trim_iters: int = 4,
    return_sections: bool = False,
):
    """
    Measure crack length (px) and width (px) using both DTM baseline and Path2-v2.2.
    Args:
        mask_bin: Binary crack mask (H, W), values in {0, 1}.
        gray: Normalized grayscale image (H, W), float32 in [0, 1].
    Returns:
        dict with median/mean/p95 width (DTM & Path2), skeleton length, valid section count.
        Returns None if insufficient valid skeleton points.
    """
    mask_u8 = (mask_bin > 0).astype(np.uint8)
    if mask_u8.sum() < 30:
        return None

    dist = cv2.distanceTransform(mask_u8, cv2.DIST_L2, 5)
    skel_full = skeletonize(mask_u8 > 0).astype(np.uint8)
    length_px = skeleton_arc_length(skel_full)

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
    t_offsets = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float32)
    gray_sp = spline_filter(gray.astype(np.float32), order=3, mode="nearest")
    dtm_ws, phys_ws, sections = [], [], []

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
        profs = map_coordinates(gray_sp, [Y_g, X_g], order=3, mode="nearest", prefilter=False)
        prof_s = gaussian_filter1d(profs.mean(axis=0), sigma=sigma_px * 10.0)

        c_win = np.abs(s) <= 3.5
        c_idx = np.where(c_win)[0][np.argmin(prof_s[c_win])]
        s_min = s[c_idx]

        bg_L = (s >= s_min - 11.0) & (s <= s_min - 4.0)
        bg_R = (s >= s_min + 4.0) & (s <= s_min + 11.0)
        if not bg_L.any() or not bg_R.any():
            continue

        s_L = _find_wall_first_shoulder(s, prof_s, c_idx, "L", np.percentile(prof_s[bg_L], 75))
        s_R = _find_wall_first_shoulder(s, prof_s, c_idx, "R", np.percentile(prof_s[bg_R], 75))
        if s_L is None or s_R is None:
            continue

        w_phys = s_R - s_L
        w_dtm = 2.0 * d_local
        if 0.8 <= w_phys <= 20.0:
            dtm_ws.append(w_dtm)
            phys_ws.append(w_phys)
            if return_sections:
                sections.append((x0, y0, nx, ny, s_L, s_R, w_dtm, w_phys))

    if len(phys_ws) < 5:
        return None

    res = {
        "length_px": length_px,
        "n_sections": len(phys_ws),
        "dtm_median": float(np.median(dtm_ws)),
        "dtm_p95": float(np.percentile(dtm_ws, 95)),
        "phys_median": float(np.median(phys_ws)),
        "phys_mean": float(np.mean(phys_ws)),
        "phys_p95": float(np.percentile(phys_ws, 95)),
    }
    if return_sections:
        res["sections"] = sections
    return res
