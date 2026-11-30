"""Exact 3D Gaussian Splatting (.ply / .npz) array loaders, LRU caching, and geometric scene analysis.

Operates in a right-handed Z-up world frame (`R_ZUP_FROM_CV = diag(1, -1, -1)`), with
minimum-area plan-view OBBs, nearest-neighbor scale estimation, and PCA normal/tilt metrics.
"""
from __future__ import annotations

import math
import os
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from plyfile import PlyData
from scipy.spatial import ConvexHull, cKDTree

SH_C0 = 0.28209479177387814
R_ZUP_FROM_CV = np.diag([1.0, -1.0, -1.0]).astype(np.float64)  # OpenCV +z down -> Z-up (det = +1)
R_ZUP_FROM_YUP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)  # Y-up -> Z-up

MAX_CACHE_ENTRIES = 16


@dataclass(frozen=True)
class SplatCloud:
    """Normalized in-memory representation of a 3D Gaussian Splat / point cloud (Z-up meters)."""

    p: np.ndarray        # (N, 3) float32 centers
    n: np.ndarray        # (N, 3) float32 unit normals
    c: np.ndarray        # (N, 3) float32 RGB in [0, 1]
    opacity: np.ndarray  # (N,) float32 opacity in [0, 1]
    scales: np.ndarray   # (N, 3) float32 positive Gaussian std devs (meters)
    source_path: str
    has_sh_color: bool = False
    has_explicit_normals: bool = False


_CACHE: "OrderedDict[tuple[str, int, str], SplatCloud]" = OrderedDict()


def clear_cache() -> None:
    _CACHE.clear()


def cache_info() -> dict[str, Any]:
    return {"entries": len(_CACHE), "max_entries": MAX_CACHE_ENTRIES, "keys": [k[0] for k in _CACHE]}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x.astype(np.float64), -30.0, 30.0)
    return (1.0 / (1.0 + np.exp(-x_clip))).astype(np.float32)


def _estimate_spacing(pts: np.ndarray, max_sub: int = 4096) -> float:
    """Mean nearest-neighbor spacing in meters."""
    n = len(pts)
    if n < 2:
        return 0.01
    if n > max_sub:
        idx = np.linspace(0, n - 1, max_sub).astype(int)
        sub = pts[idx]
    else:
        sub = pts
    d, _ = cKDTree(sub).query(sub, k=2)
    return float(max(np.mean(d[:, 1]), 1e-4))


def _estimate_normals(pts: np.ndarray, k: int = 12, max_pts_exact: int = 40_000) -> np.ndarray:
    """Fast local PCA normals oriented upward (z >= 0) when .ply lacks explicit normals."""
    n = len(pts)
    if n < 4:
        return np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (n, 1))
    if n > max_pts_exact:
        # Subsample k-NN centers and broadcast to nearest neighbor for speed on large 3DGS clouds
        idx = np.linspace(0, n - 1, max_pts_exact).astype(int)
        sub = pts[idx]
        sub_n = _estimate_normals(sub, k=k, max_pts_exact=max_pts_exact)
        _, nn = cKDTree(sub).query(pts, k=1)
        return sub_n[nn]
    kk = min(k, n)
    _, nb = cKDTree(pts).query(pts, k=kk)
    Q = pts[nb] - pts[nb].mean(axis=1, keepdims=True)
    _, _, vt = np.linalg.svd(Q, full_matrices=False)
    N = vt[:, 2].astype(np.float32)
    flip = N[:, 2] < 0.0
    N[flip] *= -1.0
    norms = np.linalg.norm(N, axis=1, keepdims=True)
    return N / np.maximum(norms, 1e-6)


def load_splat_cloud(path: str | os.PathLike[str], up_axis: str = "z") -> SplatCloud:
    """Load a 3DGS .ply (or .npz/.npy) point cloud into a cached Z-up SplatCloud.

    Cache key is `(resolved_path, mtime_ns, up_axis)` so modified files reload cleanly.
    `up_axis` accepts `"z"` (default, Z-up), `"y"` (Y-up -> Z-up), or `"cv"` (OpenCV +z down -> Z-up).
    """
    p_obj = Path(path).expanduser().resolve()
    if not p_obj.exists():
        raise FileNotFoundError(f"Point cloud / 3DGS file not found: {p_obj}")
    mtime_ns = p_obj.stat().st_mtime_ns
    key = (str(p_obj), mtime_ns, up_axis.lower())
    if key in _CACHE:
        _CACHE.move_to_end(key)
        return _CACHE[key]

    ext = p_obj.suffix.lower()
    if ext == ".ply":
        cloud = _load_ply(p_obj)
    elif ext == ".npz":
        cloud = _load_npz(p_obj)
    elif ext == ".npy":
        arr = np.asarray(np.load(p_obj), dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] < 3:
            raise ValueError(f"Expected (N, >=3) array in {p_obj}, got {arr.shape}")
        pts = arr[:, :3]
        cols = arr[:, 3:6] if arr.shape[1] >= 6 else np.full_like(pts, 0.65)
        if cols.max() > 1.5:
            cols = cols / 255.0
        sp = _estimate_spacing(pts)
        cloud = SplatCloud(
            p=pts,
            n=_estimate_normals(pts),
            c=np.clip(cols, 0.0, 1.0).astype(np.float32),
            opacity=np.ones(len(pts), dtype=np.float32),
            scales=np.full((len(pts), 3), sp, dtype=np.float32),
            source_path=str(p_obj),
        )
    else:
        raise ValueError(f"Unsupported file format {ext!r}; expected .ply, .npz, or .npy")

    # Apply coordinate conversion to Z-up if requested
    ua = up_axis.lower()
    if ua == "y":
        R = R_ZUP_FROM_YUP
        cloud = SplatCloud(
            p=(cloud.p.astype(np.float64) @ R.T).astype(np.float32),
            n=(cloud.n.astype(np.float64) @ R.T).astype(np.float32),
            c=cloud.c,
            opacity=cloud.opacity,
            scales=cloud.scales,
            source_path=cloud.source_path,
            has_sh_color=cloud.has_sh_color,
            has_explicit_normals=cloud.has_explicit_normals,
        )
    elif ua == "cv":
        R = R_ZUP_FROM_CV
        cloud = SplatCloud(
            p=(cloud.p.astype(np.float64) @ R.T).astype(np.float32),
            n=(cloud.n.astype(np.float64) @ R.T).astype(np.float32),
            c=cloud.c,
            opacity=cloud.opacity,
            scales=cloud.scales,
            source_path=cloud.source_path,
            has_sh_color=cloud.has_sh_color,
            has_explicit_normals=cloud.has_explicit_normals,
        )

    _CACHE[key] = cloud
    while len(_CACHE) > MAX_CACHE_ENTRIES:
        _CACHE.popitem(last=False)
    return cloud


def _load_npz(p_obj: Path) -> SplatCloud:
    """Load a compressed `.npz` point cloud (`p`, and optional `n`, `c`, `s`/`scales`, `opacity`)."""
    z = np.load(p_obj)
    pts = np.asarray(z["p"], dtype=np.float32)
    nrm = np.asarray(z["n"], dtype=np.float32) if "n" in z.files else _estimate_normals(pts)
    col = np.asarray(z["c"], dtype=np.float32) if "c" in z.files else np.full_like(pts, 0.65)
    if len(col) and col.max() > 1.5:
        col = col / 255.0
    if "scales" in z.files:
        sc = np.asarray(z["scales"], dtype=np.float32)
    elif "s" in z.files:
        s_val = float(np.asarray(z["s"]).mean())
        sc = np.full((len(pts), 3), max(s_val, 1e-4), dtype=np.float32)
    else:
        sc = np.full((len(pts), 3), _estimate_spacing(pts), dtype=np.float32)
    op = np.asarray(z["opacity"], dtype=np.float32) if "opacity" in z.files else np.ones(len(pts), dtype=np.float32)
    return SplatCloud(
        p=pts,
        n=nrm,
        c=np.clip(col, 0.0, 1.0).astype(np.float32),
        opacity=np.clip(op, 0.0, 1.0).astype(np.float32),
        scales=sc,
        source_path=str(p_obj),
        has_explicit_normals="n" in z.files,
    )


def _load_ply(p_obj: Path) -> SplatCloud:
    """Parse standard 3DGS .ply (f_dc_0..2, opacity, scale_0..2) or standard RGB point-cloud .ply."""
    ply = PlyData.read(str(p_obj))
    if "vertex" not in ply:
        raise ValueError(f"PLY file {p_obj} has no 'vertex' element")
    v = ply["vertex"]
    names = set(v.data.dtype.names or ())
    if not {"x", "y", "z"}.issubset(names):
        raise ValueError(f"PLY vertex missing x/y/z properties; found {sorted(names)}")

    pts = np.column_stack([np.asarray(v["x"]), np.asarray(v["y"]), np.asarray(v["z"])]).astype(np.float32)
    n_pts = len(pts)

    # Filter out non-finite vertices
    finite = np.isfinite(pts).all(axis=1)
    if not finite.all():
        pts = pts[finite]
        n_pts = len(pts)

    def _prop(key: str) -> np.ndarray:
        arr = np.asarray(v[key])
        return arr[finite] if not finite.all() else arr

    # Normals
    has_nrm = {"nx", "ny", "nz"}.issubset(names)
    if has_nrm:
        nrm = np.column_stack([_prop("nx"), _prop("ny"), _prop("nz")]).astype(np.float32)
        nlen = np.linalg.norm(nrm, axis=1, keepdims=True)
        if float((nlen > 1e-5).mean()) > 0.5:
            nrm = nrm / np.maximum(nlen, 1e-6)
        else:
            has_nrm = False
            nrm = _estimate_normals(pts)
    else:
        nrm = _estimate_normals(pts)

    # Colors: 3DGS SH DC (f_dc_0..2) or standard RGB (red/green/blue or r/g/b)
    has_sh = {"f_dc_0", "f_dc_1", "f_dc_2"}.issubset(names)
    if has_sh:
        dc = np.column_stack([_prop("f_dc_0"), _prop("f_dc_1"), _prop("f_dc_2")]).astype(np.float32)
        col = np.clip(0.5 + SH_C0 * dc, 0.0, 1.0).astype(np.float32)
    elif {"red", "green", "blue"}.issubset(names):
        col = np.column_stack([_prop("red"), _prop("green"), _prop("blue")]).astype(np.float32)
        if n_pts and col.max() > 1.5:
            col = col / 255.0
        col = np.clip(col, 0.0, 1.0)
    elif {"r", "g", "b"}.issubset(names):
        col = np.column_stack([_prop("r"), _prop("g"), _prop("b")]).astype(np.float32)
        if n_pts and col.max() > 1.5:
            col = col / 255.0
        col = np.clip(col, 0.0, 1.0)
    else:
        col = np.full((n_pts, 3), 0.65, dtype=np.float32)

    # Opacity (3DGS stores logit opacity; handle both logit and [0,1])
    if "opacity" in names:
        op_raw = _prop("opacity").astype(np.float32)
        if n_pts and (op_raw.min() < -0.05 or op_raw.max() > 1.05):
            op = _sigmoid(op_raw)
        else:
            op = np.clip(op_raw, 0.0, 1.0)
    else:
        op = np.ones(n_pts, dtype=np.float32)

    # Scales (3DGS stores log-scale; handle both log-scale and linear positive scale)
    if {"scale_0", "scale_1", "scale_2"}.issubset(names):
        sc_raw = np.column_stack([_prop("scale_0"), _prop("scale_1"), _prop("scale_2")]).astype(np.float32)
        if n_pts and sc_raw.min() < 0.0:
            sc = np.exp(np.clip(sc_raw, -12.0, 2.0)).astype(np.float32)
        else:
            sc = np.clip(sc_raw, 1e-5, 10.0).astype(np.float32)
    else:
        sp = _estimate_spacing(pts)
        sc = np.full((n_pts, 3), sp, dtype=np.float32)

    return SplatCloud(
        p=pts,
        n=nrm,
        c=col,
        opacity=op,
        scales=sc,
        source_path=str(p_obj),
        has_sh_color=has_sh,
        has_explicit_normals=has_nrm,
    )


def min_rect_2d(pts_xy: np.ndarray) -> tuple[np.ndarray, float, float, np.ndarray]:
    """Minimum-area enclosing 2D rectangle -> (center (2,), half_len >= half_wid, long_axis_unit (2,))."""
    P = np.asarray(pts_xy, dtype=np.float64)
    if len(P) < 3:
        c = P.mean(axis=0) if len(P) else np.zeros(2)
        return c, 0.005, 0.005, np.array([1.0, 0.0])
    try:
        H = P[ConvexHull(P).vertices]
    except Exception:
        H = P
    best = None
    for i in range(len(H)):
        e = H[(i + 1) % len(H)] - H[i]
        nl = float(np.linalg.norm(e))
        if nl < 1e-9:
            continue
        t = e / nl
        q = np.array([-t[1], t[0]])
        a, b = H @ t, H @ q
        ar = float((a.max() - a.min()) * (b.max() - b.min()))
        if best is None or ar < best[0]:
            best = (ar, t, q, a, b)
    if best is None:
        c = P.mean(axis=0)
        return c, 0.005, 0.005, np.array([1.0, 0.0])
    _, t, q, a, b = best
    c = t * (a.max() + a.min()) / 2.0 + q * (b.max() + b.min()) / 2.0
    ea, eb = float((a.max() - a.min()) / 2.0), float((b.max() - b.min()) / 2.0)
    return (c, ea, eb, t) if ea >= eb else (c, eb, ea, q)


def estimate_floor_and_supports(
    pts: np.ndarray,
    nrm: np.ndarray,
    floor_z: float | None = None,
    bin_m: float = 0.015,
    min_support_pts: int = 80,
) -> tuple[float, list[dict[str, Any]]]:
    """Estimate dominant floor Z and horizontal support planes (tables / shelves) from Z-up cloud."""
    z = pts[:, 2].astype(np.float64)
    if len(z) == 0:
        return (0.0 if floor_z is None else float(floor_z)), []

    # Candidate horizontal points (either near-vertical normal or lowest 20% for floor)
    up_mask = np.abs(nrm[:, 2]) >= 0.78
    z_cand = z[up_mask] if int(up_mask.sum()) >= 50 else z

    z_min, z_max = float(z_cand.min()), float(z_cand.max())
    edges = np.arange(z_min - bin_m, z_max + 2.0 * bin_m, bin_m)
    if len(edges) < 2:
        fz = float(z_min) if floor_z is None else float(floor_z)
        return fz, []
    hist, _ = np.histogram(z_cand, bins=edges)
    centers = 0.5 * (edges[:-1] + edges[1:])

    # Floor: lowest significant peak within bottom 25 cm of cloud (or user-provided floor_z)
    if floor_z is None:
        low_bins = np.flatnonzero((centers <= z_min + 0.25) & (hist >= max(20, int(0.01 * len(z_cand)))))
        if len(low_bins):
            f_bin = int(low_bins[int(np.argmax(hist[low_bins]))])
            fz = float(np.median(z_cand[np.abs(z_cand - centers[f_bin]) <= bin_m]))
        else:
            fz = float(np.quantile(z, 0.02))
    else:
        fz = float(floor_z)

    # Raised horizontal support surfaces (>= 18 cm above floor)
    supports: list[dict[str, Any]] = []
    used = np.zeros(len(hist), dtype=bool)
    order = np.argsort(-hist)
    for bi in order:
        if used[bi] or hist[bi] < min_support_pts:
            continue
        zc = float(centers[bi])
        if zc < fz + 0.18:
            continue
        # Suppress neighboring bins within 5 cm
        used[np.abs(centers - zc) <= 0.05] = True
        sel = (np.abs(z - zc) <= 0.018) & (up_mask if int(up_mask.sum()) >= 50 else True)
        if int(sel.sum()) < min_support_pts:
            continue
        sp = pts[sel]
        c2, hl, hw, ax2 = min_rect_2d(sp[:, :2])
        area_m2 = float((2.0 * hl) * (2.0 * hw))
        if area_m2 < 0.06:
            continue
        supports.append(
            dict(
                id=f"S{len(supports) + 1}",
                z_top=round(float(np.median(sp[:, 2])), 4),
                height_above_floor_m=round(float(np.median(sp[:, 2]) - fz), 4),
                center_xy=[round(float(c2[0]), 4), round(float(c2[1]), 4)],
                extents_xy_m=[round(float(2.0 * hl), 4), round(float(2.0 * hw), 4)],
                area_m2=round(area_m2, 4),
                long_axis_xy=[round(float(ax2[0]), 4), round(float(ax2[1]), 4)],
                n_points=int(sel.sum()),
            )
        )
    supports.sort(key=lambda s: s["z_top"])
    for idx, s in enumerate(supports, start=1):
        s["id"] = f"S{idx}"
    return round(fz, 4), supports


def load_cluster_labels(labels_path: str | os.PathLike[str], n_expected: int) -> np.ndarray:
    """Load per-point integer cluster IDs from .npy, .npz, or .json."""
    lp = Path(labels_path).expanduser().resolve()
    if not lp.exists():
        raise FileNotFoundError(f"Cluster labels file not found: {lp}")
    ext = lp.suffix.lower()
    if ext == ".npy":
        lab = np.asarray(np.load(lp), dtype=np.int64).ravel()
    elif ext == ".npz":
        z = np.load(lp)
        k = "labels" if "labels" in z.files else z.files[0]
        lab = np.asarray(z[k], dtype=np.int64).ravel()
    elif ext == ".json":
        raw = json_load(lp)
        lab = np.asarray(raw["labels"] if isinstance(raw, dict) else raw, dtype=np.int64).ravel()
    else:
        raise ValueError(f"Unsupported cluster labels format: {ext!r}")
    if len(lab) != n_expected:
        raise ValueError(f"Cluster labels length ({len(lab)}) != cloud point count ({n_expected})")
    return lab


def json_load(p: Path) -> Any:
    import json
    return json.loads(p.read_text())


def _point_above_support(xy: np.ndarray, sup: dict[str, Any], margin: float = 0.04) -> bool:
    c = np.asarray(sup["center_xy"], dtype=np.float64)
    ax = np.asarray(sup["long_axis_xy"], dtype=np.float64)
    n = np.array([-ax[1], ax[0]])
    d = xy - c
    hl = 0.5 * float(sup["extents_xy_m"][0]) + margin
    hw = 0.5 * float(sup["extents_xy_m"][1]) + margin
    return abs(float(d @ ax)) <= hl and abs(float(d @ n)) <= hw


def inspect_scene(
    ply_path: str,
    cluster_labels_path: str | None = None,
    floor_z: float | None = None,
    up_axis: str = "z",
    min_opacity: float = 0.05,
) -> dict[str, Any]:
    """Full exact geometric inspection of a 3DGS .ply / point cloud scene."""
    cloud = load_splat_cloud(ply_path, up_axis=up_axis)
    keep = cloud.opacity >= float(min_opacity)
    if int(keep.sum()) == 0:
        keep = np.ones(len(cloud.p), dtype=bool)
    pts = cloud.p[keep]
    nrm = cloud.n[keep]
    col = cloud.c[keep]
    op = cloud.opacity[keep]
    sc = cloud.scales[keep]

    fz, supports = estimate_floor_and_supports(pts, nrm, floor_z=floor_z)
    bmin = pts.min(axis=0).astype(np.float64)
    bmax = pts.max(axis=0).astype(np.float64)

    result: dict[str, Any] = dict(
        ply_path=str(Path(ply_path).expanduser().resolve()),
        up_axis=up_axis,
        total_splats=int(len(cloud.p)),
        visible_splats=int(len(pts)),
        has_sh_color=cloud.has_sh_color,
        has_explicit_normals=cloud.has_explicit_normals,
        scene_bounds=dict(
            min_xyz=[round(float(v), 4) for v in bmin],
            max_xyz=[round(float(v), 4) for v in bmax],
            extents_m=[round(float(v), 4) for v in (bmax - bmin)],
        ),
        opacity_stats=dict(
            min=round(float(op.min()), 4),
            median=round(float(np.median(op)), 4),
            max=round(float(op.max()), 4),
        ),
        scale_median_m=[round(float(v), 5) for v in np.median(sc, axis=0)],
        floor_z_m=fz,
        supports=supports,
        clusters=[],
        pairwise_clearances_m=[],
    )

    if cluster_labels_path is not None:
        labels_full = load_cluster_labels(cluster_labels_path, len(cloud.p))
        labels = labels_full[keep]
        cids = [int(c) for c in np.unique(labels) if c >= 0]
        c_pts_map: dict[int, np.ndarray] = {}
        clusters_out: list[dict[str, Any]] = []

        for cid in cids:
            m = labels == cid
            cp = pts[m].astype(np.float64)
            if len(cp) < 4:
                continue
            c_pts_map[cid] = cp
            cmin, cmax = cp.min(axis=0), cp.max(axis=0)
            c2, hl, hw, ax2 = min_rect_2d(cp[:, :2])
            z_bot = float(np.quantile(cp[:, 2], 0.01))
            z_top = float(np.quantile(cp[:, 2], 0.99))
            yaw_deg = math.degrees(math.atan2(float(ax2[1]), float(ax2[0])) % math.pi)

            # 3D PCA up-axis tilt relative to world +Z
            centered = cp - cp.mean(axis=0, keepdims=True)
            _, _, vt = np.linalg.svd(centered, full_matrices=False)
            iz = int(np.argmax(np.abs(vt[:, 2])))
            tvec = vt[iz].copy()
            if tvec[2] < 0:
                tvec = -tvec
            tilt_deg = math.degrees(math.acos(float(np.clip(tvec[2], -1.0, 1.0))))

            # Nearest support surface beneath this cluster
            nearest_sup = "floor"
            nearest_z = fz
            for sup in supports:
                if sup["z_top"] <= z_bot + 0.035 and _point_above_support(c2, sup):
                    if sup["z_top"] > nearest_z:
                        nearest_z = float(sup["z_top"])
                        nearest_sup = sup["id"]
            h_above = float(z_bot - nearest_z)

            clusters_out.append(
                dict(
                    cluster_id=cid,
                    n_splats=int(len(cp)),
                    centroid_xyz=[round(float(v), 4) for v in cp.mean(axis=0)],
                    aabb_min_xyz=[round(float(v), 4) for v in cmin],
                    aabb_max_xyz=[round(float(v), 4) for v in cmax],
                    aabb_extents_m=[round(float(v), 4) for v in (cmax - cmin)],
                    obb_plan_center_xy=[round(float(c2[0]), 4), round(float(c2[1]), 4)],
                    obb_extents_lwh_m=[round(float(2.0 * hl), 4), round(float(2.0 * hw), 4), round(max(z_top - z_bot, 0.005), 4)],
                    obb_yaw_deg=round(yaw_deg, 2),
                    pca_tilt_deg=round(tilt_deg, 2),
                    nearest_support=nearest_sup,
                    support_z_m=round(nearest_z, 4),
                    height_above_support_m=round(h_above, 4),
                    mean_rgb=[round(float(v), 3) for v in col[m].mean(axis=0)],
                )
            )
        result["clusters"] = clusters_out

        # Exact pairwise minimum 3D clearance distances (up to 32 largest clusters)
        top_cids = sorted(c_pts_map.keys(), key=lambda k: -len(c_pts_map[k]))[:32]
        trees = {cid: cKDTree(c_pts_map[cid]) for cid in top_cids}
        pairs: list[dict[str, Any]] = []
        for i in range(len(top_cids)):
            for j in range(i + 1, len(top_cids)):
                a, b = top_cids[i], top_cids[j]
                d_ab, _ = trees[b].query(c_pts_map[a], k=1)
                min_d = float(np.min(d_ab))
                pairs.append(dict(cluster_a=a, cluster_b=b, min_clearance_m=round(min_d, 4), touching=bool(min_d <= 0.015)))
        pairs.sort(key=lambda r: r["min_clearance_m"])
        result["pairwise_clearances_m"] = pairs

    return result
