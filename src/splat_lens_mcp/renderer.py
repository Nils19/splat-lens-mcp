"""Headless offscreen multi-view contact-sheet renderer for 3DGS .ply clouds (pure CPU: NumPy + PIL).

Uses standard pinhole Z-up projection and the Okabe-Ito colorblind-safe palette
with zero EGL/OpenGL/CUDA display dependencies.
"""
from __future__ import annotations

import io
import math
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from splat_lens_mcp.geometry import load_cluster_labels, load_splat_cloud

# Okabe-Ito colorblind-safe palette (RGB 0..255)
COL_GT = (0, 158, 115)       # Bluish green
COL_PRED = (0, 114, 178)     # Blue
COL_PRED_ALT = (0, 166, 214) # Cyan
COL_WARN = (213, 94, 0)      # Vermilion
COL_ORANGE = (230, 159, 0)   # Orange
COL_AXIS_X = (213, 94, 0)
COL_AXIS_Y = (0, 158, 115)
COL_AXIS_Z = (0, 114, 178)


def _make_intrinsics(w: int, h: int, fovy_deg: float = 52.0) -> np.ndarray:
    f = (h / 2.0) / math.tan(math.radians(fovy_deg) / 2.0)
    return np.array([[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _look_at_w2c(pos: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    f = np.asarray(target, dtype=np.float64) - np.asarray(pos, dtype=np.float64)
    f /= max(float(np.linalg.norm(f)), 1e-9)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(f, up))) > 0.985:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    r = np.cross(f, up)
    r /= max(float(np.linalg.norm(r)), 1e-9)
    d = np.cross(f, r)
    return np.asarray(pos, dtype=np.float64), np.stack([r, d, f], axis=0)


def _project_persp(pts: np.ndarray, cam_pos: np.ndarray, R_w2c: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xc = (np.asarray(pts, dtype=np.float64) - cam_pos[None, :]) @ R_w2c.T
    z = xc[:, 2]
    sz = np.where(z > 1e-4, z, 1e-4)
    u = K[0, 0] * xc[:, 0] / sz + K[0, 2]
    v = K[1, 1] * xc[:, 1] / sz + K[1, 2]
    return np.column_stack([u, v]), z


def _project_ortho(
    pts: np.ndarray,
    center: np.ndarray,
    R_w2c: np.ndarray,
    w: int,
    h: int,
    span: float,
) -> tuple[np.ndarray, np.ndarray]:
    xc = (np.asarray(pts, dtype=np.float64) - center[None, :]) @ R_w2c.T
    scale = min(w, h) * 0.84 / max(span, 1e-4)
    u = xc[:, 0] * scale + w * 0.5
    v = xc[:, 1] * scale + h * 0.5
    depth = xc[:, 2] + 10.0  # positive depth for painter's sort
    return np.column_stack([u, v]), depth


def _box_edges(box: dict[str, Any]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Convert a box spec `{center, extents, yaw_deg?}` or `{min_xyz, max_xyz}` into 12 3D wireframe edges."""
    if "min_xyz" in box and "max_xyz" in box:
        lo = np.asarray(box["min_xyz"], dtype=np.float64)
        hi = np.asarray(box["max_xyz"], dtype=np.float64)
        ctr = 0.5 * (lo + hi)
        half = 0.5 * (hi - lo)
    else:
        ctr = np.asarray(box.get("center", [0.0, 0.0, 0.0]), dtype=np.float64)
        ext = np.asarray(box.get("extents", box.get("size", [0.1, 0.1, 0.1])), dtype=np.float64)
        half = 0.5 * ext
    yaw = math.radians(float(box.get("yaw_deg", 0.0)))
    cy, sy = math.cos(yaw), math.sin(yaw)
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    corners_loc = np.array(
        [
            [-half[0], -half[1], -half[2]], [half[0], -half[1], -half[2]],
            [half[0], half[1], -half[2]], [-half[0], half[1], -half[2]],
            [-half[0], -half[1], half[2]], [half[0], -half[1], half[2]],
            [half[0], half[1], half[2]], [-half[0], half[1], half[2]],
        ],
        dtype=np.float64,
    )
    C = corners_loc @ Rz.T + ctr[None, :]
    idx = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    return [(C[a], C[b]) for a, b in idx]


def _ellipsoid_rings(box: dict[str, Any], n_seg: int = 24) -> list[list[np.ndarray]]:
    """Optional 3D uncertainty ellipsoid `{center, uncertainty_std: [sx, sy, sz]}` -> 3 orthogonal 3D rings."""
    std = box.get("uncertainty_std")
    if not std:
        return []
    ctr = np.asarray(box.get("center", [0.0, 0.0, 0.0]), dtype=np.float64)
    s = np.asarray(std, dtype=np.float64) * 2.0  # 2-sigma contour
    th = np.linspace(0.0, 2.0 * math.pi, n_seg + 1)
    ct, st = np.cos(th), np.sin(th)
    z0 = np.zeros_like(th)
    rings = [
        np.column_stack([s[0] * ct, s[1] * st, z0]) + ctr[None, :],
        np.column_stack([s[0] * ct, z0, s[2] * st]) + ctr[None, :],
        np.column_stack([z0, s[1] * ct, s[2] * st]) + ctr[None, :],
    ]
    return [[r[i] for i in range(len(r))] for r in rings]


def _render_single_panel(
    pts: np.ndarray,
    cols_u8: np.ndarray,
    center: np.ndarray,
    span: float,
    cam_spec: dict[str, Any],
    w: int,
    h: int,
    pred_boxes: list[dict[str, Any]] | None,
    gt_boxes: list[dict[str, Any]] | None,
) -> Image.Image:
    """Render one crisp 3D splat panel with axes, scale bar, and wireframe overlays."""
    bg = np.array([245, 247, 250], dtype=np.uint8)
    img = np.broadcast_to(bg, (h, w, 3)).copy()
    zbuf = np.full((h, w), np.inf, dtype=np.float32)

    is_ortho = bool(cam_spec.get("ortho", False))
    cam_pos, R_w2c = _look_at_w2c(cam_spec["pos"], center)
    K = _make_intrinsics(w, h)

    def proj(P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if is_ortho:
            return _project_ortho(P, center, R_w2c, w, h, span)
        return _project_persp(P, cam_pos, R_w2c, K)

    # Render splat cloud via depth-sorted 3x3 rasterization
    uv, zz = proj(pts)
    ok = (zz > 0.05) & (uv[:, 0] >= 2) & (uv[:, 0] < w - 2) & (uv[:, 1] >= 2) & (uv[:, 1] < h - 2)
    if np.any(ok):
        u = np.round(uv[ok, 0]).astype(np.int32)
        v = np.round(uv[ok, 1]).astype(np.int32)
        z = zz[ok].astype(np.float32)
        c = cols_u8[ok]
        ord_i = np.argsort(-z)
        u, v, z, c = u[ord_i], v[ord_i], z[ord_i], c[ord_i]
        # Core 3x3 splat stamp
        for du in (-1, 0, 1):
            for dv in (-1, 0, 1):
                uu, vv = u + du, v + dv
                hit = z <= (zbuf[vv, uu] + 0.01)
                if np.any(hit):
                    img[vv[hit], uu[hit]] = c[hit]
                    zbuf[vv[hit], uu[hit]] = np.minimum(zbuf[vv[hit], uu[hit]], z[hit])

    pil_img = Image.fromarray(img, mode="RGB")
    draw = ImageDraw.Draw(pil_img)

    # Draw world coordinate axes triad at scene min corner
    axis_len = max(0.18, min(0.5, span * 0.18))
    origin_ax = center - np.array([span * 0.36, span * 0.36, span * 0.25])
    origin_ax[2] = float(pts[:, 2].min()) if len(pts) else 0.0
    ax_pts = np.vstack([
        origin_ax,
        origin_ax + [axis_len, 0, 0],
        origin_ax + [0, axis_len, 0],
        origin_ax + [0, 0, axis_len],
    ])
    ax_uv, ax_z = proj(ax_pts)
    if np.all(ax_z > 0.05):
        o_px = (float(ax_uv[0, 0]), float(ax_uv[0, 1]))
        for idx, (col_ax, lbl) in enumerate([(COL_AXIS_X, "X"), (COL_AXIS_Y, "Y"), (COL_AXIS_Z, "Z")], start=1):
            e_px = (float(ax_uv[idx, 0]), float(ax_uv[idx, 1]))
            draw.line([o_px, e_px], fill=col_ax, width=2)
            draw.text((e_px[0] + 2, e_px[1] - 6), lbl, fill=col_ax)

    # Helper to draw 3D boxes & ellipsoids
    def _draw_box_list(boxes: list[dict[str, Any]] | None, default_col: tuple[int, int, int], width: int = 2) -> None:
        if not boxes:
            return
        for b in boxes:
            col = tuple(b["color"]) if "color" in b else default_col
            for a, bpt in _box_edges(b):
                e_uv, e_z = proj(np.vstack([a, bpt]))
                if np.all(e_z > 0.05):
                    draw.line([(float(e_uv[0, 0]), float(e_uv[0, 1])), (float(e_uv[1, 0]), float(e_uv[1, 1]))], fill=col, width=width)
            for ring in _ellipsoid_rings(b):
                r_uv, r_z = proj(np.asarray(ring))
                if np.all(r_z > 0.05):
                    poly = [(float(r_uv[i, 0]), float(r_uv[i, 1])) for i in range(len(ring))]
                    draw.line(poly, fill=COL_PRED_ALT, width=1)
            if "label" in b and "center" in b:
                l_uv, l_z = proj(np.asarray([b["center"]]))
                if l_z[0] > 0.05:
                    draw.text((float(l_uv[0, 0]) + 4, float(l_uv[0, 1]) - 10), str(b["label"]), fill=col)

    _draw_box_list(gt_boxes, COL_GT, width=2)
    _draw_box_list(pred_boxes, COL_PRED, width=2)

    # Metric scale bar at bottom-left
    bar_m = 0.5 if span >= 1.2 else (0.2 if span >= 0.45 else 0.1)
    if is_ortho:
        px_per_m = min(w, h) * 0.84 / max(span, 1e-4)
    else:
        dist_c = max(float(np.linalg.norm(cam_pos - center)), 0.2)
        px_per_m = float(K[0, 0]) / dist_c
    bar_px = max(16.0, min(w * 0.35, bar_m * px_per_m))
    bx0, by0 = 14, h - 16
    draw.line([(bx0, by0), (bx0 + bar_px, by0)], fill=(40, 45, 55), width=3)
    draw.line([(bx0, by0 - 4), (bx0, by0 + 4)], fill=(40, 45, 55), width=2)
    draw.line([(bx0 + bar_px, by0 - 4), (bx0 + bar_px, by0 + 4)], fill=(40, 45, 55), width=2)
    draw.text((bx0 + 4, by0 - 16), f"{int(round(bar_m * 100))} cm", fill=(40, 45, 55))

    # Crisp panel header badge
    title = cam_spec["name"]
    draw.rectangle([(8, 8), (8 + 7 * len(title) + 12, 26)], fill=(30, 36, 46))
    draw.text((14, 11), title, fill=(248, 250, 252))

    # Border
    draw.rectangle([(0, 0), (w - 1, h - 1)], outline=(200, 208, 218), width=1)
    return pil_img


def render_multiview_contact_sheet(
    ply_path: str,
    pred_boxes: list[dict[str, Any]] | None = None,
    gt_boxes: list[dict[str, Any]] | None = None,
    views: str = "orbit_4+top",
    highlight_cluster: int | None = None,
    cluster_labels_path: str | None = None,
    up_axis: str = "z",
    panel_size: int = 384,
    max_points: int = 80_000,
) -> tuple[bytes, dict[str, Any]]:
    """Render a 2x3 (or 2x2) multi-view contact sheet PNG + camera pose metadata."""
    cloud = load_splat_cloud(ply_path, up_axis=up_axis)
    keep = cloud.opacity >= 0.05
    if int(keep.sum()) == 0:
        keep = np.ones(len(cloud.p), dtype=bool)
    pts = cloud.p[keep]
    cols = cloud.c[keep].copy()

    # Optional cluster highlighting (dims background splats, accents selected cluster in bright orange/cyan)
    if highlight_cluster is not None and cluster_labels_path is not None:
        labs = load_cluster_labels(cluster_labels_path, len(cloud.p))[keep]
        sel = labs == int(highlight_cluster)
        cols[~sel] = cols[~sel] * 0.45 + 0.45  # softly wash out background
        if sel.any():
            cols[sel] = np.clip(cols[sel] * 0.55 + np.array([0.0, 0.45, 0.70]) * 0.45, 0.0, 1.0)

    if len(pts) > max_points:
        idx = np.linspace(0, len(pts) - 1, max_points).astype(int)
        pts = pts[idx]
        cols = cols[idx]
    cols_u8 = np.clip(np.round(cols * 255.0), 0, 255).astype(np.uint8)

    bmin, bmax = pts.min(axis=0).astype(np.float64), pts.max(axis=0).astype(np.float64)
    center = 0.5 * (bmin + bmax)
    span = max(float(np.linalg.norm(bmax - bmin)), 0.35)
    rad = span * 1.18

    def _orbit(az_deg: float, elev_deg: float, name: str) -> dict[str, Any]:
        az, el = math.radians(az_deg), math.radians(elev_deg)
        pos = center + np.array([
            rad * math.cos(el) * math.cos(az),
            rad * math.cos(el) * math.sin(az),
            rad * math.sin(el),
        ])
        return dict(name=name, pos=pos, ortho=False)

    if views == "orbit_4":
        cam_specs = [
            _orbit(-90, 28, "Orbit 0 deg"),
            _orbit(0, 28, "Orbit 90 deg"),
            _orbit(90, 28, "Orbit 180 deg"),
            _orbit(180, 28, "Orbit 270 deg"),
        ]
        grid_r, grid_c = 2, 2
    else:
        # Default "orbit_4+top": 2x3 contact sheet (4 azimuth orbits + top-down ortho + front elevation)
        cam_specs = [
            _orbit(-90, 28, "Orbit 0 deg"),
            _orbit(0, 28, "Orbit 90 deg"),
            _orbit(90, 28, "Orbit 180 deg"),
            _orbit(180, 28, "Orbit 270 deg"),
            dict(name="Top-Down (Ortho)", pos=center + np.array([0.0, -0.01, rad * 1.4]), ortho=True),
            dict(name="Front Elevation", pos=center + np.array([0.0, -rad * 1.2, 0.04]), ortho=True),
        ]
        grid_r, grid_c = 2, 3

    panels = [
        _render_single_panel(pts, cols_u8, center, span, cs, panel_size, panel_size, pred_boxes, gt_boxes)
        for cs in cam_specs
    ]

    sheet = Image.new("RGB", (grid_c * panel_size, grid_r * panel_size), (235, 238, 243))
    for idx, pimg in enumerate(panels):
        r, c = divmod(idx, grid_c)
        sheet.paste(pimg, (c * panel_size, r * panel_size))

    buf = io.BytesIO()
    sheet.save(buf, format="PNG", optimize=True)
    png_bytes = buf.getvalue()

    meta = dict(
        ply_path=str(ply_path),
        views=views,
        grid=f"{grid_r}x{grid_c}",
        image_size_px=[grid_c * panel_size, grid_r * panel_size],
        rendered_splats=int(len(pts)),
        scene_center_xyz=[round(float(v), 4) for v in center],
        scene_span_m=round(span, 4),
        n_gt_boxes=len(gt_boxes or []),
        n_pred_boxes=len(pred_boxes or []),
        cameras=[
            dict(name=cs["name"], ortho=cs["ortho"], pos=[round(float(v), 3) for v in cs["pos"]])
            for cs in cam_specs
        ],
    )
    return png_bytes, meta
