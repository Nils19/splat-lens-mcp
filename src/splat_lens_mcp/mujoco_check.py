"""Optional MuJoCo contact penetration check & forward-rollout pose comparison.

Gracefully handles missing `mujoco` extra so core `uvx` installs never fail on native deps.
Renders a pure-CPU side-by-side Before (Placed) vs. After (Settled) contact sheet via PIL.
"""
from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from splat_lens_mcp.geometry import load_splat_cloud, min_rect_2d
from splat_lens_mcp.renderer import COL_GT, COL_PRED, COL_WARN, _render_single_panel


def _quat_to_yaw_deg(q_wxyz: np.ndarray) -> float:
    w, x, y, z = [float(v) for v in q_wxyz]
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return math.degrees(yaw)


def _sample_geom_box_points(center: np.ndarray, R: np.ndarray, half: np.ndarray, n: int = 240) -> np.ndarray:
    rng = np.random.default_rng(7)
    u = rng.uniform(-1.0, 1.0, size=(n, 3)) * half[None, :]
    ax = rng.integers(0, 3, size=n)
    sg = rng.choice([-1.0, 1.0], size=n)
    u[np.arange(n), ax] = sg * half[ax]
    return u @ R.T + center[None, :]


def run_mujoco_plausibility(
    scene_xml_path: str,
    body_name: str,
    candidate_pose: list[float],
    observed_ply_path: str | None = None,
    sim_steps: int = 500,
    penetration_tol_m: float = 0.004,
) -> tuple[dict[str, Any], bytes | None]:
    """Place `body_name` at `[x, y, z, qw, qx, qy, qz]`, check initial penetration, step forward, and compare."""
    try:
        import mujoco
    except ImportError as exc:
        raise RuntimeError(
            "Optional dependency `mujoco` is not installed. Install with: uv pip install 'splat-lens-mcp[mujoco]'"
        ) from exc

    xml_p = Path(scene_xml_path).expanduser().resolve()
    if not xml_p.exists():
        raise FileNotFoundError(f"MuJoCo XML not found: {xml_p}")
    if len(candidate_pose) != 7:
        raise ValueError(f"candidate_pose must have 7 floats [x, y, z, qw, qx, qy, qz], got {len(candidate_pose)}")

    m = mujoco.MjModel.from_xml_path(str(xml_p))
    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)

    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if bid < 0:
        avail = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(m.nbody)]
        raise KeyError(f"Body {body_name!r} not found in {xml_p}; available bodies: {avail}")

    jnt_adr = int(m.body_jntadr[bid])
    if jnt_adr < 0 or int(m.jnt_type[jnt_adr]) != int(mujoco.mjtJoint.mjJNT_FREE):
        raise ValueError(f"Body {body_name!r} does not have a freejoint (required to set 6-DoF candidate_pose)")
    qadr = int(m.jnt_qposadr[jnt_adr])

    pose_arr = np.asarray(candidate_pose, dtype=np.float64)
    q = pose_arr[3:7]
    q = q / max(float(np.linalg.norm(q)), 1e-9)
    d.qpos[qadr : qadr + 3] = pose_arr[:3]
    d.qpos[qadr + 3 : qadr + 7] = q

    exploded = False
    init_pen_contacts: list[dict[str, Any]] = []
    max_pen_m = 0.0

    def _snapshot_geoms() -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
        pts_l, col_l, boxes_l = [], [], []
        for gi in range(m.ngeom):
            g_bid = int(m.geom_bodyid[gi])
            g_pos = np.asarray(d.geom_xpos[gi], dtype=np.float64)
            g_R = np.asarray(d.geom_xmat[gi], dtype=np.float64).reshape(3, 3)
            g_sz = np.asarray(m.geom_size[gi], dtype=np.float64)
            g_type = int(m.geom_type[gi])
            if g_type == int(mujoco.mjtGeom.mjGEOM_PLANE):
                continue
            half = np.array([g_sz[0], g_sz[0], g_sz[0]]) if g_type == int(mujoco.mjtGeom.mjGEOM_SPHERE) else (
                np.array([g_sz[0], g_sz[0], g_sz[1]]) if g_type == int(mujoco.mjtGeom.mjGEOM_CYLINDER) else np.maximum(g_sz, 0.015)
            )
            pts_g = _sample_geom_box_points(g_pos, g_R, half, n=320 if g_bid == bid else 220)
            rgb = COL_PRED if g_bid == bid else (145, 132, 118)
            pts_l.append(pts_g)
            col_l.append(np.tile(np.array(rgb, dtype=np.uint8), (len(pts_g), 1)))
            if g_bid == bid:
                boxes_l.append(dict(center=g_pos.tolist(), extents=(2.0 * half).tolist(), label=body_name))
        if not pts_l:
            return np.zeros((1, 3)), np.zeros((1, 3), dtype=np.uint8), []
        return np.concatenate(pts_l, axis=0), np.concatenate(col_l, axis=0), boxes_l

    before_snap = (np.zeros((1, 3)), np.zeros((1, 3), dtype=np.uint8), [])
    try:
        mujoco.mj_forward(m, d)
        before_snap = _snapshot_geoms()
        for ci in range(int(d.ncon)):
            con = d.contact[ci]
            b1 = int(m.geom_bodyid[con.geom1])
            b2 = int(m.geom_bodyid[con.geom2])
            if (b1 == bid or b2 == bid) and float(con.dist) < -penetration_tol_m:
                pen = float(-con.dist)
                max_pen_m = max(max_pen_m, pen)
                other_b = b2 if b1 == bid else b1
                init_pen_contacts.append(
                    dict(
                        other_body=mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, other_b) or f"body_{other_b}",
                        penetration_mm=round(pen * 1000.0, 2),
                    )
                )
        for _ in range(int(sim_steps)):
            mujoco.mj_step(m, d)
            if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
                exploded = True
                break
    except Exception:
        exploded = True

    after_snap = _snapshot_geoms() if not exploded else before_snap
    final_pos = np.asarray(d.qpos[qadr : qadr + 3], dtype=np.float64) if not exploded else np.full(3, np.nan)
    final_q = np.asarray(d.qpos[qadr + 3 : qadr + 7], dtype=np.float64) if not exploded else np.full(4, np.nan)

    z_drop_cm = float(abs(final_pos[2] - pose_arr[2]) * 100.0) if not exploded else float("inf")
    xy_drift_cm = float(np.linalg.norm(final_pos[:2] - pose_arr[:2]) * 100.0) if not exploded else float("inf")
    init_collision = len(init_pen_contacts) > 0
    stable = (not exploded) and (not init_collision) and (z_drop_cm < 3.0) and (xy_drift_cm < 5.0)

    obs_metrics: dict[str, Any] | None = None
    gt_boxes: list[dict[str, Any]] = []
    if observed_ply_path is not None and not exploded:
        cloud = load_splat_cloud(observed_ply_path)
        obs_pts = cloud.p[cloud.opacity >= 0.05]
        obs_ctr = obs_pts.mean(axis=0).astype(np.float64)
        _, hl, hw, ax2 = min_rect_2d(obs_pts[:, :2])
        obs_yaw = math.degrees(math.atan2(float(ax2[1]), float(ax2[0])) % math.pi)
        fin_yaw = _quat_to_yaw_deg(final_q) % 180.0
        dyaw = abs(fin_yaw - obs_yaw) % 180.0
        dyaw = min(dyaw, 180.0 - dyaw)
        obs_metrics = dict(
            observed_ply=str(observed_ply_path),
            observed_centroid_xyz=[round(float(v), 4) for v in obs_ctr],
            final_translation_err_cm=round(float(np.linalg.norm(final_pos - obs_ctr) * 100.0), 2),
            final_xy_err_cm=round(float(np.linalg.norm(final_pos[:2] - obs_ctr[:2]) * 100.0), 2),
            final_yaw_err_deg=round(float(dyaw), 2),
        )
        obs_ext = (obs_pts.max(axis=0) - obs_pts.min(axis=0)).astype(np.float64)
        gt_boxes.append(dict(center=obs_ctr.tolist(), extents=obs_ext.tolist(), label="observed", color=COL_GT))

    # Render side-by-side Before vs. After PNG
    all_pts = np.vstack([before_snap[0], after_snap[0]])
    bmin, bmax = all_pts.min(axis=0), all_pts.max(axis=0)
    ctr = 0.5 * (bmin + bmax)
    span = max(float(np.linalg.norm(bmax - bmin)), 0.5)
    cam_pos = ctr + np.array([span * 0.95, -span * 1.05, span * 0.65])
    pred_col = COL_WARN if (init_collision or exploded) else COL_PRED
    b_boxes = [dict(b, color=pred_col) for b in before_snap[2]]
    a_boxes = [dict(b, color=COL_WARN if exploded else COL_PRED) for b in after_snap[2]]

    p_before = _render_single_panel(before_snap[0], before_snap[1], ctr, span, dict(name="Before (Placed)", pos=cam_pos, ortho=False), 384, 384, b_boxes, gt_boxes)
    p_after = _render_single_panel(after_snap[0], after_snap[1], ctr, span, dict(name=f"After ({sim_steps} steps)", pos=cam_pos, ortho=False), 384, 384, a_boxes, gt_boxes)

    sheet = Image.new("RGB", (768, 384), (235, 238, 243))
    sheet.paste(p_before, (0, 0))
    sheet.paste(p_after, (384, 0))
    buf = io.BytesIO()
    sheet.save(buf, format="PNG", optimize=True)

    report = dict(
        scene_xml_path=str(xml_p),
        body_name=body_name,
        sim_steps=int(sim_steps),
        timestep_s=float(m.opt.timestep),
        exploded=exploded,
        init_collision=init_collision,
        max_penetration_mm=round(max_pen_m * 1000.0, 2),
        penetration_contacts=init_pen_contacts,
        collision_free_stable=stable,
        z_drop_cm=round(z_drop_cm, 2) if math.isfinite(z_drop_cm) else None,
        xy_drift_cm=round(xy_drift_cm, 2) if math.isfinite(xy_drift_cm) else None,
        final_pose_xyz=[round(float(v), 4) for v in final_pos] if not exploded else None,
        final_quat_wxyz=[round(float(v), 4) for v in final_q] if not exploded else None,
        observed_comparison=obs_metrics,
    )
    return report, buf.getvalue()
