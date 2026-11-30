"""FastMCP server (`splat-lens-mcp`) exposing dual-channel 3DGS spatial perception tools + inline MCP App viewer."""
from __future__ import annotations

import argparse
import base64
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from fastmcp import FastMCP
from fastmcp.utilities.types import Image
from mcp.types import TextContent

try:
    from fastmcp.apps.config import AppConfig
except ImportError:  # FastMCP v3 fallback
    from fastmcp.server.apps import AppConfig  # type: ignore[no-redef]

try:
    from fastmcp.tools.base import ToolResult
except ImportError:  # FastMCP v3 fallback
    from fastmcp.tools.tool import ToolResult  # type: ignore[no-redef]

from splat_lens_mcp.geometry import (
    estimate_floor_and_supports,
    inspect_scene,
    load_cluster_labels,
    load_splat_cloud,
)
from splat_lens_mcp.mujoco_check import run_mujoco_plausibility
from splat_lens_mcp.renderer import render_multiview_contact_sheet

VIEWER_URI = "ui://splat-lens/viewer.html"
DEMO_DIR = Path(__file__).parent / "demo"
DEMO_ALIASES = {"demo", "sample", "demo_tabletop", "demo_tabletop.ply"}
DEMO_XML_ALIASES = {"demo", "sample", "demo_scene", "demo_scene.xml"}
# Keep inline CallToolResult well below the 1 MiB MCP Apps trajectory payload cap.
# 26,000 splats * (12 B pos + 3 B rgb + 1 B rad + 4 B cluster_id) * 4/3 base64 ~= 693 KB.
INLINE_MAX_SPLATS = 26_000

mcp = FastMCP(
    name="splat-lens-mcp",
    instructions=(
        "Dual-channel spatial perception server for 3D Gaussian Splatting (.ply), point clouds (.npz/.npy), "
        "and MuJoCo rigid-body states. Pair `inspect_scene_geometry` (exact numeric metrics) with "
        "`render_multiview_grid` (visual multi-angle PNG contact sheet) and `check_mujoco_plausibility` "
        "(physics rollout). Call `open_interactive_viewer` to let the user orbit the live WebGL splat cloud. "
        "Pass `ply_path=\"demo\"` (or `scene_xml_path=\"demo\"`) to try the bundled tabletop sample scene immediately."
    ),
)


def _resolve_demo_ply(
    ply_path: str,
    cluster_labels_path: str | None = None,
) -> tuple[str, str | None]:
    """Resolve `"demo"` shorthand to the bundled tabletop 3DGS `.ply` and cluster labels."""
    if ply_path.strip().lower() in DEMO_ALIASES:
        resolved_ply = str(DEMO_DIR / "demo_tabletop.ply")
        resolved_labels = (
            str(DEMO_DIR / "demo_clusters.npy")
            if cluster_labels_path is None or cluster_labels_path.strip().lower() in {"demo", "sample"}
            else cluster_labels_path
        )
        return resolved_ply, resolved_labels
    if cluster_labels_path is not None and cluster_labels_path.strip().lower() in {"demo", "sample"}:
        cluster_labels_path = str(DEMO_DIR / "demo_clusters.npy")
    return ply_path, cluster_labels_path


def _resolve_demo_xml(scene_xml_path: str) -> str:
    """Resolve `"demo"` shorthand to the bundled MuJoCo tabletop XML."""
    if scene_xml_path.strip().lower() in DEMO_XML_ALIASES:
        return str(DEMO_DIR / "demo_scene.xml")
    return scene_xml_path


def _read_viewer_html() -> str:
    override = os.environ.get("SPLAT_LENS_VIEWER_HTML")
    if override and Path(override).is_file():
        return Path(override).read_text(encoding="utf-8")
    return (Path(__file__).parent / "viewer.html").read_text(encoding="utf-8")


def _select_splat_subset(
    ply_path: str,
    max_splats: int,
    up_axis: str = "z",
    cluster_labels_path: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, float, dict[str, Any]]:
    """Return downsampled (pts_f32, rgb_u8, rad_u8, cluster_ids_i32, rad_max, meta) with deterministic stride."""
    cloud = load_splat_cloud(ply_path, up_axis=up_axis)
    keep = cloud.opacity >= 0.05
    if int(keep.sum()) == 0:
        keep = np.ones(len(cloud.p), dtype=bool)

    pts = cloud.p[keep]
    cols = cloud.c[keep]
    sc = cloud.scales[keep]
    nrm = cloud.n[keep]

    labs_keep: np.ndarray | None = None
    if cluster_labels_path is not None:
        labs_keep = load_cluster_labels(cluster_labels_path, len(cloud.p))[keep].astype(np.int32)

    target = max(1, min(int(max_splats), len(pts)))
    if len(pts) > target:
        idx = np.linspace(0, len(pts) - 1, target).astype(int)
        pts_sub = np.ascontiguousarray(pts[idx], dtype=np.float32)
        cols_sub = np.clip(np.round(cols[idx] * 255.0), 0, 255).astype(np.uint8)
        rad_m = np.mean(sc[idx], axis=1).astype(np.float32)
        labs_sub = np.ascontiguousarray(labs_keep[idx], dtype=np.int32) if labs_keep is not None else None
    else:
        pts_sub = np.ascontiguousarray(pts, dtype=np.float32)
        cols_sub = np.clip(np.round(cols * 255.0), 0, 255).astype(np.uint8)
        rad_m = np.mean(sc, axis=1).astype(np.float32)
        labs_sub = np.ascontiguousarray(labs_keep, dtype=np.int32) if labs_keep is not None else None

    rad_max = float(max(np.quantile(rad_m, 0.98) * 2.2, 0.015))
    rad_u8 = np.clip(np.round((rad_m * 1.8 / rad_max) * 255.0), 1, 255).astype(np.uint8)

    bmin = pts_sub.min(axis=0).astype(np.float64)
    bmax = pts_sub.max(axis=0).astype(np.float64)
    center = 0.5 * (bmin + bmax)
    span = max(float(np.linalg.norm(bmax - bmin)), 0.35)
    floor_z, _ = estimate_floor_and_supports(pts, nrm)

    meta = dict(
        ply_path=str(Path(ply_path).expanduser().resolve()),
        cluster_labels_path=str(Path(cluster_labels_path).expanduser().resolve()) if cluster_labels_path else None,
        scene_name=Path(ply_path).name,
        total_splats=int(len(cloud.p)),
        visible_splats=int(len(pts)),
        target_splats=int(len(pts_sub)),
        has_cluster_ids=bool(labs_sub is not None),
        scene_center_xyz=[round(float(v), 4) for v in center],
        scene_span_m=round(span, 4),
        extents_m=[round(float(v), 4) for v in (bmax - bmin)],
        floor_z_m=float(floor_z),
        up_axis=up_axis,
        radius_max_m=round(rad_max, 5),
    )
    return pts_sub, np.ascontiguousarray(cols_sub), np.ascontiguousarray(rad_u8), labs_sub, rad_max, meta


def _pack_slice(
    pts: np.ndarray,
    cols_u8: np.ndarray,
    rad_u8: np.ndarray,
    start: int,
    end: int,
    cluster_ids: np.ndarray | None = None,
) -> dict[str, Any]:
    p_sl = np.ascontiguousarray(pts[start:end], dtype="<f4")
    c_sl = np.ascontiguousarray(cols_u8[start:end], dtype=np.uint8)
    r_sl = np.ascontiguousarray(rad_u8[start:end], dtype=np.uint8)
    out: dict[str, Any] = dict(
        chunk_offset=int(start),
        chunk_count=int(end - start),
        positions_f32_b64=base64.b64encode(p_sl.tobytes()).decode("ascii"),
        colors_u8_b64=base64.b64encode(c_sl.tobytes()).decode("ascii"),
        radii_u8_b64=base64.b64encode(r_sl.tobytes()).decode("ascii"),
    )
    if cluster_ids is not None:
        id_sl = np.ascontiguousarray(cluster_ids[start:end], dtype="<i4")
        out["cluster_ids_i32_b64"] = base64.b64encode(id_sl.tobytes()).decode("ascii")
    return out


def _write_fallback_html(payload: dict[str, Any]) -> str:
    html = _read_viewer_html()
    inject = f"<script>window.__SPLAT_LENS_INITIAL_DATA__ = {json.dumps(payload)};</script>\n"
    if "</head>" in html:
        standalone = html.replace("</head>", inject + "</head>", 1)
    else:
        standalone = inject + html
    out_dir = Path(tempfile.gettempdir()) / "splat_lens_mcp"
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_stem = Path(payload.get("scene_name", "scene")).stem.replace(" ", "_")
    out_path = out_dir / f"{safe_stem}_viewer.html"
    out_path.write_text(standalone, encoding="utf-8")
    return str(out_path)


# ---------------------------------------------------------------------------
# MCP App UI Resource
# ---------------------------------------------------------------------------
@mcp.resource(
    VIEWER_URI,
    mime_type="text/html;profile=mcp-app",
    app=AppConfig(prefers_border=False),
    meta={"ui": {"prefersBorder": False}},
)
def viewer_html_resource() -> str:
    """Self-contained WebGL radial-Gaussian splat viewer (`exp(-3.4 * r^2)`) with MCP Apps postMessage bridge."""
    return _read_viewer_html()


# ---------------------------------------------------------------------------
# Tool 1: Exact Geometric Inspection
# ---------------------------------------------------------------------------
@mcp.tool()
def inspect_scene_geometry(
    ply_path: str,
    cluster_labels_path: str | None = None,
    floor_z: float | None = None,
    up_axis: str = "z",
) -> dict[str, Any]:
    """Parse a 3D Gaussian Splatting `.ply` (or `.npz`/`.npy`) scene and return exact geometric metrics.

    Extracts `(p, n, c)`, opacities, and Gaussian scales (cached by `(path, mtime, up_axis)`),
    estimates the dominant floor plane and elevated horizontal support surfaces (tables/shelves),
    and computes per-cluster AABBs, plan-view OBBs, PCA tilts, heights above nearest support,
    and pairwise minimum 3D clearances. Pass `ply_path="demo"` to inspect the bundled sample scene.
    """
    ply_path, cluster_labels_path = _resolve_demo_ply(ply_path, cluster_labels_path)
    return inspect_scene(
        ply_path=ply_path,
        cluster_labels_path=cluster_labels_path,
        floor_z=floor_z,
        up_axis=up_axis,
    )


# ---------------------------------------------------------------------------
# Tool 2: Multi-View Contact-Sheet Visual Inspection
# ---------------------------------------------------------------------------
@mcp.tool()
def render_multiview_grid(
    ply_path: str,
    pred_boxes: list[dict[str, Any]] | None = None,
    gt_boxes: list[dict[str, Any]] | None = None,
    views: str = "orbit_4+top",
    highlight_cluster: int | None = None,
    cluster_labels_path: str | None = None,
    up_axis: str = "z",
) -> list[Any]:
    """Render a high-contrast 2x3 (or 2x2) multi-view contact sheet of a `.ply` splat cloud with 3D box overlays.

    Draws 4 azimuth orbit views plus top-down orthographic and front elevation panels (`views="orbit_4+top"`,
    or 4 azimuth views with `views="orbit_4"`), world RGB coordinate axes, metric scale bars,
    green `gt_boxes`, cyan/blue `pred_boxes` (with optional `uncertainty_std` 2-sigma ellipsoids),
    and optional `highlight_cluster` emphasis. Pass `ply_path="demo"` for the bundled sample scene.

    Returns both a JSON summary of camera poses/extents and the rendered PNG directly in vision context.
    """
    ply_path, cluster_labels_path = _resolve_demo_ply(ply_path, cluster_labels_path)
    png_bytes, meta = render_multiview_contact_sheet(
        ply_path=ply_path,
        pred_boxes=pred_boxes,
        gt_boxes=gt_boxes,
        views=views,
        highlight_cluster=highlight_cluster,
        cluster_labels_path=cluster_labels_path,
        up_axis=up_axis,
    )
    return [json.dumps(meta, indent=2), Image(data=png_bytes, format="png")]


# ---------------------------------------------------------------------------
# Tool 3: MuJoCo Physics Plausibility & Rollout Check
# ---------------------------------------------------------------------------
@mcp.tool()
def check_mujoco_plausibility(
    scene_xml_path: str,
    body_name: str,
    candidate_pose: list[float],
    observed_ply_path: str | None = None,
    sim_steps: int = 500,
) -> list[Any]:
    """Check initial penetration and forward-rollout stability of a 7-DoF candidate pose in MuJoCo.

    Places `body_name` at `candidate_pose = [x, y, z, qw, qx, qy, qz]`, inspects `mjData.contact`
    for interpenetration, steps physics forward `sim_steps`, measures settling displacement and
    resting translation/yaw error against `observed_ply_path` (if provided), and returns exact
    numeric metrics alongside a side-by-side Before/After PNG contact sheet.
    Pass `scene_xml_path="demo"` (bodies: `cyan_mug`, `floating_block`) to test the bundled scene.
    """
    scene_xml_path = _resolve_demo_xml(scene_xml_path)
    if observed_ply_path is not None:
        observed_ply_path, _ = _resolve_demo_ply(observed_ply_path, None)
    report, png_bytes = run_mujoco_plausibility(
        scene_xml_path=scene_xml_path,
        body_name=body_name,
        candidate_pose=candidate_pose,
        observed_ply_path=observed_ply_path,
        sim_steps=sim_steps,
    )
    out: list[Any] = [json.dumps(report, indent=2)]
    if png_bytes:
        out.append(Image(data=png_bytes, format="png"))
    return out


# ---------------------------------------------------------------------------
# Tool 4: Inline Interactive WebGL Viewer (MCP Apps + Temp HTML Fallback)
# ---------------------------------------------------------------------------
@mcp.tool(
    app=AppConfig(resource_uri=VIEWER_URI),
    meta={
        "com.google.antigravity/ui": {
            "entrypoints": [
                {"type": "aux_pane", "title": "Splat Lens 3D Viewer"},
            ]
        }
    },
)
def open_interactive_viewer(
    ply_path: str | None = None,
    max_splats: int = 150000,
    up_axis: str = "z",
    cluster_labels_path: str | None = None,
    pred_boxes: list[dict[str, Any]] | None = None,
    gt_boxes: list[dict[str, Any]] | None = None,
) -> ToolResult:
    """Open an interactive WebGL radial-Gaussian (`exp(-3.4 * r^2)`) 3D viewer for a `.ply` scene.

    Streams packed Float32 positions, Uint8 RGB colors, and optional Int32 SAM cluster IDs to the
    inline MCP App (`ui://splat-lens/viewer.html`) in supporting hosts (VS Code, Claude Desktop,
    Antigravity) and writes a self-contained temp HTML fallback file for hosts without inline MCP App
    support. Clicking any splat in the viewer sends its 3D coordinates (and cluster ID) back to the
    agent via `ui/update-model-context` (plus an optional "Inspect in Chat" `ui/message` button).
    If `ply_path` is omitted, opens the viewer in quick demo mode; pass `ply_path="demo"` to stream
    the bundled tabletop `.ply` scene with cluster IDs.
    """
    if not ply_path:
        summary = {
            "status": "ready",
            "mode": "demo",
            "viewer_uri": VIEWER_URI,
            "message": "Opened Splat Lens 3D Viewer in demo mode. Pass `ply_path=\"demo\"` or a .ply/.npz path to stream a scene.",
        }
        return ToolResult(
            content=[TextContent(type="text", text=json.dumps(summary, indent=2))],
            structured_content=summary,
        )

    ply_path, cluster_labels_path = _resolve_demo_ply(ply_path, cluster_labels_path)

    pts, cols_u8, rad_u8, cluster_ids, _rad_max, meta = _select_splat_subset(
        ply_path=ply_path,
        max_splats=max_splats,
        up_axis=up_axis,
        cluster_labels_path=cluster_labels_path,
    )

    # Full payload for standalone temp HTML fallback (no 1 MiB MCP message cap)
    full_payload: dict[str, Any] = {
        **meta,
        **_pack_slice(pts, cols_u8, rad_u8, 0, len(pts), cluster_ids=cluster_ids),
        "has_more_chunks": False,
        "gt_boxes": gt_boxes or [],
        "pred_boxes": pred_boxes or [],
    }
    fallback_path = _write_fallback_html(full_payload)

    # Inline MCP App payload (safely capped under 1 MiB; extra chunks stream via fetch_splat_chunk)
    inline_n = min(len(pts), INLINE_MAX_SPLATS)
    inline_payload: dict[str, Any] = {
        **meta,
        **_pack_slice(pts, cols_u8, rad_u8, 0, inline_n, cluster_ids=cluster_ids),
        "has_more_chunks": bool(len(pts) > inline_n),
        "gt_boxes": gt_boxes or [],
        "pred_boxes": pred_boxes or [],
        "fallback_html_path": fallback_path,
    }

    text_summary = {
        "status": "ok",
        "viewer_uri": VIEWER_URI,
        "ply_path": meta["ply_path"],
        "total_splats": meta["total_splats"],
        "loaded_splats": meta["target_splats"],
        "inline_splats": inline_n,
        "has_cluster_ids": meta["has_cluster_ids"],
        "streaming_remaining_chunks": bool(len(pts) > inline_n),
        "scene_center_xyz": meta["scene_center_xyz"],
        "extents_m": meta["extents_m"],
        "floor_z_m": meta["floor_z_m"],
        "fallback_html_path": fallback_path,
        "fallback_url": f"file://{fallback_path}",
    }
    return ToolResult(
        content=[TextContent(type="text", text=json.dumps(text_summary, indent=2))],
        structured_content=inline_payload,
    )


# ---------------------------------------------------------------------------
# App-Only Streaming Helper (hidden from model, called by viewer.html for >26k splats)
# ---------------------------------------------------------------------------
@mcp.tool(app=AppConfig(visibility=["app"]))
def fetch_splat_chunk(
    ply_path: str,
    offset: int,
    count: int = 24000,
    max_splats: int = 150000,
    up_axis: str = "z",
    cluster_labels_path: str | None = None,
) -> ToolResult:
    """App-only helper that streams additional splat chunks (with optional cluster IDs) to `viewer.html`."""
    ply_path, cluster_labels_path = _resolve_demo_ply(ply_path, cluster_labels_path)
    pts, cols_u8, rad_u8, cluster_ids, rad_max, _meta = _select_splat_subset(
        ply_path=ply_path,
        max_splats=max_splats,
        up_axis=up_axis,
        cluster_labels_path=cluster_labels_path,
    )
    start = max(0, min(int(offset), len(pts)))
    end = max(start, min(start + min(int(count), INLINE_MAX_SPLATS), len(pts)))
    chunk = {
        **_pack_slice(pts, cols_u8, rad_u8, start, end, cluster_ids=cluster_ids),
        "radius_max_m": round(rad_max, 5),
        "has_more_chunks": bool(end < len(pts)),
    }
    return ToolResult(
        content=[TextContent(type="text", text=f"chunk {start}:{end} of {len(pts)}")],
        structured_content=chunk,
    )


def _run_cli_demo() -> None:
    """Run a self-contained one-command demo on the bundled tabletop 3DGS scene."""
    ply_path, labels_path = _resolve_demo_ply("demo")
    xml_path = _resolve_demo_xml("demo")

    geom = inspect_scene(ply_path, cluster_labels_path=labels_path)
    png_bytes, _meta = render_multiview_contact_sheet(
        ply_path=ply_path,
        cluster_labels_path=labels_path,
        gt_boxes=[{"center": [-0.18, 0.02, 0.795], "extents": [0.11, 0.11, 0.15], "label": "cyan_mug"}],
        pred_boxes=[{"center": [0.18, -0.04, 0.81], "extents": [0.14, 0.12, 0.10], "label": "floating_block"}],
    )
    out_dir = Path(tempfile.gettempdir()) / "splat_lens_mcp"
    out_dir.mkdir(parents=True, exist_ok=True)
    grid_path = out_dir / "demo_contact_sheet.png"
    grid_path.write_bytes(png_bytes)

    pts, cols_u8, rad_u8, cids, _rad_max, vmeta = _select_splat_subset(
        ply_path=ply_path, max_splats=150000, cluster_labels_path=labels_path
    )
    viewer_path = _write_fallback_html(
        {
            **vmeta,
            **_pack_slice(pts, cols_u8, rad_u8, 0, len(pts), cluster_ids=cids),
            "has_more_chunks": False,
            "gt_boxes": [{"center": [-0.18, 0.02, 0.795], "extents": [0.11, 0.11, 0.15], "label": "cyan_mug"}],
            "pred_boxes": [{"center": [0.18, -0.04, 0.81], "extents": [0.14, 0.12, 0.10], "label": "floating_block"}],
        }
    )

    summary: dict[str, Any] = {
        "demo_scene": ply_path,
        "total_splats": geom["total_splats"],
        "floor_z_m": geom["floor_z_m"],
        "supports": geom["supports"],
        "clusters": [
            {
                "cluster_id": c["cluster_id"],
                "height_above_support_m": c["height_above_support_m"],
                "aabb_extents_m": c["aabb_extents_m"],
            }
            for c in geom["clusters"]
        ],
        "contact_sheet_png": str(grid_path),
        "interactive_viewer_html": viewer_path,
    }
    try:
        mj_rep, mj_png = run_mujoco_plausibility(
            scene_xml_path=xml_path,
            body_name="floating_block",
            candidate_pose=[0.18, -0.04, 0.81, 1.0, 0.0, 0.0, 0.0],
            sim_steps=300,
        )
        summary["mujoco_floating_block"] = {
            "init_collision": mj_rep["init_collision"],
            "z_drop_cm": mj_rep["z_drop_cm"],
            "collision_free_stable": mj_rep["collision_free_stable"],
        }
        if mj_png:
            mj_path = out_dir / "demo_mujoco_before_after.png"
            mj_path.write_bytes(mj_png)
            summary["mujoco_png"] = str(mj_path)
    except RuntimeError:
        summary["mujoco_floating_block"] = "skipped (install with `splat-lens-mcp[mujoco]`)"

    print(json.dumps(summary, indent=2))


def main() -> None:
    """CLI entry point for `splat-lens-mcp` (runs over stdio by default; pass `--demo` for a quick test)."""
    parser = argparse.ArgumentParser(prog="splat-lens-mcp", description="Dual-channel 3DGS spatial perception MCP server.")
    parser.add_argument("--demo", action="store_true", help="Run a one-command demo on the bundled tabletop 3DGS scene.")
    args, _unknown = parser.parse_known_args()
    if args.demo:
        _run_cli_demo()
        return
    mcp.run()


if __name__ == "__main__":
    main()
