"""Fast pytest suite verifying geometry math, offscreen PNG rendering, MuJoCo physics, and FastMCP discovery."""
from __future__ import annotations

import base64
import io
import json
import math
from pathlib import Path

import numpy as np
import pytest
from fastmcp import Client
from PIL import Image as PILImage
from plyfile import PlyData, PlyElement

from splat_lens_mcp.geometry import SH_C0, cache_info, clear_cache, inspect_scene, load_splat_cloud
from splat_lens_mcp.mujoco_check import run_mujoco_plausibility
from splat_lens_mcp.renderer import render_multiview_contact_sheet
from splat_lens_mcp.server import VIEWER_URI, mcp


def _write_synthetic_3dgs_ply(ply_path: Path, labels_path: Path) -> None:
    """Create a synthetic 3DGS .ply scene: floor (z=0), table (z=0.75), and 2 colored object boxes."""
    rng = np.random.default_rng(42)

    # 1. Floor at z = 0.0 (label -1)
    fx = rng.uniform(-1.0, 1.0, 600)
    fy = rng.uniform(-1.0, 1.0, 600)
    fz = rng.normal(0.0, 0.002, 600)
    p_floor = np.column_stack([fx, fy, fz])
    c_floor = np.tile(np.array([0.35, 0.37, 0.40]), (len(p_floor), 1))
    l_floor = np.full(len(p_floor), -1, dtype=np.int32)

    # 2. Raised tabletop at z = 0.75 (x in [-0.4, 0.4], y in [-0.3, 0.3], label -1)
    tx = rng.uniform(-0.40, 0.40, 450)
    ty = rng.uniform(-0.30, 0.30, 450)
    tz = rng.normal(0.75, 0.002, 450)
    p_table = np.column_stack([tx, ty, tz])
    c_table = np.tile(np.array([0.62, 0.48, 0.34]), (len(p_table), 1))
    l_table = np.full(len(p_table), -1, dtype=np.int32)

    # 3. Cluster 0: Cyan box on table (x in [-0.25, -0.15], y in [-0.05, 0.05], z in [0.75, 0.90])
    p_c0 = np.column_stack([
        rng.uniform(-0.25, -0.15, 220),
        rng.uniform(-0.05, 0.05, 220),
        rng.uniform(0.75, 0.90, 220),
    ])
    c_c0 = np.tile(np.array([0.05, 0.65, 0.85]), (len(p_c0), 1))
    l_c0 = np.full(len(p_c0), 0, dtype=np.int32)

    # 4. Cluster 1: Orange box on table (x in [0.10, 0.22], y in [-0.05, 0.05], z in [0.75, 0.85])
    # Exact XY clearance between cluster 0 (xmax=-0.15) and cluster 1 (xmin=0.10) is 0.25 m!
    p_c1 = np.column_stack([
        rng.uniform(0.10, 0.22, 220),
        rng.uniform(-0.05, 0.05, 220),
        rng.uniform(0.75, 0.85, 220),
    ])
    c_c1 = np.tile(np.array([0.90, 0.62, 0.05]), (len(p_c1), 1))
    l_c1 = np.full(len(p_c1), 1, dtype=np.int32)

    pts = np.vstack([p_floor, p_table, p_c0, p_c1]).astype(np.float32)
    cols = np.vstack([c_floor, c_table, c_c0, c_c1]).astype(np.float32)
    labs = np.concatenate([l_floor, l_table, l_c0, l_c1])

    # Convert RGB -> 3DGS SH DC coefficients f_dc_0..2
    f_dc = (cols - 0.5) / SH_C0
    n = len(pts)

    dtype = [
        ("x", "f4"), ("y", "f4"), ("z", "f4"),
        ("nx", "f4"), ("ny", "f4"), ("nz", "f4"),
        ("f_dc_0", "f4"), ("f_dc_1", "f4"), ("f_dc_2", "f4"),
        ("opacity", "f4"),
        ("scale_0", "f4"), ("scale_1", "f4"), ("scale_2", "f4"),
    ]
    verts = np.empty(n, dtype=dtype)
    verts["x"], verts["y"], verts["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    verts["nx"], verts["ny"], verts["nz"] = 0.0, 0.0, 1.0
    verts["f_dc_0"], verts["f_dc_1"], verts["f_dc_2"] = f_dc[:, 0], f_dc[:, 1], f_dc[:, 2]
    verts["opacity"] = 3.0  # sigmoid(3.0) ~= 0.953
    verts["scale_0"] = math.log(0.012)
    verts["scale_1"] = math.log(0.012)
    verts["scale_2"] = math.log(0.012)

    PlyData([PlyElement.describe(verts, "vertex")], text=False).write(str(ply_path))
    np.save(labels_path, labs)


def _write_synthetic_mujoco_xml(xml_path: Path) -> None:
    """Create a minimal MuJoCo room XML with a floor, tabletop at z=0.75, and freejoint box."""
    xml = """<mujoco model="splat_lens_test">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" size="3 3 0.05" pos="0 0 0"/>
    <body name="table" pos="0 0 0.73">
      <geom name="table_top" type="box" size="0.45 0.35 0.02"/>
    </body>
    <body name="target_box" pos="0 0 0.80">
      <freejoint name="target_box_free"/>
      <geom name="target_box_geom" type="box" size="0.05 0.05 0.05" mass="0.25"/>
    </body>
  </worldbody>
</mujoco>
"""
    xml_path.write_text(xml, encoding="utf-8")


@pytest.fixture()
def synthetic_scene(tmp_path: Path) -> dict[str, Path]:
    ply_path = tmp_path / "synthetic_room.ply"
    labels_path = tmp_path / "clusters.npy"
    xml_path = tmp_path / "room.xml"
    _write_synthetic_3dgs_ply(ply_path, labels_path)
    _write_synthetic_mujoco_xml(xml_path)
    clear_cache()
    return {"ply": ply_path, "labels": labels_path, "xml": xml_path}


# ---------------------------------------------------------------------------
# (a) Geometry, Support Height, Clearances & LRU Cache Verification
# ---------------------------------------------------------------------------
def test_inspect_scene_geometry_and_cache(synthetic_scene: dict[str, Path]) -> None:
    ply = str(synthetic_scene["ply"])
    labels = str(synthetic_scene["labels"])

    res = inspect_scene(ply, cluster_labels_path=labels)
    assert res["total_splats"] == 1490
    assert res["has_sh_color"] is True
    assert abs(res["floor_z_m"] - 0.0) < 0.02

    # Tabletop support at z ~= 0.75 m should be discovered
    table_supports = [s for s in res["supports"] if abs(s["z_top"] - 0.75) < 0.03]
    assert len(table_supports) == 1

    # Both clusters should sit on the table with height_above_support ~= 0.0 m
    assert len(res["clusters"]) == 2
    by_id = {c["cluster_id"]: c for c in res["clusters"]}
    for cid in (0, 1):
        c = by_id[cid]
        assert c["nearest_support"] == table_supports[0]["id"]
        assert abs(c["support_z_m"] - 0.75) < 0.03
        assert abs(c["height_above_support_m"]) < 0.025

    # Cluster 0 box extents (~0.10 x 0.10 x 0.15 m)
    ext0 = by_id[0]["aabb_extents_m"]
    assert 0.08 < ext0[0] < 0.12
    assert 0.08 < ext0[1] < 0.12
    assert 0.13 < ext0[2] < 0.17

    # Pairwise clearance between cluster 0 (xmax=-0.15) and cluster 1 (xmin=0.10) ~= 0.25 m
    assert len(res["pairwise_clearances_m"]) == 1
    clr = res["pairwise_clearances_m"][0]
    assert 0.23 < clr["min_clearance_m"] < 0.29
    assert clr["touching"] is False

    # Verify LRU cache hit returns the exact same SplatCloud instance
    c_first = load_splat_cloud(ply)
    c_second = load_splat_cloud(ply)
    assert c_first is c_second
    assert cache_info()["entries"] >= 1


# ---------------------------------------------------------------------------
# (b) Offscreen Multi-View Contact Sheet PNG Verification
# ---------------------------------------------------------------------------
def test_render_multiview_grid_nonblank_png(synthetic_scene: dict[str, Path]) -> None:
    png_bytes, meta = render_multiview_contact_sheet(
        ply_path=str(synthetic_scene["ply"]),
        gt_boxes=[{"center": [-0.20, 0.0, 0.825], "extents": [0.10, 0.10, 0.15], "label": "GT"}],
        pred_boxes=[{
            "center": [0.16, 0.0, 0.80],
            "extents": [0.12, 0.10, 0.10],
            "yaw_deg": 15.0,
            "uncertainty_std": [0.04, 0.04, 0.02],
            "label": "Pred",
        }],
        views="orbit_4+top",
        highlight_cluster=0,
        cluster_labels_path=str(synthetic_scene["labels"]),
    )

    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    img = PILImage.open(io.BytesIO(png_bytes))
    assert img.size == (1152, 768)  # 3 cols x 2 rows of 384x384
    arr = np.asarray(img, dtype=np.float32)
    assert float(arr.std()) > 12.0  # non-blank, visible rendered geometry & overlays
    assert meta["grid"] == "2x3"
    assert meta["n_gt_boxes"] == 1
    assert meta["n_pred_boxes"] == 1


# ---------------------------------------------------------------------------
# (c) MuJoCo Plausibility & Penetration Verification
# ---------------------------------------------------------------------------
def test_mujoco_plausibility_clean_vs_penetrating(synthetic_scene: dict[str, Path]) -> None:
    xml = str(synthetic_scene["xml"])

    # Clean placement right on top of table (table top z=0.75, box half-z=0.05 -> center z=0.802)
    clean_rep, clean_png = run_mujoco_plausibility(
        scene_xml_path=xml,
        body_name="target_box",
        candidate_pose=[0.0, 0.0, 0.802, 1.0, 0.0, 0.0, 0.0],
        observed_ply_path=str(synthetic_scene["ply"]),
        sim_steps=250,
    )
    assert clean_rep["init_collision"] is False
    assert clean_rep["collision_free_stable"] is True
    assert clean_rep["z_drop_cm"] < 2.0
    assert clean_rep["xy_drift_cm"] < 2.0
    assert clean_rep["observed_comparison"] is not None
    assert "final_translation_err_cm" in clean_rep["observed_comparison"]
    assert clean_png is not None and clean_png[:8] == b"\x89PNG\r\n\x1a\n"

    # Penetrating placement sunk 25 mm into tabletop (z=0.775)
    pen_rep, _ = run_mujoco_plausibility(
        scene_xml_path=xml,
        body_name="target_box",
        candidate_pose=[0.0, 0.0, 0.775, 1.0, 0.0, 0.0, 0.0],
        sim_steps=150,
    )
    assert pen_rep["init_collision"] is True
    assert pen_rep["max_penetration_mm"] > 10.0


# ---------------------------------------------------------------------------
# (d) FastMCP End-to-End Tool & MCP App Resource Discovery via Client(mcp)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_fastmcp_client_discovery_and_invocation(synthetic_scene: dict[str, Path]) -> None:
    async with Client(mcp) as client:
        tools = await client.list_tools()
        tool_names = {t.name for t in tools}
        expected = {
            "inspect_scene_geometry",
            "render_multiview_grid",
            "check_mujoco_plausibility",
            "open_interactive_viewer",
        }
        assert expected.issubset(tool_names)

        # Verify viewer tool links to ui://splat-lens/viewer.html MCP App resource
        viewer_tool = next(t for t in tools if t.name == "open_interactive_viewer")
        assert viewer_tool.meta is not None
        assert viewer_tool.meta.get("ui", {}).get("resourceUri") == VIEWER_URI

        # Verify ui:// resource is registered and contains our radial-Gaussian shader + postMessage bridge
        resources = await client.list_resources()
        res_uris = {str(r.uri) for r in resources}
        assert VIEWER_URI in res_uris

        html_blocks = await client.read_resource(VIEWER_URI)
        html_text = html_blocks[0].text
        assert "exp(-3.4 * r2)" in html_text
        assert "ui/initialize" in html_text
        assert "ui/notifications/tool-result" in html_text
        assert "pickNearestSplat" in html_text
        assert "ui/update-model-context" in html_text
        assert "ui/message" in html_text
        assert "Inspect in Chat" in html_text

        # Call Tool 1: inspect_scene_geometry
        r1 = await client.call_tool(
            "inspect_scene_geometry",
            {"ply_path": str(synthetic_scene["ply"]), "cluster_labels_path": str(synthetic_scene["labels"])},
        )
        d1 = json.loads(r1.content[0].text)
        assert d1["total_splats"] == 1490
        assert len(d1["clusters"]) == 2

        # Call Tool 2: render_multiview_grid -> verify JSON + PNG image block
        r2 = await client.call_tool("render_multiview_grid", {"ply_path": str(synthetic_scene["ply"])})
        types2 = [b.type for b in r2.content]
        assert "text" in types2 and "image" in types2
        img_blk = next(b for b in r2.content if b.type == "image")
        mime = getattr(img_blk, "mime_type", None) or getattr(img_blk, "mimeType", None)
        assert mime == "image/png"
        assert base64.b64decode(img_blk.data)[:8] == b"\x89PNG\r\n\x1a\n"

        # Call Tool 3: check_mujoco_plausibility -> verify JSON + PNG image block
        r3 = await client.call_tool(
            "check_mujoco_plausibility",
            {
                "scene_xml_path": str(synthetic_scene["xml"]),
                "body_name": "target_box",
                "candidate_pose": [0.0, 0.0, 0.802, 1.0, 0.0, 0.0, 0.0],
                "sim_steps": 150,
            },
        )
        assert any(b.type == "image" for b in r3.content)

        # Call Tool 4: open_interactive_viewer (empty demo mode + real .ply mode)
        r4_empty = await client.call_tool("open_interactive_viewer", {})
        assert json.loads(r4_empty.content[0].text)["mode"] == "demo"

        r4 = await client.call_tool(
            "open_interactive_viewer",
            {
                "ply_path": str(synthetic_scene["ply"]),
                "cluster_labels_path": str(synthetic_scene["labels"]),
            },
        )
        summary4 = json.loads(r4.content[0].text)
        assert summary4["loaded_splats"] == 1490
        assert summary4["has_cluster_ids"] is True
        fallback_file = Path(summary4["fallback_html_path"])
        assert fallback_file.is_file()
        assert "__SPLAT_LENS_INITIAL_DATA__" in fallback_file.read_text(encoding="utf-8")
        assert r4.structured_content is not None
        assert "positions_f32_b64" in r4.structured_content
        assert "colors_u8_b64" in r4.structured_content
        assert "cluster_ids_i32_b64" in r4.structured_content
        decoded_ids = np.frombuffer(
            base64.b64decode(r4.structured_content["cluster_ids_i32_b64"]),
            dtype="<i4",
        )
        assert len(decoded_ids) == 1490
        assert set(decoded_ids.tolist()) == {-1, 0, 1}

        # Verify app-only fetch_splat_chunk also preserves cluster_ids_i32_b64
        r_chunk = await client.call_tool(
            "fetch_splat_chunk",
            {
                "ply_path": str(synthetic_scene["ply"]),
                "offset": 1000,
                "count": 490,
                "cluster_labels_path": str(synthetic_scene["labels"]),
            },
        )
        assert r_chunk.structured_content is not None
        assert r_chunk.structured_content["chunk_count"] == 490
        assert "cluster_ids_i32_b64" in r_chunk.structured_content
        chunk_ids = np.frombuffer(
            base64.b64decode(r_chunk.structured_content["cluster_ids_i32_b64"]),
            dtype="<i4",
        )
        assert len(chunk_ids) == 490
        assert 0 in chunk_ids and 1 in chunk_ids


# ---------------------------------------------------------------------------
# (e) Bundled "demo" Shorthand Verification Across All 4 MCP Tools
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_bundled_demo_scene_shorthand() -> None:
    async with Client(mcp) as client:
        r_geom = await client.call_tool("inspect_scene_geometry", {"ply_path": "demo"})
        geom = json.loads(r_geom.content[0].text)
        assert geom["total_splats"] > 1000
        by_id = {c["cluster_id"]: c for c in geom["clusters"]}
        # Cluster 0 (cyan_mug) rests on tabletop (~0 cm), Cluster 1 (floating_block) hovers ~4 cm
        assert abs(by_id[0]["height_above_support_m"]) < 0.015
        assert 0.025 < by_id[1]["height_above_support_m"] < 0.055

        r_grid = await client.call_tool("render_multiview_grid", {"ply_path": "demo"})
        assert any(b.type == "image" for b in r_grid.content)

        r_mj = await client.call_tool(
            "check_mujoco_plausibility",
            {
                "scene_xml_path": "demo",
                "body_name": "floating_block",
                "candidate_pose": [0.18, -0.04, 0.81, 1.0, 0.0, 0.0, 0.0],
                "sim_steps": 250,
            },
        )
        mj_rep = json.loads(r_mj.content[0].text)
        assert mj_rep["z_drop_cm"] > 2.5  # floating block drops onto tabletop

        r_view = await client.call_tool("open_interactive_viewer", {"ply_path": "demo"})
        v_sum = json.loads(r_view.content[0].text)
        assert v_sum["has_cluster_ids"] is True
        assert v_sum["loaded_splats"] == geom["total_splats"]

