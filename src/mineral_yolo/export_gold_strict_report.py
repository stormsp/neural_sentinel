from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from docx import Document
from docx.shared import Inches
from pyproj import Transformer
from rasterio.transform import Affine
from shapely.geometry import Polygon, box, mapping, shape
from shapely.ops import transform as shapely_transform

from .config import load_config, resolve_path
from .export_gold_excel_examples import export_gold_excel_examples

TILE_ONLY_RE = re.compile(r"^tile_r(?P<row>\d+)_c(?P<col>\d+)$")


def _parse_tile_only(stem: str) -> tuple[int, int]:
    match = TILE_ONLY_RE.match(stem)
    if not match:
        raise ValueError(f"Unexpected tile format: {stem}")
    return int(match.group("row")), int(match.group("col"))


def _load_summary(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _project_scene_lookup(multidate_summary: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(scene["project_name"]): scene
        for scene in multidate_summary.get("scene_results", [])
    }


def _make_examples_summary(
    strict_summary: dict[str, Any],
    raw_multidate_summary: dict[str, Any],
    output_dir: Path,
) -> Path:
    examples_summary = {"scene_results": []}
    project_lookup = _project_scene_lookup(raw_multidate_summary)
    for scene in strict_summary["best_combo"]["scene_summaries"]:
        project_name = str(scene["project_name"])
        original_scene = project_lookup.get(project_name, {})
        examples_summary["scene_results"].append(
            {
                "project_name": project_name,
                "config_path": scene["scene_evaluation"]["config_path"],
                "scene_geojson_path": scene["scene_evaluation"]["output_geojson"],
                "staging": {
                    "staging_dir": original_scene.get("staging", {}).get("staging_dir"),
                },
                "prediction": {
                    "prediction_dir": scene["gate"]["gated_prediction_dir"],
                },
            }
        )
    summary_path = output_dir / "strict_examples_summary.json"
    summary_path.write_text(json.dumps(examples_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary_path


def _load_point_status(strict_summary: dict[str, Any], raw_points_geojson: str | Path) -> gpd.GeoDataFrame:
    raw_points = gpd.read_file(raw_points_geojson)
    if raw_points.crs is None:
        raw_points = raw_points.set_crs("EPSG:4326")
    raw_points = raw_points.to_crs("EPSG:4326")

    point_status: dict[str, dict[str, Any]] = {}
    for scene in strict_summary["best_combo"]["scene_summaries"]:
        scene_points = gpd.read_file(scene["scene_evaluation"]["output_geojson"]).to_crs("EPSG:4326")
        for _, row in scene_points.iterrows():
            point_id = str(row.get("point_id", ""))
            if not point_id:
                continue
            prev = point_status.get(point_id, {"hit": False, "best_conf": 0.0, "aoi_name": None, "covered": False})
            point_status[point_id] = {
                "hit": bool(prev["hit"] or row.get("hit", False)),
                "best_conf": max(float(prev["best_conf"]), float(row.get("best_conf", 0.0) or 0.0)),
                "aoi_name": row.get("aoi_name", prev["aoi_name"]),
                "covered": True,
            }

    records: list[dict[str, Any]] = []
    for _, row in raw_points.iterrows():
        point_id = str(row.get("point_id", ""))
        status = point_status.get(point_id, {"hit": False, "best_conf": 0.0, "aoi_name": None, "covered": False})
        records.append(
            {
                **row.to_dict(),
                "hit": bool(status["hit"]),
                "best_conf": float(status["best_conf"]),
                "aoi_name": status["aoi_name"],
                "covered": bool(status["covered"]),
            }
        )
    result = gpd.GeoDataFrame(records, geometry="geometry", crs="EPSG:4326")
    return result


def _xy_to_lonlat_polygon(polygon: Polygon, transformer: Transformer) -> Polygon:
    return shapely_transform(lambda x, y, z=None: transformer.transform(x, y), polygon)


def _pixel_bbox_to_polygon(transform: Affine, x1: float, y1: float, x2: float, y2: float) -> Polygon:
    p1 = transform * (x1, y1)
    p2 = transform * (x2, y1)
    p3 = transform * (x2, y2)
    p4 = transform * (x1, y2)
    return Polygon([p1, p2, p3, p4, p1])


def _build_detection_geodata(strict_summary: dict[str, Any], raw_multidate_summary: dict[str, Any]) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    project_lookup = _project_scene_lookup(raw_multidate_summary)
    det_records: list[dict[str, Any]] = []
    footprint_records: list[dict[str, Any]] = []

    for scene in strict_summary["best_combo"]["scene_summaries"]:
        project_name = str(scene["project_name"])
        original_scene = project_lookup[project_name]
        staging_dir = Path(original_scene["staging"]["staging_dir"])
        config_path = Path(scene["scene_evaluation"]["config_path"])
        config = load_config(config_path)
        raster_path = resolve_path(config, config["data"]["raster_path"])
        assert raster_path is not None
        label_dir = Path(scene["gate"]["gated_prediction_dir"]) / "labels"

        with rasterio.open(raster_path) as src:
            to_wgs84 = Transformer.from_crs(src.crs, "EPSG:4326", always_xy=True)
            raster_bounds_poly = box(*src.bounds)
            footprint_records.append(
                {
                    "project_name": project_name,
                    "geometry": _xy_to_lonlat_polygon(raster_bounds_poly, to_wgs84),
                }
            )
            for txt_path in sorted(label_dir.glob("*.txt")):
                lines = [line.strip() for line in txt_path.read_text(encoding="utf-8").splitlines() if line.strip()]
                if not lines:
                    continue
                row_off, col_off = _parse_tile_only(txt_path.stem)
                tile_path = staging_dir / f"{txt_path.stem}.png"
                if not tile_path.exists():
                    continue
                import cv2

                tile_img = cv2.imread(str(tile_path))
                if tile_img is None:
                    continue
                tile_h, tile_w = tile_img.shape[:2]
                for idx, line in enumerate(lines, start=1):
                    parts = line.split()
                    if len(parts) < 5:
                        continue
                    xc = float(parts[1]) * tile_w
                    yc = float(parts[2]) * tile_h
                    bw = float(parts[3]) * tile_w
                    bh = float(parts[4]) * tile_h
                    conf = float(parts[5]) if len(parts) >= 6 else 0.0
                    x1 = col_off + (xc - bw / 2.0)
                    y1 = row_off + (yc - bh / 2.0)
                    x2 = col_off + (xc + bw / 2.0)
                    y2 = row_off + (yc + bh / 2.0)
                    poly_src = _pixel_bbox_to_polygon(src.transform, x1, y1, x2, y2)
                    poly_wgs84 = _xy_to_lonlat_polygon(poly_src, to_wgs84)
                    det_records.append(
                        {
                            "project_name": project_name,
                            "tile_id": txt_path.stem,
                            "box_index": idx,
                            "confidence": conf,
                            "geometry": poly_wgs84,
                        }
                    )

    det_gdf = gpd.GeoDataFrame(det_records, geometry="geometry", crs="EPSG:4326")
    footprint_gdf = gpd.GeoDataFrame(footprint_records, geometry="geometry", crs="EPSG:4326")
    return det_gdf, footprint_gdf


def _save_geojson(gdf: gpd.GeoDataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(path, driver="GeoJSON")
    return path


def _download_country_basemap(output_dir: Path) -> Path | None:
    import requests

    target = output_dir / "ne_110m_admin_0_countries.geojson"
    if target.exists():
        return target
    url = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_admin_0_countries.geojson"
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        target.write_bytes(response.content)
        return target
    except Exception:
        return None


def _plot_overview_map(points_gdf: gpd.GeoDataFrame, det_gdf: gpd.GeoDataFrame, footprint_gdf: gpd.GeoDataFrame, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(14, 10), dpi=180)

    basemap_path = _download_country_basemap(output_path.parent)
    if basemap_path is not None:
        try:
            countries = gpd.read_file(basemap_path).to_crs("EPSG:4326")
            countries.plot(ax=ax, color="#f3f1e8", edgecolor="#b8b6ad", linewidth=0.5, zorder=0)
        except Exception:
            pass

    if not footprint_gdf.empty:
        footprint_gdf.boundary.plot(ax=ax, color="#6c757d", linewidth=1.2, alpha=0.9, zorder=1)
    if not det_gdf.empty:
        det_gdf.boundary.plot(ax=ax, color="#d62728", linewidth=1.1, alpha=0.85, zorder=3)

    covered = points_gdf[points_gdf["covered"] == True]
    uncovered = points_gdf[points_gdf["covered"] == False]
    hits = covered[covered["hit"] == True]
    misses = covered[covered["hit"] == False]
    if not uncovered.empty:
        uncovered.plot(ax=ax, color="#6c757d", markersize=28, marker="x", label="Gold points outside scene coverage", zorder=4)
    if not misses.empty:
        misses.plot(ax=ax, color="#ffbf00", markersize=32, marker="o", label="Covered gold points (missed)", zorder=5)
    if not hits.empty:
        hits.plot(ax=ax, color="#2ca02c", markersize=38, marker="o", label="Covered gold points (detected)", zorder=6)

    bounds = points_gdf.total_bounds
    if np.isfinite(bounds).all():
        minx, miny, maxx, maxy = bounds
        pad_x = max(0.8, (maxx - minx) * 0.15)
        pad_y = max(0.5, (maxy - miny) * 0.2)
        ax.set_xlim(minx - pad_x, maxx + pad_x)
        ax.set_ylim(miny - pad_y, maxy + pad_y)

    ax.set_title("Gold blind test: strict mode detections on real map", fontsize=16, pad=16)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.grid(True, linestyle="--", alpha=0.25)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _plot_aoi_maps(points_gdf: gpd.GeoDataFrame, det_gdf: gpd.GeoDataFrame, footprint_gdf: gpd.GeoDataFrame, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    aoi_names = [name for name in ["west63", "west61", "central61", "east61"] if name in set(points_gdf["aoi_name"].dropna().astype(str))]
    fig, axes = plt.subplots(2, 2, figsize=(14, 12), dpi=180)
    axes = axes.ravel()

    for ax in axes:
        ax.set_visible(False)

    for idx, aoi_name in enumerate(aoi_names[:4]):
        ax = axes[idx]
        ax.set_visible(True)
        footprint = footprint_gdf[footprint_gdf["project_name"].str.contains(aoi_name, case=False, na=False)]
        det = det_gdf[det_gdf["project_name"].str.contains(aoi_name, case=False, na=False)]
        pts = points_gdf[points_gdf["aoi_name"].astype(str) == aoi_name]
        if not footprint.empty:
            footprint.boundary.plot(ax=ax, color="#6c757d", linewidth=1.0, alpha=0.9, zorder=1)
        if not det.empty:
            det.boundary.plot(ax=ax, color="#d62728", linewidth=1.1, alpha=0.85, zorder=3)
        hits = pts[pts["hit"] == True]
        misses = pts[(pts["covered"] == True) & (pts["hit"] == False)]
        uncovered = pts[pts["covered"] == False]
        if not uncovered.empty:
            uncovered.plot(ax=ax, color="#6c757d", markersize=20, marker="x", zorder=4)
        if not misses.empty:
            misses.plot(ax=ax, color="#ffbf00", markersize=24, marker="o", zorder=5)
        if not hits.empty:
            hits.plot(ax=ax, color="#2ca02c", markersize=28, marker="o", zorder=6)
        bounds = pts.total_bounds if not pts.empty else footprint.total_bounds
        if np.isfinite(bounds).all():
            minx, miny, maxx, maxy = bounds
            pad_x = max(0.2, (maxx - minx) * 0.25)
            pad_y = max(0.15, (maxy - miny) * 0.25)
            ax.set_xlim(minx - pad_x, maxx + pad_x)
            ax.set_ylim(miny - pad_y, maxy + pad_y)
        ax.set_title(aoi_name)
        ax.grid(True, linestyle="--", alpha=0.2)

    fig.suptitle("Gold blind test by AOI", fontsize=16)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _write_leaflet_html(points_gdf: gpd.GeoDataFrame, det_gdf: gpd.GeoDataFrame, footprint_gdf: gpd.GeoDataFrame, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    center = points_gdf.unary_union.centroid
    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Gold strict mode map</title>
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
  <style>
    html, body, #map {{ height: 100%; margin: 0; }}
    .legend {{
      background: white; padding: 10px 12px; line-height: 1.4; border-radius: 6px;
      box-shadow: 0 1px 4px rgba(0,0,0,0.25); font: 13px Arial, sans-serif;
    }}
  </style>
</head>
<body>
<div id="map"></div>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<script>
const pointsData = {points_gdf.to_json()};
const detectionsData = {det_gdf.to_json()};
const footprintsData = {footprint_gdf.to_json()};
const map = L.map('map').setView([{center.y:.6f}, {center.x:.6f}], 5);
L.tileLayer('https://tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{
  maxZoom: 19,
  attribution: '&copy; OpenStreetMap contributors'
}}).addTo(map);

L.geoJSON(footprintsData, {{
  style: () => ({{color:'#6c757d', weight:2, fill:false}})
}}).addTo(map);

L.geoJSON(detectionsData, {{
  style: (feature) => ({{color:'#d62728', weight:2, fill:false}}),
  onEachFeature: (feature, layer) => {{
    layer.bindPopup(`Detection<br>AOI: ${{feature.properties.project_name}}<br>Conf: ${{(feature.properties.confidence || 0).toFixed(3)}}`);
  }}
}}).addTo(map);

L.geoJSON(pointsData, {{
  pointToLayer: (feature, latlng) => {{
    const covered = !!feature.properties.covered;
    const hit = !!feature.properties.hit;
    const color = !covered ? '#6c757d' : (hit ? '#2ca02c' : '#ffbf00');
    const radius = hit ? 7 : 6;
    return L.circleMarker(latlng, {{radius, color, fillColor: color, fillOpacity: 0.95, weight: 1}});
  }},
  onEachFeature: (feature, layer) => {{
    layer.bindPopup(`Point: ${{feature.properties.point_id || ''}}<br>AU: ${{feature.properties.AU || feature.properties.au || ''}}<br>Covered: ${{feature.properties.covered}}<br>Hit: ${{feature.properties.hit}}<br>AOI: ${{feature.properties.aoi_name || ''}}`);
  }}
}}).addTo(map);

const bounds = L.geoJSON(pointsData).getBounds();
if (bounds.isValid()) {{
  map.fitBounds(bounds.pad(0.2));
}}

const legend = L.control({{position:'bottomleft'}});
legend.onAdd = function() {{
  const div = L.DomUtil.create('div', 'legend');
  div.innerHTML = `
    <b>Gold blind test</b><br>
    <span style="color:#2ca02c;">●</span> detected gold point<br>
    <span style="color:#ffbf00;">●</span> covered but missed<br>
    <span style="color:#6c757d;">●</span> outside scene coverage<br>
    <span style="color:#d62728;">▭</span> strict-mode detection
  `;
  return div;
}};
legend.addTo(map);
</script>
</body>
</html>"""
    output_path.write_text(html, encoding="utf-8")
    return output_path


def _write_markdown_report(
    output_path: Path,
    metrics: dict[str, Any],
    overview_map: Path,
    aoi_map: Path,
    example_paths: list[Path],
    html_map_path: Path,
) -> Path:
    lines = [
        "# Gold strict mode report",
        "",
        "## Main result",
        "",
        f"- Covered gold points: `{metrics['points_total']}`",
        f"- Detected gold points: `{metrics['hits']}`",
        f"- Hit rate: `{metrics['hit_rate']:.2%}`",
        f"- Total predicted boxes: `{metrics['total_boxes']}`",
        f"- Gold-covering boxes: `{metrics['boxes_covering_gold']}`",
        f"- False-positive proxy: `{metrics['fp_proxy']}`",
        f"- Precision proxy: `{metrics['precision_proxy']:.3f}`",
        f"- Proxy F1: `{metrics['f1_proxy']:.3f}`",
        "",
        f"Interactive map: [{html_map_path.name}]({html_map_path.as_posix()})",
        "",
        "## Real map overview",
        "",
        f"![overview]({overview_map.as_posix()})",
        "",
        f"![aoi_map]({aoi_map.as_posix()})",
        "",
        "## Example detections",
        "",
    ]
    for path in example_paths:
        lines.append(f"![{path.stem}]({path.as_posix()})")
        lines.append("")
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def _write_docx_report(
    output_path: Path,
    metrics: dict[str, Any],
    overview_map: Path,
    aoi_map: Path,
    example_paths: list[Path],
    html_map_path: Path,
) -> Path:
    doc = Document()
    doc.add_heading("Gold strict mode report", level=1)
    doc.add_paragraph(
        "This report shows the strict low-false-positive mode for gold anomaly detection, including georeferenced detections and comparison images."
    )
    doc.add_heading("Main result", level=2)
    for text in [
        f"Covered gold points: {metrics['points_total']}",
        f"Detected gold points: {metrics['hits']}",
        f"Hit rate: {metrics['hit_rate']:.2%}",
        f"Total predicted boxes: {metrics['total_boxes']}",
        f"Gold-covering boxes: {metrics['boxes_covering_gold']}",
        f"False-positive proxy: {metrics['fp_proxy']}",
        f"Precision proxy: {metrics['precision_proxy']:.3f}",
        f"Proxy F1: {metrics['f1_proxy']:.3f}",
        f"Interactive map file: {html_map_path}",
    ]:
        doc.add_paragraph(text, style="List Bullet")
    doc.add_heading("Real map overview", level=2)
    doc.add_picture(str(overview_map), width=Inches(6.5))
    doc.add_picture(str(aoi_map), width=Inches(6.5))
    doc.add_heading("Example detections", level=2)
    for path in example_paths:
        doc.add_paragraph(path.stem.replace("_", " "))
        doc.add_picture(str(path), width=Inches(6.5))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path))
    return output_path


def export_gold_strict_report(
    strict_summary_path: str | Path,
    raw_multidate_summary_path: str | Path,
    raw_points_geojson: str | Path,
    xlsx_path: str | Path,
    output_dir: str | Path,
    example_point_ids: list[str] | None = None,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    strict_summary = _load_summary(strict_summary_path)
    raw_multidate_summary = _load_summary(raw_multidate_summary_path)

    example_point_ids = example_point_ids or ["gold_west63_001", "gold_west61_029", "gold_central61_011", "gold_east61_033"]
    examples_summary_path = _make_examples_summary(strict_summary, raw_multidate_summary, output_dir)
    examples_dir = output_dir / "examples"
    examples_summary = export_gold_excel_examples(
        summary_json=examples_summary_path,
        points_geojson=raw_points_geojson,
        xlsx_path=xlsx_path,
        point_ids=example_point_ids,
        output_dir=examples_dir,
    )
    example_paths = [Path(item["output_path"]) for item in examples_summary.get("examples", [])]

    points_gdf = _load_point_status(strict_summary, raw_points_geojson)
    det_gdf, footprint_gdf = _build_detection_geodata(strict_summary, raw_multidate_summary)

    points_geojson_path = _save_geojson(points_gdf, output_dir / "gold_points_status.geojson")
    detections_geojson_path = _save_geojson(det_gdf, output_dir / "gold_strict_detections.geojson")
    footprints_geojson_path = _save_geojson(footprint_gdf, output_dir / "gold_scene_footprints.geojson")

    overview_map = _plot_overview_map(points_gdf, det_gdf, footprint_gdf, output_dir / "gold_strict_overview_map.png")
    aoi_map = _plot_aoi_maps(points_gdf, det_gdf, footprint_gdf, output_dir / "gold_strict_aoi_map.png")
    html_map_path = _write_leaflet_html(points_gdf, det_gdf, footprint_gdf, output_dir / "gold_strict_map.html")

    best_metrics = strict_summary["best_combo"]
    markdown_path = _write_markdown_report(
        output_dir / "gold_strict_report.md",
        best_metrics,
        overview_map,
        aoi_map,
        example_paths,
        html_map_path,
    )
    docx_path = _write_docx_report(
        output_dir / "gold_strict_report.docx",
        best_metrics,
        overview_map,
        aoi_map,
        example_paths,
        html_map_path,
    )

    result = {
        "strict_summary_path": str(Path(strict_summary_path)),
        "raw_multidate_summary_path": str(Path(raw_multidate_summary_path)),
        "points_geojson": str(points_geojson_path),
        "detections_geojson": str(detections_geojson_path),
        "footprints_geojson": str(footprints_geojson_path),
        "overview_map": str(overview_map),
        "aoi_map": str(aoi_map),
        "html_map": str(html_map_path),
        "markdown_report": str(markdown_path),
        "docx_report": str(docx_path),
        "examples_dir": str(examples_dir),
        "examples": [str(path) for path in example_paths],
        "best_metrics": best_metrics,
    }
    (output_dir / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
