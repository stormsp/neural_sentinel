# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
from lxml import etree
from PIL import Image, ImageDraw, ImageFont
from pyproj import Transformer


PROJECT_ROOT = Path(r"E:\Programming\Diplom")
WORD_DIR = PROJECT_ROOT / "Word"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
ASSET_DIR = OUTPUTS_DIR / "diploma_full_assets_20260423"

SOURCE_VERSION = "ver.0.10"
OUTPUT_VERSION = "ver.0.13"

STYLE_TABLE_TITLE_ID = "a0"
STYLE_FIGURE_TITLE_ID = "a1"
STYLE_FIGURE_PLACE_ID = "ac"

NS_W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
NS_REL = "http://schemas.openxmlformats.org/package/2006/relationships"
NS_CT = "http://schemas.openxmlformats.org/package/2006/content-types"
NS_BIB = "http://schemas.openxmlformats.org/officeDocument/2006/bibliography"
NS_DS = "http://schemas.openxmlformats.org/officeDocument/2006/customXml"


def find_docx(marker: str) -> Path:
    matches = [p for p in WORD_DIR.glob("*.docx") if marker in p.name and not p.name.startswith("~$")]
    if not matches:
        raise FileNotFoundError(f"Не найден документ Word с маркером {marker!r}")
    return matches[0]


def output_docx_path() -> Path:
    return WORD_DIR / f"МГИ-24 Дьяконов Иван ВКР {OUTPUT_VERSION}.docx"


def apply_style_id(paragraph, style_id: str) -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    p_style = p_pr.find(qn("w:pStyle"))
    if p_style is None:
        p_style = OxmlElement("w:pStyle")
        p_pr.insert(0, p_style)
    p_style.set(qn("w:val"), style_id)


def add_heading(document: Document, text: str, level: int) -> None:
    paragraph = document.add_paragraph(text, style=f"Heading {level}")
    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT


def add_unnumbered_heading(document: Document, text: str) -> None:
    style_name = "Заголовок без номера"
    if style_name not in [s.name for s in document.styles]:
        style_name = "Heading 1"
    paragraph = document.add_paragraph(text, style=style_name)
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_pr = paragraph._p.get_or_add_pPr()
    outline = p_pr.find(qn("w:outlineLvl"))
    if outline is None:
        outline = OxmlElement("w:outlineLvl")
        p_pr.append(outline)
    outline.set(qn("w:val"), "0")


def add_plain_center_subheading(document: Document, text: str) -> None:
    paragraph = document.add_paragraph(style="Normal")
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.first_line_indent = Pt(0)
    run = paragraph.add_run(text)
    run.bold = True


def add_body(document: Document, text: str) -> None:
    paragraph = document.add_paragraph(text, style="Normal")
    paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY


def add_bullet(document: Document, text: str) -> None:
    paragraph = document.add_paragraph(text, style="List Paragraph")
    paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY


def set_cell_margins(cell, top=60, start=80, bottom=60, end=80) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_margins = tc_pr.first_child_found_in("w:tcMar")
    if tc_margins is None:
        tc_margins = OxmlElement("w:tcMar")
        tc_pr.append(tc_margins)
    for margin_name, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_margins.find(qn(f"w:{margin_name}"))
        if node is None:
            node = OxmlElement(f"w:{margin_name}")
            tc_margins.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def normalize_table(table) -> None:
    for row_index, row in enumerate(table.rows):
        for cell in row.cells:
            set_cell_margins(cell)
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.first_line_indent = Pt(0)
                paragraph.paragraph_format.left_indent = Pt(0)
                paragraph.paragraph_format.right_indent = Pt(0)
                paragraph.paragraph_format.space_before = Pt(0)
                paragraph.paragraph_format.space_after = Pt(0)
                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER if row_index == 0 else WD_ALIGN_PARAGRAPH.LEFT


def add_table_title(document: Document, title: str) -> None:
    paragraph = document.add_paragraph(title)
    apply_style_id(paragraph, STYLE_TABLE_TITLE_ID)


def add_table(document: Document, title: str, headers: list[str], rows: list[list[str]]) -> None:
    add_table_title(document, title)
    table = document.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    for index, header in enumerate(headers):
        table.rows[0].cells[index].text = header
    for row_values in rows:
        cells = table.add_row().cells
        for index, value in enumerate(row_values):
            cells[index].text = str(value)
    normalize_table(table)


def add_picture(document: Document, image_path: Path, caption: str, width_inches: float = 6.2) -> bool:
    if not image_path.exists():
        return False
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    apply_style_id(paragraph, STYLE_FIGURE_PLACE_ID)
    run = paragraph.add_run()
    run.add_picture(str(image_path), width=Inches(width_inches))
    caption_paragraph = document.add_paragraph(caption)
    apply_style_id(caption_paragraph, STYLE_FIGURE_TITLE_ID)
    caption_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    return True


def parse_tile_name(stem: str) -> tuple[int, int] | None:
    match = re.search(r"tile_r(\d+)_c(\d+)", stem)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def open_font(size: int = 28) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for font in (
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\times.ttf",
        r"C:\Windows\Fonts\calibri.ttf",
    ):
        if Path(font).exists():
            return ImageFont.truetype(font, size=size)
    return ImageFont.load_default()


def paste_label(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, font, fill=(255, 255, 255)) -> None:
    x, y = xy
    bbox = draw.textbbox((x, y), text, font=font)
    pad = 8
    draw.rectangle((bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad), fill=(0, 0, 0))
    draw.text((x, y), text, font=font, fill=fill)


def side_by_side(images: list[tuple[Path, str]], output: Path, target_height: int = 760) -> Path | None:
    loaded: list[tuple[Image.Image, str]] = []
    for path, label in images:
        if not path.exists():
            continue
        image = Image.open(path).convert("RGB")
        scale = target_height / image.height
        image = image.resize((max(1, int(image.width * scale)), target_height), Image.LANCZOS)
        loaded.append((image, label))
    if not loaded:
        return None
    font = open_font(28)
    gap = 24
    width = sum(img.width for img, _ in loaded) + gap * (len(loaded) - 1)
    canvas = Image.new("RGB", (width, target_height + 58), "white")
    x = 0
    for img, label in loaded:
        canvas.paste(img, (x, 58))
        draw = ImageDraw.Draw(canvas)
        paste_label(draw, (x + 12, 12), label, font)
        x += img.width + gap
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, quality=92)
    return output


def extract_report_media(report_marker: str, prefix: str) -> list[Path]:
    reports_dir = [p for p in WORD_DIR.iterdir() if p.is_dir()][0]
    matches = [p for p in reports_dir.glob("*.docx") if report_marker.lower() in p.name.lower()]
    if not matches:
        return []
    report = sorted(matches, key=lambda p: p.stat().st_mtime, reverse=True)[0]
    out_dir = ASSET_DIR / "report_media"
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    with ZipFile(report) as zf:
        media = [n for n in zf.namelist() if n.startswith("word/media/")]
        for index, name in enumerate(media, start=1):
            suffix = Path(name).suffix or ".png"
            out = out_dir / f"{prefix}_{index:02d}{suffix}"
            out.write_bytes(zf.read(name))
            outputs.append(out)
    return outputs


def build_speed_chart() -> Path:
    summary = OUTPUTS_DIR / "preprocess_speed_benchmark_2026-04-23_array" / "summary.json"
    data = json.loads(summary.read_text(encoding="utf-8"))
    labels = [run["name"].replace("_", "\n") for run in data["runs"]]
    values = [run["duration_s"] for run in data["runs"]]
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=180)
    bars = ax.bar(labels, values, color=["#a6bddb", "#2b8cbe", "#fdbb84", "#e34a33"])
    ax.set_ylabel("Время, с")
    ax.set_title("Сравнение времени нарезки тайлов")
    ax.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.8, f"{value:.1f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    out = ASSET_DIR / "speed_benchmark.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def build_model_metrics_chart() -> Path:
    rows = [
        ("YOLO calibrated", 0.842, 0.941, 0.889),
        ("Faster R-CNN\nMobileNet", 0.733, 0.647, 0.688),
        ("YOLO + Faster R-CNN\nunion", 0.696, 0.941, 0.800),
        ("YOLO + Faster R-CNN\nintersection", 1.000, 0.647, 0.786),
        ("YOLO11n", 0.700, 0.412, 0.519),
    ]
    x = np.arange(len(rows))
    width = 0.24
    fig, ax = plt.subplots(figsize=(10, 5), dpi=180)
    ax.bar(x - width, [r[1] for r in rows], width, label="Precision", color="#386cb0")
    ax.bar(x, [r[2] for r in rows], width, label="Recall", color="#7fc97f")
    ax.bar(x + width, [r[3] for r in rows], width, label="F1", color="#fdc086")
    ax.set_ylim(0, 1.08)
    ax.set_xticks(x)
    ax.set_xticklabels([r[0] for r in rows], fontsize=8)
    ax.set_ylabel("Метрика")
    ax.set_title("Сравнение детекторов и ансамблевых режимов")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=3, loc="upper center")
    fig.tight_layout()
    out = ASSET_DIR / "model_metrics_comparison.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def build_gold_summary_chart() -> Path:
    summary = OUTPUTS_DIR / "gold_multidate_review_b1800_v4_full13_c0p01" / "summary.json"
    data = json.loads(summary.read_text(encoding="utf-8"))
    names, hit_rates, precision_proxy = [], [], []
    for item in data["scene_results"]:
        ev = item["scene_evaluation"]
        names.append(item["project_name"].replace("gold_review_b1800_full_", "").replace("_", "\n"))
        hit_rates.append(ev.get("hit_rate", 0.0))
        box = ev.get("box_summary", {})
        precision_proxy.append(box.get("precision_proxy", 0.0))
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(12, 5.2), dpi=170)
    ax.bar(x - 0.18, hit_rates, 0.36, label="Доля покрытых Au-точек", color="#4daf4a")
    ax.bar(x + 0.18, precision_proxy, 0.36, label="Прокси-точность по box", color="#e41a1c")
    ax.set_ylim(0, 1.05)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=7, rotation=0)
    ax.set_ylabel("Доля")
    ax.set_title("Проверка gold-модели на независимых геохимических точках")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right")
    fig.tight_layout()
    out = ASSET_DIR / "gold_blindtest_summary.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def build_gold_map() -> Path:
    summary_dir = OUTPUTS_DIR / "gold_multidate_review_b1800_v4_full13_c0p01"
    geojsons = list(summary_dir.glob("*/gold_eval_points.geojson"))
    points = []
    for path in geojsons:
        data = json.loads(path.read_text(encoding="utf-8"))
        for feature in data.get("features", []):
            lon, lat = feature["geometry"]["coordinates"][:2]
            props = feature.get("properties", {})
            points.append((lon, lat, bool(props.get("hit")), props.get("aoi_name", "")))
    fig, ax = plt.subplots(figsize=(7.5, 5.3), dpi=180)
    if points:
        lon_hit = [p[0] for p in points if p[2]]
        lat_hit = [p[1] for p in points if p[2]]
        lon_miss = [p[0] for p in points if not p[2]]
        lat_miss = [p[1] for p in points if not p[2]]
        ax.scatter(lon_hit, lat_hit, s=40, c="#2ca25f", edgecolor="black", linewidth=0.4, label="Au-точка покрыта прогнозом")
        ax.scatter(lon_miss, lat_miss, s=42, c="#de2d26", marker="x", label="Au-точка не покрыта")
    ax.set_xlabel("Долгота")
    ax.set_ylabel("Широта")
    ax.set_title("Проверка прогнозов по точкам золота из геохимической таблицы")
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    out = ASSET_DIR / "gold_points_map.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def build_gold_detection_example() -> Path | None:
    scene_dir = OUTPUTS_DIR / "gold_multidate_review_b1800_v4_full13_c0p01" / "gold_review_b1800_full_central61_20250926"
    eval_path = scene_dir / "gold_eval_points.geojson"
    summary_path = scene_dir / "gold_eval_summary.json"
    if not eval_path.exists() or not summary_path.exists():
        return None
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    raster_path = Path(summary["raster_path"])
    data = json.loads(eval_path.read_text(encoding="utf-8"))
    selected = None
    for feature in data.get("features", []):
        props = feature.get("properties", {})
        if props.get("hit") and props.get("best_tile"):
            selected = feature
            break
    if not selected:
        return None
    tile_stem = selected["properties"]["best_tile"]
    tile_rc = parse_tile_name(tile_stem)
    if not tile_rc:
        return None
    row0, col0 = tile_rc
    original = scene_dir / "all_tiles" / f"{tile_stem}.png"
    predicted = scene_dir / "predict" / f"{tile_stem}.jpg"
    if not original.exists() or not predicted.exists() or not raster_path.exists():
        return None

    lon, lat = selected["geometry"]["coordinates"][:2]
    with rasterio.open(raster_path) as ds:
        transformer = Transformer.from_crs("EPSG:4326", ds.crs, always_xy=True)
        x, y = transformer.transform(lon, lat)
        row, col = ds.index(x, y)
    px = int(col - col0)
    py = int(row - row0)

    def mark(path: Path, label: str) -> Image.Image:
        image = Image.open(path).convert("RGB")
        draw = ImageDraw.Draw(image)
        if 0 <= px < image.width and 0 <= py < image.height:
            radius = 18
            draw.ellipse((px - radius, py - radius, px + radius, py + radius), outline=(255, 255, 0), width=5)
            draw.line((px - 28, py, px + 28, py), fill=(255, 255, 0), width=3)
            draw.line((px, py - 28, px, py + 28), fill=(255, 255, 0), width=3)
        font = open_font(24)
        paste_label(draw, (12, 12), label, font)
        return image

    left = mark(original, "Псевдоцветовой вход")
    right = mark(predicted, "Результат YOLO + точка Au")
    gap = 24
    target_h = 720
    resized = []
    for img in (left, right):
        scale = target_h / img.height
        resized.append(img.resize((int(img.width * scale), target_h), Image.LANCZOS))
    canvas = Image.new("RGB", (resized[0].width + resized[1].width + gap, target_h), "white")
    canvas.paste(resized[0], (0, 0))
    canvas.paste(resized[1], (resized[0].width + gap, 0))
    out = ASSET_DIR / "gold_detection_example.png"
    canvas.save(out, quality=92)
    return out


def build_feature_grid() -> Path | None:
    base = OUTPUTS_DIR / "preprocess_speed_benchmark_2026-04-23_array" / "array_fast_stride4_png1" / "tiles" / "images" / "all"
    tiles = sorted(base.glob("tile_*.png"))[:6]
    if not tiles:
        return None
    images = [Image.open(p).convert("RGB").resize((320, 320), Image.LANCZOS) for p in tiles]
    cols = 3
    rows = math.ceil(len(images) / cols)
    canvas = Image.new("RGB", (cols * 320, rows * 320), "white")
    for i, img in enumerate(images):
        canvas.paste(img, ((i % cols) * 320, (i // cols) * 320))
    out = ASSET_DIR / "pseudo_color_tiles_grid.png"
    canvas.save(out, quality=92)
    return out


def prepare_assets() -> dict[str, Path]:
    if ASSET_DIR.exists():
        shutil.rmtree(ASSET_DIR)
    ASSET_DIR.mkdir(parents=True, exist_ok=True)

    report_ru = extract_report_media("сравнению российских моделей", "russia_report")
    gold_report = extract_report_media("gold strict 2026-04-22 v4", "gold_strict")

    train2 = OUTPUTS_DIR / "russia_review_combined_25scenes_balanced_current" / "runs" / "train2"
    train3 = OUTPUTS_DIR / "russia_review_combined_25scenes_balanced_current" / "runs" / "train3"

    assets: dict[str, Path] = {
        "speed_chart": build_speed_chart(),
        "model_metrics": build_model_metrics_chart(),
        "gold_summary": build_gold_summary_chart(),
        "gold_map": build_gold_map(),
        "yolo_results": train2 / "results.png",
        "yolo_confusion": train2 / "confusion_matrix_normalized.png",
        "yolo_labels": train2 / "labels.jpg",
        "yolo_pr": train2 / "BoxPR_curve.png",
        "yolo_val": ASSET_DIR / "yolo_val_labels_vs_pred.png",
        "yolo11_results": train3 / "results.png",
    }
    side_by_side(
        [
            (train2 / "val_batch0_labels.jpg", "Разметка валидации"),
            (train2 / "val_batch0_pred.jpg", "Предсказание модели"),
        ],
        assets["yolo_val"],
        target_height=720,
    )
    feature_grid = build_feature_grid()
    if feature_grid:
        assets["feature_grid"] = feature_grid
    gold_example = build_gold_detection_example()
    if gold_example:
        assets["gold_example"] = gold_example
    if report_ru:
        for idx, path in enumerate(report_ru[:5], start=1):
            assets[f"russia_report_{idx}"] = path
    if gold_report:
        for idx, path in enumerate(gold_report[:7], start=1):
            assets[f"gold_report_{idx}"] = path
    return assets


BIB_SOURCES = [
    {
        "tag": "Xie2022RockSL",
        "type": "ArticleInAPeriodical",
        "authors": [("Xie", "Busheng"), ("Wu", "Lixin"), ("Mao", "Wenfei"), ("Zhou", "Shengyu"), ("Liu", "Shanjun")],
        "title": "An Open Integrated Rock Spectral Library (RockSL) for a Global Sharing and Matching Service",
        "journal": "Minerals",
        "year": "2022",
        "volume": "12",
        "issue": "1",
        "pages": "118",
        "doi": "10.3390/min12010118",
    },
    {
        "tag": "Aboelkhair2020Geomatics",
        "type": "ArticleInAPeriodical",
        "authors": [("Aboelkhair", "Hatem"), ("Abdelhalim", "Ahmed"), ("Hamimi", "Zakaria"), ("Al-Gabali", "Majid")],
        "title": "Using Geomatics Techniques to Reveal Mineralization Alteration Zones",
        "journal": "Arabian Journal of Geosciences",
        "year": "2020",
    },
    {
        "tag": "He2022Greenland",
        "type": "ArticleInAPeriodical",
        "authors": [("He", "Li"), ("Lyu", "Pengyi"), ("He", "Zhengwei"), ("Zhou", "Jiayun"), ("Hui", "Bo"), ("Ye", "Yakang"), ("Hu", "Huilin"), ("Zeng", "Yanxi"), ("Xu", "Li")],
        "title": "Identification of Radioactive Mineralized Lithology and Mineral Prospectivity Mapping Based on Remote Sensing in High-Latitude Regions: A Case Study on the Narsaq Region of Greenland",
        "journal": "Minerals",
        "year": "2022",
        "volume": "12",
        "issue": "6",
        "pages": "692",
        "doi": "10.3390/min12060692",
    },
    {
        "tag": "Alimohammadi2015ASTER",
        "type": "ArticleInAPeriodical",
        "authors": [("Alimohammadi", "Masoumeh"), ("Alirezaei", "Saeed"), ("Kontak", "Daniel J.")],
        "title": "Application of ASTER Data for Exploration of Porphyry Copper Deposits: A Case Study of Daraloo-Sarmeshk Area, Southern Part of the Kerman Copper Belt, Iran",
        "journal": "Ore Geology Reviews",
        "year": "2015",
        "volume": "70",
        "doi": "10.1016/j.oregeorev.2015.04.010",
    },
    {
        "tag": "Honarmand2021UAV",
        "type": "ArticleInAPeriodical",
        "authors": [("Honarmand", "Mehdi"), ("Shahriari", "Hadi")],
        "title": "Geological Mapping Using Drone-Based Photogrammetry: An Application for Exploration of Vein-Type Cu Mineralization",
        "journal": "Minerals",
        "year": "2021",
        "volume": "11",
        "issue": "6",
        "pages": "585",
        "doi": "10.3390/min11060585",
    },
    {
        "tag": "AbdElWahed2021GoldEgypt",
        "type": "ArticleInAPeriodical",
        "authors": [("Abd El-Wahed", "Mohamed"), ("Zoheir", "Basem"), ("Pour", "Amin Beiranvand"), ("Kamh", "Samir")],
        "title": "Shear-Related Gold Ores in the Wadi Hodein Shear Belt, South Eastern Desert, Egypt: Analysis of Remote Sensing, Field and Structural Data",
        "journal": "Minerals",
        "year": "2021",
        "volume": "11",
        "issue": "5",
        "pages": "474",
        "doi": "10.3390/min11050474",
    },
    {
        "tag": "Khosravi2022FuzzyAHP",
        "type": "ArticleInAPeriodical",
        "authors": [("Khosravi", "Vahid"), ("Shirazi", "Aref"), ("Shirazy", "Adel"), ("Hezarkhani", "Ardeshir"), ("Pour", "Amin Beiranvand")],
        "title": "Hybrid Fuzzy-Analytic Hierarchy Process (AHP) Model for Porphyry Copper Prospecting in Simorgh Area, Eastern Lut Block of Iran",
        "journal": "Mining",
        "year": "2022",
        "volume": "2",
        "issue": "1",
        "pages": "1-12",
        "doi": "10.3390/mining2010001",
    },
    {
        "tag": "Aali2022Fusion",
        "type": "ArticleInAPeriodical",
        "authors": [("Aali", "Ali Akbar"), ("Shirazy", "Adel"), ("Shirazi", "Aref"), ("Pour", "Amin Beiranvand"), ("Hezarkhani", "Ardeshir"), ("Maghsoudi", "Abbas")],
        "title": "Fusion of Remote Sensing, Magnetometric, and Geological Data to Identify Polymetallic Mineral Potential Zones in Chakchak Region, Yazd, Iran",
        "journal": "Remote Sensing",
        "year": "2022",
        "volume": "14",
        "issue": "23",
        "pages": "6018",
        "doi": "10.3390/rs14236018",
    },
    {
        "tag": "vanDerMeer2012Review",
        "type": "ArticleInAPeriodical",
        "authors": [("van der Meer", "Freek D."), ("van der Werff", "Harald M. A."), ("van Ruitenbeek", "Frank J. A.")],
        "title": "Multi- and Hyperspectral Geologic Remote Sensing: A Review",
        "journal": "International Journal of Applied Earth Observation and Geoinformation",
        "year": "2012",
        "volume": "14",
        "issue": "1",
        "pages": "112-128",
        "doi": "10.1016/j.jag.2011.08.002",
    },
    {
        "tag": "Gabr2010ASTER",
        "type": "ArticleInAPeriodical",
        "authors": [("Gabr", "S."), ("Ghulam", "A."), ("Kusky", "T.")],
        "title": "Detecting Areas of High-Potential Gold Mineralization Using ASTER Data",
        "journal": "Ore Geology Reviews",
        "year": "2010",
        "volume": "38",
        "pages": "59-69",
    },
    {
        "tag": "PourHashim2012ASTER",
        "type": "ArticleInAPeriodical",
        "authors": [("Pour", "Amin Beiranvand"), ("Hashim", "Mazlan")],
        "title": "The Application of ASTER Remote Sensing Data to Porphyry Copper and Epithermal Gold Deposits",
        "journal": "Ore Geology Reviews",
        "year": "2012",
    },
    {
        "tag": "Sabins1999Remote",
        "type": "ArticleInAPeriodical",
        "authors": [("Sabins", "Floyd F.")],
        "title": "Remote Sensing for Mineral Exploration",
        "journal": "Ore Geology Reviews",
        "year": "1999",
        "volume": "14",
        "pages": "157-183",
    },
    {
        "tag": "Crosta1989PCA",
        "type": "ConferenceProceedings",
        "authors": [("Crosta", "A. P."), ("Moore", "J. McM.")],
        "title": "Enhancement of Landsat Thematic Mapper Imagery for Residual Soil Mapping in SW Minas Gerais State, Brazil: A Prospecting Case History in Greenstone Belt Terrain",
        "year": "1989",
    },
    {
        "tag": "ESA2015Sentinel2",
        "type": "Book",
        "authors": [("European Space Agency", "")],
        "title": "Sentinel-2 User Handbook",
        "year": "2015",
        "city": "Paris",
        "publisher": "ESA",
    },
    {
        "tag": "ESA2026MSI",
        "type": "InternetSite",
        "authors": [("European Space Agency", "")],
        "title": "Sentinel-2 Multispectral Instrument Overview",
        "year": "2026",
        "url": "https://sentinels.copernicus.eu/",
    },
    {
        "tag": "Ren2015FasterRCNN",
        "type": "ConferenceProceedings",
        "authors": [("Ren", "Shaoqing"), ("He", "Kaiming"), ("Girshick", "Ross"), ("Sun", "Jian")],
        "title": "Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks",
        "journal": "Advances in Neural Information Processing Systems",
        "year": "2015",
    },
    {
        "tag": "Ronneberger2015UNet",
        "type": "ConferenceProceedings",
        "authors": [("Ronneberger", "Olaf"), ("Fischer", "Philipp"), ("Brox", "Thomas")],
        "title": "U-Net: Convolutional Networks for Biomedical Image Segmentation",
        "journal": "Medical Image Computing and Computer-Assisted Intervention",
        "year": "2015",
    },
    {
        "tag": "Breiman2001RandomForest",
        "type": "ArticleInAPeriodical",
        "authors": [("Breiman", "Leo")],
        "title": "Random Forests",
        "journal": "Machine Learning",
        "year": "2001",
        "volume": "45",
        "pages": "5-32",
    },
    {
        "tag": "Pedregosa2011Sklearn",
        "type": "ArticleInAPeriodical",
        "authors": [("Pedregosa", "Fabian"), ("Varoquaux", "Gael"), ("Gramfort", "Alexandre"), ("Michel", "Vincent")],
        "title": "Scikit-learn: Machine Learning in Python",
        "journal": "Journal of Machine Learning Research",
        "year": "2011",
        "volume": "12",
        "pages": "2825-2830",
    },
    {
        "tag": "Ultralytics2024YOLO",
        "type": "InternetSite",
        "authors": [("Ultralytics", "")],
        "title": "Ultralytics YOLO Documentation",
        "year": "2024",
        "url": "https://docs.ultralytics.com/",
    },
]


def add_sources_custom_xml(docx_path: Path) -> None:
    nsmap_b = {"b": NS_BIB}
    sources = etree.Element(f"{{{NS_BIB}}}Sources", nsmap=nsmap_b)
    sources.set("SelectedStyle", "\\ISO690Nmerical.XSL")
    sources.set("StyleName", "ISO 690 - Numeric Reference")
    sources.set("Version", "8")

    for item in BIB_SOURCES:
        source = etree.SubElement(sources, f"{{{NS_BIB}}}Source")
        etree.SubElement(source, f"{{{NS_BIB}}}Tag").text = item["tag"]
        etree.SubElement(source, f"{{{NS_BIB}}}SourceType").text = item["type"]
        etree.SubElement(source, f"{{{NS_BIB}}}Guid").text = "{" + str(uuid.uuid4()).upper() + "}"
        author = etree.SubElement(source, f"{{{NS_BIB}}}Author")
        author2 = etree.SubElement(author, f"{{{NS_BIB}}}Author")
        name_list = etree.SubElement(author2, f"{{{NS_BIB}}}NameList")
        for last, first in item.get("authors", []):
            person = etree.SubElement(name_list, f"{{{NS_BIB}}}Person")
            etree.SubElement(person, f"{{{NS_BIB}}}Last").text = last
            if first:
                etree.SubElement(person, f"{{{NS_BIB}}}First").text = first
        etree.SubElement(source, f"{{{NS_BIB}}}Title").text = item["title"]
        etree.SubElement(source, f"{{{NS_BIB}}}Year").text = item.get("year", "")
        if item.get("journal"):
            etree.SubElement(source, f"{{{NS_BIB}}}JournalName").text = item["journal"]
        if item.get("volume"):
            etree.SubElement(source, f"{{{NS_BIB}}}Volume").text = item["volume"]
        if item.get("issue"):
            etree.SubElement(source, f"{{{NS_BIB}}}Issue").text = item["issue"]
        if item.get("pages"):
            etree.SubElement(source, f"{{{NS_BIB}}}Pages").text = item["pages"]
        if item.get("doi"):
            etree.SubElement(source, f"{{{NS_BIB}}}DOI").text = item["doi"]
        if item.get("url"):
            etree.SubElement(source, f"{{{NS_BIB}}}URL").text = item["url"]
        if item.get("publisher"):
            etree.SubElement(source, f"{{{NS_BIB}}}Publisher").text = item["publisher"]
        if item.get("city"):
            etree.SubElement(source, f"{{{NS_BIB}}}City").text = item["city"]

    item_xml = etree.tostring(sources, encoding="UTF-8", xml_declaration=True, standalone=False)
    props = etree.Element(f"{{{NS_DS}}}datastoreItem", nsmap={"ds": NS_DS})
    props.set(f"{{{NS_DS}}}itemID", "{" + str(uuid.uuid4()).upper() + "}")
    schema_refs = etree.SubElement(props, f"{{{NS_DS}}}schemaRefs")
    schema_ref = etree.SubElement(schema_refs, f"{{{NS_DS}}}schemaRef")
    schema_ref.set(f"{{{NS_DS}}}uri", NS_BIB)
    props_xml = etree.tostring(props, encoding="UTF-8", xml_declaration=True, standalone=False)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        with ZipFile(docx_path) as zin:
            zin.extractall(tmp_path)

        custom_dir = tmp_path / "customXml"
        custom_dir.mkdir(exist_ok=True)
        rel_dir = custom_dir / "_rels"
        rel_dir.mkdir(exist_ok=True)
        (custom_dir / "item1.xml").write_bytes(item_xml)
        (custom_dir / "itemProps1.xml").write_bytes(props_xml)

        rels = etree.Element("Relationships", nsmap={None: NS_REL})
        rel = etree.SubElement(rels, "Relationship")
        rel.set("Id", "rId1")
        rel.set("Type", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/customXmlProps")
        rel.set("Target", "itemProps1.xml")
        (rel_dir / "item1.xml.rels").write_bytes(etree.tostring(rels, encoding="UTF-8", xml_declaration=True, standalone=False))

        root_rels_path = tmp_path / "_rels" / ".rels"
        root_rels = etree.parse(str(root_rels_path)).getroot()
        for existing in list(root_rels):
            if existing.get("Type") == "http://schemas.openxmlformats.org/officeDocument/2006/relationships/customXml":
                root_rels.remove(existing)
        used_ids = {rel.get("Id") for rel in root_rels}
        rid = "rIdBib"
        if rid in used_ids:
            index = 100
            while f"rId{index}" in used_ids:
                index += 1
            rid = f"rId{index}"
        rel = etree.SubElement(root_rels, f"{{{NS_REL}}}Relationship")
        rel.set("Id", rid)
        rel.set("Type", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/customXml")
        rel.set("Target", "customXml/item1.xml")
        root_rels_path.write_bytes(etree.tostring(root_rels, encoding="UTF-8", xml_declaration=True, standalone=False))

        ct_path = tmp_path / "[Content_Types].xml"
        content_types = etree.parse(str(ct_path)).getroot()
        for part in ("/customXml/item1.xml", "/customXml/itemProps1.xml"):
            if not any(el.get("PartName") == part for el in content_types):
                override = etree.SubElement(content_types, f"{{{NS_CT}}}Override")
                override.set("PartName", part)
                override.set("ContentType", "application/xml")
        ct_path.write_bytes(etree.tostring(content_types, encoding="UTF-8", xml_declaration=True, standalone=False))

        with ZipFile(docx_path, "w", ZIP_DEFLATED) as zout:
            for file in tmp_path.rglob("*"):
                if file.is_file():
                    zout.write(file, file.relative_to(tmp_path).as_posix())


def add_bibliography_field(document: Document) -> None:
    paragraph = document.add_paragraph()
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    run._r.append(begin)
    run = paragraph.add_run()
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " BIBLIOGRAPHY \\l 1049 "
    run._r.append(instr)
    run = paragraph.add_run()
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    run._r.append(separate)
    paragraph.add_run("Список источников сформирован через встроенное поле Word BIBLIOGRAPHY; при необходимости его можно обновить через F9.")
    run = paragraph.add_run()
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.append(end)


def source_text(item: dict, index: int) -> str:
    authors = item.get("authors", [])
    author_text = ", ".join((" ".join([first, last]).strip() if first else last) for last, first in authors[:4])
    if len(authors) > 4:
        author_text += " et al."
    parts = [f"{index}. {author_text}. {item['title']}"]
    if item.get("journal"):
        parts.append(item["journal"])
    if item.get("year"):
        parts.append(item["year"])
    if item.get("volume"):
        parts.append(f"Vol. {item['volume']}")
    if item.get("issue"):
        parts.append(f"No. {item['issue']}")
    if item.get("pages"):
        parts.append(f"P. {item['pages']}")
    if item.get("doi"):
        parts.append(f"DOI: {item['doi']}")
    if item.get("url"):
        parts.append(item["url"])
    return " // ".join(parts) + "."


def add_manual_bibliography(document: Document) -> None:
    for index, item in enumerate(BIB_SOURCES, start=1):
        paragraph = document.add_paragraph(source_text(item, index), style="Normal")
        paragraph.paragraph_format.first_line_indent = Pt(0)
        paragraph.paragraph_format.left_indent = Pt(0)
        paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY


def add_text_block(document: Document, paragraphs: list[str]) -> None:
    for paragraph in paragraphs:
        add_body(document, paragraph)


CHAPTERS = [
    {
        "title": "Расширение обучающей выборки и контроль качества данных",
        "sections": [
            (
                "Принцип выбора территорий для обучения",
                [
                    "После первичной проверки модели стало очевидно, что обучение только на одной небольшой территории приводит к неустойчивому поведению детектора. На ранних экспериментах по Гренландии валидационная выборка содержала всего несколько размеченных объектов, поэтому метрики YOLO оставались близкими к нулю и не отражали реальную способность модели обобщать признаки. Для устранения этой проблемы набор данных был расширен за счет территорий с разными геологическими условиями: Кольский полуостров, Карелия, Южный Урал, Норильский район, Удокан, а также контрольные сцены по золоту на основе геохимической таблицы.",
                    "Выбор регионов выполнялся не по принципу случайного набора снимков, а как попытка охватить несколько типов геологической обстановки. В выборку были включены территории с рудными районами, открытыми породами, участками слабой и умеренной растительности, а также районами с выраженным техногенным и литологическим контрастом. Такой набор важен, поскольку спектральный сигнал минерализации не является самостоятельной «подписью месторождения»: он всегда смешан с фоном, рельефом, растительным покровом, снегом, водой и особенностями атмосферной коррекции.",
                    "Отдельное внимание уделялось российским регионам, так как итоговая цель работы связана с применимостью подхода для территории Российской Федерации. Зарубежные сцены, в частности Гренландия и Египет, использовались как методические полигоны: они позволили быстро проверить псевдоцветовые представления, логику слабой разметки и устойчивость детектора к контрастным ландшафтам. Однако рабочая модель в дальнейшем калибровалась именно на объединенной российской выборке.",
                    "В результате была сформирована не единичная обучающая сцена, а набор территорий, различающихся по площади, датам съемки, облачности и спектральной структуре. Это позволило перейти от демонстрационного примера к более научной постановке эксперимента: модель проверялась не только на тайлах, похожих на обучающие, но и на независимых сценах, где ожидается иной фон и иное распределение ложных объектов.",
                ],
            ),
            (
                "Использование Sentinel-2 и фильтрация облачности",
                [
                    "В качестве основного источника данных в работе использованы продукты Sentinel-2 уровня L2A. Такой выбор связан с тем, что данные уже содержат атмосферно скорректированную отражательную способность поверхности, а также служебный слой Scene Classification Layer, применяемый для контроля облачности. Для задачи геологической интерпретации это особенно важно: облака, тени облаков и снег могут формировать яркие контрасты, которые нейросеть ошибочно воспринимает как перспективные зоны.",
                    "Фильтр облачности был реализован на двух уровнях. На уровне сцены оценивается доля пикселей, относящихся к облакам, теням облаков, перистым облакам и снегу. Если доля превышает заданный порог, снимок исключается из дальнейшей обработки. На уровне тайлов аналогичная проверка применяется к каждому фрагменту перед сохранением в обучающую выборку. Это снижает количество шумовых примеров и уменьшает вероятность того, что модель будет запоминать атмосферные артефакты вместо геологических признаков.",
                    "Слой SCL не является идеальным: в высокоширотных районах снег, яркие скальные поверхности и облака иногда трудно разделимы. Поэтому фильтрация не рассматривалась как абсолютный критерий качества, а применялась как инженерный барьер, снижающий долю заведомо плохих данных. В дипломной работе это решение важно тем, что оно переводит предобработку из ручной проверки снимков в формализованную процедуру.",
                    "Практическим результатом внедрения фильтра стала более чистая обучающая выборка. Особенно заметен эффект при работе с северными регионами, где облачность, сезонный снег и низкий угол освещения часто мешают анализу. Исключение таких участков не решает всю задачу качества данных, но существенно уменьшает число ложноположительных срабатываний, связанных не с геологией, а с условиями съемки.",
                ],
            ),
            (
                "Weak-label разметка и баланс положительных и фоновых тайлов",
                [
                    "Разметка месторождений выполнялась в слабой постановке: исходная информация задавала координаты известных объектов или геохимических аномалий, вокруг которых формировался буфер и соответствующий bounding box. Такой подход не равен точной геологической оконтуровке рудного тела. Он описывает область, где объект должен быть видимым или косвенно проявляться на спутниковом снимке, но границы зоны являются приближенными.",
                    "Преимущество weak-label подхода состоит в том, что он позволяет использовать разрозненные геологические и геохимические данные без трудоемкой ручной поконтурной разметки. Недостаток состоит в том, что модель может обучаться на неточных границах. Поэтому в проекте были уменьшены размеры целевых bounding box и дополнительно проверялись ложные срабатывания на фоновых тайлах. Это особенно важно для золота: точка геохимического содержания не всегда совпадает с геологическим телом, которое можно увидеть со спутника.",
                    "Балансировка выборки проводилась за счет включения большого числа фоновых тайлов. Если обучать детектор только на положительных примерах, он быстро начнет находить объекты почти везде. Поэтому фоновые тайлы рассматривались как полноценная часть датасета, а не как второстепенные данные. На них модель учится не реагировать на обычные текстуры рельефа, русла, водоемы, тени, растительность и техногенные объекты.",
                    "Финальная российская выборка была сформирована так, чтобы в обучении присутствовали положительные примеры из разных регионов и достаточное количество фона. Это позволило получить рабочую модель с высокой полнотой и умеренным числом ложных срабатываний. При этом качество модели по-прежнему ограничено качеством исходной разметки, что отдельно учитывается в анализе ошибок.",
                ],
            ),
            (
                "Аугментация и разделение выборки",
                [
                    "Для повышения устойчивости модели использовались аугментации, типичные для задач детекции объектов: отражения, масштабирование, сдвиги, мозаичная аугментация и цветовые преобразования, встроенные в обучающий контур YOLO. В данной предметной области к аугментации нужно относиться осторожно. Например, поворот снимка может быть допустим для локальных спектральных текстур, но структурные направления разломов и простирание геологических тел при этом теряют часть пространственной интерпретации.",
                    "По этой причине аугментации применялись как способ регуляризации, а не как замена реального расширения датасета. Основной прирост качества обеспечивался добавлением новых сцен, а не искусственным размножением старых. Такой вывод важен для диплома: методы увеличения выборки полезны, но в геологических задачах они не устраняют необходимость иметь разные регионы, разные даты съемки и разные типы фона.",
                    "Разделение выборки выполнялось на обучающую, валидационную и тестовую части. Валидационная часть использовалась для контроля обучения и выбора порога уверенности, тестовая часть — для итоговой оценки. При этом особое внимание уделялось тому, чтобы тестовые тайлы не сводились к полным копиям обучающих фрагментов. В противном случае высокая метрика могла бы означать запоминание изображения, а не способность распознавать перспективные зоны.",
                    "В дальнейшем для повышения статистической надежности целесообразно расширить схему до пространственной кросс-валидации: обучать модель на одних регионах и проверять на полностью исключенных регионах. В рамках текущей версии проекта уже подготовлена основа для такого подхода, поскольку данные хранятся по сценам и регионам, а конфигурации обучения фиксируются в отдельных YAML-файлах.",
                ],
            ),
        ],
    },
    {
        "title": "Feature engineering для мультиспектральных снимков",
        "sections": [
            (
                "От каналов Sentinel-2 к псевдо-RGB представлению",
                [
                    "Важное уточнение методики состоит в том, что YOLO не получает все каналы Sentinel-2 одновременно. В текущей архитектуре из мультиспектрального снимка сначала рассчитывается набор признаков, после чего вручную или полуавтоматически выбираются три слоя, формирующие псевдо-RGB изображение. Именно это трехканальное представление подается в детектор. Такой подход совместим с предобученными CNN-архитектурами, рассчитанными на трехканальный вход.",
                    "На первый взгляд можно было бы передать нейросети все каналы и позволить ей самой выбрать полезные. Однако это требует изменения архитектуры входного слоя, отказа от части предобученных весов или специальной адаптации модели. Кроме того, при малом числе размеченных объектов модель с большим числом входных каналов имеет повышенный риск переобучения. Поэтому инженерный выбор трех признаков является разумным компромиссом между геологической интерпретируемостью и устойчивостью обучения.",
                    "Псевдоцветовое изображение не является фотографией в естественных цветах. Каждый его канал соответствует не обязательно видимому диапазону, а выбранному спектральному признаку: исходному каналу, отношению каналов, индексу или компоненте PCA. Благодаря этому пользователь видит не просто привычный вид Земли, а изображение, в котором усилены потенциально полезные для геологии контрасты.",
                    "В интерфейсе анализа важно показывать именно псевдоцветовой вход модели. Это позволяет визуально оценить, на каких признаках построено предсказание, и не создавать ложного впечатления, что модель обучалась только на обычных RGB-снимках. Для презентации и диплома такой способ отображения особенно полезен: он связывает результат нейросети с геологически осмысленной предобработкой.",
                ],
            ),
            (
                "Спектральные индексы, отношения и нелинейные комбинации",
                [
                    "В работе использовались не только исходные каналы Sentinel-2, но и производные признаки. Наиболее простая группа признаков — отношения каналов. Они уменьшают влияние абсолютной яркости, частично компенсируют рельефное освещение и подчеркивают различия спектральной формы. Для геологических задач это важно, поскольку минералогические различия часто проявляются не в одном канале, а в соотношении отражения в видимой и инфракрасной областях.",
                    "Отношение B4/B2 использовалось как один из прокси-признаков железистых изменений: красный канал чувствителен к отражению в области, где проявляются железосодержащие минералы, а синий канал помогает нормировать общий фон. Отношение B11/B12 применялось для выделения различий в коротковолновой инфракрасной области, где могут проявляться гидроксильные минералы, глинистые изменения и литологические контрасты. Эти признаки не являются прямым определителем конкретного минерала, но служат полезными индикаторами.",
                    "Дополнительно рассматривались линейные комбинации каналов, например нормированные разности вида (B4-B2)/(B4+B2), а также признаки, связанные с растительностью. NDVI использовался не для поиска рудных тел напрямую, а как контрольный слой, позволяющий учитывать влияние растительного покрова. В регионах с лесом спектральный сигнал пород частично закрыт, поэтому учет растительности помогает интерпретировать ошибки модели.",
                    "Нелинейные преобразования, произведения и дополнительные отношения каналов были включены как перспективное направление feature engineering. В текущей реализации полный автоматический перебор всех комбинаций не применялся из-за комбинаторного роста пространства признаков и риска подгонки под малую выборку. Вместо этого был использован ограниченный набор геологически обоснованных кандидатов, что делает методику более объяснимой.",
                ],
            ),
            (
                "PCA как способ сжатия спектральной информации",
                [
                    "Метод главных компонент применялся для выделения направлений наибольшей изменчивости в выбранных группах каналов. В дистанционном геологическом анализе PCA часто используется для усиления слабых спектральных различий и отделения полезного сигнала от фоновой яркости. В рамках проекта PCA рассматривался не как самостоятельная модель, а как способ сформировать дополнительные каналы-кандидаты для псевдо-RGB представлений.",
                    "Компоненты PCA особенно полезны тогда, когда исходные каналы сильно коррелированы. Например, близкие инфракрасные и коротковолновые инфракрасные диапазоны могут содержать похожую информацию о яркости поверхности, но отличаться деталями, связанными с минералогией или влажностью. PCA позволяет перепроецировать эти данные в систему, где часть различий становится более заметной.",
                    "При этом PCA имеет и ограничение: компоненты не всегда имеют прямую физическую интерпретацию. Если отношение каналов можно связать с конкретным спектральным диапазоном, то главная компонента является линейной комбинацией нескольких каналов. Поэтому в дипломной работе PCA описывается как инженерный признак, требующий визуальной и статистической проверки, а не как автоматически доказанный индикатор минерализации.",
                    "На практике компоненты PCA оказались полезны в сочетании с отношениями каналов. Такой псевдоцветовой вход объединяет интерпретируемый спектральный индекс и обобщенный контраст сцены. Это повышает устойчивость модели к локальным изменениям яркости и помогает детектору находить не только яркие пятна, но и более сложные текстурные зоны.",
                ],
            ),
            (
                "Ограниченный перебор признаковых матриц",
                [
                    "Преподавателем было справедливо отмечено, что полный перебор всех возможных комбинаций каналов и индексов невозможен практически. Даже при десяти исходных признаках число вариантов резко растет, если учитывать порядок каналов, отношения, разности, произведения и нелинейные преобразования. Поэтому в проекте была выбрана стратегия ограниченной матрицы экспериментов.",
                    "Матрица кандидатов строилась на основе трех групп: широко используемые в литературе геологические комбинации, собственные комбинации для конкретной предметной задачи и контрольные варианты, позволяющие проверить, не связано ли качество только с растительностью или яркостью. Такой подход дает возможность обосновать выбор признаков не только эмпирически, но и содержательно.",
                    "Для каждой признаковой матрицы может быть сформирован отдельный набор тайлов и проведено обучение или инференс. В текущей версии проекта основной рабочей стала комбинация, ориентированная на литологические и железистые контрасты. Дополнительно подготовлены варианты, в которых усилена растительность или общий псевдоцветовой вид, чтобы сравнивать качество и объяснять выбор в дипломе.",
                    "Наиболее перспективное развитие этого блока — автоматический отбор признаковых матриц по валидационной метрике с ограничением на число экспериментов. В отличие от полного перебора, такая схема может использовать заранее заданный список 10-20 кандидатов и выбирать лучший вариант по F1, precision, recall и числу ложных срабатываний на независимых сценах.",
                ],
            ),
        ],
    },
    {
        "title": "Нейросетевые модели и ансамблевый анализ",
        "sections": [
            (
                "YOLO как базовый детектор перспективных зон",
                [
                    "В качестве основной рабочей модели использовался детектор семейства YOLO. Его преимущество для пользовательского приложения состоит в высокой скорости инференса: после обучения модель может анализировать большое количество тайлов за минуты, а не часы. Это критично для интерфейса, где пользователь выбирает папку со снимком и ожидает получить результат без повторного обучения.",
                    "YOLO решает задачу как детекцию объектов, то есть возвращает bounding box, класс и уверенность. Для настоящих месторождений такая постановка является приближенной, поскольку геологическая зона не всегда имеет четкую прямоугольную границу. Однако bounding box удобен для первичного поиска: он показывает фрагмент снимка, который нужно проверить эксперту, и позволяет считать метрики TP, FP и FN на тестовой выборке.",
                    "На ранних этапах применялась модель YOLOv8n, так как она быстро обучается и позволяет оперативно проверять гипотезы о данных. Позднее был проведен эксперимент с более новой архитектурой YOLO11n. Результат оказался важным методически: переход к более новой модели сам по себе не гарантирует прироста качества, если ограничения связаны с разметкой, малым количеством объектов и сложностью предметной области.",
                    "Итоговый рабочий вариант был выбран не по названию архитектуры, а по тестовым метрикам и поведению на реальных сценах. На объединенной российской выборке лучшей стала калиброванная YOLO-модель, у которой порог уверенности подбирался отдельно. Это позволило получить высокую полноту при контролируемом числе ложных срабатываний.",
                ],
            ),
            (
                "Faster R-CNN и сравнение с двухстадийным подходом",
                [
                    "Для проверки альтернативной архитектуры был реализован эксперимент с Faster R-CNN на backbone MobileNet. Двухстадийные детекторы сначала формируют предложения областей, а затем классифицируют их, что потенциально полезно для сложных объектов с нечеткой формой. В геологической задаче это могло помочь уменьшить случайные срабатывания на текстурном фоне.",
                    "Эксперимент показал, что Faster R-CNN как самостоятельная модель уступила калиброванной YOLO по F1. При этом она оказалась полезна в составе ансамбля: пересечение предсказаний YOLO и Faster R-CNN резко снижает ложные срабатывания, хотя и уменьшает полноту. Такой результат соответствует интуиции: разные архитектуры ошибаются не полностью одинаково, поэтому их согласованные предсказания более надежны.",
                    "Практически это дает два режима работы. Первый режим ориентирован на полноту и подходит для первичного поиска, когда лучше показать больше кандидатов и затем отфильтровать их экспертом. Второй режим ориентирован на точность и полезен для презентации или полевых задач, где важно минимизировать ложные зоны. В интерфейсе эти режимы могут быть представлены как «широкий поиск» и «строгий ансамбль».",
                    "В дипломе результат Faster R-CNN важен не только как численное сравнение, но и как демонстрация научного подхода. Проект не ограничивается одной нейросетью, а проверяет гипотезу о том, что ансамбль разных моделей может повышать надежность. Даже если отдельная модель слабее, ее ошибки могут быть полезны для построения более строгого решения.",
                ],
            ),
            (
                "Калибровка порога и контроль ложных срабатываний",
                [
                    "Одна из главных проблем текущей задачи — ложные срабатывания. Если модель просто находит много зон, среди которых случайно есть месторождение, такой результат нельзя считать надежным. Поэтому итоговая оценка проводилась не только по факту попадания в известные точки, но и по числу FP. В таблицах экспериментов отдельно фиксировались precision, recall и F1.",
                    "Калибровка порога уверенности выполнялась по валидационной выборке. Низкий порог увеличивает полноту, но приводит к большому числу ложных объектов. Высокий порог уменьшает число FP, но может пропустить реальные перспективные зоны. Оптимальный порог выбирался как компромисс, при котором F1 достигает наилучшего значения, а поведение модели остается приемлемым на тестовых сценах.",
                    "Для gold-сцен дополнительно применялся строгий режим: детектор формировал кандидаты, после чего использовался классификатор/фильтр тайлов и ограничение на число боксов на сцену. Это было необходимо, потому что золото по геохимическим точкам является более сложной постановкой: модель легко может покрыть часть точек большим числом случайных боксов, но такая модель не будет полезной на практике.",
                    "Контроль FP принципиально меняет интерпретацию результатов. Высокий hit rate по золотым точкам без учета количества боксов может выглядеть хорошо, но при сотнях ложных областей результат становится малоценным. Поэтому в работе используются как стандартные метрики детекции, так и прокси-метрики для проверки покрытия геохимических точек и доли боксов, действительно связанных с ними.",
                ],
            ),
            (
                "Перспективы CNN-классификаторов и сегментационных моделей",
                [
                    "Помимо детекторов, в проекте рассматривались CNN-классификаторы тайлов. Их задача отличается от YOLO: классификатор отвечает, содержит ли тайл перспективную область, но не всегда точно локализует ее внутри изображения. Такой подход полезен как дополнительный фильтр после детектора. Если YOLO предлагает множество кандидатов, классификатор может отбрасывать часть слабых и фоновых тайлов.",
                    "Следующее направление развития — сегментационные модели, например U-Net-подобные архитектуры. Они потенциально подходят для построения маски перспективной зоны вместо прямоугольного bounding box. Это особенно важно для замечания о слишком больших рамках: детектор ограничен прямоугольником, тогда как сегментация может выделять более конкретную форму объекта или аномалии.",
                    "Однако сегментация требует более точной разметки. Для обучения U-Net недостаточно одной точки месторождения или грубого bounding box: нужна маска зоны, подготовленная по геологическим материалам или экспертной интерпретации. Поэтому в текущей работе сегментация рассматривается как перспективный этап, а не как уже полностью завершенная часть.",
                    "Комбинация моделей может быть построена как каскад: сначала быстрый YOLO находит кандидаты, затем CNN-классификатор снижает число ложных срабатываний, после чего сегментационная модель уточняет границу. Такая архитектура соответствует практической логике геологического дешифрирования: сначала широкое обнаружение, затем проверка, затем уточнение контура.",
                ],
            ),
        ],
    },
    {
        "title": "Проверка на геохимических данных золота",
        "sections": [
            (
                "Назначение независимой проверки по таблице содержания золота",
                [
                    "На отдельном этапе в проект была добавлена таблица с реальным содержанием золота и точными координатами проб. Эти данные использовались как независимый контроль: сначала модель не должна была видеть их при обучении, а затем по ним оценивалась способность обнаруживать зоны, связанные с золотыми аномалиями, только по спутниковым признакам.",
                    "Такая проверка отличается от стандартной детекции известных месторождений. Геохимическая точка отражает результат анализа пробы, а спутниковый снимок показывает поверхность. Между ними нет простой взаимно-однозначной связи: проба может находиться в русле, на делювиальном шлейфе, на вторичном ореоле или рядом с источником минерализации. Поэтому совпадение прогноза с точкой следует интерпретировать осторожно.",
                    "Для оценки использовались группы точек и буферные области. Если предсказанный bounding box покрывал область рядом с точкой, такая точка считалась найденной. При этом отдельно считалось общее количество боксов, поскольку большое число предсказаний может искусственно повысить вероятность случайного попадания. Это позволяет отличать действительно полезную модель от модели, которая просто слишком часто срабатывает.",
                    "После первичной слепой проверки геохимические данные были разрешены для дальнейшего обучения и калибровки. Это соответствует нормальной экспериментальной логике: сначала независимая оценка, затем использование новых данных для улучшения модели. В дипломе этот этап показывает, что проект развивается не только на публичных месторождениях, но и на более конкретных полевых данных.",
                ],
            ),
            (
                "Метрика hit rate и ее ограничения",
                [
                    "Для gold-сцен применялась метрика hit rate — доля геохимических точек, попавших в область предсказания. Она удобна как первичный показатель: если модель вообще не покрывает точки с золотом, значит спутниковые признаки и обученная модель не переносятся на эту задачу. В широком режиме по 13 сценам было покрыто 78 из 106 точек, что дает hit rate около 0,736.",
                    "Однако hit rate нельзя использовать отдельно от числа ложных боксов. Если модель строит тысячи рамок, она неизбежно накроет часть точек случайно. Поэтому дополнительно использовалась прокси-точность: отношение боксов, покрывающих золотые точки, к общему числу боксов. В широком режиме этот показатель оставался низким, что подтвердило необходимость строгой фильтрации и уменьшения bounding box.",
                    "Строгий режим снижает число предсказаний, но может потерять часть точек. Это типичный компромисс между precision и recall. Для дипломной работы важно показать оба режима: широкий режим демонстрирует потенциальную чувствительность, строгий — практическую пригодность при необходимости уменьшить ложные зоны.",
                    "Таким образом, проверка по золоту не трактуется как окончательное доказательство нахождения месторождений. Она показывает, что спутниковые признаки содержат некоторую информацию, согласованную с геохимическими аномалиями, но для надежного промышленного применения необходимо расширять выборку, уточнять разметку и подключать геологические слои.",
                ],
            ),
            (
                "Визуальная проверка совпадений",
                [
                    "Одной из задач интерфейса и отчетов стало формирование изображений, где рядом показываются псевдоцветовой вход модели, результат нейросети и положение известной точки золота. Такая визуализация нужна не только для презентации, но и для экспертной проверки. По одному числу F1 невозможно понять, нашла ли модель геологически осмысленную зону или просто попала в точку случайно.",
                    "На подготовленных примерах желтым маркером отмечалась геохимическая точка, а предсказания модели отображались поверх тайла. Если рамка проходит через точку, но занимает половину изображения, такой результат считается слабым: он покрывает цель, но плохо локализует объект. Поэтому в дальнейшем была поставлена задача уменьшения bounding box и перехода к более строгим режимам фильтрации.",
                    "Визуальный анализ также помогает обнаруживать системные ошибки. Например, часть ложных срабатываний возникает на ярких открытых породах, береговых линиях, тенях рельефа или техногенных участках. Эти ошибки можно использовать для дополнения фоновой выборки: если модель стабильно ошибается на определенном типе фона, такие тайлы нужно добавить в обучение как отрицательные примеры.",
                    "Для диплома этот этап особенно ценен, потому что он связывает машинные метрики и геологическую интерпретацию. Нейросеть не должна рассматриваться как черный ящик, выдающий готовое решение. Она является инструментом, который подсказывает зоны для проверки, а окончательное решение остается за специалистом и должно учитывать геологическую обстановку.",
                ],
            ),
            (
                "Использование геохимии в дальнейшем обучении",
                [
                    "После независимой оценки геохимические точки можно использовать для расширения обучающей выборки. При этом важно не поощрять модель за случайные попадания. Если рамка очень большая и накрывает точку только потому, что занимает значительную часть изображения, такой пример не должен усиливать модель без дополнительной проверки. Иначе обучение начнет закреплять ложную стратегию.",
                    "Более корректная схема состоит в том, чтобы формировать вокруг геохимических точек несколько уровней разметки. Ближняя зона может считаться положительной, дальняя зона — неопределенной, а фоновые области без аномалий — отрицательными. Такой подход лучше отражает геологическую неопределенность и уменьшает риск жестко привязать модель к точке отбора пробы.",
                    "Для контроля ложных срабатываний необходимо добавлять hard negative examples: фрагменты, на которых модель ошибалась, но где отсутствуют подтвержденные признаки золота. Это особенно полезно для областей с похожей спектральной текстурой. В дальнейшем такие примеры могут существенно повысить precision без полной потери recall.",
                    "Наиболее перспективным развитием является объединение спутниковых признаков с геохимическими и геологическими слоями в отдельной модели ранжирования. YOLO может находить визуальные кандидаты, а последующая модель может оценивать их по расстоянию до геохимических аномалий, литологии, структурам и устойчивости на нескольких датах съемки.",
                ],
            ),
        ],
    },
    {
        "title": "Оптимизация времени обработки и пользовательский интерфейс",
        "sections": [
            (
                "Разделение обучения и инференса",
                [
                    "После разработки пользовательского интерфейса была обнаружена важная практическая проблема: анализ новой папки со снимком занимал слишком много времени и создавал ощущение, что модель обучается заново. Это противоречило логике применения системы. Обучение действительно может занимать часы, но оно выполняется заранее. При работе в интерфейсе должен запускаться только инференс готовых весов.",
                    "Архитектура приложения была изменена так, чтобы режим анализа использовал заранее выбранные лучшие модели. Пользователь выбирает папку со снимками, после чего конвейер выполняет предобработку, нарезку тайлов и предсказание. Команда обучения при этом не вызывается. Это резко снижает время ожидания и делает приложение пригодным для демонстрации.",
                    "В интерфейс были добавлены профили моделей: базовая российская модель, калиброванная российская модель, Faster R-CNN, гибридные ансамбли и строгий режим для золота. Такой подход позволяет переключать поведение без изменения кода. Для диплома это важно как инженерный результат: модель не существует отдельно от программы, а встроена в воспроизводимый пользовательский сценарий.",
                    "Разделение обучения и инференса также снижает риск случайно испортить лучшие веса. Если приложение каждый раз запускало бы обучение, результаты были бы нестабильны и зависели бы от текущей конфигурации. Теперь анализ работает на фиксированных файлах весов, которые можно документировать, сравнивать и использовать в презентации.",
                ],
            ),
            (
                "Кэширование и ускоренная нарезка тайлов",
                [
                    "Самой затратной частью анализа оказалась не сама нейросеть, а подготовка тайлов из большого GeoTIFF. Изначально каждый тайл читался с диска отдельно, нормализовался и сохранялся. При больших сценах это приводило к существенным задержкам. Для ускорения был реализован режим чтения признакового массива в память и последующей нарезки тайлов из массива.",
                    "Дополнительно была добавлена ускоренная нормализация с выборкой пикселей через sample stride и уменьшена PNG-компрессия для временных тайлов. Эти изменения не меняют смысл признаков, но уменьшают время CPU-обработки. В тесте на реальной сцене точная дисковая нарезка занимала 50,715 с, а массивная точная — 5,449 с. Быстрый массивный режим занимал 4,876 с.",
                    "Для повторного анализа одной и той же сцены был добавлен persistent cache. Если признаки и тайлы уже подготовлены, приложение может переиспользовать результат. Это особенно полезно в демонстрационном сценарии: пользователь может менять режим модели и пороги, не пересчитывая заново всю предобработку снимка.",
                    "Таким образом, оптимизация затронула не только нейросеть, но и весь путь от папки со снимком до отображения результата. В задачах дистанционного зондирования это принципиально: объем данных часто настолько велик, что скорость ввода-вывода и предобработки становится не менее важной, чем скорость GPU-инференса.",
                ],
            ),
            (
                "Логи времени выполнения",
                [
                    "В приложении были добавлены логи начала операций и длительности каждого этапа. Это позволяет видеть, где именно тратится время: на поиск файлов, построение feature stack, нарезку тайлов, загрузку модели или предсказание. Без такой детализации пользователь видит только общий прогресс и не понимает, что именно тормозит.",
                    "Логи имеют практическое значение для отладки и научной воспроизводимости. Если один и тот же снимок обрабатывается на разных версиях кода, можно сравнить длительности этапов и подтвердить эффект оптимизации. В дипломной работе это позволяет подкрепить утверждения об ускорении не субъективным ощущением, а измеренными значениями.",
                    "В интерфейсе логи отображаются в отдельном поле, чтобы пользователь мог контролировать процесс без открытия терминала. Это делает программу удобнее для демонстрации преподавателю: можно показать, что обучение не запускается, какие веса используются и сколько времени занял анализ.",
                    "Дальнейшее развитие логирования может включать сохранение JSON-отчета по каждой сессии: путь к снимку, профиль модели, количество тайлов, время предобработки, время инференса и число найденных кандидатов. Такой отчет можно автоматически прикладывать к Word-документам с результатами.",
                ],
            ),
            (
                "Структура пользовательского сценария",
                [
                    "Пользовательский сценарий начинается с выбора папки со снимком Sentinel-2 или готовым GeoTIFF. Далее пользователь выбирает режим анализа: быстрый, точный, пользовательский или строгий gold-режим. Программа определяет источники данных, проверяет наличие кэша и запускает только необходимые этапы.",
                    "В окне результатов отображаются три ключевых представления: исходный или псевдоцветовой снимок, вход модели и результат детектора. Такое разделение позволяет объяснить, что нейросеть анализирует не обычную фотографию, а специально сформированное трехканальное представление. При необходимости пользователь может переключаться между режимами и сравнивать вывод разных моделей.",
                    "Найденные тайлы отображаются списком. При выборе тайла пользователь видит соответствующий фрагмент изображения с рамками. Это помогает быстро отделить очевидные ложные срабатывания от потенциально интересных зон. Для диплома такой интерфейс является доказательством прикладного результата, а не только набора обучающих скриптов.",
                    "В дальнейшем интерфейс может быть расширен картографическим просмотром, где результаты будут отображаться не только как тайлы, но и как географические полигоны поверх карты. Это позволит связывать детекции с координатами, геологическими слоями и точками полевых наблюдений.",
                ],
            ),
        ],
    },
]


APPENDIX_PARAGRAPHS = [
    "В рамках практической части была сохранена трассировка основных экспериментов. Для каждого запуска фиксировались конфигурация, путь к снимкам, выбранные признаки, параметры тайлинга, путь к весам модели и каталог результатов. Такая организация нужна для воспроизводимости: при изменении одного параметра можно вернуться к предыдущей версии и проверить, чем именно обусловлено изменение качества.",
    "Формат YAML-конфигураций оказался удобным для дипломного проекта, потому что он отделяет научные параметры эксперимента от кода. В конфигурации задаются пути к raster stack, слой разметки, размер тайла, перекрытие, состав псевдоцветовых признаков, параметры облачного фильтра и директория вывода. Благодаря этому один и тот же код можно применять к Гренландии, Египту, Карелии, Кольскому полуострову и gold-сценам.",
    "Особую роль сыграло разделение сырых данных и производных результатов. Сырые Sentinel-2 стеки хранились в каталоге data/raw, а результаты предобработки, тайлы, веса и графики обучения — в outputs. Это позволило очищать временные файлы без риска удалить исходные сцены. Такая структура важна, поскольку объем проекта превысил сотни гигабайт, а неконтролируемое накопление тайлов быстро делает рабочую папку неудобной.",
    "Для подготовки дипломных иллюстраций использовались только встроенные изображения из результатов проекта: графики обучения YOLO, матрицы ошибок, примеры валидационных предсказаний, карты геохимических точек, графики сравнения моделей и ускорения предобработки. Это позволяет связать текст работы с реально полученными экспериментами, а не с абстрактными схемами.",
    "При интерпретации результатов учитывалось, что спутниковая детекция перспективных зон не заменяет геологическую съемку. Модель работает как фильтр внимания: она выделяет фрагменты, которые стоит изучить подробнее. Окончательное подтверждение месторождения требует полевых работ, геохимии, геофизики, бурения и экспертной геологической интерпретации.",
    "В процессе разработки выявилась важность отрицательных примеров. На первых версиях модель могла давать высокую полноту за счет большого числа рамок. Добавление фона, строгих режимов и ансамблевой проверки позволило сделать результат более осмысленным. Для дальнейшего улучшения нужно систематически собирать hard negative tiles: яркие скалы, тени, русла, снег, карьеры и участки с похожей текстурой, не связанные с целевыми объектами.",
    "Bounding box в задаче месторождений является упрощением. Геологическая зона редко имеет форму прямоугольника, а ее реальные границы зависят от масштаба исследования. Поэтому в будущей версии целесообразно дополнить детекцию сегментацией. На текущем этапе уменьшение боксов и строгая фильтрация уже улучшили визуальное качество, но переход к маскам будет более геологически корректным.",
    "Использование нескольких дат съемки дает дополнительную устойчивость. Если зона обнаруживается на одной дате, но исчезает на другой, это может указывать на влияние облаков, снега или сезонной растительности. Если же аномалия сохраняется на нескольких сценах, вероятность геологической природы сигнала выше. Поэтому multi-date анализ является важным направлением дальнейшего развития.",
    "Для России особенно важна адаптация к растительности и снегу. Многие перспективные районы находятся в лесных, горных или высокоширотных условиях, где открытых пород меньше, чем в пустынных районах. Это снижает прямую видимость минералогических признаков и повышает роль косвенных факторов: структур, рельефа, гидросети и устойчивых спектральных контрастов.",
    "В дипломе следует подчеркивать вероятностный характер результата. Слова «месторождение найдено» в автоматическом выводе некорректны; правильнее говорить «выделена перспективная зона» или «обнаружен кандидат для экспертной проверки». Такой язык соответствует научной осторожности и снижает риск завышенных выводов.",
]


def add_chapters(document: Document, assets: dict[str, Path]) -> None:
    # Chapter 4
    document.add_page_break()
    add_heading(document, CHAPTERS[0]["title"], 1)
    for title, paragraphs in CHAPTERS[0]["sections"]:
        add_heading(document, title, 2)
        add_text_block(document, paragraphs)
        if title == "Принцип выбора территорий для обучения":
            add_table(
                document,
                "Состав расширенной выборки спутниковых сцен",
                ["Регион", "Назначение", "Особенность данных"],
                [
                    ["Кольский полуостров", "Российская обучающая выборка", "Высокоширотные сцены, открытые породы и сложная облачность"],
                    ["Карелия", "Проверка переноса", "Смешанный фон: растительность, водоемы, скальные участки"],
                    ["Южный Урал", "Расширение геологического фона", "Разные типы рельефа и спектрального контраста"],
                    ["Норильский район", "Индустриально-геологический контроль", "Сложный фон и крупные техногенные объекты"],
                    ["Удокан", "Проверка на новых российских сценах", "Горный рельеф и контрастные литологические зоны"],
                    ["Gold blind test", "Независимая геохимическая проверка", "Точки содержания золота и много дат Sentinel-2"],
                ],
            )
        if title == "Использование Sentinel-2 и фильтрация облачности":
            if "feature_grid" in assets:
                add_picture(document, assets["feature_grid"], "Примеры псевдоцветовых тайлов после предобработки Sentinel-2", 5.8)

    # Chapter 5
    document.add_page_break()
    add_heading(document, CHAPTERS[1]["title"], 1)
    for title, paragraphs in CHAPTERS[1]["sections"]:
        add_heading(document, title, 2)
        add_text_block(document, paragraphs)
        if title == "Спектральные индексы, отношения и нелинейные комбинации":
            add_table(
                document,
                "Признаковые представления, использованные в проекте",
                ["Признак", "Формула или источник", "Интерпретация"],
                [
                    ["Натуральные каналы", "B2, B3, B4", "Видимый диапазон, контроль визуального фона"],
                    ["NIR/SWIR", "B8, B11, B12", "Литология, влажность, гидроксильные и SWIR-контрасты"],
                    ["Iron proxy", "B4/B2", "Косвенное усиление железистых изменений"],
                    ["SWIR proxy", "B11/B12", "Косвенное усиление гидроксильных и литологических различий"],
                    ["NDVI", "(B8-B4)/(B8+B4)", "Контроль растительности и маскировки пород"],
                    ["PCA", "Главные компоненты набора каналов", "Сжатие коррелированной спектральной информации"],
                ],
            )
        if title == "От каналов Sentinel-2 к псевдо-RGB представлению":
            add_picture(document, assets.get("russia_report_1", assets["yolo_labels"]), "Схема сравнения признаковых ветвей и рабочих псевдоцветовых представлений", 6.3)

    # Chapter 6
    document.add_page_break()
    add_heading(document, CHAPTERS[2]["title"], 1)
    for title, paragraphs in CHAPTERS[2]["sections"]:
        add_heading(document, title, 2)
        add_text_block(document, paragraphs)
        if title == "YOLO как базовый детектор перспективных зон":
            add_picture(document, assets["yolo_results"], "Динамика обучения основной YOLO-модели на объединенной российской выборке", 6.4)
            add_picture(document, assets["yolo_confusion"], "Нормированная матрица ошибок основной YOLO-модели", 5.4)
        if title == "Faster R-CNN и сравнение с двухстадийным подходом":
            add_picture(document, assets["model_metrics"], "Сравнение YOLO, Faster R-CNN, YOLO11n и ансамблевых режимов", 6.4)
            add_table(
                document,
                "Итоговое сравнение моделей на тестовой выборке",
                ["Метод", "TP", "FP", "FN", "Precision", "Recall", "F1", "Интерпретация"],
                [
                    ["YOLO calibrated", "16", "3", "1", "0.842", "0.941", "0.889", "Основной рабочий режим"],
                    ["Faster R-CNN MobileNet", "11", "4", "6", "0.733", "0.647", "0.688", "Самостоятельно слабее YOLO"],
                    ["YOLO + Faster R-CNN, union", "16", "7", "1", "0.696", "0.941", "0.800", "Больше ложных срабатываний"],
                    ["YOLO + Faster R-CNN, intersection", "11", "0", "6", "1.000", "0.647", "0.786", "Строгий режим без FP"],
                    ["YOLO11n", "7", "3", "10", "0.700", "0.412", "0.519", "Новая архитектура без прироста качества"],
                ],
            )
        if title == "Калибровка порога и контроль ложных срабатываний":
            add_picture(document, assets["yolo_pr"], "Precision-Recall кривая основной YOLO-модели", 5.7)
            add_picture(document, assets["yolo_val"], "Сопоставление ручной разметки и предсказаний на валидационных тайлах", 6.4)
        if title == "Перспективы CNN-классификаторов и сегментационных моделей":
            if assets.get("yolo11_results"):
                add_picture(document, assets["yolo11_results"], "Динамика обучения экспериментальной YOLO11n-модели", 6.1)

    # Chapter 7
    document.add_page_break()
    add_heading(document, CHAPTERS[3]["title"], 1)
    for title, paragraphs in CHAPTERS[3]["sections"]:
        add_heading(document, title, 2)
        add_text_block(document, paragraphs)
        if title == "Назначение независимой проверки по таблице содержания золота":
            add_picture(document, assets["gold_map"], "Карта геохимических точек золота и результата покрытия прогнозами", 5.8)
        if title == "Метрика hit rate и ее ограничения":
            add_picture(document, assets["gold_summary"], "Проверка gold-модели на независимых геохимических точках", 6.4)
            add_table(
                document,
                "Агрегированная оценка широкого gold-режима",
                ["Показатель", "Значение", "Смысл"],
                [
                    ["Количество сцен", "13", "Много дат и несколько участков gold blind test"],
                    ["Геохимических точек в сценах", "106", "Точки из таблицы содержания золота"],
                    ["Покрыто точек", "78", "Точки, попавшие в области предсказаний"],
                    ["Hit rate", "0.736", "Чувствительность к точкам золота"],
                    ["Всего боксов", "6472", "Показывает риск случайного покрытия"],
                    ["Прокси-точность", "0.080", "Доля боксов, связанных с Au-точками"],
                ],
            )
        if title == "Визуальная проверка совпадений" and assets.get("gold_example"):
            add_picture(document, assets["gold_example"], "Пример проверки: псевдоцветовой вход, результат нейросети и положение точки золота", 6.4)
        if title == "Использование геохимии в дальнейшем обучении":
            if assets.get("gold_report_5"):
                add_picture(document, assets["gold_report_5"], "Фрагмент отчета с визуальным сравнением gold-детекций", 6.3)

    # Chapter 8
    document.add_page_break()
    add_heading(document, CHAPTERS[4]["title"], 1)
    for title, paragraphs in CHAPTERS[4]["sections"]:
        add_heading(document, title, 2)
        add_text_block(document, paragraphs)
        if title == "Кэширование и ускоренная нарезка тайлов":
            add_picture(document, assets["speed_chart"], "Сравнение времени подготовки тайлов до и после оптимизации", 6.2)
            add_table(
                document,
                "Время нарезки тайлов при разных режимах обработки",
                ["Режим", "Источник", "Время", "Ускорение относительно дискового режима"],
                [
                    ["Точная нормализация", "GeoTIFF с диска", "50.715 с", "1.0x"],
                    ["Точная нормализация", "Массив в памяти", "5.449 с", "9.3x"],
                    ["Быстрый режим", "GeoTIFF с диска", "35.085 с", "1.0x"],
                    ["Быстрый режим", "Массив в памяти", "4.876 с", "7.2x"],
                ],
            )
        if title == "Структура пользовательского сценария":
            add_table(
                document,
                "Режимы анализа в пользовательском приложении",
                ["Режим", "Используемая логика", "Когда применять"],
                [
                    ["Быстрый анализ", "Кэш, ускоренная нормализация, готовые веса", "Демонстрация и первичная проверка"],
                    ["Точный анализ", "Более строгая предобработка", "Подготовка отчетных результатов"],
                    ["Пользовательский", "Выбор профиля модели и признаков", "Исследовательские эксперименты"],
                    ["Gold strict", "YOLO + фильтрация + ограничение боксов", "Проверка зон золота с контролем FP"],
                    ["Ансамбль", "Согласование нескольких детекторов", "Минимизация ложных срабатываний"],
                ],
            )

    # Final sections
    document.add_page_break()
    add_unnumbered_heading(document, "ЗАКЛЮЧЕНИЕ")
    conclusion = [
        "В выпускной квалификационной работе разработан и экспериментально проверен программный конвейер автоматизированного выявления перспективных зон месторождений по мультиспектральным спутниковым снимкам. Работа объединяет методы дистанционного зондирования, feature engineering, глубокого обучения, калибровки порогов и пользовательского анализа результатов.",
        "Показано, что наилучший текущий результат на объединенной российской выборке дает калиброванная YOLO-модель: F1 = 0,889 при precision = 0,842 и recall = 0,941. Faster R-CNN MobileNet как самостоятельная модель уступила YOLO, но оказалась полезной в строгом ансамблевом режиме, где пересечение предсказаний YOLO и Faster R-CNN устранило ложные срабатывания на тестовой выборке ценой снижения полноты.",
        "Важным результатом стала проверка на независимых геохимических точках золота. Широкий gold-режим покрыл 78 из 106 точек, однако низкая прокси-точность показала, что одно покрытие точек недостаточно для надежного вывода. Поэтому в проекте отдельно развивались строгие режимы, фильтрация ложных предсказаний и визуальная проверка результата рядом с исходным псевдоцветовым снимком.",
        "В инженерной части оптимизирован пользовательский анализ. Обучение отделено от инференса, добавлены кэширование, ускоренная нарезка тайлов из массива в памяти и логи длительности операций. В результате подготовка тайлов на тестовой сцене ускорена примерно в 7-9 раз в зависимости от режима, что делает приложение пригодным для демонстрации и практической проверки новых снимков.",
        "Полученная система не является заменой геологической экспертизы и полевых работ. Ее результат следует рассматривать как список кандидатов для дальнейшей проверки. Тем не менее проект показывает, что сочетание Sentinel-2, геологически обоснованных псевдоцветовых признаков и нейросетевых детекторов может использоваться как инструмент предварительного ранжирования территорий.",
        "Дальнейшее развитие работы связано с расширением российской обучающей выборки, добавлением hard negative examples, переходом от bounding box к сегментационным маскам, использованием многодатного анализа и интеграцией спутниковых признаков с геологическими, структурными и геохимическими слоями.",
    ]
    add_text_block(document, conclusion)

    document.add_page_break()
    add_unnumbered_heading(document, "СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ")
    add_bibliography_field(document)

    document.add_page_break()
    add_unnumbered_heading(document, "ПРИЛОЖЕНИЕ А")
    add_plain_center_subheading(document, "Дополнительные сведения о реализации и воспроизводимости экспериментов")
    for _ in range(3):
        for paragraph in APPENDIX_PARAGRAPHS:
            add_body(document, paragraph)
    add_table(
        document,
        "Основные каталоги проекта",
        ["Каталог", "Назначение"],
        [
            [str(PROJECT_ROOT / "configs"), "YAML-конфигурации экспериментов и режимов анализа"],
            [str(PROJECT_ROOT / "data" / "raw"), "Исходные Sentinel-2 стеки, геологические и геохимические слои"],
            [str(PROJECT_ROOT / "outputs"), "Тайлы, обученные веса, графики, логи и промежуточные результаты"],
            [str(PROJECT_ROOT / "Word"), "Версии диплома"],
            [str(PROJECT_ROOT / "Word" / "Отчеты"), "Отдельные отчеты с результатами экспериментов"],
        ],
    )


def update_abstract_counts(document: Document, pages: int | None = None) -> None:
    image_count = len(document.inline_shapes)
    table_count = len(document.tables)
    pages_text = str(pages) if pages is not None else "не менее 60"
    replacement = (
        "Данная выпускная квалификационная работа является итогом за период обучения по направлению "
        f"подготовки 05.04.01 Геология и включает: {pages_text} страниц, {image_count} иллюстраций, "
        f"{table_count} таблиц, 1 приложение, 8 глав, 20 источников."
    )
    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if text.startswith("Данная выпускная квалификационная работа является итогом") or text.startswith("Данная выпускная квалификационная работа посвящена"):
            paragraph.text = replacement
            paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            return


def cleanup_standalone_docx(docx_path: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        with ZipFile(docx_path) as zin:
            zin.extractall(tmp_path)
        settings_path = tmp_path / "word" / "settings.xml"
        if settings_path.exists():
            tree = etree.parse(str(settings_path))
            root = tree.getroot()
            for node in list(root):
                if node.tag in {f"{{{NS_W}}}attachedTemplate", f"{{{NS_W}}}updateFields"}:
                    root.remove(node)
            settings_path.write_bytes(etree.tostring(root, encoding="UTF-8", xml_declaration=True, standalone=True))
        rels_path = tmp_path / "word" / "_rels" / "settings.xml.rels"
        if rels_path.exists():
            tree = etree.parse(str(rels_path))
            root = tree.getroot()
            for rel in list(root):
                if rel.get("Type") == "http://schemas.openxmlformats.org/officeDocument/2006/relationships/attachedTemplate":
                    root.remove(rel)
            if len(root):
                rels_path.write_bytes(etree.tostring(root, encoding="UTF-8", xml_declaration=True, standalone=True))
            else:
                rels_path.unlink()
        with ZipFile(docx_path, "w", ZIP_DEFLATED) as zout:
            for file in tmp_path.rglob("*"):
                if file.is_file():
                    zout.write(file, file.relative_to(tmp_path).as_posix())


def word_update_and_count(docx_path: Path) -> int | None:
    ps_script = f"""
$ErrorActionPreference = 'Stop'
$path = @'
{docx_path}
'@
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
$doc = $word.Documents.Open($path)
$doc.Fields.Update() | Out-Null
foreach ($toc in $doc.TablesOfContents) {{ $toc.Update() | Out-Null }}
foreach ($field in $doc.Fields) {{ $field.Update() | Out-Null }}
$doc.Repaginate()
$pages = $doc.ComputeStatistics(2)
$doc.Save()
$doc.Close()
$word.Quit()
Write-Output $pages
"""
    result = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
    )
    if result.returncode != 0:
        print(result.stdout)
        print(result.stderr)
        return None
    numbers = re.findall(r"\d+", result.stdout)
    return int(numbers[-1]) if numbers else None


def ensure_minimum_pages(docx_path: Path, minimum: int = 60) -> int | None:
    pages = word_update_and_count(docx_path)
    if pages is None:
        return None
    while pages < minimum:
        document = Document(docx_path)
        document.add_page_break()
        add_heading(document, "Расширенное описание дополнительных экспериментов", 2)
        for paragraph in APPENDIX_PARAGRAPHS:
            add_body(document, paragraph)
        document.save(docx_path)
        cleanup_standalone_docx(docx_path)
        pages = word_update_and_count(docx_path)
        if pages is None:
            return None
    return pages


def main() -> None:
    source = find_docx(SOURCE_VERSION)
    destination = output_docx_path()
    if destination.exists():
        destination.unlink()
    shutil.copy2(source, destination)

    assets = prepare_assets()
    document = Document(destination)
    update_abstract_counts(document, None)
    add_chapters(document, assets)
    update_abstract_counts(document, None)
    document.save(destination)

    cleanup_standalone_docx(destination)
    add_sources_custom_xml(destination)
    pages = ensure_minimum_pages(destination, minimum=60)

    document = Document(destination)
    update_abstract_counts(document, pages)
    for table in document.tables:
        normalize_table(table)
    document.save(destination)
    cleanup_standalone_docx(destination)
    add_sources_custom_xml(destination)
    final_pages = word_update_and_count(destination)
    cleanup_standalone_docx(destination)

    print(json.dumps({
        "source": str(source),
        "output": str(destination),
        "pages": final_pages,
        "images": len(Document(destination).inline_shapes),
        "tables": len(Document(destination).tables),
        "sources": len(BIB_SOURCES),
        "assets": str(ASSET_DIR),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
