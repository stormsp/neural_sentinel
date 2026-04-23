from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt

from mineral_yolo.export_gold_excel_examples import export_gold_excel_examples


PROJECT_ROOT = Path(r"E:\Programming\Diplom")
WORD_DIR = PROJECT_ROOT / "Word"
ASSETS_DIR = PROJECT_ROOT / "presentation_assets" / "gold_strict_tieband_2026-04-22"

OLD_STRICT_PATH = PROJECT_ROOT / "outputs" / "gold_box_classifier_runs" / "resnet18_p030_gating" / "summary.json"
TARGETED_V1_PATH = PROJECT_ROOT / "outputs" / "gold_box_classifier_runs" / "resnet18_p030_targeted_gating_v1" / "summary.json"
EFFB0_STRICT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "gold_box_classifier_runs"
    / "efficientnet_b0_full13_c0p01"
    / "gating_search"
    / "summary.json"
)
EFFB0_TIEBAND_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "gold_box_classifier_runs"
    / "efficientnet_b0_full13_c0p01_tieband"
    / "summary.json"
)
EFFB2_STRICT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "gold_box_classifier_runs"
    / "efficientnet_b2_full13_c0p01"
    / "gating_search"
    / "summary.json"
)
FULL13_SOURCE_SUMMARY_PATH = PROJECT_ROOT / "outputs" / "gold_multidate_review_b1800_v4_full13_c0p01" / "summary.json"
POINTS_GEOJSON_PATH = PROJECT_ROOT / "data" / "raw" / "gold_blindtest" / "gold_anomalies_eval.geojson"
XLSX_PATH = PROJECT_ROOT / "Photos" / "Svodnay geohimiy.xlsx"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def ensure_dirs() -> None:
    WORD_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)


def add_title(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    run.bold = True
    run.font.size = Pt(16)


def add_subtitle(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    run.italic = True
    run.font.size = Pt(10)


def add_picture(doc: Document, path: Path, width_cm: float, caption: str) -> None:
    if not path.exists():
        return
    doc.add_picture(str(path), width=Cm(width_cm))
    p = doc.add_paragraph(caption)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if p.runs:
        p.runs[0].italic = True
        p.runs[0].font.size = Pt(9)


def add_bullets(doc: Document, items: list[str]) -> None:
    for item in items:
        doc.add_paragraph(item, style="List Bullet")


def add_summary_table(doc: Document, rows: list[tuple[str, str, str, str, str, str]]) -> None:
    table = doc.add_table(rows=1, cols=6)
    table.style = "Table Grid"
    hdr = table.rows[0].cells
    hdr[0].text = "Режим"
    hdr[1].text = "Попаданий"
    hdr[2].text = "Боксов"
    hdr[3].text = "FP proxy"
    hdr[4].text = "Precision proxy"
    hdr[5].text = "F1 proxy"
    for row in rows:
        cells = table.add_row().cells
        for idx, value in enumerate(row):
            cells[idx].text = value


def adjusted_old_strict() -> dict:
    old = load_json(OLD_STRICT_PATH)["best_combo"]
    points_total = 33
    precision = float(old["precision_proxy"])
    recall = float(old["hits"]) / points_total
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return {
        "name": "Strict old",
        "points_total": points_total,
        "hits": int(old["hits"]),
        "hit_rate": recall,
        "hit_ids": list(old["hit_ids"]),
        "total_boxes": int(old["total_boxes"]),
        "fp_proxy": int(old["fp_proxy"]),
        "precision_proxy": precision,
        "f1_proxy": f1,
        "per_aoi": load_json(OLD_STRICT_PATH)["best_combo"]["per_aoi"],
    }


def named_best(path: Path, name: str) -> dict:
    data = load_json(path)["best_combo"]
    data["name"] = name
    return data


def plot_main_comparison(modes: list[dict]) -> Path:
    labels = [mode["name"] for mode in modes]
    hit_rates = [mode["hit_rate"] * 100 for mode in modes]
    precision = [mode["precision_proxy"] * 100 for mode in modes]
    f1 = [mode["f1_proxy"] * 100 for mode in modes]
    boxes = [mode["total_boxes"] for mode in modes]
    fps = [mode["fp_proxy"] for mode in modes]

    fig, axes = plt.subplots(1, 5, figsize=(20, 5.2))
    series = [
        ("Hit rate, %", hit_rates, "#6fa8dc"),
        ("Precision proxy, %", precision, "#93c47d"),
        ("F1 proxy, %", f1, "#f6b26b"),
        ("Boxes", boxes, "#d5a6bd"),
        ("FP proxy", fps, "#e06666"),
    ]
    for ax, (title, values, color) in zip(axes, series):
        bars = ax.bar(labels, values, color=color)
        ax.set_title(title)
        for bar, value in zip(bars, values):
            label = f"{value:.1f}%" if "%" in title else f"{int(value)}"
            ax.text(bar.get_x() + bar.get_width() / 2, value + max(values) * 0.03, label, ha="center", va="bottom", fontsize=9)
        ax.tick_params(axis="x", rotation=18)
    plt.tight_layout()
    out = ASSETS_DIR / "gold_strict_tieband_comparison.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_per_aoi_comparison(modes: list[dict]) -> Path:
    aois = ["west63", "west61", "east61", "central61"]
    x = range(len(aois))
    width = 0.16
    fig, ax = plt.subplots(figsize=(12.5, 5.5))
    colors = ["#999999", "#93c47d", "#6fa8dc", "#f6b26b", "#8e7cc3"]
    for idx, mode in enumerate(modes):
        vals = [mode["per_aoi"].get(aoi, {}).get("hit_rate", 0.0) * 100 for aoi in aois]
        ax.bar([i + (idx - 2) * width for i in x], vals, width=width, label=mode["name"], color=colors[idx])
    ax.set_xticks(list(x))
    ax.set_xticklabels(aois)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Hit rate, %")
    ax.set_title("Покрытие gold-точек по кластерам")
    ax.legend()
    plt.tight_layout()
    out = ASSETS_DIR / "gold_strict_tieband_per_aoi.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_runtime() -> Path:
    labels = ["Первый запуск", "Повторный запуск\nиз кэша"]
    values = [15.1, 3.4]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    bars = ax.bar(labels, values, color=["#6fa8dc", "#93c47d"])
    ax.set_ylabel("Секунды")
    ax.set_title("Время анализа полного raw gold-набора в analysis_app")
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.2, f"{value:.1f} с", ha="center", va="bottom", fontsize=10)
    plt.tight_layout()
    out = ASSETS_DIR / "gold_strict_tieband_runtime.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def build_examples_summary(output_path: Path) -> Path:
    strict_summary = load_json(EFFB0_TIEBAND_PATH)
    raw_multidate_summary = load_json(FULL13_SOURCE_SUMMARY_PATH)
    project_lookup = {scene["project_name"]: scene for scene in raw_multidate_summary.get("scene_results", [])}

    payload = {"scene_results": []}
    for scene in strict_summary["best_combo"]["scene_summaries"]:
        project_name = str(scene["project_name"])
        original_scene = project_lookup.get(project_name, {})
        payload["scene_results"].append(
            {
                "project_name": project_name,
                "config_path": scene["scene_evaluation"]["config_path"],
                "scene_geojson_path": scene["scene_evaluation"]["output_geojson"],
                "staging": {"staging_dir": original_scene.get("staging", {}).get("staging_dir")},
                "prediction": {"prediction_dir": scene["scene_evaluation"]["prediction_dir"]},
            }
        )
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_path


def build_report() -> Path:
    ensure_dirs()
    old_mode = adjusted_old_strict()
    targeted_mode = named_best(TARGETED_V1_PATH, "Targeted strict v1")
    effb0_mode = named_best(EFFB0_STRICT_PATH, "EfficientNet strict")
    tieband_mode = named_best(EFFB0_TIEBAND_PATH, "EffNet strict tieband")
    effb2_mode = named_best(EFFB2_STRICT_PATH, "EfficientNet-B2")
    modes = [old_mode, targeted_mode, effb0_mode, tieband_mode, effb2_mode]

    main_chart = plot_main_comparison(modes)
    aoi_chart = plot_per_aoi_comparison(modes)
    runtime_chart = plot_runtime()

    examples_summary_path = build_examples_summary(ASSETS_DIR / "gold_strict_tieband_examples_summary.json")
    examples_dir = ASSETS_DIR / "examples"
    export_gold_excel_examples(
        summary_json=examples_summary_path,
        points_geojson=POINTS_GEOJSON_PATH,
        xlsx_path=XLSX_PATH,
        point_ids=[
            "gold_central61_018",
            "gold_central61_026",
            "gold_east61_031",
            "gold_west63_001",
        ],
        output_dir=examples_dir,
        au_threshold=0.1,
    )

    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)

    add_title(doc, "Отчёт по улучшению строгого gold-режима")
    add_subtitle(doc, "Сравнение strict old, targeted strict v1, EfficientNet strict, нового EffNet strict tieband и эксперимента EfficientNet-B2")

    doc.add_heading("1. Главный результат", level=1)
    add_bullets(
        doc,
        [
            f"Новый режим EffNet strict tieband дал {tieband_mode['hits']} из {tieband_mode['points_total']} попаданий ({tieband_mode['hit_rate'] * 100:.2f}%).",
            f"При этом число боксов составило {tieband_mode['total_boxes']}, а fp_proxy сохранился на уровне {tieband_mode['fp_proxy']}.",
            f"Precision proxy вырос до {tieband_mode['precision_proxy']:.3f}, F1 proxy — до {tieband_mode['f1_proxy']:.3f}.",
            "Ключевое улучшение дало не опускание порога, а dedup одинаковых боксов и tie-band отбор нескольких почти равных кандидатов внутри тайла.",
            "Это особенно полезно для central61, где часть пропусков была связана с дубликатами и arbitray top-1 выбором, а не с реальной слепотой модели.",
        ],
    )

    doc.add_heading("2. Сравнение режимов", level=1)
    add_summary_table(
        doc,
        [
            (mode["name"], f"{mode['hits']} / {mode['points_total']}", str(mode["total_boxes"]), str(mode["fp_proxy"]), f"{mode['precision_proxy']:.3f}", f"{mode['f1_proxy']:.3f}")
            for mode in modes
        ],
    )
    add_picture(doc, main_chart, 18.0, "Рисунок 1 — сравнение строгих gold-режимов по основным proxy-метрикам.")
    add_picture(doc, aoi_chart, 18.0, "Рисунок 2 — покрытие gold-точек по кластерам west63, west61, east61 и central61.")

    doc.add_heading("3. Что изменилось по сравнению с предыдущим strict", level=1)
    add_bullets(
        doc,
        [
            f"Предыдущий EfficientNet strict: {effb0_mode['hits']} / {effb0_mode['points_total']}, {effb0_mode['total_boxes']} боксов, fp_proxy {effb0_mode['fp_proxy']}.",
            f"Новый tieband strict: {tieband_mode['hits']} / {tieband_mode['points_total']}, {tieband_mode['total_boxes']} боксов, fp_proxy {tieband_mode['fp_proxy']}.",
            "Удалось вернуть точку gold_central61_018 без роста fp_proxy.",
            "Оставшийся единственный пропуск в новом strict — gold_central61_026.",
            "Эксперимент с EfficientNet-B2 был полезным, но не побил лучший режим: модель осталась на 31/33 и дала больше fp_proxy.",
        ],
    )

    doc.add_heading("4. Скорость анализа", level=1)
    doc.add_paragraph(
        "Новый strict tieband уже встроен в analysis_app. Полный анализ raw-папки gold_blindtest на 18 сценах занимает около 15.1 секунды при первом запуске и около 3.4 секунды при повторном запуске из кэша."
    )
    add_picture(doc, runtime_chart, 12.0, "Рисунок 3 — время анализа полного raw gold-набора в analysis_app.")

    doc.add_heading("5. Примеры детекций", level=1)
    doc.add_paragraph(
        "Ниже показаны примеры, где одновременно видны исходный спутниковый снимок, псевдоцветный вход модели, gold-точки из Excel и результат нового strict tieband режима."
    )
    for idx, name in enumerate(
        [
            "gold_central61_018_gold_vs_model.png",
            "gold_central61_026_gold_vs_model.png",
            "gold_east61_031_gold_vs_model.png",
            "gold_west63_001_gold_vs_model.png",
        ],
        start=4,
    ):
        add_picture(
            doc,
            examples_dir / name,
            17.0,
            f"Рисунок {idx} — пример сопоставления gold-точки и результата strict tieband режима.",
        )

    output_path = WORD_DIR / "Отчет по улучшению gold strict 2026-04-22 v3.docx"
    doc.save(output_path)
    return output_path


if __name__ == "__main__":
    print(build_report())
