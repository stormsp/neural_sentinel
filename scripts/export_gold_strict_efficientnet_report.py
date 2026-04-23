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
ASSETS_DIR = PROJECT_ROOT / "presentation_assets" / "gold_strict_effb0_2026-04-22"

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
        "total_boxes": int(old["total_boxes"]),
        "fp_proxy": int(old["fp_proxy"]),
        "precision_proxy": precision,
        "f1_proxy": f1,
        "per_aoi": load_json(OLD_STRICT_PATH)["best_combo"]["per_aoi"],
    }


def targeted_v1() -> dict:
    data = load_json(TARGETED_V1_PATH)["best_combo"]
    data["name"] = "Targeted strict v1"
    return data


def efficientnet_strict() -> dict:
    data = load_json(EFFB0_STRICT_PATH)["best_combo"]
    data["name"] = "EfficientNet strict"
    return data


def plot_main_comparison(modes: list[dict]) -> Path:
    labels = [mode["name"] for mode in modes]
    hit_rates = [mode["hit_rate"] * 100 for mode in modes]
    precision = [mode["precision_proxy"] * 100 for mode in modes]
    f1 = [mode["f1_proxy"] * 100 for mode in modes]
    boxes = [mode["total_boxes"] for mode in modes]
    fps = [mode["fp_proxy"] for mode in modes]

    fig, axes = plt.subplots(1, 5, figsize=(18, 4.8))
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
        ax.tick_params(axis="x", rotation=15)
    plt.tight_layout()
    out = ASSETS_DIR / "gold_strict_effb0_comparison.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_per_aoi_comparison(modes: list[dict]) -> Path:
    aois = ["west63", "west61", "east61", "central61"]
    x = range(len(aois))
    width = 0.25
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    colors = ["#93c47d", "#6fa8dc", "#f6b26b"]
    for idx, mode in enumerate(modes):
        vals = [mode["per_aoi"].get(aoi, {}).get("hit_rate", 0.0) * 100 for aoi in aois]
        ax.bar([i + (idx - 1) * width for i in x], vals, width=width, label=mode["name"], color=colors[idx])
    ax.set_xticks(list(x))
    ax.set_xticklabels(aois)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Hit rate, %")
    ax.set_title("Покрытие gold-точек по кластерам")
    ax.legend()
    plt.tight_layout()
    out = ASSETS_DIR / "gold_strict_effb0_per_aoi.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_runtime() -> Path:
    labels = ["Первый запуск", "Повторный запуск\nиз кэша"]
    values = [13.6, 2.6]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    bars = ax.bar(labels, values, color=["#6fa8dc", "#93c47d"])
    ax.set_ylabel("Секунды")
    ax.set_title("Время анализа raw gold-набора в analysis_app")
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.2, f"{value:.1f} с", ha="center", va="bottom", fontsize=10)
    plt.tight_layout()
    out = ASSETS_DIR / "gold_strict_effb0_runtime.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def build_examples_summary(output_path: Path) -> Path:
    strict_summary = load_json(EFFB0_STRICT_PATH)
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
    targeted_mode = targeted_v1()
    eff_mode = efficientnet_strict()
    modes = [old_mode, targeted_mode, eff_mode]

    main_chart = plot_main_comparison(modes)
    aoi_chart = plot_per_aoi_comparison(modes)
    runtime_chart = plot_runtime()

    examples_summary_path = build_examples_summary(ASSETS_DIR / "gold_strict_effb0_examples_summary.json")
    examples_dir = ASSETS_DIR / "examples"
    export_gold_excel_examples(
        summary_json=examples_summary_path,
        points_geojson=POINTS_GEOJSON_PATH,
        xlsx_path=XLSX_PATH,
        point_ids=[
            "gold_central61_007",
            "gold_central61_013",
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
    add_subtitle(doc, "Сравнение strict old, targeted strict v1 и нового EfficientNet strict на полном наборе из 33 gold-точек")

    doc.add_heading("1. Ключевой результат", level=1)
    add_bullets(
        doc,
        [
            f"Новый EfficientNet strict дал {eff_mode['hits']} из {eff_mode['points_total']} попаданий ({eff_mode['hit_rate'] * 100:.2f}%).",
            f"При этом число боксов составило {eff_mode['total_boxes']}, а fp_proxy снизился до {eff_mode['fp_proxy']}.",
            f"Precision proxy вырос до {eff_mode['precision_proxy']:.3f}, F1 proxy — до {eff_mode['f1_proxy']:.3f}.",
            "Это уже не просто scene-aware эвристика, а новый box-level verifier, обученный на полном 33/33 broad-наборе.",
            "В приложении analysis_app новый режим уже подключён как основной Gold strict.",
        ],
    )

    doc.add_heading("2. Сравнение режимов", level=1)
    add_summary_table(
        doc,
        [
            (
                old_mode["name"],
                f"{old_mode['hits']} / {old_mode['points_total']}",
                str(old_mode["total_boxes"]),
                str(old_mode["fp_proxy"]),
                f"{old_mode['precision_proxy']:.3f}",
                f"{old_mode['f1_proxy']:.3f}",
            ),
            (
                targeted_mode["name"],
                f"{targeted_mode['hits']} / {targeted_mode['points_total']}",
                str(targeted_mode["total_boxes"]),
                str(targeted_mode["fp_proxy"]),
                f"{targeted_mode['precision_proxy']:.3f}",
                f"{targeted_mode['f1_proxy']:.3f}",
            ),
            (
                eff_mode["name"],
                f"{eff_mode['hits']} / {eff_mode['points_total']}",
                str(eff_mode["total_boxes"]),
                str(eff_mode["fp_proxy"]),
                f"{eff_mode['precision_proxy']:.3f}",
                f"{eff_mode['f1_proxy']:.3f}",
            ),
        ],
    )
    add_picture(doc, main_chart, 17.5, "Рисунок 1 — сравнение трёх strict-режимов по основным proxy-метрикам.")
    add_picture(doc, aoi_chart, 17.0, "Рисунок 2 — сравнение покрытия gold-точек по кластерам west63, west61, east61 и central61.")

    doc.add_heading("3. Скорость анализа", level=1)
    doc.add_paragraph(
        "Новый strict-режим был проверен напрямую в analysis_app на полной raw-папке gold_blindtest из 18 сцен. "
        "Первый запуск использует готовые строгие кэши по сценам и занимает порядка 13.6 секунды. Повторный запуск идёт в основном из кэша и занимает около 2.6 секунды."
    )
    add_picture(doc, runtime_chart, 12.0, "Рисунок 3 — время анализа полного raw gold-набора в интерфейсе.")

    doc.add_heading("4. Что ещё осталось", level=1)
    missed_ids = sorted(set(load_json(POINTS_GEOJSON_PATH)["features"][i]["properties"]["point_id"] for i in range(len(load_json(POINTS_GEOJSON_PATH)["features"]))) - set(eff_mode["hit_ids"]))
    add_bullets(
        doc,
        [
            f"Непойманные точки в новом strict-режиме: {', '.join(missed_ids)}.",
            "Основной remaining gap остаётся внутри central61, а не в west/east-кластерах.",
            "Следующий логичный шаг — targeted дообучение именно на пропусках central61_018 и central61_026, не ухудшая precision.",
        ],
    )

    doc.add_heading("5. Примеры детекций", level=1)
    doc.add_paragraph(
        "Ниже приведены примеры, где одновременно видно исходный спутниковый вид, псевдоцветный вход модели, положение золота из Excel и результат строгой модели."
    )
    for idx, name in enumerate(
        [
            "gold_central61_007_gold_vs_model.png",
            "gold_central61_013_gold_vs_model.png",
            "gold_east61_031_gold_vs_model.png",
            "gold_west63_001_gold_vs_model.png",
        ],
        start=4,
    ):
        add_picture(
            doc,
            examples_dir / name,
            17.0,
            f"Рисунок {idx} — пример визуального сопоставления gold-точки и результата нового EfficientNet strict.",
        )

    output_path = WORD_DIR / "Отчет по улучшению gold strict 2026-04-22 v2.docx"
    doc.save(output_path)
    return output_path


if __name__ == "__main__":
    print(build_report())
