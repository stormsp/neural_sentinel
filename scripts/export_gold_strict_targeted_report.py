from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt


PROJECT_ROOT = Path(r"E:\Programming\Diplom")
WORD_DIR = PROJECT_ROOT / "Word"
ASSETS_DIR = PROJECT_ROOT / "presentation_assets" / "gold_strict_targeted_2026-04-22"
TARGETED_DIR = PROJECT_ROOT / "outputs" / "gold_box_classifier_runs" / "resnet18_p030_targeted_gating_v1"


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


def add_summary_table(doc: Document, rows: list[tuple[str, str, str, str, str]]) -> None:
    table = doc.add_table(rows=1, cols=5)
    table.style = "Table Grid"
    hdr = table.rows[0].cells
    hdr[0].text = "Режим"
    hdr[1].text = "Попаданий"
    hdr[2].text = "Боксов"
    hdr[3].text = "FP proxy"
    hdr[4].text = "Комментарий"
    for row in rows:
        cells = table.add_row().cells
        for idx, value in enumerate(row):
            cells[idx].text = value


def plot_targeted_vs_old(old_strict: dict, targeted: dict) -> Path:
    labels = ["Strict old", "Strict targeted v1"]
    hit_rates = [old_strict["hit_rate"] * 100, targeted["hit_rate"] * 100]
    precision = [old_strict["precision_proxy"] * 100, targeted["precision_proxy"] * 100]
    f1 = [old_strict["f1_proxy"] * 100, targeted["f1_proxy"] * 100]
    boxes = [old_strict["total_boxes"], targeted["total_boxes"]]

    fig, axes = plt.subplots(1, 4, figsize=(15, 4.6))
    series = [
        ("Hit rate, %", hit_rates, "#6fa8dc"),
        ("Precision proxy, %", precision, "#93c47d"),
        ("F1 proxy, %", f1, "#f6b26b"),
        ("Boxes", boxes, "#d5a6bd"),
    ]
    for ax, (title, values, color) in zip(axes, series):
        bars = ax.bar(labels, values, color=color)
        ax.set_title(title)
        for bar, value in zip(bars, values):
            label = f"{value:.1f}%" if title != "Boxes" else f"{int(value)}"
            ax.text(bar.get_x() + bar.get_width() / 2, value + max(values) * 0.03, label, ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    out = ASSETS_DIR / "gold_strict_targeted_comparison.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_per_aoi(old_strict: dict, targeted: dict) -> Path:
    aois = ["west63", "west61", "east61", "central61"]
    old_vals = [old_strict["per_aoi"].get(aoi, {}).get("hit_rate", 0.0) * 100 for aoi in aois]
    new_vals = [targeted["per_aoi"].get(aoi, {}).get("hit_rate", 0.0) * 100 for aoi in aois]

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    x = range(len(aois))
    width = 0.35
    ax.bar([i - width / 2 for i in x], old_vals, width=width, label="Strict old", color="#93c47d")
    ax.bar([i + width / 2 for i in x], new_vals, width=width, label="Targeted strict v1", color="#6fa8dc")
    ax.set_xticks(list(x))
    ax.set_xticklabels(aois)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Hit rate, %")
    ax.set_title("Покрытие gold-точек по кластерам")
    ax.legend()
    plt.tight_layout()
    out = ASSETS_DIR / "gold_strict_targeted_per_aoi.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def build_report() -> Path:
    ensure_dirs()
    comparison = load_json(TARGETED_DIR / "comparison_vs_old_strict.json")
    old_strict = comparison["old_strict_adjusted_to_33"]
    old_strict["per_aoi"] = load_json(PROJECT_ROOT / "outputs" / "gold_box_classifier_runs" / "resnet18_p030_gating" / "summary.json")["best_combo"]["per_aoi"]
    targeted = comparison["targeted_strict_v1"]
    gained_ids = comparison["gained_hit_ids"]

    chart_main = plot_targeted_vs_old(old_strict, targeted)
    chart_aoi = plot_per_aoi(old_strict, targeted)

    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)

    add_title(doc, "Отчёт по улучшению строгого gold-режима")
    add_subtitle(doc, "Сравнение старого strict и targeted strict v1 на полном наборе из 33 gold-точек")

    doc.add_heading("1. Ключевой результат", level=1)
    add_bullets(
        doc,
        [
            f"Старый strict на полном наборе: {old_strict['hits']} из {comparison['points_total']} ({old_strict['hit_rate'] * 100:.2f}%), {old_strict['total_boxes']} боксов, fp_proxy={old_strict['fp_proxy']}.",
            f"Новый targeted strict v1: {targeted['hits']} из {comparison['points_total']} ({targeted['hit_rate'] * 100:.2f}%), {targeted['total_boxes']} боксов, fp_proxy={targeted['fp_proxy']}.",
            f"Precision proxy вырос с {old_strict['precision_proxy']:.3f} до {targeted['precision_proxy']:.3f}.",
            f"F1 proxy вырос с {old_strict['f1_proxy']:.3f} до {targeted['f1_proxy']:.3f}.",
            "Улучшение получено не за счёт роста числа ложных боксов, а за счёт двух очень чистых точечных добавок по east61 и одной по central61 edge.",
        ],
    )

    doc.add_heading("2. Что именно добавлено", level=1)
    add_bullets(
        doc,
        [
            "Сцена central61edge_20241010: режим det=0.05, top1, один новый hit без дополнительных ложных боксов.",
            "Сцена east61_20250913: режим det=0.3, top1, два новых hit без дополнительных ложных боксов.",
            "Остальные сцены сохранены из старого strict-режима без изменений, чтобы не терять его чистоту.",
            f"Новые пойманные gold-точки относительно старого strict: {', '.join(gained_ids)}.",
        ],
    )

    doc.add_heading("3. Сравнение метрик", level=1)
    add_summary_table(
        doc,
        [
            (
                "Strict old",
                f"{old_strict['hits']} / {comparison['points_total']}",
                str(old_strict["total_boxes"]),
                str(old_strict["fp_proxy"]),
                f"precision={old_strict['precision_proxy']:.3f}, F1={old_strict['f1_proxy']:.3f}",
            ),
            (
                "Targeted strict v1",
                f"{targeted['hits']} / {comparison['points_total']}",
                str(targeted["total_boxes"]),
                str(targeted["fp_proxy"]),
                f"precision={targeted['precision_proxy']:.3f}, F1={targeted['f1_proxy']:.3f}",
            ),
        ],
    )
    add_picture(doc, chart_main, 17.0, "Рисунок 1 — сравнение старого и нового strict-режимов по основным proxy-метрикам.")
    add_picture(doc, chart_aoi, 17.0, "Рисунок 2 — распределение hit rate по кластерам west63, west61, east61 и central61.")

    doc.add_heading("4. Примеры визуальных детекций", level=1)
    doc.add_paragraph(
        "Для наглядности ниже приведены примеры overlay-изображений, где одновременно видны исходный вид местности, псевдоцветовый вход модели и область детекции."
    )
    example_paths = [
        PROJECT_ROOT / "presentation_assets" / "gold_strict_mode_report" / "examples" / "gold_central61_011_gold_vs_model.png",
        PROJECT_ROOT / "presentation_assets" / "gold_excel_vs_model_examples" / "gold_east61_031_gold_vs_model.png",
        PROJECT_ROOT / "presentation_assets" / "gold_strict_mode_report" / "examples" / "gold_west63_001_gold_vs_model.png",
    ]
    for idx, image_path in enumerate(example_paths, start=3):
        add_picture(doc, image_path, 16.5, f"Рисунок {idx} — пример визуального сопоставления gold-точки и результата модели.")

    output_path = WORD_DIR / "Отчет по улучшению gold strict 2026-04-22.docx"
    doc.save(output_path)
    return output_path


if __name__ == "__main__":
    print(build_report())
