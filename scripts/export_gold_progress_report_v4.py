from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt


PROJECT_ROOT = Path(r"E:\Programming\Diplom")
WORD_DIR = PROJECT_ROOT / "Word"
ASSETS_DIR = PROJECT_ROOT / "presentation_assets" / "gold_progress_2026-04-22_v4"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def ensure_dirs() -> None:
    WORD_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)


def count_boxes_in_prediction_dir(prediction_dir: Path) -> int:
    label_dir = prediction_dir / "labels"
    total = 0
    if not label_dir.exists():
        return total
    for label_path in label_dir.glob("*.txt"):
        total += sum(1 for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip())
    return total


def count_boxes_from_multidate_summary(summary: dict) -> int:
    total = 0
    for scene in summary.get("scene_results", []):
        prediction_dir = Path(scene["prediction"]["prediction_dir"])
        total += count_boxes_in_prediction_dir(prediction_dir)
    return total


def plot_mode_comparison(old_broad: dict, strict: dict, broad_v2: dict, broad_v4: dict) -> Path:
    labels = ["Broad old", "Strict", "Broad v2", "Broad v4"]
    hit_rates = [
        old_broad["union"]["hit_rate"] * 100,
        strict["best_combo"]["hit_rate"] * 100,
        broad_v2["union"]["hit_rate"] * 100,
        broad_v4["union"]["hit_rate"] * 100,
    ]
    box_counts = [
        count_boxes_from_multidate_summary(old_broad),
        strict["best_combo"]["total_boxes"],
        count_boxes_from_multidate_summary(broad_v2),
        count_boxes_from_multidate_summary(broad_v4),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    colors = ["#6fa8dc", "#93c47d", "#ffd966", "#f6b26b"]

    bars = axes[0].bar(labels, hit_rates, color=colors)
    axes[0].set_title("Сравнение gold hit-rate")
    axes[0].set_ylabel("Hit rate, %")
    axes[0].set_ylim(0, 100)
    for bar, value in zip(bars, hit_rates):
        axes[0].text(bar.get_x() + bar.get_width() / 2, value + 1.0, f"{value:.1f}%", ha="center", va="bottom", fontsize=10)

    bars = axes[1].bar(labels, box_counts, color=colors)
    axes[1].set_title("Число детекций (боксов)")
    axes[1].set_ylabel("Boxes")
    for bar, value in zip(bars, box_counts):
        axes[1].text(bar.get_x() + bar.get_width() / 2, value + max(box_counts) * 0.01, f"{int(value)}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    output = ASSETS_DIR / "gold_mode_comparison_v4.png"
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output


def plot_cluster_comparison(old_broad: dict, broad_v2: dict, broad_v4: dict) -> Path:
    aois = ["west63", "west61", "east61", "central61"]
    labels = ["Broad old", "Broad v2", "Broad v4"]
    values = [
        [old_broad["per_aoi_union"].get(aoi, {}).get("hit_rate", 0.0) * 100 for aoi in aois],
        [broad_v2["per_aoi_union"].get(aoi, {}).get("hit_rate", 0.0) * 100 for aoi in aois],
        [broad_v4["per_aoi_union"].get(aoi, {}).get("hit_rate", 0.0) * 100 for aoi in aois],
    ]
    colors = ["#6fa8dc", "#ffd966", "#f6b26b"]
    x = range(len(aois))
    width = 0.24

    fig, ax = plt.subplots(figsize=(10, 4.8))
    for idx, (label, row, color) in enumerate(zip(labels, values, colors)):
        positions = [i + (idx - 1) * width for i in x]
        ax.bar(positions, row, width=width, label=label, color=color)
    ax.set_xticks(list(x))
    ax.set_xticklabels(aois)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Hit rate, %")
    ax.set_title("Покрытие gold-точек по кластерам")
    ax.legend()
    plt.tight_layout()
    output = ASSETS_DIR / "gold_cluster_comparison_v4.png"
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output


def plot_strict_comparison(strict_old: dict, strict_v4: dict) -> Path:
    labels = ["Strict old", "Strict on v4"]
    precision = [
        strict_old["best_combo"]["precision_proxy"] * 100,
        strict_v4["best_combo"]["precision_proxy"] * 100,
    ]
    f1 = [
        strict_old["best_combo"]["f1_proxy"] * 100,
        strict_v4["best_combo"]["f1_proxy"] * 100,
    ]
    hits = [
        strict_old["best_combo"]["hits"],
        strict_v4["best_combo"]["hits"],
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    for ax, values, title, color in [
        (axes[0], precision, "Precision proxy", "#93c47d"),
        (axes[1], f1, "F1 proxy", "#6fa8dc"),
        (axes[2], hits, "Gold hits", "#f6b26b"),
    ]:
        bars = ax.bar(labels, values, color=color)
        if title != "Gold hits":
            ax.set_ylim(0, 100)
        ax.set_title(title)
        for bar, value in zip(bars, values):
            suffix = "%" if title != "Gold hits" else ""
            fmt = f"{value:.1f}{suffix}" if title != "Gold hits" else f"{int(value)}"
            ax.text(bar.get_x() + bar.get_width() / 2, value + max(values) * 0.03, fmt, ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    output = ASSETS_DIR / "gold_strict_comparison_v4.png"
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output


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


def add_bullets(doc: Document, items: list[str]) -> None:
    for item in items:
        doc.add_paragraph(item, style="List Bullet")


def add_picture(doc: Document, path: Path, width_cm: float, caption: str) -> None:
    doc.add_picture(str(path), width=Cm(width_cm))
    p = doc.add_paragraph(caption)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if p.runs:
        p.runs[0].italic = True
        p.runs[0].font.size = Pt(9)


def add_summary_table(doc: Document, rows: list[tuple[str, str, str, str, str]]) -> None:
    table = doc.add_table(rows=1, cols=5)
    table.style = "Table Grid"
    hdr = table.rows[0].cells
    hdr[0].text = "Режим"
    hdr[1].text = "Найдено точек"
    hdr[2].text = "Всего точек"
    hdr[3].text = "Hit rate"
    hdr[4].text = "Комментарий"
    for row in rows:
        cells = table.add_row().cells
        for idx, value in enumerate(row):
            cells[idx].text = value


def build_report() -> Path:
    ensure_dirs()

    old_broad = load_json(PROJECT_ROOT / "outputs" / "gold_multidate_review_b1800_c0p002" / "summary.json")
    broad_v2 = load_json(PROJECT_ROOT / "outputs" / "gold_multidate_review_b1800_v2_c0p002" / "summary.json")
    broad_v4 = load_json(PROJECT_ROOT / "outputs" / "gold_multidate_review_b1800_v4_c0p002" / "summary.json")
    strict_old = load_json(PROJECT_ROOT / "outputs" / "gold_box_classifier_runs" / "resnet18_p030_gating" / "summary.json")
    strict_v4 = load_json(PROJECT_ROOT / "outputs" / "gold_v4_strict_search" / "summary.json")

    gold_points = json.loads((PROJECT_ROOT / "data" / "raw" / "gold_blindtest" / "gold_anomalies_eval.geojson").read_text(encoding="utf-8"))
    all_ids = sorted(feature["properties"]["point_id"] for feature in gold_points["features"])
    old_hits = set(old_broad["union"]["hit_ids"])
    v2_hits = set(broad_v2["union"]["hit_ids"])
    v4_hits = set(broad_v4["union"]["hit_ids"])
    gained_vs_old = sorted(v4_hits - old_hits)
    gained_vs_v2 = sorted(v4_hits - v2_hits)
    missed_v4 = sorted(set(all_ids) - v4_hits)

    mode_chart = plot_mode_comparison(old_broad, strict_old, broad_v2, broad_v4)
    cluster_chart = plot_cluster_comparison(old_broad, broad_v2, broad_v4)
    strict_chart = plot_strict_comparison(strict_old, strict_v4)

    doc = Document()
    section = doc.sections[0]
    section.orientation = WD_ORIENT.PORTRAIT
    section.page_width, section.page_height = section.page_height, section.page_width
    section.left_margin = Cm(2.0)
    section.right_margin = Cm(2.0)
    section.top_margin = Cm(2.0)
    section.bottom_margin = Cm(2.0)

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Times New Roman"
    normal_style.font.size = Pt(12)

    add_title(doc, "Отчёт по улучшению gold-модели")
    add_subtitle(doc, "Состояние проекта после добавления v4 broad-модели")

    doc.add_heading("1. Главное изменение", level=1)
    add_bullets(
        doc,
        [
            f"Новая broad v4 модель подняла blind hit-rate до {broad_v4['union']['hits']} из {broad_v4['union']['points_total']} ({broad_v4['union']['hit_rate'] * 100:.2f}%).",
            f"Предыдущая broad v2 давала {broad_v2['union']['hits']} из {broad_v2['union']['points_total']} ({broad_v2['union']['hit_rate'] * 100:.2f}%).",
            f"Исходная broad-модель давала {old_broad['union']['hits']} из {old_broad['union']['points_total']} ({old_broad['union']['hit_rate'] * 100:.2f}%).",
            f"Старый strict-режим всё ещё остаётся лучшим practical-режимом по чистоте: {strict_old['best_combo']['hits']} из {strict_old['best_combo']['points_total']}, {strict_old['best_combo']['total_boxes']} боксов, fp_proxy={strict_old['best_combo']['fp_proxy']}.",
            "Итоговая рабочая схема на сейчас: broad v4 для максимального поиска, old strict для аккуратной ручной проверки.",
        ],
    )

    doc.add_heading("2. Сравнение режимов", level=1)
    add_summary_table(
        doc,
        [
            (
                "Broad old",
                str(old_broad["union"]["hits"]),
                str(old_broad["union"]["points_total"]),
                f"{old_broad['union']['hit_rate'] * 100:.2f}%",
                "Исходный high-recall режим",
            ),
            (
                "Strict old",
                str(strict_old["best_combo"]["hits"]),
                str(strict_old["best_combo"]["points_total"]),
                f"{strict_old['best_combo']['hit_rate'] * 100:.2f}%",
                f"precision_proxy={strict_old['best_combo']['precision_proxy']:.3f}, fp_proxy={strict_old['best_combo']['fp_proxy']}",
            ),
            (
                "Broad v2",
                str(broad_v2["union"]["hits"]),
                str(broad_v2["union"]["points_total"]),
                f"{broad_v2['union']['hit_rate'] * 100:.2f}%",
                "Добавлены сцены east61_20250913 и central61edge_20241010",
            ),
            (
                "Broad v4",
                str(broad_v4["union"]["hits"]),
                str(broad_v4["union"]["points_total"]),
                f"{broad_v4['union']['hit_rate'] * 100:.2f}%",
                "Добавлена сильная сцена central61_20250926",
            ),
        ],
    )
    doc.add_paragraph(
        f"Broad v4 теперь закрывает почти весь blind-набор. Остаются только две непройденные точки: {', '.join(missed_v4)}."
    )
    add_picture(doc, mode_chart, 16.0, "Рисунок 1 — Сравнение old broad, strict, broad v2 и broad v4.")
    add_picture(doc, cluster_chart, 16.0, "Рисунок 2 — Покрытие gold-точек по кластерам.")
    add_picture(doc, strict_chart, 16.0, "Рисунок 3 — Почему strict old пока лучше strict на базе v4.")

    doc.add_heading("3. Что именно улучшилось", level=1)
    if gained_vs_old:
        doc.add_paragraph("Новые точки, которые broad v4 начала ловить по сравнению с исходной broad-моделью:")
        add_bullets(doc, gained_vs_old)
    if gained_vs_v2:
        doc.add_paragraph("Дополнительный прирост именно относительно broad v2:")
        add_bullets(doc, gained_vs_v2)
    doc.add_paragraph("Точки, которые broad v4 всё ещё пропускает:")
    add_bullets(doc, missed_v4)

    doc.add_heading("4. Интерпретация результата", level=1)
    add_bullets(
        doc,
        [
            "Главный прирост дал не новый порог, а новая сцена central61_20250926: она резко усилила центральный gold-кластер.",
            "Broad v4 хорошо подходит для поиска подозрительных зон и последующего ручного анализа.",
            "Strict на базе v4 пока теряет слишком много recall, поэтому в интерфейсе лучше держать связку: broad v4 + старый strict.",
            "Следующий логичный шаг — targeted training именно по двум оставшимся непройденным точкам central61.",
        ],
    )

    doc.add_heading("5. Примеры детекций", level=1)
    doc.add_paragraph(
        "Ниже оставлены примеры из strict-отчёта: слева показан обычный вид Земли, в центре — псевдоцвет, который реально подаётся в нейросеть, справа — итоговая детекция."
    )
    example_paths = [
        PROJECT_ROOT / "presentation_assets" / "gold_strict_mode_report" / "examples" / "gold_central61_011_gold_vs_model.png",
        PROJECT_ROOT / "presentation_assets" / "gold_strict_mode_report" / "examples" / "gold_east61_031_gold_vs_model.png",
        PROJECT_ROOT / "presentation_assets" / "gold_strict_mode_report" / "examples" / "gold_west63_001_gold_vs_model.png",
    ]
    for idx, image_path in enumerate(example_paths, start=1):
        if image_path.exists():
            add_picture(doc, image_path, 16.0, f"Рисунок {idx + 3} — Пример распознавания золотоносной зоны.")

    output_path = WORD_DIR / "Отчет по улучшению gold-модели 2026-04-22 v2.docx"
    doc.save(output_path)
    return output_path


if __name__ == "__main__":
    path = build_report()
    print(str(path))
