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
ASSETS_DIR = PROJECT_ROOT / "presentation_assets" / "gold_progress_2026-04-22_v5"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def ensure_dirs() -> None:
    WORD_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)


def count_boxes_in_prediction_dir(prediction_dir: Path) -> int:
    label_dir = prediction_dir / "labels"
    total = 0
    if not label_dir.exists():
        return 0
    for label_path in label_dir.glob("*.txt"):
        total += sum(1 for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip())
    return total


def count_boxes_from_multidate_summary(summary: dict) -> int:
    return sum(count_boxes_in_prediction_dir(Path(scene["prediction"]["prediction_dir"])) for scene in summary.get("scene_results", []))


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
    hdr[1].text = "Найдено"
    hdr[2].text = "Всего точек"
    hdr[3].text = "Hit rate"
    hdr[4].text = "Комментарий"
    for row in rows:
        cells = table.add_row().cells
        for idx, value in enumerate(row):
            cells[idx].text = value


def plot_mode_comparison(old_broad: dict, strict_old: dict, broad_v2: dict, broad_v4: dict) -> Path:
    labels = ["Broad old", "Strict", "Broad v2", "Broad v4 final"]
    hit_rates = [
        old_broad["union"]["hit_rate"] * 100,
        strict_old["best_combo"]["hit_rate"] * 100,
        broad_v2["union"]["hit_rate"] * 100,
        broad_v4["union"]["hit_rate"] * 100,
    ]
    box_counts = [
        count_boxes_from_multidate_summary(old_broad),
        strict_old["best_combo"]["total_boxes"],
        count_boxes_from_multidate_summary(broad_v2),
        count_boxes_from_multidate_summary(broad_v4),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    colors = ["#6fa8dc", "#93c47d", "#ffd966", "#f6b26b"]

    bars = axes[0].bar(labels, hit_rates, color=colors)
    axes[0].set_title("Сравнение hit rate по режимам")
    axes[0].set_ylabel("Hit rate, %")
    axes[0].set_ylim(0, 105)
    for bar, value in zip(bars, hit_rates):
        axes[0].text(bar.get_x() + bar.get_width() / 2, value + 1.2, f"{value:.1f}%", ha="center", va="bottom", fontsize=10)

    bars = axes[1].bar(labels, box_counts, color=colors)
    axes[1].set_title("Число детекций (боксов)")
    axes[1].set_ylabel("Boxes")
    for bar, value in zip(bars, box_counts):
        axes[1].text(bar.get_x() + bar.get_width() / 2, value + max(box_counts) * 0.01, f"{int(value)}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    output = ASSETS_DIR / "gold_mode_comparison_v5.png"
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output


def plot_cluster_comparison(old_broad: dict, broad_v2: dict, broad_v4: dict) -> Path:
    aois = ["west63", "west61", "east61", "central61"]
    labels = ["Broad old", "Broad v2", "Broad v4 final"]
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
    output = ASSETS_DIR / "gold_cluster_comparison_v5.png"
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output


def plot_strict_vs_broad(strict_old: dict, broad_v4: dict) -> Path:
    labels = ["Strict old", "Broad v4 final"]
    hit_rates = [
        strict_old["best_combo"]["hit_rate"] * 100,
        broad_v4["union"]["hit_rate"] * 100,
    ]
    precision_proxy = [
        strict_old["best_combo"]["precision_proxy"] * 100,
        broad_v4["union"]["hits"] / max(count_boxes_from_multidate_summary(broad_v4), 1) * 100,
    ]
    total_boxes = [
        strict_old["best_combo"]["total_boxes"],
        count_boxes_from_multidate_summary(broad_v4),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    charts = [
        ("Hit rate", hit_rates, "#6fa8dc", True),
        ("Precision proxy / hit density", precision_proxy, "#93c47d", True),
        ("Boxes", total_boxes, "#f6b26b", False),
    ]
    for ax, (title, values, color, percent) in zip(axes, charts):
        bars = ax.bar(labels, values, color=color)
        if percent:
            ax.set_ylim(0, 105)
        ax.set_title(title)
        for bar, value in zip(bars, values):
            text = f"{value:.1f}%" if percent else f"{int(value)}"
            ax.text(bar.get_x() + bar.get_width() / 2, value + max(values) * 0.03, text, ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    output = ASSETS_DIR / "gold_strict_vs_broad_v5.png"
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output


def build_report() -> Path:
    ensure_dirs()

    old_broad = load_json(PROJECT_ROOT / "outputs" / "gold_multidate_review_b1800_c0p002" / "summary.json")
    broad_v2 = load_json(PROJECT_ROOT / "outputs" / "gold_multidate_review_b1800_v2_c0p002" / "summary.json")
    broad_v4 = load_json(PROJECT_ROOT / "outputs" / "gold_multidate_review_b1800_v4_full13_c0p002" / "summary.json")
    strict_old = load_json(PROJECT_ROOT / "outputs" / "gold_box_classifier_runs" / "resnet18_p030_gating" / "summary.json")

    gold_points = load_json(PROJECT_ROOT / "data" / "raw" / "gold_blindtest" / "gold_anomalies_eval.geojson")
    all_ids = sorted(feature["properties"]["point_id"] for feature in gold_points["features"])
    old_hits = set(old_broad["union"]["hit_ids"])
    v2_hits = set(broad_v2["union"]["hit_ids"])
    v4_hits = set(broad_v4["union"]["hit_ids"])
    gained_vs_old = sorted(v4_hits - old_hits)
    gained_vs_v2 = sorted(v4_hits - v2_hits)
    missed_v4 = sorted(set(all_ids) - v4_hits)

    mode_chart = plot_mode_comparison(old_broad, strict_old, broad_v2, broad_v4)
    cluster_chart = plot_cluster_comparison(old_broad, broad_v2, broad_v4)
    strict_chart = plot_strict_vs_broad(strict_old, broad_v4)

    doc = Document()
    section = doc.sections[0]
    section.orientation = WD_ORIENT.PORTRAIT
    section.page_width, section.page_height = section.page_height, section.page_width
    section.left_margin = Cm(2.0)
    section.right_margin = Cm(2.0)
    section.top_margin = Cm(2.0)
    section.bottom_margin = Cm(2.0)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)

    add_title(doc, "Отчёт по улучшению gold-модели")
    add_subtitle(doc, "Финальное состояние после добавления новых сцен central61 и blind-test 33/33")

    doc.add_heading("1. Ключевой результат", level=1)
    add_bullets(
        doc,
        [
            f"Финальная broad-модель теперь показывает {broad_v4['union']['hits']} из {broad_v4['union']['points_total']} gold-точек, то есть {broad_v4['union']['hit_rate'] * 100:.2f}% blind hit rate.",
            f"Предыдущая broad v2 давала {broad_v2['union']['hits']} из {broad_v2['union']['points_total']} ({broad_v2['union']['hit_rate'] * 100:.2f}%).",
            f"Самая ранняя broad-версия давала {old_broad['union']['hits']} из {old_broad['union']['points_total']} ({old_broad['union']['hit_rate'] * 100:.2f}%).",
            f"Строгий режим остаётся лучшим для ручной верификации: {strict_old['best_combo']['hits']} из {strict_old['best_combo']['points_total']} при {strict_old['best_combo']['total_boxes']} боксах и fp_proxy={strict_old['best_combo']['fp_proxy']}.",
            "Главный вклад в рост качества дал не новый retrain, а добавление очень чистых сцен для проблемного кластера central61.",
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
                f"precision_proxy={strict_old['best_combo']['precision_proxy']:.3f}",
            ),
            (
                "Broad v2",
                str(broad_v2["union"]["hits"]),
                str(broad_v2["union"]["points_total"]),
                f"{broad_v2['union']['hit_rate'] * 100:.2f}%",
                "Промежуточное усиление по east61/central61",
            ),
            (
                "Broad v4 final",
                str(broad_v4["union"]["hits"]),
                str(broad_v4["union"]["points_total"]),
                f"{broad_v4['union']['hit_rate'] * 100:.2f}%",
                "Финальная broad-модель с новыми сценами central61",
            ),
        ],
    )
    add_picture(doc, mode_chart, 16.0, "Рисунок 1 — сравнение hit rate и числа детекций по основным gold-режимам.")
    add_picture(doc, cluster_chart, 16.0, "Рисунок 2 — покрытие gold-точек по кластерам west63, west61, east61 и central61.")
    add_picture(doc, strict_chart, 16.0, "Рисунок 3 — баланс между строгим режимом и финальной broad-моделью.")

    doc.add_heading("3. Что именно улучшилось", level=1)
    if gained_vs_old:
        doc.add_paragraph("Точки, которые финальная broad-модель начала находить по сравнению с исходной broad-версией:")
        add_bullets(doc, gained_vs_old)
    if gained_vs_v2:
        doc.add_paragraph("Дополнительный прирост по сравнению с broad v2:")
        add_bullets(doc, gained_vs_v2)
    if missed_v4:
        doc.add_paragraph("Оставшиеся пропуски у финальной broad-модели:")
        add_bullets(doc, missed_v4)
    else:
        doc.add_paragraph("Пропусков больше не осталось: финальная broad-модель покрывает все 33 из 33 blind gold-точек.")

    doc.add_heading("4. Интерпретация результата", level=1)
    add_bullets(
        doc,
        [
            "Broad v4 final теперь подходит как основной режим максимального поиска предполагаемых золотоносных зон.",
            "Strict old остаётся лучшим инструментом для осторожной ручной проверки, когда нужно минимизировать ложные срабатывания.",
            "Финальный практический пайплайн можно формулировать так: сначала broad v4 ищет максимум потенциальных зон, затем strict-режим помогает сузить кандидатов для ручного анализа.",
            "Наиболее проблемный кластер central61 удалось закрыть за счёт новых чистых дат 2025-09-13 и 2025-09-18, а также сцены edge-тайла 56VLP.",
        ],
    )

    doc.add_heading("5. Примеры детекций", level=1)
    doc.add_paragraph(
        "Ниже приведены примеры из текущего отчётного набора. Слева показан обычный вид Земли, в центре — псевдоцветовый вход модели, справа — детекция нейросети и положение gold-точки."
    )
    example_paths = [
        PROJECT_ROOT / "presentation_assets" / "gold_strict_mode_report" / "examples" / "gold_central61_011_gold_vs_model.png",
        PROJECT_ROOT / "presentation_assets" / "gold_strict_mode_report" / "examples" / "gold_east61_031_gold_vs_model.png",
        PROJECT_ROOT / "presentation_assets" / "gold_strict_mode_report" / "examples" / "gold_west63_001_gold_vs_model.png",
    ]
    for idx, image_path in enumerate(example_paths, start=4):
        add_picture(doc, image_path, 16.0, f"Рисунок {idx} — пример визуального сопоставления gold-точки и детекции модели.")

    output_path = WORD_DIR / "Отчет по улучшению gold-модели 2026-04-22 v3.docx"
    doc.save(output_path)
    return output_path


if __name__ == "__main__":
    print(build_report())
