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
ASSETS_DIR = PROJECT_ROOT / "presentation_assets" / "gold_progress_2026-04-22"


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


def plot_mode_comparison(old_broad: dict, strict: dict, new_broad: dict) -> Path:
    labels = ["Broad old", "Strict", "Broad v2"]
    hit_rates = [
        old_broad["union"]["hit_rate"] * 100,
        strict["best_combo"]["hit_rate"] * 100,
        new_broad["union"]["hit_rate"] * 100,
    ]
    box_counts = [
        sum(count_boxes_in_prediction_dir(Path(scene["prediction"]["prediction_dir"])) for scene in old_broad["scene_results"]),
        strict["best_combo"]["total_boxes"],
        sum(count_boxes_in_prediction_dir(Path(scene["prediction"]["prediction_dir"])) for scene in new_broad["scene_results"]),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    colors = ["#6fa8dc", "#93c47d", "#ffd966"]

    bars = axes[0].bar(labels, hit_rates, color=colors)
    axes[0].set_title("Доля найденных gold-точек")
    axes[0].set_ylabel("Hit rate, %")
    axes[0].set_ylim(0, 100)
    for bar, value in zip(bars, hit_rates):
        axes[0].text(bar.get_x() + bar.get_width() / 2, value + 1.0, f"{value:.1f}%", ha="center", va="bottom", fontsize=10)

    bars = axes[1].bar(labels, box_counts, color=colors)
    axes[1].set_title("Общее число боксов")
    axes[1].set_ylabel("Boxes")
    for bar, value in zip(bars, box_counts):
        axes[1].text(bar.get_x() + bar.get_width() / 2, value + max(box_counts) * 0.01, f"{int(value)}", ha="center", va="bottom", fontsize=10)

    plt.tight_layout()
    output = ASSETS_DIR / "gold_mode_comparison.png"
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output


def plot_aoi_comparison(old_broad: dict, new_broad: dict) -> Path:
    aois = ["west63", "west61", "east61", "central61"]
    old_rates = [old_broad["per_aoi_union"][aoi]["hit_rate"] * 100 for aoi in aois]
    new_rates = [new_broad["per_aoi_union"][aoi]["hit_rate"] * 100 for aoi in aois]

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    x = range(len(aois))
    width = 0.35
    ax.bar([i - width / 2 for i in x], old_rates, width=width, label="Broad old", color="#6fa8dc")
    ax.bar([i + width / 2 for i in x], new_rates, width=width, label="Broad v2", color="#ffd966")
    ax.set_xticks(list(x))
    ax.set_xticklabels(aois)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Hit rate, %")
    ax.set_title("Покрытие gold-точек по кластерам")
    ax.legend()
    plt.tight_layout()
    output = ASSETS_DIR / "gold_aoi_comparison.png"
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output


def plot_runtime(summary: dict) -> Path:
    labels = ["Raw gold_blindtest", "Ready all_tiles"]
    values = [
        summary["analysis_app"]["raw_gold_blindtest_runtime_seconds"],
        summary["analysis_app"]["all_tiles_runtime_seconds"],
    ]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    bars = ax.bar(labels, values, color=["#8e7cc3", "#76a5af"])
    ax.set_ylabel("Seconds")
    ax.set_title("Время анализа в интерфейсе")
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.05, f"{value:.1f} c", ha="center", va="bottom", fontsize=10)
    plt.tight_layout()
    output = ASSETS_DIR / "gold_runtime_comparison.png"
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


def add_summary_table(doc: Document, old_broad: dict, strict: dict, new_broad: dict) -> None:
    table = doc.add_table(rows=1, cols=5)
    table.style = "Table Grid"
    hdr = table.rows[0].cells
    hdr[0].text = "Режим"
    hdr[1].text = "Найдено точек"
    hdr[2].text = "Всего точек"
    hdr[3].text = "Hit rate"
    hdr[4].text = "Доп. качество"

    rows = [
        (
            "Broad old",
            str(old_broad["union"]["hits"]),
            str(old_broad["union"]["points_total"]),
            f"{old_broad['union']['hit_rate'] * 100:.2f}%",
            "Старый режим максимальной полноты",
        ),
        (
            "Strict",
            str(strict["best_combo"]["hits"]),
            str(strict["best_combo"]["points_total"]),
            f"{strict['best_combo']['hit_rate'] * 100:.2f}%",
            f"30 боксов, fp_proxy=5, precision_proxy={strict['best_combo']['precision_proxy']:.3f}",
        ),
        (
            "Broad v2",
            str(new_broad["union"]["hits"]),
            str(new_broad["union"]["points_total"]),
            f"{new_broad['union']['hit_rate'] * 100:.2f}%",
            "Новая модель с доп. сценами central61/east61",
        ),
    ]

    for row in rows:
        cells = table.add_row().cells
        for idx, value in enumerate(row):
            cells[idx].text = value


def build_report() -> Path:
    ensure_dirs()

    old_broad = load_json(PROJECT_ROOT / "outputs" / "gold_multidate_review_b1800_c0p002" / "summary.json")
    strict = load_json(PROJECT_ROOT / "outputs" / "gold_box_classifier_runs" / "resnet18_p030_gating" / "summary.json")
    new_broad = load_json(PROJECT_ROOT / "outputs" / "gold_multidate_review_b1800_v2_c0p002" / "summary.json")
    overnight = load_json(PROJECT_ROOT / "outputs" / "overnight_2026-04-22_gold_improvements_summary.json")

    gold_points = json.loads((PROJECT_ROOT / "data" / "raw" / "gold_blindtest" / "gold_anomalies_eval.geojson").read_text(encoding="utf-8"))
    all_ids = [feature["properties"]["point_id"] for feature in gold_points["features"]]
    old_hits = set(old_broad["union"]["hit_ids"])
    new_hits = set(new_broad["union"]["hit_ids"])
    gained_hits = sorted(new_hits - old_hits)
    missed_hits = sorted(set(all_ids) - new_hits)

    mode_chart = plot_mode_comparison(old_broad, strict, new_broad)
    aoi_chart = plot_aoi_comparison(old_broad, new_broad)
    runtime_chart = plot_runtime(overnight)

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
    add_subtitle(doc, "Состояние проекта на 22.04.2026")

    doc.add_heading("1. Краткий итог", level=1)
    add_bullets(
        doc,
        [
            f"Новый broad gold режим v2 дал {new_broad['union']['hits']} попаданий из {new_broad['union']['points_total']} ({new_broad['union']['hit_rate'] * 100:.2f}%).",
            f"Предыдущий broad режим давал {old_broad['union']['hits']} из {old_broad['union']['points_total']} ({old_broad['union']['hit_rate'] * 100:.2f}%).",
            f"Текущий strict gold режим остаётся лучшим по чистоте: {strict['best_combo']['hits']} из {strict['best_combo']['points_total']}, всего {strict['best_combo']['total_boxes']} боксов и fp_proxy={strict['best_combo']['fp_proxy']}.",
            "analysis_app остаётся inference-only: обучение из интерфейса не запускается.",
            f"Время анализа в интерфейсе: raw gold_blindtest около {overnight['analysis_app']['raw_gold_blindtest_runtime_seconds']:.1f} с, готовые all_tiles около {overnight['analysis_app']['all_tiles_runtime_seconds']:.1f} с.",
        ],
    )

    doc.add_heading("2. Сравнение режимов", level=1)
    add_summary_table(doc, old_broad, strict, new_broad)
    doc.add_paragraph(
        "Важно: strict и old broad считались по 31 точке, потому что исходный набор сцен не покрывал две аномалии. "
        "Новый broad v2 уже покрывает 33 точки за счёт добавленных сцен central61edge_20241010 и east61_20250913."
    )
    add_picture(doc, mode_chart, 15.5, "Рисунок 1 — Сравнение old broad, strict и broad v2.")
    add_picture(doc, aoi_chart, 15.5, "Рисунок 2 — Покрытие gold-точек по кластерам.")
    add_picture(doc, runtime_chart, 12.5, "Рисунок 3 — Время анализа в интерфейсе.")

    doc.add_heading("3. Что именно улучшилось", level=1)
    if gained_hits:
        doc.add_paragraph("Новые точки, которые удалось зацепить в broad v2:")
        add_bullets(doc, gained_hits)
    else:
        doc.add_paragraph("Новых точек по сравнению со старым broad режимом не появилось.")

    doc.add_paragraph("Точки, которые broad v2 всё ещё пропускает:")
    add_bullets(doc, missed_hits)

    doc.add_heading("4. Примеры детекций", level=1)
    doc.add_paragraph(
        "Ниже — примеры из текущего strict gold режима. Слева показан обычный вид Земли, "
        "в центре — псевдоцвет, который подаётся в модель, справа — итоговая детекция."
    )
    example_paths = [
        PROJECT_ROOT / "presentation_assets" / "gold_strict_mode_report" / "examples" / "gold_central61_011_gold_vs_model.png",
        PROJECT_ROOT / "presentation_assets" / "gold_strict_mode_report" / "examples" / "gold_east61_033_gold_vs_model.png",
        PROJECT_ROOT / "presentation_assets" / "gold_strict_mode_report" / "examples" / "gold_west63_001_gold_vs_model.png",
    ]
    for idx, example_path in enumerate(example_paths, start=4):
        add_picture(doc, example_path, 15.5, f"Рисунок {idx} — Пример детекции {example_path.stem.replace('_gold_vs_model', '')}.")

    doc.add_heading("5. Вывод и следующий шаг", level=1)
    add_bullets(
        doc,
        [
            "Broad v2 сейчас лучший разведочный режим для поиска максимального числа перспективных gold-зон.",
            "Strict режим по-прежнему лучше подходит для ручной проверки, потому что сильно ограничивает число ложных срабатываний.",
            "Следующий логичный этап — добивать именно центральный кластер central61, потому что там остаются почти все непройденные точки.",
            "В интерфейс добавлен отдельный профиль Gold broad, чтобы можно было быстро переключаться между режимом поиска и строгим режимом.",
        ],
    )

    output_docx = WORD_DIR / "Отчет по улучшению gold-модели 2026-04-22.docx"
    doc.save(output_docx)
    return output_docx


if __name__ == "__main__":
    report_path = build_report()
    print(report_path)
