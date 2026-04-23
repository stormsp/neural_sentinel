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
ASSETS_DIR = PROJECT_ROOT / "presentation_assets" / "gold_meta_strict_2026-04-22"

BROAD_PATH = PROJECT_ROOT / "outputs" / "gold_multidate_review_b1800_v4_full13_c0p01" / "summary.json"
TIEBAND_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "gold_box_classifier_runs"
    / "efficientnet_b0_full13_c0p01_tieband"
    / "summary.json"
)
META_SUMMARY_PATH = PROJECT_ROOT / "outputs" / "gold_meta_classifier_runs" / "hgb_full13_v1" / "summary.json"
META_GATING_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "gold_meta_classifier_runs"
    / "hgb_full13_v1"
    / "gating_search"
    / "summary.json"
)
SHRINK_SEARCH_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "gold_meta_classifier_runs"
    / "hgb_full13_v1"
    / "shrink_search_v2"
    / "summary.json"
)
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


def broad_mode() -> dict:
    data = load_json(BROAD_PATH)
    total_boxes = 0
    boxes_covering_gold = 0
    for scene in data.get("scene_results", []):
        box_summary = scene.get("scene_evaluation", {}).get("box_summary", {})
        total_boxes += int(box_summary.get("total_boxes", 0))
        boxes_covering_gold += int(box_summary.get("boxes_covering_gold", 0))
    fp_proxy = max(0, total_boxes - boxes_covering_gold)
    precision_proxy = (boxes_covering_gold / total_boxes) if total_boxes else 0.0
    hit_rate = float(data["union"]["hit_rate"])
    f1_proxy = 0.0 if precision_proxy + hit_rate == 0 else 2 * precision_proxy * hit_rate / (precision_proxy + hit_rate)
    return {
        "name": "Gold broad v4",
        "points_total": int(data["union"]["points_total"]),
        "hits": int(data["union"]["hits"]),
        "hit_rate": hit_rate,
        "total_boxes": total_boxes,
        "fp_proxy": fp_proxy,
        "precision_proxy": precision_proxy,
        "f1_proxy": f1_proxy,
        "per_aoi": data.get("per_aoi_union", {}),
    }


def tieband_mode() -> dict:
    best = load_json(TIEBAND_PATH)["best_combo"]
    best["name"] = "Strict tieband"
    return best


def meta_mode() -> dict:
    best = load_json(META_SUMMARY_PATH)["best_gating"]
    best["name"] = "Meta strict"
    return best


def plot_main_comparison(modes: list[dict]) -> Path:
    labels = [mode["name"] for mode in modes]
    hit_rates = [mode["hit_rate"] * 100 for mode in modes]
    precision = [mode["precision_proxy"] * 100 for mode in modes]
    f1 = [mode["f1_proxy"] * 100 for mode in modes]
    boxes = [mode["total_boxes"] for mode in modes]

    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    series = [
        ("Hit rate, %", hit_rates, "#6fa8dc"),
        ("Precision proxy, %", precision, "#93c47d"),
        ("F1 proxy, %", f1, "#f6b26b"),
        ("Boxes", boxes, "#d5a6bd"),
    ]
    for ax, (title, values, color) in zip(axes, series):
        bars = ax.bar(labels, values, color=color)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=16)
        for bar, value in zip(bars, values):
            label = f"{value:.1f}%" if "%" in title else f"{int(value)}"
            ax.text(bar.get_x() + bar.get_width() / 2, value + max(values) * 0.03, label, ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    out = ASSETS_DIR / "gold_meta_strict_comparison.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_group_cv(summary: dict) -> Path:
    cv = summary["group_cv"]
    folds = cv["folds"]
    labels = [f"Fold {row['fold']}" for row in folds]
    precision = [row["precision"] * 100 for row in folds]
    recall = [row["recall"] * 100 for row in folds]
    f1 = [row["f1"] * 100 for row in folds]

    x = list(range(len(labels)))
    width = 0.24
    fig, ax = plt.subplots(figsize=(11.5, 5.5))
    ax.bar([i - width for i in x], precision, width=width, label="Precision", color="#93c47d")
    ax.bar(x, recall, width=width, label="Recall", color="#6fa8dc")
    ax.bar([i + width for i in x], f1, width=width, label="F1", color="#f6b26b")
    ax.set_ylim(0, 105)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Метрика, %")
    ax.set_title("Group scene-level CV для meta-classifier")
    ax.legend()
    plt.tight_layout()
    out = ASSETS_DIR / "gold_meta_strict_group_cv.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_shrink_search() -> Path:
    data = load_json(SHRINK_SEARCH_PATH)["results"]
    factors = [row["factor"] for row in data]
    hit_rates = [row["hit_rate"] * 100 for row in data]
    precision = [row["precision_proxy"] * 100 for row in data]
    f1 = [row["f1_proxy"] * 100 for row in data]

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    ax.plot(factors, hit_rates, marker="o", label="Hit rate, %", color="#6fa8dc")
    ax.plot(factors, precision, marker="s", label="Precision proxy, %", color="#93c47d")
    ax.plot(factors, f1, marker="^", label="F1 proxy, %", color="#f6b26b")
    ax.set_xlabel("Коэффициент shrink для рамок")
    ax.set_ylabel("Метрика, %")
    ax.set_title("Попытка сузить рамки в meta strict")
    ax.invert_xaxis()
    ax.grid(alpha=0.25)
    ax.legend()
    plt.tight_layout()
    out = ASSETS_DIR / "gold_meta_strict_shrink_search.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_runtime() -> Path:
    labels = ["Первый запуск", "Повторный запуск"]
    values = [14.93, 8.518]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    bars = ax.bar(labels, values, color=["#6fa8dc", "#93c47d"])
    ax.set_ylabel("Секунды")
    ax.set_title("Время анализа raw gold_blindtest в analysis_app")
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.2, f"{value:.1f} с", ha="center", va="bottom", fontsize=10)
    plt.tight_layout()
    out = ASSETS_DIR / "gold_meta_strict_runtime.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def build_examples_summary(output_path: Path) -> Path:
    strict_summary = load_json(META_GATING_PATH)
    raw_multidate_summary = load_json(BROAD_PATH)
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
    broad = broad_mode()
    tieband = tieband_mode()
    meta = meta_mode()
    meta_summary = load_json(META_SUMMARY_PATH)

    main_chart = plot_main_comparison([broad, tieband, meta])
    cv_chart = plot_group_cv(meta_summary)
    shrink_chart = plot_shrink_search()
    runtime_chart = plot_runtime()

    examples_summary_path = build_examples_summary(ASSETS_DIR / "gold_meta_strict_examples_summary.json")
    examples_dir = ASSETS_DIR / "examples"
    export_gold_excel_examples(
        summary_json=examples_summary_path,
        points_geojson=POINTS_GEOJSON_PATH,
        xlsx_path=XLSX_PATH,
        point_ids=[
            "gold_central61_026",
            "gold_central61_007",
            "gold_east61_032",
            "gold_west63_001",
        ],
        output_dir=examples_dir,
        au_threshold=0.1,
    )

    asset_summary = {
        "broad": broad,
        "strict_tieband": tieband,
        "meta_strict": meta,
        "group_cv": meta_summary["group_cv"],
        "runtime_seconds": {"first_run": 14.93, "second_run": 8.518},
    }
    (ASSETS_DIR / "summary.json").write_text(json.dumps(asset_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)

    add_title(doc, "Отчёт по улучшению gold strict: meta-classifier")
    add_subtitle(doc, "Сравнение broad v4, strict tieband и нового meta strict на blind-test наборе из 33 gold-точек")

    doc.add_heading("1. Главный результат", level=1)
    add_bullets(
        doc,
        [
            f"Новый режим Meta strict дал {meta['hits']} из {meta['points_total']} попаданий, то есть {meta['hit_rate'] * 100:.2f}% на текущем blind-test.",
            f"При этом число боксов сократилось до {meta['total_boxes']} при fp_proxy = {meta['fp_proxy']}.",
            f"Precision proxy = {meta['precision_proxy']:.3f}, F1 proxy = {meta['f1_proxy']:.3f}.",
            "Это лучший текущий компромисс между полнотой и чистотой результатов на gold-наборе.",
            "Режим уже встроен в analysis_app как основной Gold strict и работает без обучения из интерфейса.",
        ],
    )

    doc.add_heading("2. Сравнение с предыдущими режимами", level=1)
    add_summary_table(
        doc,
        [
            (mode["name"], f"{mode['hits']} / {mode['points_total']}", str(mode["total_boxes"]), str(mode["fp_proxy"]), f"{mode['precision_proxy']:.3f}", f"{mode['f1_proxy']:.3f}")
            for mode in [broad, tieband, meta]
        ],
    )
    add_picture(doc, main_chart, 18.0, "Рисунок 1 — сравнение broad v4, strict tieband и нового meta strict по основным proxy-метрикам.")

    doc.add_heading("3. Устойчивость meta-classifier", level=1)
    add_bullets(
        doc,
        [
            f"Meta-classifier обучался на {meta_summary['rows_total']} боксах, из них положительных {meta_summary['positive_rows']} и отрицательных {meta_summary['negative_rows']}.",
            f"Group scene-level CV: precision mean = {meta_summary['group_cv']['precision_mean']:.3f}, recall mean = {meta_summary['group_cv']['recall_mean']:.3f}, F1 mean = {meta_summary['group_cv']['f1_mean']:.3f}.",
            "Это важная проверка против тривиального переобучения: модель держится не только на одной сцене, а на разбиении по сценам.",
        ],
    )
    add_picture(doc, cv_chart, 16.5, "Рисунок 2 — precision, recall и F1 по fold-ам group scene-level CV для meta-classifier.")

    doc.add_heading("4. Почему рамки не стали уже", level=1)
    doc.add_paragraph(
        "Дополнительно был выполнен отдельный sweep по shrink-factor для финальных рамок meta strict. "
        "Результат оказался неожиданно жёстким: уже при shrink = 0.9 hit rate падает с 100% до 93.94%, "
        "а при более сильном сужении деградация становится ещё заметнее. Это означает, что текущие рамки "
        "в meta strict уже близки к нижней границе допустимого размера, если мы хотим сохранить полное покрытие blind-test."
    )
    add_picture(doc, shrink_chart, 16.0, "Рисунок 3 — попытка сузить рамки в meta strict: чем уже box, тем сильнее падает hit rate.")

    doc.add_heading("5. Скорость анализа", level=1)
    doc.add_paragraph(
        "После интеграции meta strict в analysis_app был выполнен headless-тест на полной raw-папке gold_blindtest. "
        "Первый запуск занял около 14.9 секунды, повторный — около 8.5 секунды. "
        "Для raw-набора такого размера это уже нормальный inference-only режим: интерфейс не обучает модель, "
        "а только использует готовые веса, готовые сцены и кэш."
    )
    add_picture(doc, runtime_chart, 12.0, "Рисунок 4 — время анализа raw gold_blindtest в analysis_app для meta strict.")

    doc.add_heading("6. Примеры детекций", level=1)
    doc.add_paragraph(
        "Ниже приведены примеры, где одновременно показаны исходный спутниковый вид, псевдоцветный вход модели, gold-точки из Excel и итог новой strict-модели."
    )
    for idx, name in enumerate(
        [
            "gold_central61_026_gold_vs_model.png",
            "gold_central61_007_gold_vs_model.png",
            "gold_east61_032_gold_vs_model.png",
            "gold_west63_001_gold_vs_model.png",
        ],
        start=5,
    ):
        add_picture(
            doc,
            examples_dir / name,
            17.0,
            f"Рисунок {idx} — пример сопоставления gold-точки и результата meta strict.",
        )

    output_path = WORD_DIR / "Отчет по улучшению gold strict 2026-04-22 v4.docx"
    doc.save(output_path)
    return output_path


if __name__ == "__main__":
    print(build_report())
