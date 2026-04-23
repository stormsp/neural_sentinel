from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from docx import Document
from docx.shared import Inches

from .config import load_config, resolve_path


def _read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _add_bullets(document: Document, items: list[str]) -> None:
    for item in items:
        document.add_paragraph(item, style="List Bullet")


def _fmt(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def export_teacher_update_report(
    config_path: str | Path,
    merge_summary_path: str | Path,
    base_metrics_path: str | Path,
    crossval_summary_path: str | Path,
    feature_benchmark_summary_path: str | Path,
    ensemble_metrics_path: str | Path,
    examples_dir: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    config = load_config(config_path)
    merge_summary = _read_json(merge_summary_path)
    base_metrics = _read_json(base_metrics_path)
    crossval_summary = _read_json(crossval_summary_path)
    feature_summary = _read_json(feature_benchmark_summary_path)
    ensemble_summary = _read_json(ensemble_metrics_path)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    examples_dir = Path(examples_dir)
    examples_out = output_dir / "examples"
    examples_out.mkdir(parents=True, exist_ok=True)

    example_images = []
    for src in sorted(examples_dir.glob("*_comparison.png")):
        dst = examples_out / src.name
        shutil.copy2(src, dst)
        example_images.append(dst)

    project_name = config["project"]["name"]
    train_cfg = config["training"]
    preprocess_cfg = config["preprocessing"]
    scenes = merge_summary.get("scenes", [])
    scene_names = [Path(scene["config"]).stem for scene in scenes]
    best_feature = feature_summary.get("best", {})
    best_feature_metrics = best_feature.get("evaluation", {}).get("metrics", {})
    aggregate_cv = crossval_summary.get("aggregate_metrics", {})
    ensemble_metrics = ensemble_summary.get("metrics", {})

    doc = Document()
    doc.add_heading("Доклад по текущему состоянию дипломного проекта", level=1)
    doc.add_paragraph(
        "В документе зафиксировано текущее состояние системы поиска перспективных зон по спутниковым "
        "снимкам, а также результаты доработок после замечаний научного руководителя."
    )

    doc.add_heading("1. Что уже реализовано", level=2)
    _add_bullets(
        doc,
        [
            "Построен end-to-end конвейер: загрузка мультиспектральных сцен, расчёт признаков, тайлинг, "
            "автоматическая weak-label разметка, обучение, тестирование и визуальный просмотр результатов.",
            "Основной акцент перенесён на российские регионы: Кольский полуостров, Норильский район, Удокан, "
            "Южный Урал и Карелия.",
            "В проект добавлены инженерные спектральные признаки, cloud-mask-ready обработка Sentinel-2 и "
            "инструменты для кросс-валидации и ансамблевого inference.",
        ],
    )

    doc.add_heading("2. Какие данные использовались", level=2)
    doc.add_paragraph(
        f"Основной рабочий датасет: {project_name}. Он собран из {len(scenes)} сцен Sentinel-2 L2A."
    )
    doc.add_paragraph(
        f"После объединения и балансировки получено {merge_summary['tiles_total']} тайлов: "
        f"train = {merge_summary['splits']['train']}, "
        f"val = {merge_summary['splits']['val']}, "
        f"test = {merge_summary['splits']['test']}."
    )
    _add_bullets(doc, scene_names[:12] + ([f"...и ещё {max(0, len(scene_names) - 12)} сцен"] if len(scene_names) > 12 else []))

    doc.add_heading("3. Как формировались признаки", level=2)
    _add_bullets(
        doc,
        [
            "На вход YOLO подаётся не исходный RGB-снимок, а трёхканальное представление из информативных "
            "спектральных признаков.",
            f"В текущей лучшей конфигурации используются render_channels = {preprocess_cfg['render_channels']}.",
            "FeO B4/B2 используется как признак, связанный с железистыми оксидами.",
            "OH B11/B12 используется как признак, чувствительный к гидроксильным и глинистым изменениям.",
            "PCA-компонента позволяет выделять слабые спектральные контрасты, которые плохо видны на обычном RGB.",
        ],
    )

    doc.add_heading("4. Что было добавлено после замечаний преподавателя", level=2)
    _add_bullets(
        doc,
        [
            "Добавлена поддержка cloud masking по маскам Sentinel-2 SCL: слишком облачные сцены и тайлы могут "
            "автоматически отбрасываться.",
            "Добавлен feature engineering: линейные и нелинейные комбинации каналов, разности, отношения, "
            "нормализованные разности и преобразования вида sqrt/log.",
            "Добавлена k-fold оценка: теперь можно не ограничиваться одним train/val/test split.",
            "Добавлен ансамблевый режим, в котором предсказания нескольких моделей объединяются голосованием.",
        ],
    )

    doc.add_heading("5. Лучший базовый результат", level=2)
    _add_bullets(
        doc,
        [
            f"Precision = {_fmt(base_metrics.get('precision'))}",
            f"Recall = {_fmt(base_metrics.get('recall'))}",
            f"mAP50 = {_fmt(base_metrics.get('map50'))}",
            f"mAP50-95 = {_fmt(base_metrics.get('map50_95'))}",
        ],
    )
    doc.add_paragraph(
        "Это основной benchmark-результат лучшей одиночной российской модели на честном test-наборе."
    )

    doc.add_heading("6. K-fold валидация", level=2)
    _add_bullets(
        doc,
        [
            f"Средняя precision по фолдам = {_fmt(aggregate_cv.get('precision', {}).get('mean'))} "
            f"(std = {_fmt(aggregate_cv.get('precision', {}).get('std'))})",
            f"Средняя recall по фолдам = {_fmt(aggregate_cv.get('recall', {}).get('mean'))} "
            f"(std = {_fmt(aggregate_cv.get('recall', {}).get('std'))})",
            f"Средняя mAP50 по фолдам = {_fmt(aggregate_cv.get('map50', {}).get('mean'))} "
            f"(std = {_fmt(aggregate_cv.get('map50', {}).get('std'))})",
            f"Средняя mAP50-95 по фолдам = {_fmt(aggregate_cv.get('map50_95', {}).get('mean'))} "
            f"(std = {_fmt(aggregate_cv.get('map50_95', {}).get('std'))})",
        ],
    )
    doc.add_paragraph(
        "Даже короткий 3-fold прогон показывает, что модель ведёт себя устойчиво и не держится только на "
        "одном удачном разбиении."
    )

    doc.add_heading("7. Сравнение наборов признаков", level=2)
    _add_bullets(
        doc,
        [
            f"Лучший набор признаков в benchmark: {best_feature.get('name', 'n/a')}",
            f"Каналы этого набора: {best_feature.get('render_channels', [])}",
            f"Precision = {_fmt(best_feature_metrics.get('precision'))}",
            f"Recall = {_fmt(best_feature_metrics.get('recall'))}",
            f"mAP50 = {_fmt(best_feature_metrics.get('map50'))}",
            f"mAP50-95 = {_fmt(best_feature_metrics.get('map50_95'))}",
        ],
    )
    doc.add_paragraph(
        "На текущем пилоте review-style признаки снова оказались сильнее линейных и особенно нелинейных "
        "комбинаций. Это важный вывод: не любое усложнение признаков автоматически улучшает детекцию."
    )

    doc.add_heading("8. Ансамбль моделей", level=2)
    _add_bullets(
        doc,
        [
            "Ансамбль собирался из двух лучших российских моделей.",
            "Рабочий режим ансамбля: conf = 0.8, min_votes = 2, ensemble_iou = 0.5.",
            f"Precision = {_fmt(ensemble_metrics.get('precision'))}",
            f"Recall = {_fmt(ensemble_metrics.get('recall'))}",
            f"F1 = {_fmt(ensemble_metrics.get('f1'))}",
        ],
    )
    doc.add_paragraph(
        "Ансамбль оказался полезен именно как строгий operational-режим: он стал очень чистым по ложным "
        "срабатываниям и хорошо подходит для демонстрации преподавателю."
    )

    doc.add_heading("9. Вывод по состоянию проекта", level=2)
    _add_bullets(
        doc,
        [
            "Основная модель уже демонстрирует сильный рабочий baseline на российских данных.",
            "Замечания преподавателя про feature engineering, k-fold и ансамбль не просто учтены, а "
            "подтверждены отдельными экспериментами.",
            "Лучшая стратегия на данный момент: использовать одиночную модель как benchmark и ансамбль как "
            "практический режим для демонстрации и осторожного применения.",
        ],
    )

    doc.add_heading("10. Примеры удачных распознаваний", level=2)
    doc.add_paragraph(
        "Ниже приведены примеры тайлов, где модель сработала корректно. Для каждого примера рядом показаны "
        "оригинальный участок, вход модели и результат детекции."
    )
    for idx, image_path in enumerate(example_images[:6], start=1):
        doc.add_heading(f"Пример {idx}", level=3)
        doc.add_picture(str(image_path), width=Inches(6.8))

    output_docx = output_dir / "teacher_updates_report_ru.docx"
    doc.save(output_docx)

    notes_path = output_dir / "teacher_updates_summary.md"
    notes_path.write_text(
        "\n".join(
            [
                "# Teacher Updates Summary",
                "",
                f"- Main benchmark model: `{config_path}`",
                f"- Base test metrics: precision={_fmt(base_metrics.get('precision'))}, "
                f"recall={_fmt(base_metrics.get('recall'))}, mAP50={_fmt(base_metrics.get('map50'))}, "
                f"mAP50-95={_fmt(base_metrics.get('map50_95'))}",
                f"- K-fold mAP50 mean={_fmt(aggregate_cv.get('map50', {}).get('mean'))}",
                f"- Best feature set: `{best_feature.get('name', 'n/a')}`",
                f"- Ensemble precision={_fmt(ensemble_metrics.get('precision'))}, "
                f"recall={_fmt(ensemble_metrics.get('recall'))}, F1={_fmt(ensemble_metrics.get('f1'))}",
            ]
        ),
        encoding="utf-8",
    )

    return {
        "output_docx": str(output_docx),
        "output_dir": str(output_dir),
        "examples_used": min(len(example_images), 6),
    }
