from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from docx import Document
from docx.enum.text import WD_BREAK
from docx.shared import Inches

from .config import load_config


def _read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _fmt(value: float) -> str:
    return f"{value:.3f}"


def _add_bullets(document: Document, items: list[str]) -> None:
    for item in items:
        document.add_paragraph(item, style="List Bullet")


def export_current_status_report(
    *,
    best_config_path: str | Path,
    best_merge_summary_path: str | Path,
    best_metrics_path: str | Path,
    examples_dir: str | Path,
    output_docx: str | Path,
    comparison_metrics_path: str | Path | None = None,
) -> dict[str, Any]:
    config = load_config(best_config_path)
    merge_summary = _read_json(best_merge_summary_path)
    best_metrics = _read_json(best_metrics_path)
    comparison_metrics = _read_json(comparison_metrics_path) if comparison_metrics_path else None

    output_docx = Path(output_docx)
    output_docx.parent.mkdir(parents=True, exist_ok=True)
    examples_dir = Path(examples_dir)
    example_images = sorted(examples_dir.glob("*_comparison.png"))

    scenes = merge_summary.get("scenes", [])
    scene_names = [Path(scene["config"]).stem for scene in scenes]

    document = Document()
    document.add_heading("Доклад по текущим результатам дипломной работы", level=1)
    document.add_paragraph(
        "Документ отражает текущее состояние проекта по автоматизированному выявлению потенциальных "
        "рудных объектов на спутниковых изображениях с помощью YOLO и спектрально-производных признаков."
    )

    document.add_heading("1. Цель и постановка задачи", level=2)
    document.add_paragraph(
        "Цель работы состоит в разработке конвейера, который принимает мультиспектральный спутниковый снимок, "
        "преобразует его в геологически более информативное представление и затем использует нейросетевой "
        "детектор для поиска зон, пространственно связанных с известными месторождениями и проявлениями."
    )

    document.add_heading("2. Что было сделано к текущему моменту", level=2)
    _add_bullets(
        document,
        [
            "Собран рабочий программный конвейер: импорт Sentinel-2, расчёт индексов и PCA, тайлинг, weak-label разметка, обучение, оценка и визуальная проверка.",
            "Проведены пилотные эксперименты на зарубежных полигонах, после чего основной акцент был перенесён на российские регионы.",
            "Собрана объединённая российская выборка по нескольким регионам: Кольский полуостров, Норильск/Талнах, Удокан, Южный Урал и Карелия.",
            "Подготовлены средства визуальной проверки результатов: интерактивный просмотрщик, Word-экспорт примеров и отчёты на русском языке.",
        ],
    )

    document.add_heading("3. Какие данные использовались", level=2)
    document.add_paragraph(
        "Основным источником исходных снимков выступили сцены Sentinel-2 L2A. Для каждого полигона были выбраны "
        "летне-осенние сцены с минимальной облачностью, затем из них формировались локальные стеки по AOI."
    )
    document.add_paragraph(
        f"Лучший текущий российский датасет собран из {len(scenes)} сцен. После объединения и балансировки "
        f"получено {merge_summary['tiles_total']} исходных тайлов, а итоговый split составил: "
        f"train = {merge_summary['splits']['train']}, val = {merge_summary['splits']['val']}, "
        f"test = {merge_summary['splits']['test']}."
    )
    document.add_paragraph("Список сцен, вошедших в лучший датасет:")
    _add_bullets(document, scene_names)

    document.add_heading("4. Как формировалась разметка", level=2)
    document.add_paragraph(
        "Разметка строилась по схеме weak supervision. В качестве исходных данных использовались координаты "
        "известных месторождений, проявлений и крупных рудных объектов. Каждая точка переводилась в буфер "
        "заданного радиуса, после чего по пересечению буфера с тайлом автоматически формировался bounding box "
        "для формата YOLO."
    )
    _add_bullets(
        document,
        [
            "Разметка строится в WGS84 и затем корректно переводится в CRS конкретной сцены.",
            "Для тайлов используется стратифицированный split и балансировка, чтобы положительные примеры не растворялись в фоне.",
            "Пустые тайлы в train подрезаются, а положительные тайлы повторяются несколько раз, что снижает дисбаланс классов.",
        ],
    )

    document.add_heading("5. Почему были выбраны именно эти слои и признаки", level=2)
    document.add_paragraph(
        "Для детекции использовались не просто RGB-изображения, а спектральные признаки, приближенные к подходам, "
        "которые описываются в обзорной литературе по дистанционному поиску зон минерализации."
    )
    _add_bullets(
        document,
        [
            "B4/B2 (feo_b4_b2): приближение признака, чувствительного к железистым окислам.",
            "B11/B12 (oh_b11_b12): признак, связанный с гидроксильными и глинистыми изменениями.",
            "NDVI: позволяет отделять растительность от обнажённых пород и техногенных объектов.",
            "PCA по наборам Green/RedEdge/NIRnarrow/SWIR1 и Green/NIR/SWIR1/SWIR2: помогает усилить слабо заметные спектральные контрасты.",
            "На вход модели подавалось геологически-информативное псевдо-RGB представление, а не обычная фотография Земли.",
        ],
    )

    document.add_heading("6. Лучший текущий результат", level=2)
    document.add_paragraph(
        f"На данный момент лучшей является модель {config['project']['name']}. На честном тестовом наборе она показала:"
    )
    _add_bullets(
        document,
        [
            f"Precision = {_fmt(best_metrics['precision'])}",
            f"Recall = {_fmt(best_metrics['recall'])}",
            f"mAP50 = {_fmt(best_metrics['map50'])}",
            f"mAP50-95 = {_fmt(best_metrics['map50_95'])}",
        ],
    )
    document.add_paragraph(
        "Это уже рабочий российский baseline: модель не просто обучается технически, а действительно выдаёт "
        "осмысленные положительные срабатывания на тестовых тайлах из нескольких регионов."
    )

    if comparison_metrics is not None:
        document.add_heading("7. Отдельный исследовательский вывод по Карелии", level=2)
        document.add_paragraph(
            "Дополнительно был проведён эксперимент с агрессивным расширением карельских weak labels. "
            "Он оказался полезным именно как исследовательский результат: увеличение числа грубых точек "
            "не всегда улучшает модель."
        )
        _add_bullets(
            document,
            [
                f"После добавления шумных карельских точек precision упал до {_fmt(comparison_metrics['precision'])}.",
                f"Recall снизился до {_fmt(comparison_metrics['recall'])}.",
                f"mAP50 снизился до {_fmt(comparison_metrics['map50'])}.",
                "Вывод: weak-label разметку нужно расширять аккуратно, иначе качество общей модели падает.",
            ],
        )

    document.add_heading("8. Примеры удачных распознаваний", level=2)
    document.add_paragraph(
        "Ниже приведены лучшие примеры: слева показан исходный фрагмент поверхности Земли, по центру — вход модели, "
        "справа — результат распознавания с предсказанными рамками."
    )
    for idx, image_path in enumerate(example_images, start=1):
        document.add_heading(f"Пример {idx}", level=3)
        document.add_picture(str(image_path), width=Inches(6.8))
        if idx != len(example_images):
            document.paragraphs[-1].runs[-1].add_break(WD_BREAK.PAGE)

    document.add_heading("9. Что можно говорить на показе", level=2)
    _add_bullets(
        document,
        [
            "Был реализован полный конвейер от скачивания спутниковых сцен до обучения и проверки YOLO-модели.",
            "Для модели использовались не обычные RGB-изображения, а специальные спектральные признаки, более близкие к геологической интерпретации.",
            "Лучший результат на текущий момент получен на объединённом российском датасете по нескольким регионам.",
            "Дополнительный эксперимент по Карелии показал, что качество weak labels критично влияет на итоговые метрики.",
        ],
    )

    document.add_heading("10. Следующие шаги", level=2)
    _add_bullets(
        document,
        [
            "Уточнять карельские координаты и заменять грубые weak labels на более надёжные объекты.",
            "Добавлять новые российские полигоны, но только после верификации координат и покрытия сценами.",
            "Пробовать более точные полигоны вместо point-buffer разметки там, где удаётся получить GIS-границы.",
            "Сравнить несколько версий модели: только российский baseline, baseline + Карелия, baseline + очищенная Карелия.",
        ],
    )

    document.save(output_docx)
    return {
        "output_docx": str(output_docx),
        "examples_used": len(example_images),
        "scenes_used": len(scenes),
    }
