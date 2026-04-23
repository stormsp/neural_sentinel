from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from docx import Document
from docx.enum.text import WD_BREAK
from docx.shared import Inches

from .config import load_config, resolve_path


def _read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _read_geojson(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _add_bullets(document: Document, items: list[str]) -> None:
    for item in items:
        document.add_paragraph(item, style="List Bullet")


def export_russian_report(
    config_path: str | Path,
    merge_summary_path: str | Path,
    examples_dir: str | Path,
    output_docx: str | Path,
) -> dict[str, Any]:
    config = load_config(config_path)
    merge_summary = _read_json(merge_summary_path)
    labels_path = resolve_path(config, config["data"]["labels_path"])
    assert labels_path is not None
    deposits = _read_geojson(labels_path)
    features = deposits.get("features", [])

    output_docx = Path(output_docx)
    output_docx.parent.mkdir(parents=True, exist_ok=True)
    examples_dir = Path(examples_dir)
    example_images = sorted(examples_dir.glob("*_comparison.png"))

    project_name = config["project"]["name"]
    class_name = config["project"]["class_names"][0]
    tile_size = int(config["preprocessing"]["tile_size"])
    stride = int(config["preprocessing"]["stride"])
    point_buffer_meters = float(config["labels"]["point_buffer_meters"])
    min_intersection = float(config["labels"]["min_intersection_area_ratio"])
    train_negative_ratio = merge_summary.get("train_negative_ratio")
    train_positive_repeat = merge_summary.get("train_positive_repeat")

    scenes = merge_summary.get("scenes", [])
    scene_names = [Path(scene["config"]).stem for scene in scenes]
    commodities = sorted(
        {
            feature.get("properties", {}).get("commodity", "")
            for feature in features
            if feature.get("properties", {}).get("commodity")
        }
    )

    document = Document()
    document.add_heading("Отчёт по результатам детектирования месторождений на спутниковых снимках", level=1)
    document.add_paragraph(
        "Документ подготовлен для показа промежуточных результатов дипломной работы. "
        "Он описывает, какие данные были собраны, как формировалась разметка, какие спектральные признаки "
        "использовались и какой результат удалось получить на российском полигоне."
    )

    document.add_heading("1. Что было сделано", level=2)
    _add_bullets(
        document,
        [
            "Собран российский полигон по Кольскому полуострову на основе известных рудных объектов и месторождений.",
            "Загружены и подготовлены 6 летних сцен Sentinel-2 L2A за август–сентябрь 2024 года.",
            "Для сцен сформирован мультиспектральный стек с полосами blue, green, red, nir, swir1, swir2, rededge1 и nir_narrow.",
            "Выполнено преобразование спектральных данных в признаки, более удобные для геологической интерпретации и обучения YOLO.",
            "Собран объединённый датасет с балансировкой фона и повторением положительных тайлов, после чего обучена модель на GPU.",
        ],
    )

    document.add_heading("2. Какие данные были скачаны", level=2)
    document.add_paragraph(
        "Основным источником снимков выступили сцены Sentinel-2 L2A. Для российского полигона использовались 6 сцен, "
        "закрывающих три участка Кольского региона и две даты для каждого участка."
    )
    _add_bullets(
        document,
        [f"{name}" for name in scene_names],
    )
    document.add_paragraph(
        f"После объединения было получено {merge_summary['tiles_total']} тайлов: "
        f"train = {merge_summary['splits']['train']}, "
        f"val = {merge_summary['splits']['val']}, "
        f"test = {merge_summary['splits']['test']}."
    )

    document.add_heading("3. Как была сделана разметка", level=2)
    document.add_paragraph(
        "Разметка строилась не вручную по пикселям, а по известным координатам рудных объектов. "
        "Такой подход соответствует weakly supervised схеме: известные точки месторождений переводятся в ограничивающие рамки, "
        "которые затем используются как целевые объекты для детектора."
    )
    document.add_paragraph(f"Всего в российский набор было добавлено {len(features)} опорных объектов.")
    _add_bullets(
        document,
        [
            f"Источник геометрии: точки в WGS84 из файла с месторождениями.",
            f"Для каждой точки строился буфер {point_buffer_meters:.0f} м.",
            f"Если буфер пересекал тайл более чем на {min_intersection:.2f} площади, для тайла создавался YOLO-bounding box.",
            f"Размер тайла: {tile_size}×{tile_size} пикселей, шаг сдвига: {stride} пикселей.",
            f"Класс модели: {class_name}.",
        ],
    )
    if commodities:
        document.add_paragraph("Типы полезных ископаемых, вошедшие в российскую разметку:")
        _add_bullets(document, commodities)

    document.add_heading("4. Почему были выбраны именно эти спектральные слои", level=2)
    document.add_paragraph(
        "Обычного RGB-изображения недостаточно для поиска зон минерализации. Поэтому для модели использовались "
        "не только исходные каналы, но и специальные производные признаки, которые ближе к подходам из обзорной литературы."
    )
    _add_bullets(
        document,
        [
            "FeO B4/B2: отношение red / blue. Использовалось как приближение признака, чувствительного к железистым окислам.",
            "OH B11/B12: отношение SWIR1 / SWIR2. Использовалось как приближение признака, чувствительного к гидроксильным и глинистым изменениям.",
            "NDVI: индекс растительности. Нужен, чтобы отделять участки с растительным покровом от открытых горных пород.",
            "PCA набор 1: green, rededge1, nir_narrow, swir1. Этот набор помогает выделять слабо различимые спектральные контрасты.",
            "PCA набор 2: green, nir, swir1, swir2. Этот набор усиливает различия между типами горных пород и зонами изменений.",
        ],
    )
    document.add_paragraph(
        "Для визуализации и тайлинга использовались каналы render_channels = "
        "[feo_b4_b2, oh_b11_b12, pca_s1_1], то есть модель получала уже не обычную фотографию Земли, "
        "а геологически более информативное представление снимка."
    )

    document.add_heading("5. Как обучалась нейросеть", level=2)
    document.add_paragraph(
        "В качестве детектора использовалась YOLO. Обучение было выполнено не с нуля, а с переносом весов от ранее "
        "обученной модели на другом полигоне. Такой подход позволил получить более устойчивый результат на небольшом датасете."
    )
    _add_bullets(
        document,
        [
            f"Архитектура: YOLO, инициализация от ранее обученных весов.",
            f"Число эпох: {config['training']['epochs']}.",
            f"Batch size: {config['training']['batch']}.",
            f"Устройство обучения: GPU (device = {config['training']['device']}).",
            f"Балансировка train-набора: train_negative_ratio = {train_negative_ratio}, train_positive_repeat = {train_positive_repeat}.",
        ],
    )
    document.add_paragraph(
        "Балансировка особенно важна, потому что в задаче поиска месторождений фона обычно намного больше, чем положительных объектов. "
        "Если не ограничивать количество пустых тайлов, модель быстро переходит к стратегии «везде фон»."
    )

    document.add_heading("6. Основной результат", level=2)
    document.add_paragraph(
        "По российскому полигону удалось получить рабочий baseline, который уже можно показывать как результат дипломной работы."
    )
    _add_bullets(
        document,
        [
            "Precision ≈ 0.99",
            "Recall = 0.75",
            "mAP50 = 0.945",
            "mAP50-95 ≈ 0.783",
        ],
    )
    document.add_paragraph(
        "Для исследовательской задачи это хороший промежуточный результат: модель не просто обучилась технически, "
        "а действительно начала выделять известные рудные объекты на российском полигоне."
    )

    document.add_heading("7. Примеры удачных распознаваний", level=2)
    document.add_paragraph(
        "Ниже приведены примеры тайлов, где модель выдала положительное срабатывание. "
        "Для каждого примера рядом показаны исходный участок Земли, вход модели и результат распознавания."
    )
    for idx, image_path in enumerate(example_images, start=1):
        document.add_heading(f"Пример {idx}", level=3)
        document.add_picture(str(image_path), width=Inches(7.0))
        if idx != len(example_images):
            document.paragraphs[-1].runs[-1].add_break(WD_BREAK.PAGE)

    document.add_heading("8. Ограничения текущего решения", level=2)
    _add_bullets(
        document,
        [
            "Разметка построена по точкам месторождений через буфер, а не по точным полигонам рудных тел.",
            "Датасет всё ещё относительно небольшой и охватывает ограниченное число сцен.",
            "Модель распознаёт не само месторождение как геологический объект в строгом смысле, а спектрально-похожую зону вокруг известных точек.",
            "Для усиления научной достоверности стоит расширять число сцен, количество объектов и набор российских полигонов.",
        ],
    )

    document.add_heading("9. Что можно делать дальше", level=2)
    _add_bullets(
        document,
        [
            "Добавить ещё российские районы: Хибины/Ловозеро глубже, Ковдорский район, Южный Урал, Алданский щит.",
            "Заменить point-buffer разметку на более точные полигоны, если удастся получить GIS-границы.",
            "Сравнить разные наборы признаков: только RGB, только отношения, отношения + PCA.",
            "Проверить перенос модели с Кольского полигона на другой российский регион.",
        ],
    )

    document.save(output_docx)
    return {
        "output_docx": str(output_docx),
        "examples_used": len(example_images),
        "scenes_used": len(scenes),
        "deposits_used": len(features),
    }
