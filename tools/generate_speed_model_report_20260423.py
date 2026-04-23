# -*- coding: utf-8 -*-
from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches


PROJECT_ROOT = Path(r"E:\Programming\Diplom")
OUTPUT_PATH = PROJECT_ROOT / "Word" / "Отчеты" / "Отчет по ускорению и экспериментам моделей 2026-04-23.docx"


def add_metric_table(document: Document, headers: list[str], rows: list[tuple[str, ...]]) -> None:
    table = document.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    for idx, value in enumerate(headers):
        table.rows[0].cells[idx].text = value
    for row in rows:
        cells = table.add_row().cells
        for idx, value in enumerate(row):
            cells[idx].text = value


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    doc = Document()
    doc.styles["Normal"].font.name = "Times New Roman"

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("Отчет по ускорению предобработки и новым экспериментам моделей")
    run.bold = True
    run.font.name = "Times New Roman"

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.add_run("Дата: 23.04.2026").font.name = "Times New Roman"

    doc.add_heading("1. Оптимизация времени обработки снимков", level=1)
    doc.add_paragraph(
        "В интерфейсный пайплайн добавлена ускоренная нарезка тайлов напрямую из массива признаков. "
        "Раньше после расчета feature stack программа сохраняла GeoTIFF на диск, а затем снова читала его "
        "для нарезки тайлов. Теперь при первом запуске по новой сцене тайлы формируются из уже рассчитанного "
        "массива в памяти."
    )
    doc.add_paragraph(
        "Дополнительно для режима анализа включены быстрые настройки: выборка пикселей при percentile-нормализации, "
        "меньшее сжатие PNG, отключение лишнего preview-экспорта и hardlink вместо копирования файлов, если это возможно."
    )
    add_metric_table(
        doc,
        ["Режим", "Источник тайлов", "Время нарезки", "Результат"],
        [
            ("Точный, stride=1, PNG=3", "GeoTIFF с диска", "50.715 с", "25 тайлов"),
            ("Точный, stride=1, PNG=3", "Массив в памяти", "5.449 с", "25 тайлов"),
            ("Быстрый, stride=4, PNG=1", "GeoTIFF с диска", "35.085 с", "25 тайлов"),
            ("Быстрый, stride=4, PNG=1", "Массив в памяти", "4.876 с", "25 тайлов"),
        ],
    )
    doc.add_paragraph(
        "Вывод: ключевой этап нарезки ускорен примерно в 7-10 раз на тестовой Sentinel-2 сцене при одинаковом числе тайлов."
    )

    doc.add_heading("2. Эксперимент Faster R-CNN MobileNet", level=1)
    doc.add_paragraph(
        "Обучена дополнительная модель Faster R-CNN MobileNet на исправленной 25-сценной российской выборке. "
        "Как самостоятельный детектор она слабее основной YOLO, но полезна как строгий проверочный голос в ансамбле."
    )
    add_metric_table(
        doc,
        ["Модель", "TP", "FP", "FN", "Precision", "Recall/F1"],
        [
            ("YOLO calibrated", "16", "3", "1", "0.842", "R=0.941, F1=0.889"),
            ("Faster R-CNN MobileNet", "11", "4", "6", "0.733", "R=0.647, F1=0.688"),
            ("YOLO + Faster R-CNN, union", "16", "7", "1", "0.696", "R=0.941, F1=0.800"),
            ("YOLO + Faster R-CNN, intersection", "11", "0", "6", "1.000", "R=0.647, F1=0.786"),
        ],
    )
    doc.add_paragraph(
        "Вывод: основной рабочий быстрый режим остается на калиброванной YOLO. Faster R-CNN добавлен в интерфейс "
        "как свежий компонент строгого гибридного режима, где требуется минимизировать ложные срабатывания."
    )

    doc.add_heading("3. Эксперимент YOLO11n", level=1)
    doc.add_paragraph(
        "Проведен эксперимент с более новой архитектурой YOLO11n. Несмотря на более современную архитектуру, "
        "на текущем датасете она уступила уже дообученной рабочей модели."
    )
    add_metric_table(
        doc,
        ["Модель", "Порог", "TP", "FP/FN", "F1"],
        [
            ("YOLO11n, val-best threshold", "0.676", "7", "FP=3, FN=10", "0.519"),
            ("Текущая YOLO calibrated", "0.491", "16", "FP=3, FN=1", "0.889"),
        ],
    )
    doc.add_paragraph("Вывод: YOLO11n сохранена как экспериментальная ветка, но не назначена основной моделью в интерфейсе.")

    doc.add_heading("4. Изменения в проекте", level=1)
    for item in [
        "Добавлена функция tile_feature_array для быстрой нарезки тайлов из массива признаков.",
        "Интерфейс analysis_app теперь использует быстрый путь при первом расчете feature stack.",
        "В режиме анализа включены fast normalization sampling и PNG compression=1.",
        "Копирование файлов в сессии заменено на hardlink/copy fallback.",
        "Faster R-CNN MobileNet в интерфейсе обновлен на свежую модель от 23.04.2026.",
        "Гибридный MobileNet-режим переведен в строгий вариант min_votes=2 для снижения false positive.",
    ]:
        doc.add_paragraph(item, style="List Bullet")

    doc.add_heading("5. Иллюстрации", level=1)
    for caption, image_path in [
        (
            "Графики обучения текущей лучшей YOLO",
            PROJECT_ROOT
            / "outputs"
            / "russia_review_combined_25scenes_balanced_current"
            / "runs"
            / "train2"
            / "results.png",
        ),
        (
            "Графики обучения YOLO11n",
            PROJECT_ROOT
            / "outputs"
            / "russia_review_combined_25scenes_balanced_current"
            / "runs"
            / "train3"
            / "results.png",
        ),
    ]:
        if image_path.exists():
            doc.add_paragraph(caption)
            doc.add_picture(str(image_path), width=Inches(6.5))

    doc.save(OUTPUT_PATH)
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
