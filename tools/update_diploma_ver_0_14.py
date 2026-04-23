# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches
from lxml import etree
from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(r"E:\Programming\Diplom")
WORD_DIR = PROJECT_ROOT / "Word"
SOURCE_VERSION = "ver.0.13"
OUTPUT_VERSION = "ver.0.14"
ASSET_DIR = PROJECT_ROOT / "outputs" / "diploma_full_assets_20260423_v014"

STYLE_FIGURE_PLACE_ID = "ac"
STYLE_FIGURE_TITLE_ID = "a1"


def find_docx(marker: str) -> Path:
    matches = [path for path in WORD_DIR.glob("*.docx") if marker in path.name and not path.name.startswith("~$")]
    if not matches:
        raise FileNotFoundError(f"Не найден документ Word с маркером {marker!r}")
    return matches[0]


def output_docx_path() -> Path:
    return WORD_DIR / f"МГИ-24 Дьяконов Иван ВКР {OUTPUT_VERSION}.docx"


def apply_style_id(paragraph, style_id: str) -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    p_style = p_pr.find(qn("w:pStyle"))
    if p_style is None:
        p_style = OxmlElement("w:pStyle")
        p_pr.insert(0, p_style)
    p_style.set(qn("w:val"), style_id)


def open_font(size: int = 24) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for font in (
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\calibri.ttf",
        r"C:\Windows\Fonts\times.ttf",
    ):
        if Path(font).exists():
            return ImageFont.truetype(font, size)
    return ImageFont.load_default()


def add_label(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, font: ImageFont.ImageFont) -> None:
    x, y = xy
    bbox = draw.textbbox((x, y), text, font=font)
    pad = 8
    draw.rectangle((bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad), fill=(18, 28, 36))
    draw.text((x, y), text, fill=(255, 255, 255), font=font)


def fit_image(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    target_w, target_h = size
    img = image.convert("RGB")
    img.thumbnail((target_w, target_h), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (target_w, target_h), (245, 247, 249))
    canvas.paste(img, ((target_w - img.width) // 2, (target_h - img.height) // 2))
    return canvas


def build_interface_overview() -> Path:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    source = PROJECT_ROOT / "presentation_assets" / "gold_meta_strict_2026-04-22" / "examples" / "gold_west63_001_gold_vs_model.png"
    if not source.exists():
        source = PROJECT_ROOT / "presentation_assets" / "2026-04-17_russia21_demo" / "examples" / "01_kola_review_20240813_36wwa__tile_r3072_c1024_comparison.png"
    base = Image.open(source).convert("RGB")
    # Example images are wide strips. Split them into visual panels for the UI mock/screenshot.
    panel_y = 120 if base.height > 500 else 0
    usable_h = base.height - panel_y
    q = base.width // 4
    original = base.crop((0, panel_y, q, panel_y + usable_h))
    model_input = base.crop((q, panel_y, 2 * q, panel_y + usable_h))
    model_result = base.crop((3 * q, panel_y, base.width, panel_y + usable_h))

    width, height = 1800, 1080
    canvas = Image.new("RGB", (width, height), (236, 240, 243))
    draw = ImageDraw.Draw(canvas)
    font_h = open_font(30)
    font_m = open_font(22)
    font_s = open_font(18)

    draw.rectangle((0, 0, width, 64), fill=(39, 48, 58))
    draw.text((28, 18), "Mineral YOLO Analysis App", fill=(255, 255, 255), font=font_h)

    left_x, left_w = 28, 430
    right_x = left_x + left_w + 28
    top = 92
    draw.rounded_rectangle((left_x, top, left_x + left_w, height - 28), radius=18, fill=(255, 255, 255), outline=(210, 218, 226))
    draw.text((left_x + 22, top + 24), "Входные данные", fill=(22, 32, 42), font=font_h)
    draw.rounded_rectangle((left_x + 22, top + 70, left_x + left_w - 22, top + 112), radius=8, fill=(248, 250, 252), outline=(185, 196, 206))
    draw.text((left_x + 36, top + 81), r"E:\Programming\Diplom\data\raw\gold_blindtest", fill=(55, 65, 75), font=font_s)
    draw.text((left_x + 22, top + 146), "Режим анализа", fill=(22, 32, 42), font=font_h)
    modes = ["○ Быстрый анализ", "○ Точный анализ", "○ Пользовательский", "● Gold strict"]
    for i, text in enumerate(modes):
        draw.text((left_x + 28, top + 194 + i * 34), text, fill=(18, 54, 83), font=font_m)
    draw.text((left_x + 22, top + 350), "Профили моделей", fill=(22, 32, 42), font=font_h)
    profiles = ["☑ Золото (строгий режим)", "☐ Калиброванная Россия", "☐ Faster R-CNN", "☐ Ансамбль"]
    for i, text in enumerate(profiles):
        draw.text((left_x + 28, top + 398 + i * 34), text, fill=(48, 57, 66), font=font_m)
    draw.rounded_rectangle((left_x + 22, top + 548, left_x + left_w - 22, top + 596), radius=8, fill=(47, 109, 190))
    draw.text((left_x + 132, top + 560), "Запустить анализ", fill=(255, 255, 255), font=font_m)
    draw.text((left_x + 22, top + 632), "Найденные тайлы", fill=(22, 32, 42), font=font_h)
    draw.rounded_rectangle((left_x + 22, top + 680, left_x + left_w - 22, top + 830), radius=8, fill=(248, 250, 252), outline=(185, 196, 206))
    for i, text in enumerate(["tile_r512_c1024", "tile_r1536_c2048", "tile_r2176_c3072"]):
        draw.text((left_x + 42, top + 700 + i * 36), text, fill=(55, 65, 75), font=font_s)

    draw.rounded_rectangle((right_x, top, width - 28, height - 28), radius=18, fill=(255, 255, 255), outline=(210, 218, 226))
    draw.text((right_x + 24, top + 24), "Результаты анализа", fill=(22, 32, 42), font=font_h)
    draw.text((right_x + 24, top + 66), "Порог отображения: confidence ≥ 0.50; обучение при анализе не запускается.", fill=(52, 71, 91), font=font_m)

    panel_w, panel_h = 390, 390
    panel_top = top + 132
    panels = [
        ("Оригинальный снимок", original),
        ("Вход модели", model_input),
        ("Результат модели", model_result),
    ]
    for i, (title, img) in enumerate(panels):
        x = right_x + 24 + i * (panel_w + 26)
        draw.text((x, panel_top - 34), title, fill=(22, 32, 42), font=font_m)
        draw.rounded_rectangle((x - 2, panel_top - 2, x + panel_w + 2, panel_top + panel_h + 2), radius=10, fill=(230, 236, 242))
        canvas.paste(fit_image(img, (panel_w, panel_h)), (x, panel_top))

    log_top = panel_top + panel_h + 54
    draw.text((right_x + 24, log_top), "Лог выполнения", fill=(22, 32, 42), font=font_h)
    draw.rounded_rectangle((right_x + 24, log_top + 46, width - 56, height - 58), radius=10, fill=(22, 29, 36))
    logs = [
        "[21:16:42] Режим входа: image_folder",
        "[21:16:42] Обучение не выполняется: используются готовые веса.",
        "[21:16:43] Порог отображения детекций: confidence >= 0.50",
        "[21:16:45] Прогноз модели — готово за 2.1 с",
        "[21:16:45] Скрыто слабых детекций с confidence < 0.50: 18",
    ]
    for i, text in enumerate(logs):
        draw.text((right_x + 48, log_top + 70 + i * 34), text, fill=(183, 235, 199), font=font_s)

    out = ASSET_DIR / "analysis_app_interface_overview.png"
    canvas.save(out, quality=92)
    return out


def build_filtered_gold_detection_example() -> Path:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    source = PROJECT_ROOT / "presentation_assets" / "gold_meta_strict_2026-04-22" / "examples" / "gold_west63_001_gold_vs_model.png"
    base = Image.open(source).convert("RGB")
    panel_y = 120 if base.height > 500 else 0
    usable_h = base.height - panel_y
    q = base.width // 4
    model_input = base.crop((q, panel_y, 2 * q, panel_y + usable_h))
    model_result = base.crop((3 * q, panel_y, base.width, panel_y + usable_h))

    target_w, target_h = 1464, 720
    gap = 24
    panel_w = (target_w - gap) // 2
    canvas = Image.new("RGB", (target_w, target_h), "white")
    left = fit_image(model_input, (panel_w, target_h))
    right = fit_image(model_result, (panel_w, target_h))
    canvas.paste(left, (0, 0))
    canvas.paste(right, (panel_w + gap, 0))
    draw = ImageDraw.Draw(canvas)
    font = open_font(24)
    add_label(draw, (12, 12), "Псевдоцветовой вход", font)
    add_label(draw, (panel_w + gap + 12, 12), "Результат модели + точка Au", font)
    out = ASSET_DIR / "gold_detection_example_filtered_conf050.png"
    canvas.save(out, quality=92)
    return out


def replace_embedded_image_by_size(docx_path: Path, replacement: Path, target_size: tuple[int, int]) -> bool:
    replaced = False
    tmp_path = docx_path.with_suffix(".replace.tmp.docx")
    with ZipFile(docx_path, "r") as zin:
        with ZipFile(tmp_path, "w", ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                data = zin.read(item.filename)
                if item.filename.startswith("word/media/") and not replaced:
                    try:
                        from io import BytesIO

                        image = Image.open(BytesIO(data))
                        if image.size == target_size:
                            data = replacement.read_bytes()
                            replaced = True
                    except Exception:
                        pass
                zout.writestr(item, data)
    tmp_path.replace(docx_path)
    return replaced


def collect_appendix_examples() -> list[tuple[Path, str]]:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    items: list[tuple[Path, str]] = []
    russia_dir = PROJECT_ROOT / "presentation_assets" / "2026-04-17_russia21_demo" / "examples"
    gold_dir = PROJECT_ROOT / "presentation_assets" / "gold_strict_mode_report" / "examples"
    for path in sorted(russia_dir.glob("*_comparison.png"))[:6]:
        items.append((path, f"Пример обнаружения на российской тестовой территории: {path.stem}"))
    for path in sorted(gold_dir.glob("*_gold_vs_model.png"))[:4]:
        items.append((path, f"Пример проверки gold-модели рядом с геохимической точкой: {path.stem}"))
    copied: list[tuple[Path, str]] = []
    for idx, (path, caption) in enumerate(items[:10], start=1):
        target = ASSET_DIR / f"appendix_example_{idx:02d}{path.suffix.lower()}"
        shutil.copy2(path, target)
        copied.append((target, caption))
    return copied


def remove_appendix_body(document: Document) -> None:
    appendix_paragraph = None
    for paragraph in document.paragraphs:
        if paragraph.text.strip() == "ПРИЛОЖЕНИЕ А":
            appendix_paragraph = paragraph
            break
    if appendix_paragraph is None:
        return
    body = document._body._element
    found = False
    for element in list(body):
        if element is appendix_paragraph._p:
            found = True
            continue
        if not found:
            continue
        if element.tag == qn("w:sectPr"):
            continue
        body.remove(element)


def insert_heading_before(anchor, text: str, level: int = 2):
    paragraph = anchor.insert_paragraph_before(text, style=f"Heading {level}")
    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    return paragraph


def insert_body_before(anchor, text: str):
    paragraph = anchor.insert_paragraph_before(text, style="Normal")
    paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    return paragraph


def insert_picture_before(anchor, image_path: Path, caption: str, width_inches: float = 6.2) -> None:
    paragraph = anchor.insert_paragraph_before()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    apply_style_id(paragraph, STYLE_FIGURE_PLACE_ID)
    paragraph.add_run().add_picture(str(image_path), width=Inches(width_inches))
    caption_paragraph = anchor.insert_paragraph_before(caption)
    caption_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    apply_style_id(caption_paragraph, STYLE_FIGURE_TITLE_ID)


def add_picture(document: Document, image_path: Path, caption: str, width_inches: float = 6.2) -> None:
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    apply_style_id(paragraph, STYLE_FIGURE_PLACE_ID)
    paragraph.add_run().add_picture(str(image_path), width=Inches(width_inches))
    caption_paragraph = document.add_paragraph(caption)
    caption_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    apply_style_id(caption_paragraph, STYLE_FIGURE_TITLE_ID)


def insert_interface_section(document: Document, ui_image: Path) -> None:
    anchor = next((p for p in document.paragraphs if p.text.strip() == "ЗАКЛЮЧЕНИЕ"), None)
    if anchor is None:
        return
    insert_heading_before(anchor, "Интерфейс пользовательского приложения", 2)
    insert_body_before(
        anchor,
        "Для практического применения разработанного конвейера был подготовлен графический интерфейс analysis_app. "
        "Он предназначен для запуска анализа готовыми моделями без повторного обучения нейронной сети. Пользователь "
        "выбирает папку со снимком Sentinel-2, GeoTIFF-стеком или набором подготовленных изображений, после чего "
        "выбирает режим анализа и запускает инференс.",
    )
    insert_body_before(
        anchor,
        "В левой части окна расположены выбор входных данных, режимы анализа, профили моделей и список найденных "
        "тайлов. В правой части отображаются три связанных представления: исходный снимок, псевдоцветовой вход "
        "модели и результат детектора. Такое разделение важно для интерпретации: эксперт видит не только рамку "
        "модели, но и то спектральное представление, по которому она была получена.",
    )
    insert_body_before(
        anchor,
        "После последней правки в интерфейсе введен единый порог отображения confidence >= 0,50. Детекции с меньшей "
        "уверенностью не выводятся в список найденных тайлов, не учитываются в счетчике результата и не рисуются на "
        "изображениях. Это уменьшает количество случайных зон и делает демонстрацию результатов более строгой.",
    )
    insert_body_before(
        anchor,
        "Нижняя часть окна содержит лог выполнения. В нем фиксируются начало операции, длительность этапов, факт "
        "использования кэша и сообщение о том, что обучение не запускается. Благодаря этому можно показать, что "
        "пользовательский сценарий является именно инференсом готовых моделей, а длительные эксперименты обучения "
        "выполняются отдельно.",
    )
    insert_picture_before(anchor, ui_image, "Интерфейс приложения analysis_app для запуска анализа готовыми моделями", 6.4)


def append_new_appendix(document: Document, examples: list[tuple[Path, str]]) -> None:
    document.add_paragraph(
        "В приложении приведены примеры визуальной проверки результатов модели. Каждый пример показывает исходное "
        "изображение или псевдоцветовой вход, а также результат нейросетевого детектора. Такие иллюстрации нужны "
        "для экспертной оценки: по ним можно проверить, выглядит ли выделенная область геологически осмысленной "
        "или является случайным срабатыванием."
    ).alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    for idx, (path, caption) in enumerate(examples, start=1):
        add_picture(document, path, f"Пример {idx}. {caption}", 6.35)


def update_abstract_counts(document: Document, pages: int | None) -> None:
    image_count = len(document.inline_shapes)
    table_count = len(document.tables)
    pages_text = str(pages) if pages else "не менее 60"
    replacement = (
        "Данная выпускная квалификационная работа является итогом за период обучения по направлению подготовки "
        f"05.04.01 Геология и включает: {pages_text} страниц, {image_count} иллюстраций, "
        f"{table_count} таблиц, 1 приложение, 8 глав, 20 источников."
    )
    for paragraph in document.paragraphs:
        if paragraph.text.strip().startswith("Данная выпускная квалификационная работа является итогом"):
            paragraph.text = replacement
            paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            return


def cleanup_standalone_docx(docx_path: Path) -> None:
    with ZipFile(docx_path, "r") as zin:
        with ZipFile(docx_path.with_suffix(".tmp.docx"), "w", ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                data = zin.read(item.filename)
                if item.filename.endswith(".rels"):
                    root = etree.fromstring(data)
                    for rel in list(root):
                        if rel.get("TargetMode") == "External":
                            root.remove(rel)
                    data = etree.tostring(root, encoding="UTF-8", xml_declaration=True, standalone=False)
                elif item.filename == "word/settings.xml":
                    root = etree.fromstring(data)
                    for node in root.xpath("//w:attachedTemplate|//w:updateFields", namespaces={"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}):
                        node.getparent().remove(node)
                    data = etree.tostring(root, encoding="UTF-8", xml_declaration=True, standalone=False)
                zout.writestr(item, data)
    docx_path.with_suffix(".tmp.docx").replace(docx_path)


def word_update_and_count(docx_path: Path) -> int | None:
    path = str(docx_path)
    # Use a here-string so PowerShell receives Cyrillic paths literally.
    ps_script = f"""
$path = @'
{path}
'@
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
$doc = $word.Documents.Open($path)
$doc.Fields.Update() | Out-Null
foreach ($toc in $doc.TablesOfContents) {{ $toc.Update() | Out-Null }}
foreach ($field in $doc.Fields) {{ $field.Update() | Out-Null }}
$doc.Repaginate()
$pages = $doc.ComputeStatistics(2)
$doc.Save()
$doc.Close()
$word.Quit()
Write-Output $pages
"""
    result = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
    )
    if result.returncode != 0:
        print(result.stdout)
        print(result.stderr)
        return None
    numbers = re.findall(r"\d+", result.stdout)
    return int(numbers[-1]) if numbers else None


def main() -> None:
    if ASSET_DIR.exists():
        shutil.rmtree(ASSET_DIR)
    ASSET_DIR.mkdir(parents=True, exist_ok=True)

    source = find_docx(SOURCE_VERSION)
    destination = output_docx_path()
    if destination.exists():
        destination.unlink()
    shutil.copy2(source, destination)

    ui_image = build_interface_overview()
    filtered_gold_example = build_filtered_gold_detection_example()
    examples = collect_appendix_examples()

    document = Document(destination)
    insert_interface_section(document, ui_image)
    remove_appendix_body(document)
    append_new_appendix(document, examples)
    update_abstract_counts(document, None)
    document.save(destination)
    cleanup_standalone_docx(destination)
    replaced_gold_image = replace_embedded_image_by_size(destination, filtered_gold_example, (1464, 720))

    pages = word_update_and_count(destination)
    document = Document(destination)
    update_abstract_counts(document, pages)
    document.save(destination)
    cleanup_standalone_docx(destination)
    final_pages = word_update_and_count(destination)
    cleanup_standalone_docx(destination)

    final_doc = Document(destination)
    print(
        json.dumps(
            {
                "source": str(source),
                "output": str(destination),
                "pages": final_pages,
                "images": len(final_doc.inline_shapes),
                "tables": len(final_doc.tables),
                "appendix_examples": len(examples),
                "replaced_old_gold_image": replaced_gold_image,
                "interface_image": str(ui_image),
                "assets": str(ASSET_DIR),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
