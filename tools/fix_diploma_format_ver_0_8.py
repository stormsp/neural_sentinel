# -*- coding: utf-8 -*-
from __future__ import annotations

import re
import shutil
import tempfile
from copy import deepcopy
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from lxml import etree


PROJECT_ROOT = Path(r"E:\Programming\Diplom")
WORD_DIR = PROJECT_ROOT / "Word"
SOURCE_VERSION = "ver.0.7"
OUTPUT_VERSION = "ver.0.8"

STYLE_TABLE_TITLE_ID = "a0"
STYLE_FIGURE_TITLE_ID = "a1"
STYLE_FIGURE_PLACE_ID = "ac"
STYLE_TABLE_PLACE_ID = "ae"


def find_docx_by_marker(marker: str) -> Path:
    matches = [
        path
        for path in WORD_DIR.glob("*.docx")
        if marker in path.name and not path.name.startswith("~$")
    ]
    if not matches:
        raise FileNotFoundError(f"Не найден файл Word с маркером {marker!r}")
    return matches[0]


def find_template() -> Path:
    matches = [
        path
        for path in WORD_DIR.glob("*.docx")
        if "ver." not in path.name and not path.name.startswith("~$")
    ]
    if not matches:
        raise FileNotFoundError("Не найден исходный шаблон Word.")
    return matches[0]


def set_paragraph_style_id(paragraph, style_id: str) -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    p_style = p_pr.find(qn("w:pStyle"))
    if p_style is None:
        p_style = OxmlElement("w:pStyle")
        p_pr.insert(0, p_style)
    p_style.set(qn("w:val"), style_id)


def delete_paragraph(paragraph) -> None:
    element = paragraph._element
    parent = element.getparent()
    if parent is not None:
        parent.remove(element)


def delete_section_by_heading(document: Document, heading_text_part: str) -> None:
    paragraphs = list(document.paragraphs)
    start = None
    for index, paragraph in enumerate(paragraphs):
        if paragraph.style.name == "Heading 2" and heading_text_part in paragraph.text:
            start = index
            break
    if start is None:
        return

    end = len(paragraphs)
    for index in range(start + 1, len(paragraphs)):
        style_name = paragraphs[index].style.name
        if style_name in {"Heading 1", "Heading 2"}:
            end = index
            break

    for paragraph in paragraphs[start:end]:
        delete_paragraph(paragraph)


def strip_manual_heading_numbers(document: Document) -> None:
    for paragraph in document.paragraphs:
        if paragraph.style.name == "Heading 1":
            paragraph.text = re.sub(r"^Глава\s+\d+\.\s*", "", paragraph.text).strip()
        elif paragraph.style.name == "Heading 2":
            paragraph.text = re.sub(r"^\d+\.\d+\s+", "", paragraph.text).strip()


def add_bookmark(paragraph, name: str, bookmark_id: int) -> None:
    start = OxmlElement("w:bookmarkStart")
    start.set(qn("w:id"), str(bookmark_id))
    start.set(qn("w:name"), name)

    end = OxmlElement("w:bookmarkEnd")
    end.set(qn("w:id"), str(bookmark_id))

    first_run_index = 0
    if paragraph._p.pPr is not None:
        first_run_index = 1
    paragraph._p.insert(first_run_index, start)
    paragraph._p.append(end)


def add_ref_field(paragraph, bookmark_name: str, display_text: str, switch: str = r"\w") -> None:
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    run._r.append(begin)

    run = paragraph.add_run()
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = f" REF {bookmark_name} {switch} \\h "
    run._r.append(instr)

    run = paragraph.add_run()
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    run._r.append(separate)

    paragraph.add_run(display_text)

    run = paragraph.add_run()
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.append(end)


def insert_paragraph_before(element, text: str, style_id: str, bookmark_name: str | None, bookmark_id: int | None):
    paragraph_element = OxmlElement("w:p")
    p_pr = OxmlElement("w:pPr")
    p_style = OxmlElement("w:pStyle")
    p_style.set(qn("w:val"), style_id)
    p_pr.append(p_style)
    paragraph_element.append(p_pr)

    run = OxmlElement("w:r")
    text_el = OxmlElement("w:t")
    text_el.text = text
    run.append(text_el)
    paragraph_element.append(run)

    element.addprevious(paragraph_element)

    class _ParagraphProxy:
        def __init__(self, p):
            self._p = p

    proxy = _ParagraphProxy(paragraph_element)
    if bookmark_name and bookmark_id is not None:
        add_bookmark(proxy, bookmark_name, bookmark_id)
    return paragraph_element


def add_table_titles(document: Document) -> None:
    table_titles = [
        ("Этапы разработанного программного конвейера", "tab_pipeline", 10),
        ("Группы признаков, используемые в признаковом пространстве", "tab_features", 11),
        ("Параметры формирования объединенной российской выборки", "tab_dataset", 12),
        ("Время нарезки тайлов при разных вариантах обработки", "tab_tiling_time_ch2", 13),
        ("Результаты основной YOLO-модели на тестовой выборке", "tab_yolo_metrics", 14),
        ("Сравнение моделей и ансамблевых режимов на тестовой выборке", "tab_model_comparison", 15),
        ("Оценка ускорения нарезки тайлов", "tab_tiling_time_ch3", 16),
    ]
    if len(document.tables) != len(table_titles):
        raise RuntimeError(f"Ожидалось {len(table_titles)} таблиц, найдено {len(document.tables)}.")

    for table, (title, bookmark, bookmark_id) in zip(document.tables, table_titles):
        insert_paragraph_before(table._tbl, title, STYLE_TABLE_TITLE_ID, bookmark, bookmark_id)


def append_reference_sentence(
    document: Document,
    text_fragment: str,
    prefix: str,
    bookmark_name: str,
    display_text: str,
) -> None:
    for paragraph in document.paragraphs:
        if text_fragment in paragraph.text:
            paragraph.add_run(" " + prefix)
            add_ref_field(paragraph, bookmark_name, display_text)
            paragraph.add_run(".")
            return


def fix_figure(document: Document) -> None:
    figure_caption = None
    for paragraph in document.paragraphs:
        if "Динамика обучения основной YOLO-модели" in paragraph.text:
            figure_caption = paragraph
            break
    if figure_caption is None:
        return

    figure_caption.text = "Динамика обучения основной YOLO-модели на объединенной российской выборке"
    set_paragraph_style_id(figure_caption, STYLE_FIGURE_TITLE_ID)
    add_bookmark(figure_caption, "fig_yolo_training", 20)

    body = figure_caption._p.getparent()
    caption_index = list(body).index(figure_caption._p)
    for element in reversed(list(body)[:caption_index]):
        if element.tag == qn("w:p") and element.xpath(".//w:drawing"):
            class _ParagraphProxy:
                def __init__(self, p):
                    self._p = p
            set_paragraph_style_id(_ParagraphProxy(element), STYLE_FIGURE_PLACE_ID)
            break

    append_reference_sentence(
        document,
        "На тестовой выборке основная модель показала",
        "Графики обучения нейросети показаны на ",
        "fig_yolo_training",
        "Рисунок 3.1",
    )


def add_table_references(document: Document) -> None:
    references = [
        (
            "Общая последовательность обработки включает",
            "Основные этапы конвейера представлены в ",
            "tab_pipeline",
            "Таблица 2.1",
        ),
        (
            "Дополнительно используется PCA",
            "Сводка групп признаков приведена в ",
            "tab_features",
            "Таблица 2.2",
        ),
        (
            "Для снижения дисбаланса классов",
            "Параметры выборки представлены в ",
            "tab_dataset",
            "Таблица 2.3",
        ),
        (
            "Для ускорения анализа добавлен постоянный кэш",
            "Оценка времени нарезки приведена в ",
            "tab_tiling_time_ch2",
            "Таблица 2.4",
        ),
        (
            "Соответствующие значения precision, recall и F1",
            "Итоговые показатели основной модели приведены в ",
            "tab_yolo_metrics",
            "Таблица 3.1",
        ),
        (
            "Для проверки устойчивости выбранного решения",
            "Результаты сравнения представлены в ",
            "tab_model_comparison",
            "Таблица 3.2",
        ),
        (
            "После оптимизации тайлы формируются напрямую",
            "Сравнение времени обработки приведено в ",
            "tab_tiling_time_ch3",
            "Таблица 3.3",
        ),
    ]
    for fragment, prefix, bookmark, display in references:
        append_reference_sentence(document, fragment, prefix, bookmark, display)


def add_update_fields_on_open(document: Document) -> None:
    settings = document.settings.element
    for existing in settings.findall(qn("w:updateFields")):
        settings.remove(existing)
    update_fields = OxmlElement("w:updateFields")
    update_fields.set(qn("w:val"), "true")
    settings.append(update_fields)


def copy_template_styles(template_path: Path, target_path: Path) -> None:
    style_ids = {
        STYLE_TABLE_TITLE_ID,
        STYLE_FIGURE_TITLE_ID,
        STYLE_FIGURE_PLACE_ID,
        STYLE_TABLE_PLACE_ID,
    }
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        with ZipFile(target_path) as target_zip:
            target_zip.extractall(tmp_path)

        with ZipFile(template_path) as template_zip:
            template_styles = etree.fromstring(template_zip.read("word/styles.xml"))

        target_styles_path = tmp_path / "word" / "styles.xml"
        target_styles = etree.fromstring(target_styles_path.read_bytes())

        for style_id in style_ids:
            existing = target_styles.xpath(f'//w:style[@w:styleId="{style_id}"]', namespaces=ns)
            for node in existing:
                node.getparent().remove(node)
            template_nodes = template_styles.xpath(f'//w:style[@w:styleId="{style_id}"]', namespaces=ns)
            if not template_nodes:
                raise RuntimeError(f"В шаблоне не найден стиль {style_id}.")
            target_styles.append(deepcopy(template_nodes[0]))

        target_styles_path.write_bytes(
            etree.tostring(target_styles, xml_declaration=True, encoding="UTF-8", standalone="yes")
        )

        rebuilt_path = target_path.with_suffix(".tmp.docx")
        with ZipFile(rebuilt_path, "w", ZIP_DEFLATED) as rebuilt:
            for path in tmp_path.rglob("*"):
                if path.is_file():
                    rebuilt.write(path, path.relative_to(tmp_path).as_posix())
        rebuilt_path.replace(target_path)


def main() -> None:
    source_path = find_docx_by_marker(SOURCE_VERSION)
    template_path = find_template()
    output_path = WORD_DIR / source_path.name.replace(SOURCE_VERSION, OUTPUT_VERSION)
    shutil.copy2(source_path, output_path)

    document = Document(output_path)
    strip_manual_heading_numbers(document)
    delete_section_by_heading(document, "Выводы по второй главе")
    delete_section_by_heading(document, "Выводы по третьей главе")
    add_table_titles(document)
    add_table_references(document)
    fix_figure(document)
    add_update_fields_on_open(document)
    document.save(output_path)

    copy_template_styles(template_path, output_path)
    print(output_path)


if __name__ == "__main__":
    main()
