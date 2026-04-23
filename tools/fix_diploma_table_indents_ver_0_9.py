# -*- coding: utf-8 -*-
from __future__ import annotations

import shutil
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt


PROJECT_ROOT = Path(r"E:\Programming\Diplom")
WORD_DIR = PROJECT_ROOT / "Word"
SOURCE_VERSION = "ver.0.8"
OUTPUT_VERSION = "ver.0.9"


def find_docx_by_marker(marker: str) -> Path:
    matches = [
        path
        for path in WORD_DIR.glob("*.docx")
        if marker in path.name and not path.name.startswith("~$")
    ]
    if not matches:
        raise FileNotFoundError(f"Не найден файл Word с маркером {marker!r}")
    return matches[0]


def set_cell_width(cell, width_cm: float) -> None:
    width_twips = int(width_cm * 567)
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_w = tc_pr.find(qn("w:tcW"))
    if tc_w is None:
        tc_w = OxmlElement("w:tcW")
        tc_pr.append(tc_w)
    tc_w.set(qn("w:w"), str(width_twips))
    tc_w.set(qn("w:type"), "dxa")


def clear_cell_margins(cell) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = tc_pr.find(qn("w:tcMar"))
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for side in ("top", "left", "bottom", "right"):
        node = tc_mar.find(qn(f"w:{side}"))
        if node is None:
            node = OxmlElement(f"w:{side}")
            tc_mar.append(node)
        node.set(qn("w:w"), "60")
        node.set(qn("w:type"), "dxa")


def fix_paragraph(paragraph, is_header: bool = False) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER if is_header else WD_ALIGN_PARAGRAPH.LEFT
    fmt = paragraph.paragraph_format
    fmt.first_line_indent = Cm(0)
    fmt.left_indent = Cm(0)
    fmt.right_indent = Cm(0)
    fmt.space_before = Pt(0)
    fmt.space_after = Pt(0)
    fmt.line_spacing = 1.0

    p_pr = paragraph._p.get_or_add_pPr()
    ind = p_pr.find(qn("w:ind"))
    if ind is None:
        ind = OxmlElement("w:ind")
        p_pr.append(ind)
    ind.set(qn("w:left"), "0")
    ind.set(qn("w:right"), "0")
    ind.set(qn("w:firstLine"), "0")
    ind.set(qn("w:hanging"), "0")

    for run in paragraph.runs:
        run.font.name = "Times New Roman"
        run.font.size = Pt(12)
        run.bold = bool(is_header)


def fix_table(table, widths_cm: list[float] | None = None) -> None:
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    for row_index, row in enumerate(table.rows):
        for col_index, cell in enumerate(row.cells):
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            clear_cell_margins(cell)
            if widths_cm and col_index < len(widths_cm):
                set_cell_width(cell, widths_cm[col_index])
            for paragraph in cell.paragraphs:
                fix_paragraph(paragraph, is_header=(row_index == 0))


def main() -> None:
    source_path = find_docx_by_marker(SOURCE_VERSION)
    output_path = WORD_DIR / source_path.name.replace(SOURCE_VERSION, OUTPUT_VERSION)
    shutil.copy2(source_path, output_path)

    document = Document(output_path)
    for table_index, table in enumerate(document.tables):
        if table_index == 5:
            fix_table(table, widths_cm=[3.2, 1.0, 1.0, 1.0, 2.0, 1.7, 1.5, 4.2])
        elif table_index == 4:
            fix_table(table, widths_cm=[4.4, 1.1, 1.1, 1.1, 2.0, 1.8, 1.5])
        elif table_index in {3, 6}:
            fix_table(table, widths_cm=[4.0, 3.6, 2.4, 4.0])
        else:
            fix_table(table)

    document.save(output_path)
    print(output_path)


if __name__ == "__main__":
    main()
