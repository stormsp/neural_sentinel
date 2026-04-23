# -*- coding: utf-8 -*-
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from lxml import etree


PROJECT_ROOT = Path(r"E:\Programming\Diplom")
WORD_DIR = PROJECT_ROOT / "Word"
SOURCE_VERSION = "ver.0.9"
OUTPUT_VERSION = "ver.0.10"
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
ATTACHED_TEMPLATE_REL = (
    "http://schemas.openxmlformats.org/officeDocument/2006/relationships/attachedTemplate"
)


def find_docx_by_marker(marker: str) -> Path:
    matches = [
        path
        for path in WORD_DIR.glob("*.docx")
        if marker in path.name and not path.name.startswith("~$")
    ]
    if not matches:
        raise FileNotFoundError(f"Не найден файл Word с маркером {marker!r}")
    return matches[0]


def remove_external_template_and_autoupdate(docx_path: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        with ZipFile(docx_path) as source_zip:
            source_zip.extractall(tmp_path)

        settings_path = tmp_path / "word" / "settings.xml"
        if settings_path.exists():
            settings = etree.fromstring(settings_path.read_bytes())
            for tag_name in ("attachedTemplate", "updateFields"):
                for node in settings.findall(f"{{{W_NS}}}{tag_name}"):
                    settings.remove(node)
            settings_path.write_bytes(
                etree.tostring(settings, xml_declaration=True, encoding="UTF-8", standalone="yes")
            )

        settings_rels_path = tmp_path / "word" / "_rels" / "settings.xml.rels"
        if settings_rels_path.exists():
            rels = etree.fromstring(settings_rels_path.read_bytes())
            for rel in list(rels):
                if rel.get("Type") == ATTACHED_TEMPLATE_REL:
                    rels.remove(rel)
            if len(rels):
                settings_rels_path.write_bytes(
                    etree.tostring(rels, xml_declaration=True, encoding="UTF-8", standalone="yes")
                )
            else:
                settings_rels_path.unlink()

        rebuilt_path = docx_path.with_suffix(".tmp.docx")
        with ZipFile(rebuilt_path, "w", ZIP_DEFLATED) as rebuilt_zip:
            for path in tmp_path.rglob("*"):
                if path.is_file():
                    rebuilt_zip.write(path, path.relative_to(tmp_path).as_posix())
        rebuilt_path.replace(docx_path)


def main() -> None:
    source_path = find_docx_by_marker(SOURCE_VERSION)
    output_path = WORD_DIR / source_path.name.replace(SOURCE_VERSION, OUTPUT_VERSION)
    shutil.copy2(source_path, output_path)
    remove_external_template_and_autoupdate(output_path)
    print(output_path)


if __name__ == "__main__":
    main()
