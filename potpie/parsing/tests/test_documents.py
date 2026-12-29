"""Synthetic and pinned reference fixtures exercise the installed native parser offline."""

import ast
import json
import zlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from potpie_parsing import (
    ParsingError,
    document_formats,
    parse_path,
    parse_path_with_spans,
    parse_to_directory,
)

FIXTURES = (
    Path(__file__).parents[3] / "crates" / "potpie-parsing" / "tests" / "fixtures"
)

REL = "http://schemas.openxmlformats.org/package/2006/relationships"
OFFICE = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
CONTENT = "http://schemas.openxmlformats.org/package/2006/content-types"
WORD = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
SHEET = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
PRESENTATION = "http://schemas.openxmlformats.org/presentationml/2006/main"
DRAWING = "http://schemas.openxmlformats.org/drawingml/2006/main"


def staged(path):
    manifest = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    text = "\n".join(
        (path / section["slug"] / f"{chunk['seq']:04}.txt").read_text(encoding="utf-8")
        for section in manifest["sections"]
        for chunk in section["chunks"]
    )
    return manifest, text


def pdf_bytes(
    *,
    scanned=False,
    digital=True,
    rotate=False,
    digital_pages=1,
    page_content=None,
    page_tree_attributes="",
    blank_page=None,
):
    """Create a small PDF with real text and/or a full-page bitmap."""
    objects = []

    def add(data):
        objects.append(data.encode() if isinstance(data, str) else data)
        return len(objects)

    def stream(data, **_):
        return b"<< /Length %d >>\nstream\n" % len(data) + data + b"\nendstream"

    add("<< /Type /Catalog /Pages 2 0 R >>")
    add("")
    font = add("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    pages = []
    for page_number in range(1, digital_pages + 1) if digital else ():
        content = add(
            stream(
                page_content
                or (
                    b"BT /F1 14 Tf 42 720 Td "
                    b"(Rotation and incident recovery guide with keyword quartzrelay.) Tj "
                    + f"0 -22 Td (Review checklist {page_number} before deploying the service.) Tj ET".encode()
                )
            )
        )
        rotation = "/Rotate 90" if rotate else ""
        pages.append(
            add(
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] {rotation} "
                f"/Resources << /Font << /F1 {font} 0 R >> >> /Contents {content} 0 R >>"
            )
        )
    if blank_page is not None:
        if blank_page == "no-contents":
            contents = ""
        elif blank_page == "empty-array":
            contents = "/Contents []"
        elif blank_page == "compressed":
            compressed = zlib.compress(b" \r\n")
            content = add(
                b"<< /Length %d /Filter /FlateDecode >>\nstream\n" % len(compressed)
                + compressed
                + b"\nendstream"
            )
            contents = f"/Contents [{content} 0 R]"
        else:
            content = add(stream(b"" if blank_page == "empty-stream" else b" \r\n\t"))
            contents = f"/Contents {content} 0 R"
        pages.append(
            add(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] {contents} >>")
        )
    if scanned:
        image = zlib.compress(bytes([180]) * 256 * 256)
        bitmap = add(
            b"<< /Type /XObject /Subtype /Image /Width 256 /Height 256 "
            b"/ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode "
            b"/Length %d >>\nstream\n" % len(image) + image + b"\nendstream"
        )
        content = add(stream(b"q 612 0 0 792 0 0 cm /Im0 Do Q"))
        pages.append(
            add(
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /XObject << /Im0 {bitmap} 0 R >> >> /Contents {content} 0 R >>"
            )
        )
    children = " ".join(f"{page} 0 R" for page in pages)
    objects[1] = (
        f"<< /Type /Pages /Count {len(pages)} /Kids [{children}] {page_tree_attributes} >>"
    ).encode()
    buffer = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for index, obj in enumerate(objects, 1):
        offsets.append(len(buffer))
        buffer.extend(b"%d 0 obj\n" % index + obj + b"\nendobj\n")
    xref = len(buffer)
    buffer.extend(b"xref\n0 %d\n0000000000 65535 f \n" % len(offsets))
    for offset in offsets[1:]:
        buffer.extend(b"%010d 00000 n \n" % offset)
    buffer.extend(
        b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n"
        % (len(offsets), xref)
    )
    return bytes(buffer)


def package(path, main, media, parts):
    with ZipFile(path, "w", ZIP_DEFLATED) as archive:
        archive.writestr(
            "[Content_Types].xml",
            f'<Types xmlns="{CONTENT}"><Override PartName="/{main}" ContentType="{media}"/></Types>',
        )
        archive.writestr(
            "_rels/.rels",
            f'<Relationships xmlns="{REL}"><Relationship Id="id" Type="{OFFICE}/officeDocument" Target="{main}"/></Relationships>',
        )
        for name, body in parts.items():
            archive.writestr(name, body)


def test_formats_and_digital_pdf_page_citations(tmp_path):
    assert set(document_formats()) == {
        "markdown",
        "text",
        "html",
        "csv",
        "tsv",
        "jsonl",
        "pdf",
        "docx",
        "pptx",
        "xlsx",
        "epub",
        "odt",
        "ods",
        "odp",
        "doc",
        "ppt",
        "xls",
        "xlsb",
        "rtf",
    }
    source = tmp_path / "digital.pdf"
    source.write_bytes(pdf_bytes(rotate=True))
    out = tmp_path / "out"
    receipt = parse_to_directory(source, out)
    manifest, text = staged(out)

    assert receipt.skipped_pages == []
    assert "quartzrelay" in text
    assert {
        chunk["page"] for section in manifest["sections"] for chunk in section["chunks"]
    } == {1}
    assert all(
        "offset" not in chunk
        for section in manifest["sections"]
        for chunk in section["chunks"]
    )


@pytest.mark.parametrize("rotate", [False, True])
def test_pdf_preview_spans_preserve_page_geometry_and_v1_payload(tmp_path, rotate):
    source = tmp_path / "digital.pdf"
    source.write_bytes(pdf_bytes(rotate=rotate, digital_pages=2))
    preview = parse_path_with_spans(source)
    assert preview.to_import_files() == parse_path(source).to_import_files()
    assert "source_spans" not in preview.to_import_files()["meta.json"]
    for section in preview.to_dict()["sections"]:
        [chunk] = section["chunks"]
        spans = chunk["source_spans"]
        for span in spans:
            location = span["location"]
            assert location["kind"] == "pdf"
            assert location["page"] == chunk["page"]
            x0, y0, x1, y1 = location["bbox"]
            width, height = (792, 612) if rotate else (612, 792)
            assert 0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height
        mapped = [chunk["text"][span["start"] : span["end"]] for span in spans]
        assert any("quartzrelay" in text for text in mapped)
        assert any(f"checklist {chunk['page']}" in text for text in mapped)


@pytest.mark.parametrize("rotation", [0, 90, -90, 180])
def test_pdf_preview_omits_partially_clipped_runs(tmp_path, rotation):
    source = tmp_path / "cropped.pdf"
    source.write_bytes(
        pdf_bytes(
            page_tree_attributes=f"/CropBox [50 600 340 780] /Rotate {rotation}",
            page_content=(
                b"BT /F1 14 Tf 42 720 Td (Left clipped text.) Tj ET "
                b"BT /F1 14 Tf 180 720 Td (Fully visible text is here.) Tj ET "
                b"BT /F1 14 Tf 320 680 Td (Right clipped text.) Tj ET"
            ),
        )
    )
    preview = parse_path_with_spans(source)
    assert preview.to_import_files() == parse_path(source).to_import_files()
    chunks = [
        chunk
        for section in preview.to_dict()["sections"]
        for chunk in section["chunks"]
    ]
    text = " ".join(chunk["text"] for chunk in chunks)
    assert "Left clipped" in text and "Right clipped" in text
    mapped = []
    for chunk in chunks:
        for span in chunk.get("source_spans", []):
            x0, y0, x1, y1 = span["location"]["bbox"]
            width, height = (180, 290) if rotation % 180 else (290, 180)
            assert 0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height
            mapped.append(chunk["text"][span["start"] : span["end"]])
    assert mapped == ["Fully visible text is here."]


def test_pdf_preview_matches_padded_runs(tmp_path):
    source = tmp_path / "padded.pdf"
    source.write_bytes(
        pdf_bytes(page_content=b"BT /F1 12 Tf 42 720 Td (  Unique page text.  ) Tj ET")
    )
    preview = parse_path_with_spans(source)
    assert preview.to_import_files() == parse_path(source).to_import_files()
    [chunk] = preview.to_dict()["sections"][0]["chunks"]
    [span] = chunk["source_spans"]
    assert chunk["text"][span["start"] : span["end"]] == "Unique page text."
    assert span["location"]["page"] == 1


def test_pdf_preview_omits_ambiguous_repeated_runs(tmp_path):
    source = tmp_path / "duplicate.pdf"
    source.write_bytes(
        pdf_bytes(
            page_content=(
                b"BT /F1 12 Tf 42 720 Td (Identical line of text.) Tj "
                b"0 -22 Td (Identical line of text.) Tj "
                b"0 -22 Td (Unique check number.) Tj ET"
            )
        )
    )
    preview = parse_path_with_spans(source).to_dict()
    chunks = [chunk for section in preview["sections"] for chunk in section["chunks"]]
    assert sum(chunk["text"].count("Identical line") for chunk in chunks) == 2
    assert [
        chunk["text"][span["start"] : span["end"]]
        for chunk in chunks
        for span in chunk.get("source_spans", [])
    ] == ["Unique check number."]


def test_pdf_reads_two_prose_columns_in_order(tmp_path):
    left = [
        "Printing displays a message on the",
        "screen and lets readers check the value",
        "before running the whole example again.",
        "Input begins when the program asks the",
        "reader for a value and waits until the",
        "input stream has received enough data.",
        "Returning a value completes the work",
        "and lets the part that called this code",
        "continue using the returned result.",
        "Strings can hold a sequence of letters",
        "that the program sends to an output",
        "stream before the function returns.",
    ]
    right = [
        "A function groups a reusable operation",
        "so several parts of the program can",
        "run it using the same instructions.",
        "Parameters describe the values that",
        "the calling code can supply before the",
        "function starts running its statements.",
        "A call transfers control to the function",
        "and the caller waits until that operation",
        "has finished and sends back a result.",
        "Results can be used again by saving",
        "them in a variable before running",
        "another part of the program.",
    ]
    content = "\n".join(
        f"BT /F1 10 Tf {x} {720 - i * 15} Td ({line}) Tj ET"
        for x, column in ((55, left), (345, right))
        for i, line in enumerate(column)
    )
    source = tmp_path / "two-columns.pdf"
    source.write_bytes(pdf_bytes(page_content=content.encode("ascii")))
    output = tmp_path / "staged"

    parse_to_directory(source, output)
    manifest, text = staged(output)
    assert {
        chunk["page"] for section in manifest["sections"] for chunk in section["chunks"]
    } == {1}
    words = " ".join(text.split())
    positions = [words.index(line) for line in left + right]
    assert positions == sorted(positions)


def placed_pdf(items, *, graphics="", rotate=False):
    text = "\n".join(
        f"BT /F1 {size} Tf {x} {y} Td ({value}) Tj ET" for size, x, y, value in items
    )
    return pdf_bytes(page_content=f"{graphics}\n{text}".encode("ascii"), rotate=rotate)


@pytest.mark.parametrize(
    ("left_rows", "right_rows", "leading", "stagger", "row_major", "rotate"),
    [
        (2, 2, 38, 0, False, False),
        (3, 3, 16, 0, False, False),
        (4, 3, 24, 8, False, True),
        (4, 3, 24, 8, True, True),
        (4, 4, 38, 0, True, False),
    ],
)
def test_pdf_reads_sparse_columns_before_moving_to_next_column(
    tmp_path, left_rows, right_rows, leading, stagger, row_major, rotate
):
    left = [f"Left instruction {i + 1} ends here." for i in range(left_rows)]
    right = [f"Right instruction {i + 1} ends here." for i in range(right_rows)]
    items = [
        (10, x, 700 - offset - i * leading, value)
        for x, offset, column in ((50, 0, left), (270, stagger, right))
        for i, value in enumerate(column)
    ]
    if row_major:
        items.sort(key=lambda item: (-item[2], item[1]))
    source = tmp_path / "sparse-columns.pdf"
    source.write_bytes(placed_pdf(items, rotate=rotate))
    output = tmp_path / "out"
    receipt = parse_to_directory(source, output)
    manifest, text = staged(output)
    assert all(
        chunk["page"] == 1 for s in manifest["sections"] for chunk in s["chunks"]
    )
    assert receipt.chunks == 1
    phrases = " ".join(text.split())
    if row_major:
        # Interleaved source runs can be table rows even with uneven baselines.
        expected = [item[3] for item in items]
    else:
        expected = left + right
    offsets = [phrases.index(line) for line in expected]
    assert offsets == sorted(offsets)


def test_pdf_sparse_columns_keep_spanning_text_and_all_three_columns(tmp_path):
    title = "Maintenance handbook for the entire processing facility"
    footer = "Keep this record in the maintenance archive."
    columns = [
        [f"{name} checks are done daily.", f"{name} readings are written twice."]
        for name in ("Intake", "Outlet", "Coolant")
    ]
    items = (
        [(18, 35, 750, title)]
        + [
            (10, x, 690 - 34 * i, line)
            for x, column in zip((35, 225, 420), columns, strict=True)
            for i, line in enumerate(column)
        ]
        + [(8, 35, 95, footer)]
    )
    source = tmp_path / "three-columns.pdf"
    source.write_bytes(placed_pdf(items))
    output = tmp_path / "out"
    parse_to_directory(source, output)
    manifest, text = staged(output)
    assert [section["title"] for section in manifest["sections"]] == [
        f"Page 1 · {title}"
    ]
    phrases = " ".join(text.split())
    expected = [title, *(line for column in columns for line in column), footer]
    offsets = [phrases.index(line) for line in expected]
    assert offsets == sorted(offsets)


@pytest.mark.parametrize("column_major", [False, True])
def test_pdf_short_columns_require_independent_source_order(tmp_path, column_major):
    rows = [
        ("Intake checklist", "Outlet checklist"),
        ("Intake record", "Outlet record"),
    ]
    items = [
        (10, x, 710 - 38 * index, value)
        for index, row in enumerate(rows)
        for x, value in zip((50, 270), row, strict=True)
    ]
    expected = [value for row in rows for value in row]
    if column_major:
        items.sort(key=lambda item: (item[1], -item[2]))
        expected = [value for column in zip(*rows, strict=True) for value in column]
    source = tmp_path / "short-columns.pdf"
    source.write_bytes(placed_pdf(items))
    output = tmp_path / "out"
    receipt = parse_to_directory(source, output)
    _, text = staged(output)
    offsets = [text.index(value) for value in expected]
    assert offsets == sorted(offsets)
    if column_major:
        assert receipt.chunks == 1


@pytest.mark.parametrize(
    ("ruled", "value_offset"),
    [(True, 0), (False, 0), (False, 4), (False, 8), (False, 12)],
)
def test_pdf_keeps_rows_with_a_shared_label_and_value(tmp_path, ruled, value_offset):
    rows = [
        ("Product identifier", "Stock count"),
        (
            "The intake valve remains fully open.",
            "Pressure stays within the marked range.",
        ),
        (
            "The output valve must close completely.",
            "The gauge returns to its initial position.",
        ),
        (
            "The main pump operates continuously.",
            "The meter retains its previous setting.",
        ),
    ]
    row_spacing = 18 if ruled else 38
    items = [
        (10, x, 703 - row_spacing * index - offset, value)
        for index, row in enumerate(rows)
        for (x, offset), value in zip(((55, 0), (330, value_offset)), row, strict=True)
    ]
    grid = (
        "40 638 510 76 re S 310 638 m 310 714 l S "
        "40 692 m 550 692 l S 40 675 m 550 675 l S 40 656 m 550 656 l S"
        if ruled
        else ""
    )
    source = tmp_path / "table.pdf"
    source.write_bytes(placed_pdf(items, graphics=grid))
    output = tmp_path / "out"
    parse_to_directory(source, output)
    _, text = staged(output)
    offsets = [text.index(value) for row in rows for value in row]
    assert offsets == sorted(offsets)


def test_pdf_keeps_ruled_numeric_table_cells(tmp_path):
    rows = [("Product identifier", "Stock count"), ("Bolts", "12"), ("Screws", "31")]
    items = [
        (10, x, 710 - 28 * index, value)
        for index, row in enumerate(rows)
        for x, value in zip((55, 285), row, strict=True)
    ]
    grid = "40 630 500 92 re S 238 630 m 238 722 l S 40 692 m 540 692 l S 40 664 m 540 664 l S"
    source = tmp_path / "inventory.pdf"
    source.write_bytes(placed_pdf(items, graphics=grid))
    output = tmp_path / "out"
    parse_to_directory(source, output)
    _, text = staged(output)
    assert "|---|---|" in text
    assert "|Bolts|12|" in text
    assert "|Screws|31|" in text


def test_pdf_allows_a_bom_and_whitespace_before_the_header(tmp_path):
    source = tmp_path / "prefixed.pdf"
    source.write_bytes(b"\xef\xbb\xbf\r\n  " + pdf_bytes())
    output = tmp_path / "out"
    assert parse_to_directory(source, output).source_kind == "pdf"
    assert "quartzrelay" in staged(output)[1]


def test_pdf_refuses_oversized_page_tree_before_staging(tmp_path):
    source = tmp_path / "too-many-pages.pdf"
    source.write_bytes(pdf_bytes(digital_pages=2_001))
    output = tmp_path / "out"
    with pytest.raises(ParsingError) as error:
        parse_to_directory(source, output)
    assert error.value.code == "resource_document_too_large"
    assert not output.exists()


def test_mixed_and_scan_only_pdf(tmp_path):
    source = tmp_path / "mixed.pdf"
    source.write_bytes(pdf_bytes(scanned=True))
    out = tmp_path / "out"
    with pytest.raises(ParsingError) as error:
        parse_to_directory(source, out)
    assert error.value.code == "resource_document_degraded"
    assert error.value.skipped_pages == [2]
    assert not out.exists()

    receipt = parse_to_directory(source, out, allow_degraded=True)
    assert receipt.skipped_pages == [2]
    assert "quartzrelay" in staged(out)[1]
    assert [
        chunk["page"]
        for section in staged(out)[0]["sections"]
        for chunk in section["chunks"]
    ] == [1]

    source.write_bytes(pdf_bytes(scanned=True, digital=False))
    with pytest.raises(ParsingError) as error:
        parse_to_directory(source, tmp_path / "scan", allow_degraded=True)
    assert error.value.code == "resource_document_needs_ocr"
    assert error.value.skipped_pages == [1]
    assert not (tmp_path / "scan").exists()


@pytest.mark.parametrize(
    "blank_page",
    ["no-contents", "empty-stream", "empty-array", "compressed", "whitespace"],
)
def test_blank_pdf_page_does_not_require_ocr(tmp_path, blank_page):
    source = tmp_path / "separator.pdf"
    source.write_bytes(pdf_bytes(blank_page=blank_page))
    out = tmp_path / "out"

    receipt = parse_to_directory(source, out)

    assert receipt.skipped_pages == []
    manifest, text = staged(out)
    assert "quartzrelay" in text
    assert [c["page"] for s in manifest["sections"] for c in s["chunks"]] == [1]


def test_blank_pdf_page_does_not_hide_the_following_scan(tmp_path):
    source = tmp_path / "mixed.pdf"
    source.write_bytes(pdf_bytes(blank_page="no-contents", scanned=True))
    out = tmp_path / "out"

    with pytest.raises(ParsingError) as error:
        parse_to_directory(source, out)
    assert error.value.code == "resource_document_degraded"
    assert error.value.skipped_pages == [3]
    assert not out.exists()
    assert parse_to_directory(source, out, allow_degraded=True).skipped_pages == [3]


def test_docx_and_filename_conflict(tmp_path):
    source = tmp_path / "office.docx"
    main = "word/document.xml"
    media = "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"
    doc = f'<w:document xmlns:w="{WORD}"><w:body><w:p><w:r><w:t>Word handoff procedure</w:t></w:r></w:p></w:body></w:document>'
    package(source, main, media, {main: doc})
    assert parse_to_directory(source, tmp_path / "word").source_kind == "docx"
    assert "Word handoff procedure" in staged(tmp_path / "word")[1]
    wrong = tmp_path / "wrong.txt"
    wrong.write_bytes(source.read_bytes())
    with pytest.raises(ParsingError) as error:
        parse_to_directory(wrong, tmp_path / "wrong")
    assert error.value.code == "resource_format_conflict"


@pytest.mark.parametrize("extra_tab", [None, "chartsheet", "dialogsheet"])
def test_xlsx_preserves_original_sheet_rows_and_cached_values(tmp_path, extra_tab):
    source = tmp_path / "sparse.xlsx"
    main = "xl/workbook.xml"
    media = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"
    sheet_list = '<sheet name="Inventory" sheetId="2" r:id="rId2"/>'
    links = f'<Relationship Id="rId2" Type="{OFFICE}/worksheet" Target="worksheets/sheet1.xml"/>'
    parts = {}
    if extra_tab:
        sheet_list = '<sheet name="Overview" sheetId="1" r:id="rId1"/>' + sheet_list
        part = f"{extra_tab}s/sheet1.xml"
        links += (
            f'<Relationship Id="rId1" Type="{OFFICE}/{extra_tab}" Target="{part}"/>'
        )
        parts[f"xl/{part}"] = (
            f'<{extra_tab} xmlns="{SHEET}"><sheetViews/></{extra_tab}>'
        )
    workbook = f'<workbook xmlns="{SHEET}" xmlns:r="{OFFICE}"><sheets>{sheet_list}</sheets></workbook>'
    relationships = f'<Relationships xmlns="{REL}">{links}</Relationships>'
    worksheet = f'''
    <worksheet xmlns="{SHEET}"><sheetData>
      <row r="2"><c r="A2" t="inlineStr"><is><t>SKU</t></is></c><c r="XFD2" t="inlineStr"><is><t>Units</t></is></c></row>
      <row r="900000"><c r="A900000" t="inlineStr"><is><t>bolts 🙂</t></is></c><c r="B900000" t="str"><f>IF(FALSE,1,"")</f><v/></c><c r="XFD900000"><f>2+2</f><v>9</v></c></row>
    </sheetData></worksheet>'''
    package(
        source,
        main,
        media,
        {
            **parts,
            main: workbook,
            "xl/_rels/workbook.xml.rels": relationships,
            "xl/worksheets/sheet1.xml": worksheet,
        },
    )
    out = tmp_path / "sheet"
    assert parse_to_directory(source, out).source_kind == "xlsx"
    manifest, text = staged(out)
    [section] = manifest["sections"]
    assert section["slug"] == f"sheet-{2 if extra_tab else 1}-rows-2"
    assert section["title"] == "Inventory · rows 2–900000"
    assert "Row 900000 · A=bolts" in text
    assert "XFD=9" in text
    assert "2+2" not in text
    preview = parse_path_with_spans(source)
    assert preview.to_import_files() == parse_path(source).to_import_files()
    [chunk] = preview.to_dict()["sections"][0]["chunks"]
    cells = [
        (
            span["location"],
            chunk["text"][span["start"] : span["end"]],
        )
        for span in chunk["source_spans"]
    ]
    assert cells == [
        ({"kind": "cell", "sheet": "Inventory", "row": row, "column": col}, text)
        for row, col, text in [
            (2, 1, "SKU"),
            (2, 16384, "Units"),
            (900000, 1, "bolts 🙂"),
            (900000, 16384, "9"),
        ]
    ]


def test_xlsx_omits_ambiguous_duplicate_cell_coordinates(tmp_path):
    source = tmp_path / "duplicate.xlsx"
    duplicate = b'<c r="A2" t="inlineStr"><is><t>Second value</t></is></c>'
    with ZipFile(FIXTURES / "sparse.xlsx") as original, ZipFile(source, "w") as archive:
        for name in original.namelist():
            content = original.read(name)
            if name == "xl/worksheets/sheet1.xml":
                content = content.replace(b"</row>", duplicate + b"</row>", 1)
            archive.writestr(name, content)

    preview = parse_path_with_spans(source)
    assert preview.to_import_files() == parse_path(source).to_import_files()
    [chunk] = preview.to_dict()["sections"][0]["chunks"]
    assert "A=SKU" in chunk["text"] and "A=Second value" in chunk["text"]
    cells = [
        (span["location"]["row"], span["location"]["column"])
        for span in chunk["source_spans"]
    ]
    assert cells == [(2, 16384), (900000, 1), (900000, 16384)]


@pytest.mark.parametrize(
    ("cell_type", "missing_cache"), [(b"", b""), (b"", b"<v/>"), (b' t="str"', b"")]
)
def test_xlsx_reports_formula_without_cached_result_before_staging(
    tmp_path, cell_type, missing_cache
):
    source = tmp_path / "inventory.xlsx"
    with ZipFile(FIXTURES / "sparse.xlsx") as original, ZipFile(source, "w") as archive:
        for name in original.namelist():
            content = original.read(name)
            if name == "xl/worksheets/sheet1.xml":
                content = content.replace(
                    b'<c r="XFD900000"><f>2+2</f><v>9</v>',
                    b'<c r="XFD900000"' + cell_type + b"><f>2+2</f>" + missing_cache,
                )
            archive.writestr(name, content)

    output = tmp_path / "staged"
    with pytest.raises(ParsingError) as error:
        parse_to_directory(source, output)
    assert error.value.code == "resource_xlsx_missing_formula_cache"
    assert "Inventory" in str(error.value) and "XFD900000" in str(error.value)
    assert not output.exists()


@pytest.mark.parametrize(("epoch", "serial"), [(0, 46358), (1, 44896)])
def test_xlsx_renders_dates_and_elapsed_time_preserving_row_labels(
    tmp_path, epoch, serial
):
    source = tmp_path / "schedule.xlsx"
    workbook = f'''<workbook xmlns="{SHEET}" xmlns:r="{OFFICE}">
      <workbookPr date1904="{epoch}"/>
      <sheets><sheet name="Schedule" sheetId="1" r:id="rId1"/></sheets>
    </workbook>'''
    relationships = f'''<Relationships xmlns="{REL}">
      <Relationship Id="rId1" Type="{OFFICE}/worksheet" Target="worksheets/sheet1.xml"/>
      <Relationship Id="rId2" Type="{OFFICE}/styles" Target="styles.xml"/>
    </Relationships>'''
    styles = f'''<styleSheet xmlns="{SHEET}">
      <numFmts count="2">
        <numFmt numFmtId="164" formatCode="h:mm:ss.000 &quot;day&quot;"/>
        <numFmt numFmtId="165" formatCode="mmm h:mm"/>
      </numFmts>
      <cellXfs count="7">
        <xf numFmtId="0"/><xf numFmtId="14"/><xf numFmtId="22"/><xf numFmtId="46"/>
        <xf numFmtId="19"/><xf numFmtId="164"/><xf numFmtId="165"/>
      </cellXfs>
    </styleSheet>'''
    date_time = serial + (15 * 3_600_000 + 30 * 60_000 + 125) / 86_400_000
    worksheet = f'''<worksheet xmlns="{SHEET}"><sheetData>
      <row r="1"><c r="A1" t="inlineStr"><is><t xml:space="preserve">   </t></is></c></row>
      <row r="2">
        <c r="A2" s="1"><v>{serial}</v></c><c r="B2" s="2"><v>{date_time}</v></c>
        <c r="C2" s="4"><v>{date_time}</v></c><c r="D2" s="5"><v>{date_time}</v></c>
        <c r="E2" s="4"><v>{serial}</v></c><c r="F2" s="6"><v>{date_time}</v></c>
      </row>
      <row r="4"><c r="A4" s="3"><v>2.125</v></c><c r="B4" s="3"><v>-0.0625</v></c></row>
      <row r="5"><c r="A5" s="1"><v>4000000</v></c><c r="B5"><v>0</v></c><c r="C5" t="b"><v>0</v></c></row>
    </sheetData></worksheet>'''
    package(
        source,
        "xl/workbook.xml",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml",
        {
            "xl/workbook.xml": workbook,
            "xl/_rels/workbook.xml.rels": relationships,
            "xl/styles.xml": styles,
            "xl/worksheets/sheet1.xml": worksheet,
        },
    )
    out = tmp_path / "schedule"
    parse_to_directory(source, out)
    manifest, text = staged(out)
    assert manifest["sections"][0]["title"] == "Schedule · rows 2–5"
    assert "Row 1" not in text
    assert "Row 2 · A=2026-12-02" in text
    assert "B=2026-12-02 15:30:00.125" in text
    assert "C=15:30:00.125" in text and "D=15:30:00.125" in text
    assert "E=00:00:00" in text and "F=2026-12-02 15:30:00.125" in text
    assert "Row 4 · A=51:00:00" in text
    assert "B=-01:30:00" in text
    assert "Row 5 · A=4000000" in text
    assert "B=0" in text and "C=false" in text


def test_xlsx_spans_follow_split_cell_values_and_skip_repeated_headers(tmp_path):
    source = tmp_path / "continuations.xlsx"
    main = "xl/workbook.xml"
    workbook = (
        f'<workbook xmlns="{SHEET}" xmlns:r="{OFFICE}"><sheets>'
        '<sheet name="Notes" sheetId="1" r:id="s"/></sheets></workbook>'
    )
    relationships = (
        f'<Relationships xmlns="{REL}"><Relationship Id="s" '
        f'Type="{OFFICE}/worksheet" Target="worksheets/sheet1.xml"/></Relationships>'
    )
    rows = ["Header", "x" * 3000, "y" * 1800, "🙂" * 9000]
    worksheet_rows = "".join(
        f'<row r="{row}"><c r="B{row}" t="inlineStr"><is><t>{value}</t></is></c></row>'
        for row, value in enumerate(rows, start=1)
    )
    package(
        source,
        main,
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml",
        {
            main: workbook,
            "xl/_rels/workbook.xml.rels": relationships,
            "xl/worksheets/sheet1.xml": (
                f'<worksheet xmlns="{SHEET}"><sheetData>{worksheet_rows}</sheetData></worksheet>'
            ),
        },
    )
    sections = parse_path_with_spans(source).to_dict()["sections"]
    assert "Header" in sections[1]["chunks"][0]["text"]
    values = {row: [] for row in range(1, len(rows) + 1)}
    for section in sections:
        for chunk in section["chunks"]:
            for span in chunk["source_spans"]:
                row = span["location"]["row"]
                assert span["location"] == {
                    "kind": "cell",
                    "sheet": "Notes",
                    "row": row,
                    "column": 2,
                }
                values[row].append(chunk["text"][span["start"] : span["end"]])
    assert len(values[4]) > 1
    assert ["".join(parts) for parts in values.values()] == rows


def test_html_hides_table_rows_and_preserves_code_line_breaks(tmp_path):
    source = tmp_path / "visibility.html"
    source.write_text(
        "<h1>Example</h1><pre><code>first<br><span hidden>concealed code</span>"
        "  second</code></pre><table><thead><tr><th>Name</th>"
        "<th hidden>Internal</th><th>Status</th></tr></thead><tbody hidden>"
        "<tr><td>concealed group</td><td></td><td>Old</td></tr></tbody><tbody>"
        '<tr aria-hidden="true"><td>concealed row</td><td>Old</td></tr>'
        "<tr><td>Current</td><td hidden>concealed cell</td><td>OK</td></tr>"
        "</tbody></table>",
        encoding="utf-8",
    )
    out = tmp_path / "out"
    parse_to_directory(source, out)
    _, text = staged(out)
    assert "```\nfirst\n  second\n```" in text
    assert "| Name |  | Status |\n| --- | --- | --- |\n| Current |  | OK |" in text
    assert "concealed" not in text and "Internal" not in text


@pytest.mark.parametrize(
    "deep_html",
    [
        "<pre>" + "<span>" * 130 + "text" + "</span>" * 130 + "</pre>",
        "<section>" * 125
        + "<table><tr><td>Value</td></tr></table>"
        + "</section>" * 125,
    ],
    ids=["preformatted-code", "table"],
)
def test_html_enforces_depth_in_code_and_tables(tmp_path, deep_html):
    source = tmp_path / "deep.html"
    source.write_text(deep_html, encoding="utf-8")
    out = tmp_path / "out"
    with pytest.raises(ParsingError) as error:
        parse_to_directory(source, out)
    assert error.value.code == "resource_document_too_large"
    assert not out.exists()


def test_html_structures_and_csv_continuations(tmp_path):
    html = tmp_path / "guide.html"
    html.write_text(
        "<nav>navigation only</nav><article><h1>Guide</h1><p>Body text.</p>"
        "<script>ignored analytics</script><table><tr><th>Key</th><th>Value</th></tr>"
        "<tr><td>Mode</td><td>Strict</td></tr></table></article>",
        encoding="utf-8",
    )
    out = tmp_path / "html"
    assert parse_to_directory(html, out).source_kind == "html"
    manifest, text = staged(out)
    assert manifest["sections"][0]["slug"] == "guide"
    assert "| Key | Value |" in text and "| Mode | Strict |" in text
    assert "navigation only" not in text and "ignored analytics" not in text

    csv = tmp_path / "rows.csv"
    csv.write_text('Key,Value\n\nsparse,"' + "🙂" * 9_000 + '"\n', encoding="utf-8")
    out = tmp_path / "csv"
    assert parse_to_directory(csv, out).source_kind == "csv"
    manifest, text = staged(out)
    assert text.count("🙂") == 9_000
    assert "row 3" in manifest["sections"][-1]["title"]
    assert all(
        len(file.read_text(encoding="utf-8")) <= 8000 for file in out.rglob("*.txt")
    )


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
def test_source_locations_with_different_line_endings(tmp_path, newline):
    markdown = tmp_path / "guide.md"
    markdown.write_bytes(
        newline.join(
            ("# First", "", "Known text.", "", "# Second", "", "Next topic.")
        ).encode("utf-8")
    )
    markdown_out = tmp_path / "markdown"
    parse_to_directory(markdown, markdown_out)
    manifest, _ = staged(markdown_out)
    assert manifest["sections"][1]["chunks"][0]["offset"] == 5

    spreadsheet = tmp_path / "rows.csv"
    spreadsheet.write_bytes(
        newline.join(("Key,Value", "", 'Alpha,"first', 'second"', "Beta,20")).encode(
            "utf-8"
        )
    )
    sheet_out = tmp_path / "csv"
    parse_to_directory(spreadsheet, sheet_out)
    manifest, text = staged(sheet_out)
    assert manifest["sections"][0]["title"] == "CSV · rows 1–5"
    assert "Row 3 · A=Alpha" in text
    assert "Row 5 · A=Beta" in text


def test_tsv_preserves_record_rows_and_sparse_columns(tmp_path):
    source = tmp_path / "values.TSV"
    source.write_bytes(
        b'\xef\xbb\xbfKey\tLabel\tCount\r\n\r\nAlpha\t"two\twords\r\non lines"\t12\r\nBeta\t\t13'
    )
    output = tmp_path / "stage"
    assert parse_to_directory(source, output).source_kind == "tsv"
    manifest, text = staged(output)
    assert manifest["sections"][0]["title"] == "TSV · rows 1–5"
    assert "Row 3 · A=Alpha  | B=two words on lines  | C=12" in text
    assert "Row 5 · A=Beta  | C=13" in text


@pytest.mark.parametrize("extension", ["jsonl", "ndjson"])
def test_jsonl_preserves_physical_rows_and_raw_values(tmp_path, extension):
    source = tmp_path / f"events.{extension}"
    source.write_bytes('\ufeff{"item":"café"}\r\n\r\n[1, "ready"]\r\nnull'.encode())
    output = tmp_path / "stage"
    assert parse_to_directory(source, output).source_kind == "jsonl"
    manifest, text = staged(output)
    assert manifest["sections"][0]["title"] == "JSONL · rows 1–4"
    assert text.splitlines() == [
        'Row 1 · {"item":"café"}',
        'Row 3 · [1, "ready"]',
        "Row 4 · null",
    ]


@pytest.mark.parametrize(
    "invalid", ['{"broken":}', "1 2", '"\\q"', "\u00a0null", "[1,]"]
)
def test_jsonl_rejects_invalid_rows_without_publishing(tmp_path, invalid):
    source = tmp_path / "events.jsonl"
    source.write_text(f'{{"valid":"record"}}\n{invalid}\n', encoding="utf-8")
    output = tmp_path / "stage"
    with pytest.raises(ParsingError) as error:
        parse_to_directory(source, output)
    assert error.value.code == "resource_document_invalid"
    assert not output.exists()


def test_jsonl_does_not_repeat_the_first_record_in_later_sections(tmp_path):
    source = tmp_path / "events.jsonl"
    rows = [{"id": number, "text": "é" * 250} for number in range(1, 60)]
    records = [json.dumps(row, ensure_ascii=False) for row in rows]
    source.write_text("\n".join(records), encoding="utf-8")
    output = tmp_path / "events"
    receipt = parse_to_directory(source, output)
    assert receipt.sections > 2
    _, text = staged(output)
    assert text.splitlines() == [
        f"Row {number} · {record}" for number, record in enumerate(records, start=1)
    ]


@pytest.mark.parametrize("extension", ["csv", "tsv", "jsonl"])
def test_long_record_keeps_search_terms_whole_at_chunk_boundaries(tmp_path, extension):
    source = tmp_path / f"long.{extension}"
    term = "uninterruptedidentifier"
    record = "é " * 1989 + term + " z" * 1400
    if extension == "jsonl":
        source.write_text(
            json.dumps({"text": record}, ensure_ascii=False), encoding="utf-8"
        )
    else:
        source.write_text(record, encoding="utf-8")
    preview = parse_path(source)
    [section] = preview.to_dict()["sections"]
    chunks = section["chunks"]
    assert len(chunks) == 2
    assert ["row 1" in chunk["label"] for chunk in chunks] == [True, True]
    assert all(len(chunk["text"]) <= 8000 for chunk in chunks)
    assert sum(term in chunk["text"] for chunk in chunks) == 1
    assert "".join(chunk["text"] for chunk in chunks).count(record) == 1


@pytest.mark.parametrize(("extension", "delimiter"), [("csv", ","), ("tsv", "\t")])
def test_delimited_import_refuses_a_missing_closing_quote(
    tmp_path, extension, delimiter
):
    source = tmp_path / f"guide.{extension}"
    source.write_text(
        f'Name{delimiter}Status\n"first\nsecond{delimiter}closed\n', encoding="utf-8"
    )
    output = tmp_path / "out"
    with pytest.raises(ParsingError) as error:
        parse_to_directory(source, output)
    assert error.value.code == "resource_document_invalid"
    assert not output.exists()
    source.write_text(
        f'Name{delimiter}Status\n"first ""quoted""\nsecond"{delimiter}closed',
        encoding="utf-8",
    )
    parse_to_directory(source, output)
    assert 'first "quoted" second' in staged(output)[1]


def test_long_markdown_fence_preserves_an_indented_literal_closer(tmp_path):
    source = tmp_path / "guide.md"
    source.write_text(
        "~~~text\n" + "body example\n" * 700 + "    ~~~\n", encoding="utf-8"
    )
    output = tmp_path / "out"
    assert parse_to_directory(source, output).chunks >= 2
    assert "\n    ~~~\n" in staged(output)[1]


def test_notion_table_cells_produce_searchable_text():
    from potpie_parsing import payload_sections

    payload = [
        {
            "type": "table",
            "table": {},
            "children": [
                {
                    "type": "table_row",
                    "table_row": {
                        "cells": [
                            [{"plain_text": "Deployment quota"}],
                            [],
                            [{"text": {"content": "350"}}],
                        ]
                    },
                },
            ],
        }
    ]
    [(_, text)] = payload_sections(
        json.dumps(payload).encode(), "application/vnd.notion.blocks+json", 1000, 1000
    )
    assert "Deployment quota |  | 350" in text


def test_bad_binary_and_ocr_only_image_return_stable_errors(tmp_path):
    source = tmp_path / "bad.pdf"
    source.write_bytes(b"%PDF-1.4\nnot valid")
    with pytest.raises(ParsingError) as error:
        parse_to_directory(source, tmp_path / "bad")
    assert error.value.code == "resource_document_invalid"

    source = tmp_path / "scan.png"
    source.write_bytes(b"\x89PNG\r\n\x1a\n")
    with pytest.raises(ParsingError) as error:
        parse_to_directory(source, tmp_path / "image")
    assert error.value.code == "resource_document_needs_ocr"


@pytest.mark.parametrize("inherited_formatting", [False, True])
def test_pptx_extracts_slide_text(tmp_path, inherited_formatting):
    source = tmp_path / "slides.pptx"
    main = "ppt/presentation.xml"
    media = "application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"
    default_style = (
        '<p:defaultTextStyle><a:lvl1pPr><a:buChar char="•"/>'
        '<a:defRPr b="1" i="1" strike="sngStrike"/>'
        "</a:lvl1pPr></p:defaultTextStyle>"
        if inherited_formatting
        else ""
    )
    presentation = (
        f'<p:presentation xmlns:p="{PRESENTATION}" xmlns:r="{OFFICE}" xmlns:a="{DRAWING}">'
        '<p:sldIdLst><p:sldId id="256" r:id="rId1"/></p:sldIdLst>'
        f"{default_style}</p:presentation>"
    )
    relationships = f'<Relationships xmlns="{REL}"><Relationship Id="rId1" Type="{OFFICE}/slide" Target="slides/slide1.xml"/></Relationships>'
    slide = f'''<p:sld xmlns:p="{PRESENTATION}" xmlns:a="{DRAWING}">
    <p:cSld><p:spTree><p:sp><p:nvSpPr><p:cNvPr id="1" name="Text"/>
    <p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:spPr/><p:txBody>
    <a:bodyPr/><a:lstStyle/><a:p><a:r><a:t>Incident response slide</a:t></a:r></a:p>
    </p:txBody></p:sp></p:spTree></p:cSld></p:sld>'''
    package(
        source,
        main,
        media,
        {
            main: presentation,
            "ppt/_rels/presentation.xml.rels": relationships,
            "ppt/slides/slide1.xml": slide,
        },
    )
    out = tmp_path / "powerpoint"
    assert parse_to_directory(source, out).source_kind == "pptx"
    assert "Incident response slide" in staged(out)[1]


def test_binding_model_and_plugin_staging(tmp_path, monkeypatch):
    from potpie_parsing import (
        ParsedDocument,
        _plugins,
        formats,
        parse_bytes,
        parse_bytes_to_directory,
        read_dir,
        register_parser,
    )

    class FixtureParser:
        name = "fixture-plugin"
        extensions = ("potpietest", "md")

        def parse(self, data, ref, options):
            return {"sections": [{"title": "Plugin content", "text": data.decode()}]}

    doc = parse_bytes("memory.md", b"# Heading\n\nNative bytes")
    assert isinstance(doc, ParsedDocument)
    assert doc.to_dict()["sections"][0]["chunks"][0]["text"].endswith("Native bytes")
    assert "heading/0000.txt" in doc.to_import_files()
    doc.write_dir(tmp_path / "model")
    assert staged(tmp_path / "model")[1].endswith("Native bytes")
    assert read_dir(tmp_path / "model").to_import_files() == doc.to_import_files()

    monkeypatch.setattr(_plugins, "_parsers", _plugins._parsers.copy())
    register_parser(FixtureParser())
    assert any(
        row.get("name") == "fixture-plugin" and row["origin"] == "python"
        for row in formats()
    )
    assert (
        parse_bytes_to_directory(
            "memory.md", b"# Heading\n\nNative parser", tmp_path / "builtin"
        ).source_kind
        == "markdown"
    )
    assert (
        parse_bytes_to_directory(
            "fixture.potpietest", b"Plugin text", tmp_path / "plugin"
        ).source_kind
        == "fixture-plugin"
    )
    assert staged(tmp_path / "plugin")[1] == "Plugin text"
    assert (
        parse_bytes("fixture.potpietest", b"Plugin text").source_kind
        == "fixture-plugin"
    )


@pytest.mark.parametrize(("scanned", "pages"), [(False, []), (True, [2])])
def test_plugin_preserves_chunks_and_skipped_pages_from_parsed_document(
    tmp_path, monkeypatch, scanned, pages
):
    from potpie_parsing import (
        _plugins,
        parse_bytes,
        parse_bytes_to_directory,
        read_dir,
        register_parser,
    )

    class PdfPlugin:
        name = "fixture-pdf-plugin"
        extensions = ("pdf",)

        def parse(self, data, ref, options):
            return _plugins._native.parse_bytes(
                ref, data, allow_degraded=options.allow_degraded
            )

    monkeypatch.setattr(_plugins, "_parsers", {})
    register_parser(PdfPlugin(), override=True)
    data = pdf_bytes(scanned=scanned)
    native = _plugins._native.parse_bytes("example.pdf", data, allow_degraded=scanned)
    output = tmp_path / "staged"
    if scanned:
        with pytest.raises(ParsingError) as error:
            parse_bytes_to_directory("example.pdf", data, output)
        assert error.value.code == "resource_document_degraded"
        assert error.value.skipped_pages == pages
        assert not output.exists()

    document = parse_bytes("example.pdf", data, allow_degraded=scanned)
    assert document.source_kind == "fixture-pdf-plugin"
    assert document.skipped_pages == document.to_dict()["skipped_pages"] == pages
    sections = native.to_dict()["sections"]
    assert sections[0]["slug"] == "page-1-body"
    assert sections[0]["chunks"][0]["page"] == 1
    assert document.to_dict()["sections"] == sections
    source_ref = "file:///fixture/example.pdf"
    receipt = parse_bytes_to_directory(
        "example.pdf",
        data,
        output,
        allow_degraded=scanned,
        reference_resolver=lambda _digest: source_ref,
    )
    stored = read_dir(output)
    assert receipt.skipped_pages == stored.skipped_pages == pages
    assert receipt.source_ref == stored.to_dict()["source_ref"] == source_ref
    assert stored.to_dict()["sections"] == sections
    manifest, _ = staged(output)
    assert manifest.get("skipped_pages", []) == pages


def test_cpp_outline_ranges_include_function_and_method_bodies(tmp_path):
    from potpie_parsing.workspace import outline

    source = tmp_path / "sample.cpp"
    source.write_text(
        "struct Valve {\n    int measure() const;\n};\n"
        "int sample() {\n    return 1;\n}\n"
        "int Valve::measure() const {\n    return sample();\n}\n",
        encoding="utf-8",
    )
    assert [
        (item.name, item.kind, item.line, item.end_line) for item in outline(source)
    ] == [
        ("Valve", "class", 1, 3),
        ("measure", "function", 2, 2),
        ("sample", "function", 4, 6),
        ("measure", "method", 7, 9),
    ]


def test_workspace_evidence_shares_nested_ignores_and_symbol_ranges(tmp_path):
    from potpie_parsing.workspace import (
        build_index,
        discover_documents,
        find_symbols,
        outline,
    )

    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / ".gitignore").write_text("ignored.*\n", encoding="utf-8")
    (nested / "ignored.md").write_text("ignored document", encoding="utf-8")
    (nested / "visible.md").write_text("# Visible", encoding="utf-8")
    (nested / "ignored.py").write_text("def hidden(): pass\n", encoding="utf-8")
    file = nested / "code.py"
    file.write_text("def rotate():\n    return 'quartzrelay'\n", encoding="utf-8")
    assert discover_documents(tmp_path, 10) == ["nested/visible.md"]
    (item,) = outline(file)
    assert (item.name, item.line, item.end_line) == ("rotate", 1, 2)
    assert [
        (item.name, item.path) for item in find_symbols(tmp_path, "rotate", 10)
    ] == [("rotate", "nested/code.py")]
    assert [
        hit.path for hit in build_index(str(tmp_path)).search_content("quartzrelay", 10)
    ] == ["nested/code.py"]
    assert build_index(str(tmp_path)).search_files("ignored", 10) == []


def test_workspace_discovery_reports_missing_roots(tmp_path):
    from potpie_parsing.workspace import discover_documents, find_symbols

    missing = tmp_path / "missing-workspace"
    with pytest.raises(ValueError, match="missing-workspace"):
        discover_documents(missing, 10)
    with pytest.raises(ValueError, match="missing-workspace"):
        find_symbols(missing, "run", 10)


def test_find_symbols_keeps_workspace_order_and_limit_across_many_files(tmp_path):
    from potpie_parsing.workspace import find_symbols

    # More files than are parsed at once, two matches in each, and a limit
    # that ends inside a file: the answer is the first matches in path order,
    # whichever files finished parsing first.
    for index in range(150):
        (tmp_path / f"m{index:03}.py").write_text(
            f"def first_probe_{index}(): pass\n\n"
            f"def other_{index}(): pass\n\n"
            f"def second_probe_{index}(): pass\n",
            encoding="utf-8",
        )
    in_order = [
        (f"m{index:03}.py", f"{position}_probe_{index}")
        for index in range(150)
        for position in ("first", "second")
    ]

    def found(limit: int) -> list[tuple[str, str]]:
        return [
            (item.path, item.name) for item in find_symbols(tmp_path, "PROBE", limit)
        ]

    assert found(201) == in_order[:201]
    assert found(1) == in_order[:1]
    assert found(1000) == in_order


def test_connector_payload_sections_preserve_budget_and_headings():
    from potpie_parsing import payload_sections

    notion = json.dumps(
        [
            {
                "type": "heading_1",
                "heading_1": {"rich_text": [{"plain_text": "Alpha"}]},
            },
            {
                "type": "paragraph",
                "paragraph": {"rich_text": [{"plain_text": "First passage"}]},
            },
            {"type": "heading_2", "heading_2": {"rich_text": [{"plain_text": "Beta"}]}},
            {
                "type": "paragraph",
                "paragraph": {"rich_text": [{"plain_text": "Second passage"}]},
            },
        ]
    ).encode()
    assert [
        title
        for title, _ in payload_sections(
            notion, "application/vnd.notion.blocks+json", 80, 30
        )
    ] == ["Alpha", "Beta"]
    sections = payload_sections(
        b"<h1>Handbook</h1><p>Rotate the key</p><h2>Escalation</h2><p>Contact support</p>",
        "application/vnd.confluence.storage+xml",
        40,
        24,
    )
    assert sections[0][0] == "Handbook"
    assert sum(len(body) for _, body in sections) <= 40


@pytest.mark.parametrize(
    ("filename", "kind", "expected"),
    [
        ("book.epub", "epub", "Fixture Book"),
        ("text.odt", "odt", "Style-bold paragraph"),
        ("sheet.ods", "ods", "15.5%"),
        ("pres.odp", "odp", "Deck Title Slide"),
        ("handmade-blockstyle.doc", "doc", "fn main()"),
        ("handmade-sparsenotes.ppt", "ppt", "Notes for the second slide"),
        ("sheet.xls", "xls", "15.5%"),
        ("handmade-sheet.xlsb", "xlsb", "wide merge"),
        ("text.rtf", "rtf", "Style-bold paragraph"),
    ],
)
def test_extended_formats_qualify_real_fixtures(tmp_path, filename, kind, expected):
    out = tmp_path / "staged"
    receipt = parse_to_directory(FIXTURES / filename, out)
    manifest, text = staged(out)
    assert receipt.source_kind == manifest["source_kind"] == kind
    assert expected in text
    assert receipt.chunks > 0


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("handmade-order.pptx", "Body after the title"),
        ("handmade-links.pptx", "Second slide content"),
        ("handmade-altpath.pptx", "Relocated deck title"),
        ("handmade-strict.pptx", "Strict body text"),
    ],
)
def test_presentation_uses_slide_positions_without_exposing_internal_markers(
    tmp_path, filename, expected
):
    out = tmp_path / "staged"
    parse_to_directory(FIXTURES / filename, out)
    manifest, text = staged(out)
    assert expected in text
    assert "PotpieSlideBoundary" not in text
    assert all(section["slug"].startswith("slide-") for section in manifest["sections"])
    assert all(
        chunk["label"].startswith("Slide ")
        for section in manifest["sections"]
        for chunk in section["chunks"]
    )
    if filename == "handmade-links.pptx":
        anchor = '<a id="slide-2"></a>'
        assert text.count(anchor) == 1
        found_jump_link = False
        for section in manifest["sections"]:
            for chunk in section["chunks"]:
                body = (out / section["slug"] / f"{chunk['seq']:04}.txt").read_text()
                if "Second slide content" in body:
                    assert chunk["label"].startswith("Slide 2 ·")
                    assert anchor in body
                if "Jump to the second slide" in body:
                    found_jump_link = True
                    assert chunk["label"].startswith("Slide 1 ·")
                    assert anchor not in body
        assert found_jump_link, "Expected a link to the second slide in the first slide"


def test_encrypted_opendocument_has_a_typed_error(tmp_path):
    with pytest.raises(ParsingError) as error:
        parse_to_directory(FIXTURES / "encrypted--errors.odt", tmp_path / "staged")
    assert error.value.code == "resource_document_encrypted"


def test_reference_resolver_failure_leaves_no_published_output(tmp_path):
    source = tmp_path / "guide.md"
    source.write_text("# Guide\n\nIncident policy", encoding="utf-8")

    def missing_origin(_digest):
        raise RuntimeError("Reference lookup failed")

    with pytest.raises(RuntimeError, match="Reference lookup failed"):
        parse_to_directory(source, tmp_path / "out", reference_resolver=missing_origin)
    assert list(tmp_path.iterdir()) == [source]


def test_staging_never_replaces_a_directory_created_while_parsing(tmp_path):
    source = tmp_path / "guide.md"
    source.write_text("# Guide\n\nIncident policy", encoding="utf-8")
    output = tmp_path / "out"

    def create_output(_digest):
        output.mkdir()
        (output / "winner.txt").write_text("Keep me", encoding="utf-8")

    with pytest.raises(ParsingError) as error:
        parse_to_directory(source, output, reference_resolver=create_output)
    assert error.value.code == "resource_output_exists"
    assert (output / "winner.txt").read_text(encoding="utf-8") == "Keep me"
    assert not (output / "meta.json").exists()
    assert not list(tmp_path.glob(".potpie-parse-*"))


@pytest.mark.parametrize(
    ("media_type", "source_kind", "data"),
    [
        (
            "application/vnd.confluence.storage+xml",
            "confluence",
            b"<p>Page update.</p>",
        ),
        ("Text/HTML; charset=utf-8", "html", b"<p>Page update.</p>"),
        (
            "application/vnd.notion.blocks+json",
            "notion",
            b'[{"type":"paragraph","paragraph":{"rich_text":[{"plain_text":"Page update."}]}}]',
        ),
    ],
)
def test_fetched_payload_uses_the_same_staged_model(media_type, source_kind, data):
    from potpie_parsing import parse_bytes

    origin = f"{source_kind}://page/42"
    parsed = parse_bytes(data, media_type=media_type, ref=origin)
    assert parsed.source_kind == source_kind
    manifest = json.loads(parsed.to_import_files()["meta.json"])
    assert manifest["source_ref"] == origin
    body = parsed.to_dict()["sections"][0]["chunks"][0]["text"]
    assert "Page update." in body


def test_installed_public_type_stubs_match_parser_and_workspace_modules():
    import potpie_parsing
    from potpie_parsing import workspace

    for module, stub in (
        (potpie_parsing, "__init__.pyi"),
        (workspace, "workspace.pyi"),
    ):
        path = Path(module.__file__).with_name(stub)
        api = ast.parse(path.read_text(encoding="utf-8"))
        for declaration in api.body:
            if isinstance(declaration, (ast.ClassDef, ast.FunctionDef)):
                actual = getattr(module, declaration.name)
                assert callable(actual), declaration.name
                if isinstance(declaration, ast.ClassDef):
                    for method in declaration.body:
                        if isinstance(method, ast.FunctionDef):
                            assert hasattr(actual, method.name), (
                                f"{declaration.name}.{method.name}"
                            )
