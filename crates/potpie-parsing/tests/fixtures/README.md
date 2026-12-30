The Office, OpenDocument, and EPUB reference files come from the MIT-licensed AnyDoc test corpus at commit
`0a6a4fd29e5c0315972de348fa63de8e767f632e`, which produced the pinned AnyDoc
0.2.5 crate. The fixtures exercise text and structured content across
document formats, including relocated, strict, and linked PowerPoint decks.

[Source corpus](https://github.com/firecrawl/anydoc/tree/0a6a4fd29e5c0315972de348fa63de8e767f632e/tests/fixtures) · [AnyDoc license notice](../../../../potpie/parsing/THIRD_PARTY_NOTICES)

Potpie generated `digital.pdf`, `office.docx`, and `sparse.xlsx` using
the synthetic rotated-page, word processing, and sparse workbook builders in
[`test_documents.py`](../../../../potpie/parsing/tests/test_documents.py) for installed CLI acceptance.
