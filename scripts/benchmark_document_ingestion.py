"""Measure parse, stage, and lexical search against installed Potpie wheels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import resource
from statistics import median, quantiles
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from potpie_context_engine.adapters.outbound.resources.index.sqlite_fts import (
    SqliteFtsResourceIndex,
)
from potpie_context_engine.adapters.outbound.resources.local_resource_store import (
    LocalResourceStore,
)
from potpie_context_engine.core.ports.resource_store import format_resource_id
from potpie_parsing import parse_to_directory


def synthetic_pdf(pages: int) -> bytes:
    """A small, deterministic multi-page PDF with two sparse text columns."""
    content = b"\n".join(
        f"BT /F1 10 Tf {x} {710 - 38 * row} Td ({side} checklist item {row + 1} is ready.) Tj ET".encode()
        for x, side in ((50, "Intake"), (330, "Outlet"))
        for row in range(4)
    )
    children = " ".join(f"{5 + index} 0 R" for index in range(pages))
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Count {pages} /Kids [{children}] >>".encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(content), content),
    ]
    objects.extend(
        [
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 3 0 R >> >> /Contents 4 0 R >>"
        ]
        * pages
    )
    data = bytearray(b"%PDF-1.4\n")
    offsets = []
    for index, item in enumerate(objects, start=1):
        offsets.append(len(data))
        data.extend(f"{index} 0 obj\n".encode() + item + b"\nendobj\n")
    xref = len(data)
    data.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
    for offset in offsets:
        data.extend(f"{offset:010} 00000 n \n".encode())
    data.extend(
        f"trailer\n<< /Root 1 0 R /Size {len(objects) + 1} >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )
    return bytes(data)


def parse_samples(source: Path, root: Path, expected_chunks: int) -> tuple[float, Path]:
    samples = []
    for run in range(4):
        stage = root / f"{source.suffix[1:]}-{run}"
        start = perf_counter()
        receipt = parse_to_directory(source, stage)
        samples.append(perf_counter() - start)
        if receipt.chunks != expected_chunks:
            raise RuntimeError(f"{source.name} produced {receipt.chunks} chunks")
    return round(median(samples[1:]) * 1000, 3), stage


def lexical_search(stage: Path, home: Path) -> dict[str, float]:
    store = LocalResourceStore(home=home)
    manifest = store.import_dir(pot_id="benchmark", slug="runbook", source_dir=stage)
    ids = tuple(
        format_resource_id(
            manifest.doc, section.slug, ref.seq, revision=manifest.revision
        )
        for section in manifest.sections
        for ref in section.chunks
    )
    index = SqliteFtsResourceIndex(home=home)
    try:
        chunks = store.get_many(pot_id="benchmark", resource_ids=ids)
        index.index_document(pot_id="benchmark", manifest=manifest, chunks=chunks)
        index.close()
        index = SqliteFtsResourceIndex(home=home)
        samples = []
        for iteration in range(110):
            query = f"checkmark{iteration % 10}"
            start = perf_counter()
            result = index.search(pot_id="benchmark", query=query)
            samples.append(perf_counter() - start)
            if not result.hits or f"/{query}/" not in result.hits[0].resource_id:
                raise RuntimeError(f"Search failed to retrieve {query}")
        warm = samples[10:]
        return {
            "lexical_search_ms": round(median(warm) * 1000, 3),
            "lexical_search_p95_ms": round(
                quantiles(warm, n=20, method="inclusive")[-1] * 1000, 3
            ),
            "lexical_first_query_ms": round(samples[0] * 1000, 3),
        }
    finally:
        index.close()


def write_search_fixture(markdown: Path, sections: int) -> None:
    markdown.write_text(
        "".join(
            f"# checkmark{index}\n\nRecord the equipment condition.\n\n"
            for index in range(sections)
        ),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--search-sections", type=int, default=500)
    args = parser.parse_args()
    if args.search_sections < 10:
        parser.error("--search-sections must be at least 10")
    with TemporaryDirectory(prefix="potpie-doc-bench-") as temporary:
        root = Path(temporary)
        markdown = root / "runbook.md"
        write_search_fixture(markdown, 500)
        pdf = root / "columns.pdf"
        pdf.write_bytes(synthetic_pdf(120))
        markdown_ms, stage = parse_samples(markdown, root, 500)
        pdf_ms, _ = parse_samples(pdf, root, 120)
        if args.search_sections != 500:
            write_search_fixture(markdown, args.search_sections)
            stage = root / "search-stage"
            receipt = parse_to_directory(markdown, stage)
            if receipt.chunks != args.search_sections:
                raise RuntimeError(f"Search corpus produced {receipt.chunks} chunks")
        search_metrics = lexical_search(stage, root / "engine")
    # ru_maxrss is in bytes on macOS and KiB on Linux.
    units = 1024**2 if sys.platform == "darwin" else 1024
    peak_mib = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / units, 2)
    metrics = {
        "markdown_ms": markdown_ms,
        "sparse_pdf_ms": pdf_ms,
        **search_metrics,
        "process_peak_rss_mib": peak_mib,
    }
    # Leave headroom for shared CI hosts while catching large regressions.
    limits = {
        "markdown_ms": 1200,
        "sparse_pdf_ms": 800,
        "lexical_search_ms": 10,
        "lexical_search_p95_ms": 25,
        "lexical_first_query_ms": 200,
        "process_peak_rss_mib": 256,
    }
    report = (
        json.dumps(
            {
                "search_corpus_chunks": args.search_sections,
                "metrics": metrics,
                "limits": limits,
            },
            indent=2,
        )
        + "\n"
    )
    args.output.write_text(report, encoding="utf-8")
    print(report, end="")
    exceeded = [name for name, value in metrics.items() if value > limits[name]]
    if exceeded:
        raise SystemExit(f"Ingestion benchmark limits exceeded: {', '.join(exceeded)}")


if __name__ == "__main__":
    main()
