"""Build sample_data/sample_cv.pdf from sample_data/sample_cv.txt.

The PDF is the fake CV used by the tests and the demo. This script writes a
minimal PDF by hand (built-in Helvetica font, one text line per source line),
so it needs no extra library. Run it again only after changing sample_cv.txt:

    python scripts/make_sample_cv.py
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "sample_data" / "sample_cv.txt"
TARGET = ROOT / "sample_data" / "sample_cv.pdf"

PAGE_WIDTH, PAGE_HEIGHT = 595, 842  # A4, in points (1/72 inch)
MARGIN = 50
FONT_SIZE = 10
LEADING = 14  # vertical distance between lines
LINES_PER_PAGE = (PAGE_HEIGHT - 2 * MARGIN) // LEADING
MAX_LINE_LENGTH = 95  # longer lines would run off the page (no word wrap)


def escape(text: str) -> str:
    """Escape the characters that have a special meaning inside a PDF string."""
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def page_content(lines: list[str]) -> bytes:
    """The drawing commands for one page: write each line, then move down."""
    commands = ["BT", f"{LEADING} TL", f"{MARGIN} {PAGE_HEIGHT - MARGIN} Td"]
    for line in lines:
        # Section headings (all capitals) are bold (font F2); the rest is regular (F1).
        font = "F2" if line.isupper() else "F1"
        commands.append(f"/{font} {FONT_SIZE} Tf ({escape(line)}) Tj T*")
    commands.append("ET")
    return "\n".join(commands).encode("latin-1")


def build_pdf(lines: list[str]) -> bytes:
    """Return the bytes of a PDF that shows the given lines."""
    pages = [lines[i : i + LINES_PER_PAGE] for i in range(0, len(lines), LINES_PER_PAGE)]

    # A PDF is a list of numbered objects. Fixed ones: 1 catalog, 2 page list,
    # 3 and 4 fonts. Then each page needs two objects: the page and its content.
    objects: dict[int, bytes] = {
        1: b"<< /Type /Catalog /Pages 2 0 R >>",
        3: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        4: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>",
    }
    page_ids = []
    for index, page_lines in enumerate(pages):
        page_id, content_id = 5 + 2 * index, 6 + 2 * index
        stream = page_content(page_lines)
        objects[content_id] = b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream)
        objects[page_id] = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {PAGE_WIDTH} {PAGE_HEIGHT}] "
            f"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents {content_id} 0 R >>"
        ).encode()
        page_ids.append(page_id)
    kids = " ".join(f"{page_id} 0 R" for page_id in page_ids)
    objects[2] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode()

    # Write the objects, remembering where each one starts: the cross-reference
    # table (xref) at the end lists those byte offsets so readers can find them.
    pdf = bytearray(b"%PDF-1.4\n")
    offsets = {}
    for object_id in sorted(objects):
        offsets[object_id] = len(pdf)
        pdf += b"%d 0 obj\n%s\nendobj\n" % (object_id, objects[object_id])
    xref_start = len(pdf)
    size = max(objects) + 1
    pdf += b"xref\n0 %d\n0000000000 65535 f \n" % size
    for object_id in range(1, size):
        pdf += b"%010d 00000 n \n" % offsets[object_id]
    pdf += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (size, xref_start)
    return bytes(pdf)


def main() -> None:
    lines = SOURCE.read_text(encoding="utf-8").splitlines()
    too_long = [line for line in lines if len(line) > MAX_LINE_LENGTH]
    if too_long:
        raise SystemExit(f"Lines longer than {MAX_LINE_LENGTH} characters: {too_long}")
    TARGET.write_bytes(build_pdf(lines))
    print(f"Wrote {TARGET.relative_to(ROOT)} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
