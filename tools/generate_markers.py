#!/usr/bin/env python3
"""Generate print-ready A4 vector PDF and SVGs for AprilTag 36h11 markers (IDs 0, 1, 2)."""

from pathlib import Path

MM_TO_PT = 72.0 / 25.4
PAGE_W_MM = 210.0
PAGE_H_MM = 297.0

CARD_W_MM = 200.0
TITLE_BAND_MM = 40.0
CARD_H_MM = 200.0 + TITLE_BAND_MM  # 240.0 mm (200x200 tag+quiet + 40 mm title band)
TAG_SIZE_MM = 160.0
QUIET_MM = (CARD_W_MM - TAG_SIZE_MM) / 2.0  # 20.0 mm
CELL_MM = TAG_SIZE_MM / 8.0  # 20.0 mm per cell (6x6 data + 1-cell border)

CARD_X0 = (PAGE_W_MM - CARD_W_MM) / 2.0  # 5.0 mm
CARD_Y0 = 15.0  # top margin to top trim line
CARD_X1 = CARD_X0 + CARD_W_MM  # 205.0 mm
CARD_Y1 = CARD_Y0 + CARD_H_MM  # 255.0 mm
CENTER_X = PAGE_W_MM / 2.0  # 105.0 mm

TAG_X0 = CARD_X0 + QUIET_MM  # 25.0 mm
TAG_Y0 = CARD_Y0 + QUIET_MM  # 35.0 mm (tag spans y=35..195; bottom quiet zone y=195..215)
TITLE_FONT_PT = 92.0  # cap height ~23.3 mm
TITLE_BASELINE_Y = 242.0  # caps top ~218.7 mm (23.7 mm below black tag), 13.0 mm above bottom cut line

# Official AprilRobotics/apriltag-imgs tag36h11 upright 8x8 grids ('#'=black, '.'=white)
# Verified 180-deg equivalent to OpenCV cv2.aruco.DICT_APRILTAG_36h11.
TAGS = [
    (
        0,
        "plastic",
        "PET",
        "PET (plastic)",
        [
            "########",
            "#..#.#.#",
            "##...#.#",
            "##..####",
            "#.#.####",
            "##.#..##",
            "####.###",
            "########",
        ],
    ),
    (
        1,
        "can",
        "CAN",
        "CAN",
        [
            "########",
            "#..#..##",
            "##.#...#",
            "#....###",
            "##..####",
            "#.#..#.#",
            "###.##.#",
            "########",
        ],
    ),
    (
        2,
        "general",
        "OTHER",
        "OTHER (general)",
        [
            "########",
            "#..#...#",
            "##.##.##",
            "#.######",
            "###.##.#",
            "####.###",
            "###...##",
            "########",
        ],
    ),
]

# Approximate Helvetica Type1 glyph widths (in 1/1000 em) for balanced centering.
_HELV_WIDTHS = {
    " ": 278, "!": 278, "\"": 355, "%": 889, "&": 667, "'": 191, "(": 333, ")": 333,
    "+": 584, ",": 278, "-": 333, ".": 278, "/": 278, ":": 278, ";": 278, "=": 584,
    "^": 469, "_": 556, "|": 260,
    "0": 556, "1": 556, "2": 556, "3": 556, "4": 556,
    "5": 556, "6": 556, "7": 556, "8": 556, "9": 556,
    "A": 667, "B": 667, "C": 722, "D": 722, "E": 667, "F": 611, "G": 778, "H": 722,
    "I": 278, "J": 500, "K": 667, "L": 556, "M": 833, "N": 722, "O": 778, "P": 667,
    "Q": 778, "R": 722, "S": 667, "T": 611, "U": 722, "V": 667, "W": 944, "X": 667,
    "Y": 667, "Z": 611,
    "a": 556, "b": 556, "c": 500, "d": 556, "e": 556, "f": 278, "g": 556, "h": 556,
    "i": 222, "j": 222, "k": 500, "l": 222, "m": 833, "n": 556, "o": 556, "p": 556,
    "q": 556, "r": 333, "s": 500, "t": 278, "u": 556, "v": 500, "w": 722, "x": 500,
    "y": 500, "z": 500,
}


# Official Adobe Helvetica-Bold AFM glyph widths (1/1000 em; '-' uses StandardEncoding /hyphen = 333).
_HELV_BOLD_WIDTHS = {
    " ": 278, "!": 333, "\"": 474, "%": 889, "&": 722, "'": 278, "(": 333, ")": 333,
    "+": 584, ",": 278, "-": 333, ".": 278, "/": 278, ":": 333, ";": 333, "=": 584,
    "^": 584, "_": 556, "|": 280,
    "0": 556, "1": 556, "2": 556, "3": 556, "4": 556,
    "5": 556, "6": 556, "7": 556, "8": 556, "9": 556,
    "A": 722, "B": 722, "C": 722, "D": 722, "E": 667, "F": 611, "G": 778, "H": 722,
    "I": 278, "J": 556, "K": 722, "L": 611, "M": 833, "N": 722, "O": 778, "P": 667,
    "Q": 778, "R": 722, "S": 667, "T": 611, "U": 722, "V": 667, "W": 944, "X": 667,
    "Y": 667, "Z": 611,
    "a": 556, "b": 611, "c": 556, "d": 611, "e": 556, "f": 333, "g": 611, "h": 611,
    "i": 278, "j": 278, "k": 556, "l": 278, "m": 889, "n": 611, "o": 611, "p": 611,
    "q": 611, "r": 389, "s": 556, "t": 333, "u": 611, "v": 556, "w": 778, "x": 556,
    "y": 556, "z": 500,
}


def text_width_pt(text: str, font_pt: float, bold: bool = False) -> float:
    widths = _HELV_BOLD_WIDTHS if bold else _HELV_WIDTHS
    units = sum(widths.get(ch, 556) for ch in text)
    return units * font_pt / 1000.0


def mm_from_pt(font_pt: float) -> float:
    return font_pt / MM_TO_PT


def pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def pt(mm: float) -> float:
    return mm * MM_TO_PT


def pdf_y(y_top_mm: float) -> float:
    return pt(PAGE_H_MM - y_top_mm)


def build_page_content(tag_id: int, title: str, meta_label: str, grid: list[str]) -> bytes:
    assert len(grid) == 8 and all(len(row) == 8 for row in grid)
    cmds: list[str] = []

    # Pure white card background (ensures clean 20.0 mm quiet zone + 40.0 mm title band).
    cmds.append("1 1 1 rg")
    cmds.append(f"{pt(CARD_X0):.4f} {pdf_y(CARD_Y1):.4f} {pt(CARD_W_MM):.4f} {pt(CARD_H_MM):.4f} re f")

    # Black 8x8 tag cells (each cell exactly 20.0 x 20.0 mm -> 160.0 x 160.0 mm).
    cmds.append("0 0 0 rg")
    for r, row in enumerate(grid):
        for c, ch in enumerate(row):
            if ch == "#":
                x = TAG_X0 + c * CELL_MM
                y_bot = TAG_Y0 + (r + 1) * CELL_MM
                cmds.append(f"{pt(x):.4f} {pdf_y(y_bot):.4f} {pt(CELL_MM):.4f} {pt(CELL_MM):.4f} re f")

    # Trim guide lines strictly ON the 200 x 240 mm card boundary (outside quiet zone).
    cmds.append("0.533 0.533 0.533 RG")
    cmds.append(f"{pt(0.25):.4f} w")
    cmds.append(f"[{pt(2.0):.4f} {pt(1.5):.4f}] 0 d")
    # Horizontal trim lines inset 10 mm from A4 edges to stay inside printer margins.
    cmds.append(f"{pt(10.0):.4f} {pdf_y(CARD_Y0):.4f} m {pt(200.0):.4f} {pdf_y(CARD_Y0):.4f} l S")
    cmds.append(f"{pt(10.0):.4f} {pdf_y(CARD_Y1):.4f} m {pt(200.0):.4f} {pdf_y(CARD_Y1):.4f} l S")
    # Vertical trim lines along x=5 mm and x=205 mm.
    cmds.append(f"{pt(CARD_X0):.4f} {pdf_y(CARD_Y0):.4f} m {pt(CARD_X0):.4f} {pdf_y(CARD_Y1):.4f} l S")
    cmds.append(f"{pt(CARD_X1):.4f} {pdf_y(CARD_Y0):.4f} m {pt(CARD_X1):.4f} {pdf_y(CARD_Y1):.4f} l S")
    cmds.append("[] 0 d")

    # Center alignment ticks strictly outside the 200 x 240 mm card.
    cmds.append("0 0 0 RG")
    cmds.append(f"{pt(0.3):.4f} w")
    cmds.append(f"{pt(CENTER_X):.4f} {pdf_y(CARD_Y0 - 4.0):.4f} m {pt(CENTER_X):.4f} {pdf_y(CARD_Y0):.4f} l S")
    cmds.append(f"{pt(CENTER_X):.4f} {pdf_y(CARD_Y1):.4f} m {pt(CENTER_X):.4f} {pdf_y(CARD_Y1 + 4.0):.4f} l S")

    def add_centered_text(text: str, y_top_mm: float, font_pt: float, bold: bool = False) -> None:
        font_name = "/F2" if bold else "/F1"
        x_pt = pt(CENTER_X) - text_width_pt(text, font_pt, bold=bold) / 2.0
        y_pt = pdf_y(y_top_mm)
        cmds.append(f"0 0 0 rg BT {font_name} {font_pt:.2f} Tf {x_pt:.4f} {y_pt:.4f} Td ({pdf_escape(text)}) Tj ET")

    def add_text_at(text: str, x_mm: float, y_top_mm: float, font_pt: float, bold: bool = False) -> None:
        font_name = "/F2" if bold else "/F1"
        x_pt = pt(x_mm) - text_width_pt(text, font_pt, bold=bold) / 2.0
        y_pt = pdf_y(y_top_mm)
        cmds.append(f"0 0 0 rg BT {font_name} {font_pt:.2f} Tf {x_pt:.4f} {y_pt:.4f} Td ({pdf_escape(text)}) Tj ET")

    # Large bold title inside trim card, strictly below 20.0 mm bottom quiet zone (y=195..215 mm).
    add_centered_text(title, TITLE_BASELINE_Y, TITLE_FONT_PT, bold=True)

    # Top orientation & center alignment instruction (above card).
    add_centered_text("^ TOP (RIM +20 mm above cut line) | CENTER x=105 mm ^", 9.0, 7.5, bold=False)

    # 100.0 mm scale verification bar (below cut line).
    bar_x0 = CENTER_X - 50.0  # 55.0 mm
    bar_x1 = CENTER_X + 50.0  # 155.0 mm
    bar_y = 268.5
    cmds.append("0 0 0 RG")
    cmds.append(f"{pt(0.45):.4f} w")
    cmds.append(f"{pt(bar_x0):.4f} {pdf_y(bar_y):.4f} m {pt(bar_x1):.4f} {pdf_y(bar_y):.4f} l S")
    for mm_off in range(0, 101, 10):
        tx = bar_x0 + mm_off
        is_major = mm_off in (0, 50, 100)
        tick_h = 3.5 if is_major else 2.2
        cmds.append(f"{pt(0.40 if is_major else 0.25):.4f} w")
        cmds.append(f"{pt(tx):.4f} {pdf_y(bar_y - tick_h):.4f} m {pt(tx):.4f} {pdf_y(bar_y):.4f} l S")
    add_text_at("0", bar_x0, 263.3, 7.0, bold=False)
    add_text_at("50 mm", bar_x0 + 50.0, 263.3, 7.0, bold=False)
    add_text_at("100.0 mm", bar_x1, 263.3, 7.0, bold=False)

    # Metadata & print/mount instructions (below scale bar).
    add_centered_text(f"AprilTag 36h11 | ID {tag_id} - {meta_label}", 274.2, 9.0, bold=True)
    add_centered_text(
        "tag_size (8x8 black square): 160.0 mm (20.0 mm/cell) | Trim card: 200 x 240 mm (Quiet zone: 20 mm)",
        278.7,
        7.5,
        bold=False,
    )
    add_centered_text(
        "PRINT AT 100% (ACTUAL SIZE) ON A4 - DO NOT FIT TO PAGE. Verify 100.0 mm bar & 160.0 mm square.",
        282.7,
        7.5,
        bold=False,
    )
    add_centered_text(
        "MOUNT: Center horizontally on 250 mm bin front; top cut line 20 mm below rim (tag center 120 mm below rim).",
        286.7,
        7.5,
        bold=False,
    )

    return ("\n".join(cmds) + "\n").encode("ascii")


def write_pdf(out_path: Path) -> None:
    objects: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    catalog_id = add_obj(b"")  # placeholder
    pages_id = add_obj(b"")    # placeholder
    font1_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    font2_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>")

    page_ids: list[int] = []
    media_box = f"[0 0 {pt(PAGE_W_MM):.4f} {pt(PAGE_H_MM):.4f}]"
    for tag_id, _slug, title, meta_label, grid in TAGS:
        stream = build_page_content(tag_id, title, meta_label, grid)
        content_obj = (
            f"<< /Length {len(stream)} >>\nstream\n".encode("ascii")
            + stream
            + b"endstream"
        )
        content_id = add_obj(content_obj)
        page_obj = (
            f"<< /Type /Page /Parent {pages_id} 0 R "
            f"/MediaBox {media_box} "
            f"/Resources << /Font << /F1 {font1_id} 0 R /F2 {font2_id} 0 R >> >> "
            f"/Contents {content_id} 0 R >>"
        ).encode("ascii")
        page_ids.append(add_obj(page_obj))

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[pages_id - 1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii")
    objects[catalog_id - 1] = f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode("ascii")

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for idx, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{idx} 0 obj\n".encode("ascii"))
        out.extend(body)
        out.extend(b"\nendobj\n")

    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("ascii")
    )
    out_path.write_bytes(bytes(out))


def xml_escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def write_svg(out_path: Path, tag_id: int, title: str, meta_label: str, grid: list[str]) -> None:
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{PAGE_W_MM}mm" height="{PAGE_H_MM}mm" '
        f'viewBox="0 0 {PAGE_W_MM} {PAGE_H_MM}">',
        f'  <rect x="0" y="0" width="{PAGE_W_MM}" height="{PAGE_H_MM}" fill="#ffffff"/>',
        f'  <!-- Trim card {CARD_W_MM} x {CARD_H_MM} mm (quiet zone {QUIET_MM} mm + title band {TITLE_BAND_MM} mm) -->',
        f'  <rect x="{CARD_X0}" y="{CARD_Y0}" width="{CARD_W_MM}" height="{CARD_H_MM}" fill="#ffffff"/>',
        '  <!-- AprilTag 36h11 8x8 black square (160.0 x 160.0 mm, 20.0 mm/cell) -->',
        '  <g fill="#000000">',
    ]
    for r, row in enumerate(grid):
        for c, ch in enumerate(row):
            if ch == "#":
                x = TAG_X0 + c * CELL_MM
                y = TAG_Y0 + r * CELL_MM
                lines.append(f'    <rect x="{x:.3f}" y="{y:.3f}" width="{CELL_MM:.3f}" height="{CELL_MM:.3f}"/>')
    lines.extend([
        "  </g>",
        '  <!-- Large bold title inside trim card, strictly below 20.0 mm bottom quiet zone -->',
        f'  <text x="{CENTER_X}" y="{TITLE_BASELINE_Y:.1f}" text-anchor="middle" '
        f'font-family="Helvetica, Arial, sans-serif" font-size="{mm_from_pt(TITLE_FONT_PT):.2f}" '
        f'font-weight="bold" fill="#000000">{xml_escape(title)}</text>',
        '  <!-- Cut guides strictly on trim boundary -->',
        '  <g stroke="#888888" stroke-width="0.25" stroke-dasharray="2,1.5" fill="none">',
        f'    <line x1="10" y1="{CARD_Y0}" x2="200" y2="{CARD_Y0}"/>',
        f'    <line x1="10" y1="{CARD_Y1}" x2="200" y2="{CARD_Y1}"/>',
        f'    <line x1="{CARD_X0}" y1="{CARD_Y0}" x2="{CARD_X0}" y2="{CARD_Y1}"/>',
        f'    <line x1="{CARD_X1}" y1="{CARD_Y0}" x2="{CARD_X1}" y2="{CARD_Y1}"/>',
        "  </g>",
        '  <!-- Center alignment ticks outside quiet zone -->',
        '  <g stroke="#000000" stroke-width="0.3" fill="none">',
        f'    <line x1="{CENTER_X}" y1="{CARD_Y0 - 4.0}" x2="{CENTER_X}" y2="{CARD_Y0}"/>',
        f'    <line x1="{CENTER_X}" y1="{CARD_Y1}" x2="{CENTER_X}" y2="{CARD_Y1 + 4.0}"/>',
        "  </g>",
        f'  <text x="{CENTER_X}" y="9.0" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" '
        f'font-size="{mm_from_pt(7.5):.2f}" fill="#000000">^ TOP (RIM +20 mm above cut line) | CENTER x=105 mm ^</text>',
        '  <!-- 100.0 mm scale verification bar -->',
        '  <g stroke="#000000" fill="none">',
        f'    <line x1="{CENTER_X - 50.0}" y1="268.5" x2="{CENTER_X + 50.0}" y2="268.5" stroke-width="0.45"/>',
    ])
    for mm_off in range(0, 101, 10):
        tx = CENTER_X - 50.0 + mm_off
        is_major = mm_off in (0, 50, 100)
        tick_h = 3.5 if is_major else 2.2
        sw = "0.40" if is_major else "0.25"
        lines.append(f'    <line x1="{tx:.1f}" y1="{268.5 - tick_h:.1f}" x2="{tx:.1f}" y2="268.5" stroke-width="{sw}"/>')
    lines.extend([
        "  </g>",
        f'  <g font-family="Helvetica, Arial, sans-serif" font-size="{mm_from_pt(7.0):.2f}" text-anchor="middle" fill="#000000">',
        f'    <text x="{CENTER_X - 50.0}" y="263.3">0</text>',
        f'    <text x="{CENTER_X}" y="263.3">50 mm</text>',
        f'    <text x="{CENTER_X + 50.0}" y="263.3">100.0 mm</text>',
        "  </g>",
        '  <g font-family="Helvetica, Arial, sans-serif" text-anchor="middle" fill="#000000">',
        f'    <text x="{CENTER_X}" y="274.2" font-size="{mm_from_pt(9.0):.2f}" font-weight="bold">'
        f'{xml_escape(f"AprilTag 36h11 | ID {tag_id} - {meta_label}")}</text>',
        f'    <text x="{CENTER_X}" y="278.7" font-size="{mm_from_pt(7.5):.2f}">'
        'tag_size (8x8 black square): 160.0 mm (20.0 mm/cell) | Trim card: 200 x 240 mm (Quiet zone: 20 mm)</text>',
        f'    <text x="{CENTER_X}" y="282.7" font-size="{mm_from_pt(7.5):.2f}">'
        f'{xml_escape("PRINT AT 100% (ACTUAL SIZE) ON A4 - DO NOT FIT TO PAGE. Verify 100.0 mm bar & 160.0 mm square.")}</text>',
        f'    <text x="{CENTER_X}" y="286.7" font-size="{mm_from_pt(7.5):.2f}">'
        'MOUNT: Center horizontally on 250 mm bin front; top cut line 20 mm below rim (tag center 120 mm below rim).</text>',
        "  </g>",
        "</svg>",
        "",
    ])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    out_dir = repo_root / "assets" / "markers"
    out_dir.mkdir(parents=True, exist_ok=True)

    pdf_path = out_dir / "apriltag_36h11_id0_1_2_a4.pdf"
    write_pdf(pdf_path)
    print(f"Wrote {pdf_path}")

    for tag_id, slug, title, meta_label, grid in TAGS:
        svg_path = out_dir / f"apriltag_36h11_id{tag_id}_{slug}.svg"
        write_svg(svg_path, tag_id, title, meta_label, grid)
        print(f"Wrote {svg_path}")


if __name__ == "__main__":
    main()
