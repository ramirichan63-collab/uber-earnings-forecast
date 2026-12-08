
import io
import re

import pymupdf

try:
    import pytesseract
    from PIL import Image
except ImportError:                                        
    pytesseract = None
    Image = None

from trips import L1_RE, L2_RE, PERIOD_RE, EARNINGS_RE, _classify, _h24, _minutes, _money, MON

AMOUNT_RE = re.compile(r"-?CA\$\s?[\d,]+\.\d{2}")
OCR_DPI = 200
                                                                     
                                                                 
OCR_CONFIG = "--psm 6"


def _mon(name):
    return MON.get(name.strip().title())


def _normalize_ocr_text(text: str) -> str:
    text = text.replace("CA§", "CA$")
    text = re.sub(r"CA\$\s?(\d{1,3}) (\d{3}\.\d{2})", r"CA$\1,\2", text)
    text = re.sub(r"CA\$(\d{1,3})\.(\d{3}\.\d{2})", r"CA$\1,\2", text)
    text = re.sub(r",(\d{4})", r", \1", text)
    return text


                                                                  
                                               
                                                                  
                                           
PERIOD_OCR_RE = re.compile(
    r"(\w{3}) (\d+), (\d{4})(?: \d+ ?[AP]M)?\s*[-–—]\s*"
    r"(\w{3}) (\d+), (\d{4})(?: \d+ ?[AP]M)?"
)


def tesseract_available() -> bool:
    if pytesseract is None:
        return False
    try:
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


def _require_tesseract():
    if not tesseract_available():
        raise RuntimeError(
            "Tesseract OCR is not available. Install the binary "
            "(Debian/Ubuntu: sudo apt install tesseract-ocr) and the "
            "Python package (pip install pytesseract). The text-layer "
            "parser in trips.py still works without it."
        )


def render_page(data: bytes, page_no: int = 0, dpi: int = OCR_DPI):
    doc = pymupdf.open(stream=data, filetype="pdf")
    page = doc[page_no]
    pix = page.get_pixmap(dpi=dpi)
    return Image.open(io.BytesIO(pix.tobytes("png")))


def ocr_page_text(data: bytes, page_no: int = 0, dpi: int = OCR_DPI) -> dict:
    _require_tesseract()
    image = render_page(data, page_no, dpi)
    text = pytesseract.image_to_string(image, config=OCR_CONFIG)
    data_out = pytesseract.image_to_data(
        image, config=OCR_CONFIG, output_type=pytesseract.Output.DICT)
    confs = [int(c) for c in data_out["conf"] if str(c).strip() != "-1"]
    return {
        "text": text,
        "mean_conf": sum(confs) / len(confs) if confs else 0.0,
        "n_words": len(confs),
    }


def ocr_lines(data: bytes, dpi: int = OCR_DPI) -> list:
    _require_tesseract()
    doc = pymupdf.open(stream=data, filetype="pdf")
    lines = []
    for pno in range(len(doc)):
        image = render_page(data, pno, dpi)
        d = pytesseract.image_to_data(
            image, config=OCR_CONFIG, output_type=pytesseract.Output.DICT)
        rows = []
        for i, word in enumerate(d["text"]):
            if not word or not str(word).strip():
                continue
            top = d["top"][i]
            row = next((r for r in rows if abs(r["top"] - top) < 12), None)
            if row is None:
                row = {"top": top, "items": []}
                rows.append(row)
            row["items"].append((d["left"][i], word))
        rows.sort(key=lambda r: r["top"])
        for row in rows:
            row["items"].sort(key=lambda it: it[0])
            line = " ".join(w for _x, w in row["items"])
            line = _normalize_ocr_text(line)
            line = line.replace("CA$ ", "CA$").replace("- CA$", "-CA$")
            line = re.sub(r"\s+", " ", line).strip()
            if line:
                lines.append(line)
    return lines


def ocr_statement(data: bytes, filename: str) -> dict:
    lines = ocr_lines(data)
    full = " ".join(lines)
    pm = PERIOD_RE.search(full) or PERIOD_OCR_RE.search(full)
    st = EARNINGS_RE.search(full)
    total = _money(st.group(1)) if st else 0.0
    rows = []
    week_start = week_end = None
    if pm:
        sy, ey = int(pm[3]), int(pm[6])
        sm, em = _mon(pm[1]), _mon(pm[4])
        if sm is None or em is None:
            year_of = None
        else:
            s0 = _minutes(sy, sm, int(pm[2]))
            e0 = _minutes(ey, em, int(pm[5]))
            from datetime import datetime as _dt, timezone as _tz
            week_start = _dt.fromtimestamp(s0 * 60, tz=_tz.utc)
            week_end = _dt.fromtimestamp(e0 * 60, tz=_tz.utc)

            def year_of(md: str) -> int:
                mo, d = md.split(" ")
                mm = _mon(mo)
                if mm is None:
                    return ey
                for y in (sy, ey):
                    t = _minutes(y, mm, int(d))
                    if s0 - 1440 <= t <= e0 + 1440:
                        return y
                return ey
    else:
        year_of = None
    for i, ln in enumerate(lines):
        m = L1_RE.match(ln)
        if not m:
            continue
        ev = _classify(m.group(2))
        if not ev:
            continue
        earn = _money(m.group(3).split(" ")[0])
        pr = ts = None
        m2 = L2_RE.match(lines[i + 1] if i + 1 < len(lines) else "")
        if m2 and year_of is not None:
            mo, d = m.group(1).split(" ")
            mm = _mon(mo)
            if mm is not None:
                pr = _minutes(year_of(m.group(1)), mm, int(d),
                              _h24(m2.group(1), m2.group(3)), int(m2.group(2)))
                if m2.group(4):
                    mo2, d2 = m2.group(4).split(" ")
                    mm2 = _mon(mo2)
                    if mm2 is not None:
                        ts = _minutes(year_of(m2.group(4)), mm2, int(d2),
                                      _h24(m2.group(5), m2.group(7)),
                                      int(m2.group(6)))
        rows.append({"ev": ev, "earn": earn, "pr": pr, "ts": ts})
    check_sum = sum(r["earn"] for r in rows)
    try:
        mean_conf = ocr_page_text(data, 0, OCR_DPI)["mean_conf"]
    except Exception:
        mean_conf = 0.0
    return {
        "file": filename,
        "label": pm.group(0) if pm else None,
        "week_start": week_start,
        "week_end": week_end,
        "total": total,
        "rows": rows,
        "check_sum": check_sum,
        "check_diff": check_sum - total,
        "check_ok": abs(check_sum - total) < 0.02,
        "n_lines": len(rows),
        "mean_conf": mean_conf,
    }


def compare_ocr_vs_text(text_parse: dict, ocr_parse: dict) -> dict:
    text_amounts = sorted(r["earn"] for r in text_parse["rows"])
    ocr_amounts = sorted(r["earn"] for r in ocr_parse["rows"])
    matched = 0
    remaining = list(ocr_amounts)
    for amount in text_amounts:
        if amount in remaining:
            remaining.remove(amount)
            matched += 1
    return {
        "file": text_parse["file"],
                                                                     
                                                                     
                               
        "period_match": (
            text_parse.get("week_start") is not None
            and ocr_parse.get("week_start") is not None
            and text_parse["week_start"].date()
            == ocr_parse["week_start"].date()
            and text_parse.get("week_end") is not None
            and ocr_parse.get("week_end") is not None
            and text_parse["week_end"].date()
            == ocr_parse["week_end"].date()
        ),
        "text_total": text_parse["total"],
        "ocr_total": ocr_parse["total"],
        "total_diff": ocr_parse["total"] - text_parse["total"],
        "total_match": abs(ocr_parse["total"] - text_parse["total"]) < 0.02,
        "text_rows": len(text_parse["rows"]),
        "ocr_rows": len(ocr_parse["rows"]),
        "amounts_matched": matched,
        "amounts_only_in_text": len(text_amounts) - matched,
        "amounts_only_in_ocr": len(remaining),
        "text_check_ok": text_parse["check_ok"],
        "ocr_check_ok": ocr_parse["check_ok"],
    }
