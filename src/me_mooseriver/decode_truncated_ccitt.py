"""Recover intact CCITT Group 4 scanlines from Hamlin's server-truncated Moose River PDFs.

Both PDFs served by http://hamlinassociatesinc.com/MooseRiver/Maps/ end abruptly mid-stream:
- Missing endstream, 2 0 obj (Width), 3 0 obj (Height), 4 0 obj (Length), xref, trailer, %%EOF.
- Wrapping the raw stream in a minimal classic TIFF (Compression=4, K=-1) lets libtiff decode
  every intact scanline up to the byte-EOF truncation point.
"""
from __future__ import annotations
import io
import os
import struct
import warnings
import numpy as np
from PIL import Image, ImageFile
import config as C

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None
warnings.simplefilter("ignore")


def make_g4_tiff(stream: bytes, width: int, height: int) -> bytes:
    entries = [
        (256, 4, 1, width),            # ImageWidth
        (257, 4, 1, height),           # ImageLength
        (258, 3, 1, 1),                # BitsPerSample
        (259, 3, 1, 4),                # Compression = CCITT T.6 (Group 4)
        (262, 3, 1, 0),                # Photometric = WhiteIsZero
        (273, 4, 1, 8 + 2 + 12 * 8 + 4),  # StripOffsets
        (278, 4, 1, height),           # RowsPerStrip
        (279, 4, 1, len(stream)),      # StripByteCounts
    ]
    ifd = struct.pack("<2sHIH", b"II", 42, 8, len(entries))
    for tag, typ, cnt, val in entries:
        ifd += struct.pack("<HHII", tag, typ, cnt, val)
    return ifd + struct.pack("<I", 0) + stream


def recover_sheet(sheet: str) -> dict:
    C.ensure_dirs()
    meta = C.SHEETS[sheet]
    pdf_path = os.path.join(C.RAW_DIR, meta["pdf"])
    raw = open(pdf_path, "rb").read()
    marker = raw.find(b"stream\n")
    if marker == -1:
        raise RuntimeError(f"No stream marker in {pdf_path}")
    stream = raw[marker + 7 :]
    w = meta["recovered_width_px"]
    h_probe = meta["recovered_height_px"] + 500

    im = Image.open(io.BytesIO(make_g4_tiff(stream, w, h_probe)))
    im.load()
    arr = np.array(im, dtype=np.uint8)
    nonwhite = np.where((arr == 0).any(axis=1))[0]
    last_row = int(nonwhite[-1])
    cropped = im.crop((0, 0, w, last_row + 1))

    out_png = os.path.join(C.IMG_DIR, meta["recovered_image"])
    cropped.save(out_png)

    prev_w = 1800
    prev_h = int(round(prev_w * (last_row + 1) / w))
    prev = cropped.convert("L").resize((prev_w, prev_h), Image.Resampling.BOX)
    prev_png = os.path.join(C.QA_DIR, meta["preview_image"])
    prev.save(prev_png)

    return {
        "sheet": sheet,
        "pdf": meta["pdf"],
        "server_bytes": len(raw),
        "has_endstream": b"endstream" in raw,
        "has_trailer": b"trailer" in raw,
        "has_eof": b"%%EOF" in raw,
        "recovered_width_px": w,
        "recovered_height_px": last_row + 1,
        "out_png": out_png,
        "preview_png": prev_png,
    }


def main():
    for s in ("1", "2"):
        info = recover_sheet(s)
        print(info)


if __name__ == "__main__":
    main()
