"""Extract full-resolution upright raster images from Orient, ME tax map PDFs."""
from __future__ import annotations
import os
import cv2
import numpy as np
import pymupdf
import config as C


def extract_all() -> None:
    os.makedirs(C.SHEETS_IMG_DIR, exist_ok=True)
    for s in C.ALL_SHEETS:
        pdf_path = os.path.join(C.RAW_DIR, C.SHEET_FILES[s])
        doc = pymupdf.open(pdf_path)
        page = doc[0]
        info = page.get_images(full=True)[0]
        base = doc.extract_image(info[0])
        arr = cv2.imdecode(np.frombuffer(base["image"], np.uint8), cv2.IMREAD_GRAYSCALE)
        if page.rotation == 270:
            arr = cv2.rotate(arr, cv2.ROTATE_90_COUNTERCLOCKWISE)
        elif page.rotation == 90:
            arr = cv2.rotate(arr, cv2.ROTATE_90_CLOCKWISE)
        elif page.rotation == 180:
            arr = cv2.rotate(arr, cv2.ROTATE_180)
        doc.close()

        raw_out = os.path.join(C.SHEETS_IMG_DIR, f"sheet_{s}.png")
        cv2.imwrite(raw_out, arr)
        if s == "01":
            b = np.where(arr < 246, 0, 255).astype(np.uint8)
        elif s == "02":
            b = np.where(arr < 240, 0, 255).astype(np.uint8)
        else:
            b = np.where(arr < 128, 0, 255).astype(np.uint8)
        cv2.imwrite(os.path.join(C.SHEETS_IMG_DIR, f"sheet_{s}_bin.png"), b)
        print(f"sheet_{s}: {arr.shape[1]}x{arr.shape[0]} ink={(b == 0).mean()*100:.2f}%")


if __name__ == "__main__":
    extract_all()
