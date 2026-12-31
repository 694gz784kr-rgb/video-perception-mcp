"""Requested OCR languages reach Tesseract, so umlauts and accents are read as shown."""

from __future__ import annotations

import shutil
import subprocess

import cv2
import numpy as np
import pytest

from video_perception_mcp.analysis import ocr


def _installed_packs() -> set[str]:
    if not shutil.which("tesseract"):
        return set()
    res = subprocess.run(["tesseract", "--list-langs"], capture_output=True, text=True, timeout=30, check=False)
    return set(res.stdout.split())


needs_german = pytest.mark.skipif("deu" not in _installed_packs(), reason="Tesseract with German (deu) not installed")


def _text_image(text: str) -> np.ndarray:
    img = np.zeros((200, 900, 3), np.uint8)
    cv2.putText(img, text, (60, 120), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 3, cv2.LINE_AA)
    return img


@needs_german
def test_tesseract_reads_umlauts_when_german_is_requested():
    lines = ocr.TesseractOCR().recognize(_text_image("Größe prüfen"), ["de-DE"])
    assert [ln["text"] for ln in lines] == ["Größe prüfen"]


@pytest.mark.parametrize(("tags", "packs"), [
    (["de-DE"], "deu"),
    (["en-US", "de-DE"], "eng+deu"),
    (["zh-Hant"], "chi_tra"),
    (["zh-Hans-CN"], "chi_sim"),
    (["deu"], "deu"),  # Tesseract's own names work too
    (["de-DE", "de-AT"], "deu"),
])
def test_language_tags_become_tesseract_packs(tags, packs):
    assert ocr.tesseract_languages(tags) == packs


@pytest.mark.parametrize("tag", ["../../tmp/evil", "deu+eng", "-psm", ""])
def test_values_that_are_not_language_tags_are_refused(tag):
    with pytest.raises(ValueError, match="language"):
        ocr.tesseract_languages([tag])
