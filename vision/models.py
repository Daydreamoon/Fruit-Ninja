"""Model files the vision thread needs, downloaded once into models/.

MediaPipe's Tasks API can take a path — but not a *Chinese* path: the C++ file
layer fails to open `D:\\数字图像处理\\...` (M0 report). Everything therefore
passes `model_asset_buffer=path.read_bytes()`, and this module exists so the two
extra models (hand landmarks, person mask) are ensured the same way the pose
model always was: cached in models/, downloaded from the official bucket on
first run.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

HAND_MODEL = "hand_landmarker.task"
SEG_MODEL = "selfie_segmenter.tflite"

_URLS = {
    HAND_MODEL: (
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/1/hand_landmarker.task",
    ),
    SEG_MODEL: (
        "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
        "selfie_segmenter/float16/1/selfie_segmenter.tflite",
    ),
}


def ensure_model(name: str, timeout: float = 30.0) -> Path:
    """Return models/<name>, downloading it on first use."""
    path = MODELS_DIR / name
    if path.exists() and path.stat().st_size > 0:
        return path
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    last: Exception | None = None
    for url in _URLS[name]:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "airfruit"})
            with urllib.request.urlopen(req, timeout=timeout) as fh:
                data = fh.read()
            if not data:
                raise OSError("empty body")
            path.write_bytes(data)
            return path
        except Exception as exc:  # noqa: BLE001 — try the next mirror
            last = exc
    raise RuntimeError(f"cannot download {name}: {last}")
