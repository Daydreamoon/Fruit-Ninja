"""Shared state between the vision thread and the render thread.

The vision thread writes, the render thread reads; a plain threading.Lock
guards everything — semantically the plan's QMutex, but stdlib Lock gives a
real context manager.

Everything spatial is stored NORMALIZED (0..1, already mirrored to the
player's view). The game window is 16:9 and the camera is 16:9, so the window
draws these straight onto game pixels — the camera image *is* the background,
which means the skeleton, the ghost and the blade all share one coordinate
space and never drift apart.

Three results travel together because they come from the same frame:
* hands  — MediaPipe hand landmarks (21 points per hand, five finger chains);
* mask   — person/background mask from the selfie segmenter (1 byte per cell);
* bg     — the camera frame itself, downscaled, the game's background.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass

PREVIEW_W, PREVIEW_H = 480, 270  # camera frame sent to the render thread
MASK_W, MASK_H = 320, 180  # person mask; the renderer only upscales it 4x


@dataclass
class BladePoint:
    x: float  # normalized 0..1, mirrored (player view)
    y: float
    visibility: float
    side: str = "right"  # "left" / "right": stable identity so trails don't swap


@dataclass
class HandFrame:
    """One detected hand: 21 landmarks, five fingers, index tip is the blade."""

    side: str
    score: float
    points: tuple[tuple[float, float], ...]  # 21x (x, y), normalized + mirrored


@dataclass(frozen=True)
class VisionFrame:
    """One immutable vision sample; replaced wholesale on every publish."""

    blades: tuple[BladePoint, ...] = ()
    hands: tuple[HandFrame, ...] = ()
    bg: bytes | None = None  # PREVIEW_W x PREVIEW_H BGR, 3 bytes/px
    mask: bytes | None = None  # MASK_W x MASK_H, 255 = person
    status: str = "init"
    infer_ms: float = 0.0
    hz: int = 0
    total: int = 0
    pub_t: float = 0.0  # perf_counter of the last publish (new-sample marker)


class SharedVisionState:
    """Latest vision results + rolling sample-rate stats, lock-guarded."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._frame = VisionFrame()
        self._samples: deque[float] = deque(maxlen=120)
        self.sample_count = 0

    @property
    def status(self) -> str:
        with self._lock:
            return self._frame.status

    def publish(
        self,
        blades: list[BladePoint],
        hands: list[HandFrame],
        bg: bytes | None,
        mask: bytes | None,
        infer_ms: float,
    ) -> None:
        with self._lock:
            now = time.perf_counter()
            self._samples.append(now)
            self.sample_count += 1
            self._frame = VisionFrame(
                blades=tuple(blades),
                hands=tuple(hands),
                bg=bg,
                mask=mask,
                status="ok",
                infer_ms=infer_ms,
                hz=len(self._samples),
                total=self.sample_count,
                pub_t=now,
            )

    def publish_status(self, status: str) -> None:
        with self._lock:
            self._frame = VisionFrame(
                blades=self._frame.blades,
                hands=self._frame.hands,
                bg=self._frame.bg,
                mask=self._frame.mask,
                status=status,
                infer_ms=self._frame.infer_ms,
                hz=self._frame.hz,
                total=self._frame.total,
                pub_t=self._frame.pub_t,
            )

    def snapshot(self) -> VisionFrame:
        with self._lock:
            now = time.perf_counter()
            while self._samples and now - self._samples[0] > 1.0:
                self._samples.popleft()
            frame = self._frame
            return VisionFrame(
                blades=frame.blades,
                hands=frame.hands,
                bg=frame.bg,
                mask=frame.mask,
                status=frame.status,
                infer_ms=frame.infer_ms,
                hz=len(self._samples),
                total=self.sample_count,
                pub_t=frame.pub_t,
            )
