"""Blade trail rendering: fade-out tail + inter-sample interpolation (M3).

The vision thread pushes one point per hand at ~30 Hz. The render loop runs
at 60 fps, so between two pushes the visible tip would stutter (a fast hand
moves ~50 px per 33 ms sample). BladeTrail keeps the pushed history for the
glowing tail (0.25 s lifetime, like the reference project) and extrapolates
a virtual tip from the last two samples so the blade tip glides at render rate.

Coordinates: game pixels. The window maps normalized vision coords once,
right after snapshot; nothing here knows about vision.
"""
from __future__ import annotations

import math

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPainter, QPen

TRAIL_LIFETIME = 0.25  # s — matches the reference project's KNIFE_TRAIL_LIFETIME
MAX_POINTS = 48  # hard cap; 0.25 s @30 Hz ≈ 8, cap is pure safety

# --- latency compensation -------------------------------------------------
# A published sample is already old when the renderer sees it: the frame was
# captured one exposure ago (60 ms in a dim room, where the external camera
# drops to ~16.7 fps), spent ~10 ms in the landmark model, then waited for the
# next render tick. Instead of showing the hand where it *was*, the tip is
# pushed forward by that measured lag, so the reticle and the blade sit where
# the hand is now. Over-guessing is worse than under-guessing, hence the caps.
PREDICT_LEAD_FRAC = 0.55  # lead ≈ this fraction of the measured sample interval
PREDICT_LEAD_BASE = 0.02  # s, plus a fixed floor for the pipeline itself
PREDICT_LEAD_MAX = 0.10  # s, cap: guessing further than this overshoots badly
PREDICT_MAX_AHEAD = 0.28  # s, never extrapolate further than this
PREDICT_MAX_SPEED = 6000.0  # px/s, rejects landmark teleport pairs


class BladeTrail:
    """One hand's trail: pushed samples + an extrapolated virtual tip."""

    def __init__(self, lifetime: float = TRAIL_LIFETIME) -> None:
        self._lifetime = lifetime
        # history of (x, y, t_perf)
        self._pts: list[tuple[float, float, float]] = []
        self._last: tuple[float, float, float] | None = None
        self._prev: tuple[float, float, float] | None = None

    # ---- input (vision rate ~30 Hz) ----

    def push(self, x: float, y: float, t: float) -> None:
        if self._last is not None and t <= self._last[2]:
            return  # out-of-order / duplicate sample: keep history monotonic
        self._prev = self._last
        self._last = (x, y, t)
        self._pts.append(self._last)
        if len(self._pts) > MAX_POINTS:
            del self._pts[: len(self._pts) - MAX_POINTS]

    # ---- rendering (game rate ~60 fps) ----

    def tip(self, now: float) -> tuple[float, float] | None:
        """Blade position the player means *now*, not where the sample says.

        Linear velocity from the last two samples, pushed ahead by the sample
        age plus a lead proportional to the sample interval (a 17 Hz camera
        needs a longer lead than a 30 Hz one), capped so a stopped hand never
        drifts away.
        """
        if self._last is None:
            return None
        lx, ly, lt = self._last
        vx, vy = self._velocity()
        if vx == 0.0 and vy == 0.0:
            return lx, ly
        ahead = min(max(now - lt, 0.0) + self._lead(), PREDICT_MAX_AHEAD)
        return lx + vx * ahead, ly + vy * ahead

    def _lead(self) -> float:
        if self._last is None or self._prev is None:
            return PREDICT_LEAD_BASE
        dt = self._last[2] - self._prev[2]
        return max(PREDICT_LEAD_BASE, min(PREDICT_LEAD_MAX, PREDICT_LEAD_FRAC * dt + PREDICT_LEAD_BASE))

    def _velocity(self) -> tuple[float, float]:
        if self._last is None or self._prev is None:
            return 0.0, 0.0
        lx, ly, lt = self._last
        px, py, pt = self._prev
        dt = lt - pt
        if dt <= 1e-6:
            return 0.0, 0.0
        vx, vy = (lx - px) / dt, (ly - py) / dt
        speed = math.hypot(vx, vy)
        if speed > PREDICT_MAX_SPEED:
            k = PREDICT_MAX_SPEED / speed
            vx, vy = vx * k, vy * k
        return vx, vy

    def fresh(self, now: float, max_age: float = 0.45) -> bool:
        """True when the newest sample is recent enough to still show a cursor."""
        return self._last is not None and (now - self._last[2]) <= max_age

    def draw(self, p: QPainter, now: float) -> None:
        self._prune(now)
        if len(self._pts) < 2:
            return
        pts = self._pts
        tip = self.tip(now)
        segs: list[tuple[float, float, float, float, float]] = []
        for i in range(len(pts) - 1):
            x0, y0, t0 = pts[i]
            x1, y1, t1 = pts[i + 1]
            if math.hypot(x1 - x0, y1 - y0) < 0.5:
                continue  # sample noise: skip zero-length hair
            segs.append((x0, y0, x1, y1, t1))
        if tip is not None:
            lx, ly, lt = self._last
            tx, ty = tip
            if math.hypot(tx - lx, ty - ly) >= 0.5:
                segs.append((lx, ly, tx, ty, now))

        for x0, y0, x1, y1, t_new in segs:
            newness = max(0.0, 1.0 - (now - t_new) / self._lifetime)
            w = 2.0 + 9.0 * newness
            # Soft glow, then the bright core. Round caps/joins are what make
            # consecutive segments read as one smooth stroke instead of a row
            # of rectangles (M5: butt caps looked chunky at 30 Hz sampling).
            glow = QPen(QColor(255, 190, 110, int(60 * newness)), w * 2.2)
            glow.setCapStyle(Qt.PenCapStyle.RoundCap)
            glow.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            p.setPen(glow)
            p.drawLine(int(x0), int(y0), int(x1), int(y1))
            core = QPen(QColor(255, 252, 240, int(235 * newness)), w)
            core.setCapStyle(Qt.PenCapStyle.RoundCap)
            core.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            p.setPen(core)
            p.drawLine(int(x0), int(y0), int(x1), int(y1))

    def _prune(self, now: float) -> None:
        while self._pts and now - self._pts[0][2] > self._lifetime:
            self._pts.pop(0)

    def collision_segments(
        self, now: float, window: float = 0.1
    ) -> list[tuple[float, float, float, float]]:
        """Recent blade pieces (x0, y0, x1, y1) for slicing tests.

        Uses only the last `window` seconds of samples plus the extrapolated
        tip segment, so a fast swipe stays 'live' for slicing briefly after
        the hand moved on.
        """
        pts = [p for p in self._pts if now - p[2] <= window]
        segs: list[tuple[float, float, float, float]] = []
        for a, b in zip(pts, pts[1:]):
            segs.append((a[0], a[1], b[0], b[1]))
        tip = self.tip(now)
        if pts and tip is not None:
            lx, ly, _lt = self._last
            tx, ty = tip
            segs.append((lx, ly, tx, ty))
        return segs

    def stats(self) -> dict:
        return {"points": len(self._pts), "active": self._last is not None}
