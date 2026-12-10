"""AirFruit game window: QTimer-driven 60fps rendering + AR vision layer.

The camera image IS the game background: the player appears in it as a
translucent ghost (person mask), their five fingers are drawn as glowing
chains, and the index fingertip is the blade. Render thread owns nothing
vision-related: every tick it snapshots the SharedVisionState written by the
vision thread and draws from it.
"""
from __future__ import annotations

import dataclasses
import math
import sys
import time

import numpy as np
from PySide6.QtCore import QRect, Qt, QTimer
from PySide6.QtGui import (
    QColor,
    QFont,
    QImage,
    QLinearGradient,
    QPainter,
    QPen,
    QPixmap,
    QRadialGradient,
)
from PySide6.QtWidgets import QWidget

from game.audio import AudioBank
from game.recorder import Recorder
from game.state import GameState
from game.trail import BladeTrail
from vision.shared import MASK_H, MASK_W, PREVIEW_H, PREVIEW_W, SharedVisionState, VisionFrame
from vision.thread import VisionThread

GAME_W, GAME_H = 1280, 720
DEMO_PUSH_PERIOD = 1.0 / 30.0  # trail demo feeds the trail at vision rate
DEMO_BLADE_SPEED = 4200.0  # px/s — fast enough to reach a falling fruit
HAND_LABELS = {"left": "左手", "right": "右手"}
HAND_MODE_LABELS = {
    "single": "单手（只出一把刀）",
    "both": "双手（两把刀）",
    "left": "只认左手",
    "right": "只认右手",
}
PRIMARY_VIS_MARGIN = 0.15  # a rival hand must be this much more visible to win
PRIMARY_SWITCH_S = 0.3  # ...and stay that way this long before the blade moves

# mediapipe hand topology: five finger chains plus the palm arches. The colour
# per finger mirrors the reference video: the index finger (the blade) is the
# one that glows brightest.
THUMB, INDEX, MIDDLE, RING, PINKY = (
    (255, 168, 68),
    (255, 242, 130),
    (120, 236, 172),
    (128, 190, 255),
    (216, 150, 255),
)
HAND_BONES = (
    (0, 1, THUMB), (1, 2, THUMB), (2, 3, THUMB), (3, 4, THUMB),
    (0, 5, INDEX), (5, 6, INDEX), (6, 7, INDEX), (7, 8, INDEX),
    (0, 9, MIDDLE), (9, 10, MIDDLE), (10, 11, MIDDLE), (11, 12, MIDDLE),
    (0, 13, RING), (13, 14, RING), (14, 15, RING), (15, 16, RING),
    (0, 17, PINKY), (17, 18, PINKY), (18, 19, PINKY), (19, 20, PINKY),
    (5, 9, (200, 200, 210)), (9, 13, (200, 200, 210)),
    (13, 17, (200, 200, 210)), (5, 17, (200, 200, 210)),
)
INDEX_TIP = 8


class GameWindow(QWidget):
    def __init__(
        self,
        use_synthetic: bool = False,
        camera_index: int = 0,
        audio: bool = True,
        record_path: str | None = None,
    ) -> None:
        super().__init__()
        self.setWindowTitle("AirFruit · 隔空切水果")
        self.setFixedSize(GAME_W, GAME_H)

        self._t0 = time.perf_counter()
        self._last_tick = self._t0
        self._tick_times: list[float] = []
        self._paint_times: list[float] = []
        self._pulse_t = 0.0  # dt-integrated idle animation
        self.hand_mode = "single"  # single | both | left | right (H / 1..4 keys)
        self._primary: str | None = None  # the hand holding the blade in single mode
        self._primary_rival: str | None = None
        self._rival_since = 0.0
        self.tick_count = 0
        self.paint_count = 0

        self._bg: QPixmap | None = None
        self._make_background()

        # --- vision layer ---
        self.vision_shared = SharedVisionState()
        self._vision = VisionThread(self.vision_shared, camera_index=camera_index, synthetic=use_synthetic)
        self._vis = VisionFrame()
        self._vision_started = False
        # camera frame + ghost layer, rebuilt only when a new vision sample lands
        self._bg_img: QImage | None = None
        self._ghost_img: QImage | None = None
        self._img_pub_t = -1.0

        # --- blade trails (M3) ---
        # keyed by side: a hand keeps its own trail even when the other one
        # leaves, so a single-hand player never inherits a stale second blade
        self._trails: dict[str, BladeTrail] = {"left": BladeTrail(), "right": BladeTrail()}
        self._last_pub_t = 0.0
        # synthetic vision sees no person, so the selftest feeds the trails a
        # scripted two-hand sweep instead — this exercises the M3 render path.
        self._trail_demo = use_synthetic
        self._demo_t = 0.0
        self._demo_acc = 0.0
        self._last_blade_t = 0.0  # for the "no hand detected" hint
        self._not_ready_since: float | None = None  # start-up clock for the hint
        # scripted hands chase fruit, so the synthetic selftest slices reliably
        self._demo_pos = {
            "left": (GAME_W * 0.42, GAME_H * 0.62),
            "right": (GAME_W * 0.58, GAME_H * 0.38),
        }

        # --- game state (M4) ---
        self.state = GameState()

        # --- polish layer (M5): procedural sound + optional MP4 capture ---
        self.audio = AudioBank(enabled=audio)
        self.recorder = Recorder(record_path) if record_path else None
        # offscreen scene buffer: painted once per frame, blitted to the window
        # and handed to the recorder as-is
        self._canvas = QImage(GAME_W, GAME_H, QImage.Format.Format_RGB32)

        self._timer = QTimer(self)
        self._timer.setInterval(16)  # ~60 Hz request
        self._timer.timeout.connect(self._tick)

    # ---- lifecycle ----

    def start(self) -> None:
        self._timer.start()
        self._vision.start()
        self._vision_started = True
        if self.recorder is not None:
            self.recorder.start((GAME_W, GAME_H))

    def shutdown(self) -> None:
        """Idempotent stop of both loops; safe from closeEvent and selftest."""
        if self._timer.isActive():
            self._timer.stop()
        if self._vision_started:
            self._vision.stop()
            self._vision_started = False
        if self.recorder is not None:
            self.recorder.stop()

    def closeEvent(self, event) -> None:  # noqa: N802
        self.shutdown()
        super().closeEvent(event)

    def keyPressEvent(self, event) -> None:  # noqa: N802
        """Hand-mode override: the automatic rules (raised + moving) cover the
        usual case, a key is the escape hatch when they guess wrong."""
        key = event.key()
        if key == Qt.Key.Key_H:
            self.hand_mode = "both" if self.hand_mode == "single" else "single"
        elif key == Qt.Key.Key_1:
            self.hand_mode = "single"
        elif key == Qt.Key.Key_2:
            self.hand_mode = "both"
        elif key == Qt.Key.Key_3:
            self.hand_mode = "left"
        elif key == Qt.Key.Key_4:
            self.hand_mode = "right"
        else:
            super().keyPressEvent(event)
            return
        print(f"[AirFruit] 用手模式：{HAND_MODE_LABELS[self.hand_mode]}", file=sys.stderr, flush=True)
        self.update()

    def _select_blades(self, blades, now: float):
        """Decide which detected hands get a blade.

        The default is ONE blade. A pose model asked for one person still puts
        a wrist on the arm it cannot see, and that estimate drifts around the
        frame -- which reads as "a second hand waving on its own" although only
        one hand is in front of the camera. So unless the player asks for two
        (key 2), only the most confident hand is used, and it is kept sticky
        instead of being re-picked every frame.
        """
        if self.hand_mode in ("left", "right"):
            return [b for b in blades if b.side == self.hand_mode]
        if self.hand_mode == "both" or len(blades) <= 1:
            self._primary = blades[0].side if blades else None
            self._primary_rival = None
            return blades
        cur = next((b for b in blades if b.side == self._primary), None)
        if cur is None:
            best = max(blades, key=lambda b: b.visibility)
            self._primary, self._primary_rival = best.side, None
            return [best]
        rival = next((b for b in blades if b.side != cur.side), None)
        if rival is not None and rival.visibility > cur.visibility + PRIMARY_VIS_MARGIN:
            # only hand over after the rival has been clearly better for a while:
            # otherwise two noisy visibility estimates make the blade jump sides
            if self._primary_rival != rival.side:
                self._primary_rival, self._rival_since = rival.side, now
            elif now - self._rival_since >= PRIMARY_SWITCH_S:
                self._primary, self._primary_rival = rival.side, None
                return [rival]
        else:
            self._primary_rival = None
        return [cur]

    def _tick(self) -> None:
        now = time.perf_counter()
        dt = min(now - self._last_tick, 0.05)  # clamp stalls (window drags etc.)
        self._last_tick = now
        self._tick_times.append(now)
        self.tick_count += 1

        self._pulse_t += dt
        self._vis = self.vision_shared.snapshot()
        blades = self._select_blades(list(self._vis.blades), now)
        if len(blades) != len(self._vis.blades):
            # downstream (trails, cursors, skeleton highlight) then all agree on
            # which hands are in play
            self._vis = dataclasses.replace(self._vis, blades=tuple(blades))
        if blades:
            self._last_blade_t = now
        self._rebuild_vision_images()
        self._feed_trails(dt)

        # --- M4 game step: physics/waves, then blade-vs-fruit collisions ---
        # Real-camera start-up takes a few seconds (model + camera). Freezing the
        # world until vision reports "ok" keeps the first round fair: no fruit is
        # spawned (and missed) while the player cannot see their own hands yet.
        if self._world_ready():
            self._not_ready_since = None
            self.state.update(dt)
            if not self.state.game_over:
                now = time.perf_counter()
                segs: list[tuple[float, float, float, float]] = []
                for tr in self._trails.values():
                    segs.extend(tr.collision_segments(now))
                if segs:
                    self.state.collide_blade(segs)
        elif self._not_ready_since is None:
            self._not_ready_since = now  # start of the "still starting" clock
        self._flush_audio_events()
        self.update()
        if self.recorder is not None and self.recorder.status == "recording":
            # the recorder reads the same canvas the screen shows, so recording
            # costs a copy + encode instead of a second full repaint (grab()
            # repainted the whole scene and halved the frame rate)
            self.recorder.capture(self._canvas)

    def _flush_audio_events(self) -> None:
        """Turn game events raised this tick into sound (M5)."""
        events = self.state.events
        if not events:
            return
        del events[:]  # drain regardless of whether audio is enabled
        if not self.audio.enabled:
            return
        for name in events:
            if name == "boom":
                self.audio.play("boom")
                QTimer.singleShot(450, lambda: self.audio.play("gameover"))
            else:
                self.audio.play(name)

    def _world_ready(self) -> bool:
        """True once blades can actually arrive (synthetic mode is always ready).

        Camera start-up costs a few seconds; spawning fruit before that would
        hand the player a pile of unavoidable misses.
        """
        if self._trail_demo:
            return True
        return self._vis.status == "ok"

    def _push_demo_blades(self, now: float) -> None:
        """Scripted hands for --selftest: chase fruit, sweep when there is none.

        The synthetic camera sees no person, so the selftest drives the trails
        itself. Aiming at the lowest *fruit* (never a bomb, value==0) makes the
        slice assertion deterministic instead of depending on where a fixed
        sweep happens to cross a randomly spawned fruit. Speed is bounded so the
        trail still reads as a hand and the collision segments look real.
        """
        targets = sorted(
            (f for f in self.state.fruits if f.value > 0), key=lambda f: f.y, reverse=True
        )
        for k, side in enumerate(("left", "right")):
            x, y = self._demo_pos[side]
            if k < len(targets):
                tx, ty = targets[k].x, targets[k].y
            else:  # idle sweep while waiting for the next wave
                tx = GAME_W * (0.5 + 0.35 * math.sin(self._demo_t * 1.7 + k * 2.1))
                ty = GAME_H * (0.5 + 0.28 * math.sin(self._demo_t * 2.3 + k * 1.3))
            dx, dy = tx - x, ty - y
            dist = math.hypot(dx, dy)
            if dist > 1e-6:
                step = min(dist, DEMO_BLADE_SPEED * DEMO_PUSH_PERIOD)
                x += dx / dist * step
                y += dy / dist * step
            self._demo_pos[side] = (x, y)
            self._trails[side].push(x, y, now)

    def _rebuild_vision_images(self) -> None:
        """Build the camera background + translucent person from one sample.

        Cheap by construction: the camera frame arrives at 480x270 and the mask
        at 160x90, and both are only rebuilt when a new sample lands (not on
        every one of the 60 render ticks per second). Qt does the upscaling with
        smooth filtering, which is also what softens the mask edges.
        """
        v = self._vis
        if v.pub_t == self._img_pub_t:
            return
        self._img_pub_t = v.pub_t
        self._bg_img = None
        self._ghost_img = None
        if not v.bg:
            return
        # Scale ONCE per new sample, not once per painted frame: the render
        # thread paints 60x/s while the camera only delivers ~17 new samples,
        # and a smooth 0.9 MP upscale is exactly the kind of per-frame work the
        # plan forbids. Measured: this moved a recorded run from 55.6 to 61 fps.
        bg = QImage(
            v.bg, PREVIEW_W, PREVIEW_H, 3 * PREVIEW_W, QImage.Format.Format_BGR888
        ).copy()
        self._bg_img = (
            bg.scaled(
                GAME_W,
                GAME_H,
                Qt.AspectRatioMode.IgnoreAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            # RGB32/ARGB32_Premultiplied are the formats the raster paint engine
            # blits without a per-draw conversion: the recorder's grab() repaints
            # the whole window, so a per-draw conversion costs twice per frame.
            .convertToFormat(QImage.Format.Format_RGB32)
        )
        if not v.mask or v.status != "ok":
            return

        mask = np.frombuffer(v.mask, dtype=np.uint8).reshape(MASK_H, MASK_W)
        body = mask > 127
        if not body.any():
            return

        # The ghost is a CONSTANT cool silhouette, not the player's processed
        # pixels: a bright shirt photoshopped to 50% still reads as a bright
        # shirt, while a dark blue haze over a dimmed room reads as "a
        # transparent person". The game stays visible through it because the
        # alpha is only ~43%.
        rgba = np.empty((MASK_H, MASK_W, 4), dtype=np.uint8)
        rgba[..., 0] = 18  # R
        rgba[..., 1] = 40  # G
        rgba[..., 2] = 64  # B
        rgba[..., 3] = np.where(body, 200, 0).astype(np.uint8)

        # Outline: mask minus a two-step 4-neighbour erosion -> a glowing rim
        # that makes the person read as a silhouette instead of a smudge.
        eroded = body
        for _ in range(2):
            eroded = (
                eroded
                & np.roll(eroded, 1, 0)
                & np.roll(eroded, -1, 0)
                & np.roll(eroded, 1, 1)
                & np.roll(eroded, -1, 1)
            )
        edge = body & ~eroded
        rgba[edge, 0] = 120
        rgba[edge, 1] = 240
        rgba[edge, 2] = 235
        rgba[edge, 3] = 240
        ghost = QImage(
            rgba.tobytes(), MASK_W, MASK_H, 4 * MASK_W, QImage.Format.Format_RGBA8888
        ).copy()
        self._ghost_img = ghost.scaled(
            GAME_W,
            GAME_H,
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        ).convertToFormat(QImage.Format.Format_ARGB32_Premultiplied)

    def _feed_trails(self, dt: float) -> None:
        """Push the newest blade samples into the trails.

        Real mode: a new vision publish is detected by a changed pub_t; each
        hand present in the publish extends its trail (the other one just stops
        receiving and fades out). Demo mode (synthetic vision sees no person): a
        scripted two-hand sweep at the vision rate, so --selftest exercises the
        full render path.

        Coordinates are used as they come: the camera image is the background
        and it is 16:9 like the window, so a fingertip at (0.4, 0.6) of the
        picture belongs at (0.4, 0.6) of the screen. That is what keeps the
        blade exactly under the drawn fingertip.
        """
        now = time.perf_counter()
        if self._trail_demo:
            self._demo_t += dt
            self._demo_acc += dt
            if self._demo_acc >= DEMO_PUSH_PERIOD:
                self._demo_acc = 0.0
                self._push_demo_blades(now)
            return
        v = self._vis
        if v.pub_t == self._last_pub_t:
            return  # same vision sample: nothing new to push
        self._last_pub_t = v.pub_t
        for b in v.blades:
            trail = self._trails.get(b.side)
            if trail is None:
                continue
            trail.push(b.x * GAME_W, b.y * GAME_H, v.pub_t)

    # ---- painting ----

    def _make_background(self) -> None:
        """Render the static background once (plan: never rebuild per frame)."""
        px = QPixmap(GAME_W, GAME_H)
        p = QPainter(px)
        grad = QLinearGradient(0, 0, 0, GAME_H)
        grad.setColorAt(0.0, QColor(18, 24, 38))
        grad.setColorAt(1.0, QColor(8, 10, 16))
        p.fillRect(0, 0, GAME_W, GAME_H, grad)
        glow = QRadialGradient(GAME_W / 2, GAME_H + 120, GAME_H)
        glow.setColorAt(0.0, QColor(255, 120, 60, 60))
        glow.setColorAt(1.0, QColor(0, 0, 0, 0))
        p.fillRect(0, 0, GAME_W, GAME_H, glow)
        p.end()
        self._bg = px

    def paintEvent(self, event) -> None:  # noqa: N802
        now = time.perf_counter()
        self._paint_times.append(now)
        self.paint_count += 1

        # Render the whole scene into the offscreen canvas, then blit it. The
        # recorder reads the very same canvas, so what is on screen and what
        # lands in the MP4 can never drift apart -- and recording never costs a
        # second scene render.
        p = QPainter(self._canvas)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        v = self._vis
        blades = v.blades
        status = v.status

        # The camera image IS the background: the player sees themselves and the
        # room, dimmed so the fruit reads clearly, with their body as a
        # translucent ghost so nothing important hides behind a silhouette.
        if self._bg_img is not None:
            p.drawImage(0, 0, self._bg_img)
            p.fillRect(0, 0, GAME_W, GAME_H, QColor(6, 8, 14, 135))
            if self._ghost_img is not None:
                p.drawImage(0, 0, self._ghost_img)
        else:
            p.drawPixmap(0, 0, self._bg)

        # --- M4 game objects ---
        st = self.state
        for f in st.fruits:
            self._draw_fruit(p, f)
        for h in st.halves:
            self._draw_half(p, h)
        for q in st.particles:
            alpha = max(0.0, min(1.0, q.life / 0.45))
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(q.color[0], q.color[1], q.color[2], int(200 * alpha)))
            p.drawEllipse(int(q.x - 4), int(q.y - 4), 8, 8)
        p.setFont(QFont("Microsoft YaHei", 14, QFont.Weight.Bold))
        for t in st.texts:
            alpha = max(0.0, min(1.0, t.life / 0.9))
            p.setPen(QColor(t.color[0], t.color[1], t.color[2], int(230 * alpha)))
            p.drawText(int(t.x), int(t.y), t.text)
        p.setBrush(Qt.NoBrush)
        if st.game_over:
            self._draw_game_over(p)

        # blade trails sit above the fruit (the cut glow must stay readable)
        for trail in self._trails.values():
            trail.draw(p, now)
        n_trail_pts = sum(t.stats()["points"] for t in self._trails.values())

        # hands above everything: 21 landmarks per hand drawn as five colour
        # coded finger chains, the index fingertip (the blade) brightest
        active_sides = {b.side for b in blades}
        for hand in v.hands:
            self._draw_hand(p, hand, hand.side in active_sides)

        # idle placeholder only while nothing is tracked at all (never during
        # the camera warm-up: it collided with the hint text)
        if not blades and n_trail_pts == 0 and self._world_ready():
            r = 60 + 18 * math.sin(self._pulse_t * 2 * math.pi * 0.5)
            cx, cy = GAME_W / 2, GAME_H / 2
            pen = QPen(QColor(255, 170, 60))
            pen.setWidth(3)
            p.setPen(pen)
            p.setBrush(QColor(255, 170, 60, 40))
            p.drawEllipse(int(cx - r), int(cy - r), int(2 * r), int(2 * r))
            p.setBrush(Qt.NoBrush)

        # real-camera warm-up hint: say what we are waiting for instead of
        # letting the player stare at an empty field
        if not self._world_ready():
            ready_text = {
                "loading_model": "正在加载姿态模型…",
                "opening_camera": "正在打开摄像头…",
                "starting": "正在启动识别…",
            }.get(status, f"视觉未就绪（{status}）")
            p.setFont(QFont("Microsoft YaHei", 22, QFont.Weight.Bold))
            p.setPen(QColor(255, 210, 120))
            waited = max(0.0, now - (self._not_ready_since or now))
            p.drawText(
                QRect(0, int(GAME_H * 0.40), GAME_W, 60),
                Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
                ready_text,
            )
            p.setFont(QFont("Microsoft YaHei", 14))
            p.setPen(QColor(200, 170, 120))
            p.drawText(
                QRect(0, int(GAME_H * 0.40) + 44, GAME_W, 30),
                Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
                f"已等待 {waited:.0f} 秒（摄像头首次打开较慢，最多约 10 秒）· 就绪后请把手举到镜头前",
            )
        elif not self._trail_demo and not blades and now - self._last_blade_t > 1.2:
            # camera is running but nothing is tracked: almost always "hand not
            # in frame / too close to the lens / in the dark"
            p.setFont(QFont("Microsoft YaHei", 20, QFont.Weight.Bold))
            p.setPen(QColor(255, 180, 90))
            p.drawText(
                QRect(0, int(GAME_H * 0.30), GAME_W, 40),
                Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
                "没检测到手 —— 把手举到镜头前，屏幕背景就是摄像头画面",
            )

        # the scripted selftest must never be mistaken for real input
        if self._trail_demo:
            p.setFont(QFont("Microsoft YaHei", 16, QFont.Weight.Bold))
            p.setPen(QColor(255, 120, 120))
            p.drawText(
                QRect(16, int(GAME_H) - 46, GAME_W - 32, 30),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                "自动演示模式：刀刃由脚本驱动，与你的手无关（不加 --selftest 就是真机模式）",
            )

        # The blade marker is deliberately small now: the finger skeleton shows
        # exactly where the hand is, so a 30px reticle only gets in the way. It
        # is still drawn for the scripted demo (no skeleton there) and when a
        # hand is tracked but its trail has not received a sample yet.
        if self._trail_demo or not v.hands:
            for b in blades:
                tr = self._trails.get(b.side)
                tip = tr.tip(now) if (tr is not None and tr.fresh(now)) else None
                if tip is None:
                    tip = (b.x * GAME_W, b.y * GAME_H)
                self._draw_blade_marker(p, tip, HAND_LABELS.get(b.side, b.side))

        self._draw_hud(p, status, v.infer_ms, v.hz, len(blades))
        p.end()

        screen = QPainter(self)
        screen.drawImage(0, 0, self._canvas)
        screen.end()

    def _draw_hand(self, p: QPainter, hand, active: bool) -> None:
        """Draw one hand: 24 bone segments, 21 joints, glowing index fingertip.

        Two passes per bone (wide dim glow, then a narrow bright core) is what
        makes a 16fps skeleton still read as one continuous hand instead of a
        set of jumping dots. A hand that is not the active blade is drawn at
        roughly half alpha, so it is visible but clearly not the one cutting.
        """
        pts = [(x * GAME_W, y * GAME_H) for x, y in hand.points]
        if len(pts) < 21:
            return
        glow_a = 70 if active else 32
        core_a = 240 if active else 120
        for width, alpha in ((8, glow_a), (3, core_a)):
            for a, b, colour in HAND_BONES:
                pen = QPen(QColor(colour[0], colour[1], colour[2], alpha), width)
                pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                p.setPen(pen)
                p.drawLine(int(pts[a][0]), int(pts[a][1]), int(pts[b][0]), int(pts[b][1]))
        p.setPen(Qt.NoPen)
        for i, (x, y) in enumerate(pts):
            if i == INDEX_TIP:
                continue
            p.setBrush(QColor(240, 245, 255, 200 if active else 110))
            p.drawEllipse(int(x - 3), int(y - 3), 6, 6)
        # the blade itself: a pulsing ring on the index fingertip
        x, y = pts[INDEX_TIP]
        pulse = 0.5 + 0.5 * math.sin(self._pulse_t * 2 * math.pi * 1.2)
        r = 15 + 5 * pulse
        p.setPen(QPen(QColor(255, 245, 175, 235 if active else 120), 3))
        p.setBrush(QColor(255, 240, 150, 60 if active else 20))
        p.drawEllipse(int(x - r), int(y - r), int(2 * r), int(2 * r))
        p.setBrush(Qt.NoBrush)

    def _draw_blade_marker(self, p: QPainter, tip: tuple[float, float], label: str) -> None:
        x, y = tip
        pulse = 0.5 + 0.5 * math.sin(self._pulse_t * 2 * math.pi * 0.9)
        r = 12 + 4 * pulse
        p.setPen(QPen(QColor(255, 220, 120, 200), 2))
        p.setBrush(QColor(255, 200, 80, 50))
        p.drawEllipse(int(x - r), int(y - r), int(2 * r), int(2 * r))
        p.setBrush(Qt.NoBrush)
        p.setFont(QFont("Microsoft YaHei", 11, QFont.Weight.Bold))
        p.setPen(QColor(255, 220, 140, 190))
        p.drawText(int(x + r + 4), int(y - r), label)

    def _draw_fruit(self, p: QPainter, f) -> None:
        x, y, r = int(f.x), int(f.y), int(f.radius)
        if f.bomb:
            blink = 0.5 + 0.5 * math.sin(self._pulse_t * 8)
            p.setPen(QPen(QColor(220, 60, 40, int(120 + 120 * blink)), 3))
            p.setBrush(QColor(45, 45, 52))
            p.drawEllipse(x - r, y - r, 2 * r, 2 * r)
            p.setPen(QColor(255, 140, 80))
            p.drawLine(x, y - r - 10, x, y - r + 6)  # fuse stub
            return
        grad = QRadialGradient(f.x - f.radius * 0.35, f.y - f.radius * 0.35, f.radius * 1.35)
        grad.setColorAt(0.0, QColor(*f.core))
        grad.setColorAt(1.0, QColor(f.rim[0], f.rim[1], f.rim[2], 170))
        p.setPen(Qt.NoPen)
        p.setBrush(grad)
        p.drawEllipse(x - r, y - r, 2 * r, 2 * r)

    def _draw_half(self, p: QPainter, h) -> None:
        alpha = max(0.0, min(1.0, h.life / h.max_life))
        p.save()
        p.translate(h.x, h.y)
        p.rotate(math.degrees(h.angle))
        p.setPen(Qt.NoPen)
        c = h.color
        p.setBrush(QColor(c[0], c[1], c[2], int(220 * alpha)))
        r = int(h.radius)
        p.drawPie(-r, -r, 2 * r, 2 * r, 0, 180 * 16)
        p.restore()

    def _draw_game_over(self, p: QPainter) -> None:
        p.fillRect(0, 0, GAME_W, GAME_H, QColor(0, 0, 0, 140))
        p.setPen(QColor(255, 90, 70))
        p.setFont(QFont("Microsoft YaHei", 42, QFont.Weight.Bold))
        p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, f"GAME OVER · {self.state.score} 分")

    def _draw_hud(self, p: QPainter, status: str, infer_ms: float, vis_hz: int, n_blades: int) -> None:
        fps = self.paint_fps()
        ms = self.frame_ms()
        p.setPen(QColor(230, 230, 230))
        p.setFont(QFont("Microsoft YaHei", 13))
        p.drawText(16, 26, f"FPS {fps:5.1f}   frame {ms:4.1f} ms   ticks {self.tick_count}")
        p.setPen(QColor(150, 150, 150))
        p.drawText(16, 48, f"M4 玩法闭环 · M5 打磨 · sfx {self.audio.status}")
        if status == "camera_open_failed" or status.startswith("camera_"):
            p.setPen(QColor(255, 120, 90))
        p.drawText(16, 70, f"vision: {status}   {vis_hz} Hz   infer {infer_ms:4.1f} ms   blades {n_blades}")
        p.setPen(QColor(150, 150, 150))
        p.drawText(16, 92, f"用手：{HAND_MODE_LABELS[self.hand_mode]}   按键 H 切换单手/双手，1 单手 / 2 双手 / 3 左手 / 4 右手")
        p.setPen(QColor(255, 230, 140))
        p.drawText(16, 114, self.state.hud())

    # ---- stats (sliding 1-second windows) ----

    def _trim(self, stamps: list[float]) -> int:
        now = time.perf_counter()
        keep = 0
        for i, t in enumerate(stamps):
            if now - t <= 1.0:
                keep = len(stamps) - i
                break
        del stamps[: len(stamps) - keep]
        return keep

    def paint_fps(self) -> float:
        return float(self._trim(self._paint_times))

    def frame_ms(self) -> float:
        self._trim(self._tick_times)
        if len(self._tick_times) < 2:
            return 0.0
        gaps = [b - a for a, b in zip(self._tick_times, self._tick_times[1:])]
        return 1000.0 * sum(gaps) / len(gaps)

    def summary(self) -> dict:
        elapsed = max(time.perf_counter() - self._t0, 1e-9)
        return {
            "seconds": elapsed,
            "ticks": self.tick_count,
            "paints": self.paint_count,
            "avg_tick_fps": self.tick_count / elapsed,
            "avg_paint_fps": self.paint_count / elapsed,
            "trail_points": max(
                (t.stats()["points"] for t in self._trails.values()), default=0
            ),
            # what the game actually uses: with hand_mode "single" this is 1 even
            # when the camera sees two hands (one of them may be a pose estimate)
            "blades_in_play": len(self._vis.blades),
            "hand_mode": self.hand_mode,
            "game": self.state.stats.as_dict(),
            "audio": self.audio.status,
            "muted": self.audio.muted,
            "record": self.recorder.summary() if self.recorder is not None else None,
        }
