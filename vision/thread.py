"""Vision thread: camera -> hand landmarks (21 pts/hand) + person mask.

Own tight loop in its own QThread:

    read frame -> mirror -> HandLandmarker (5 finger chains) -> ImageSegmenter
    (person mask) -> publish {hands, mask, camera frame} to SharedVisionState.

The render thread never touches OpenCV or MediaPipe.

Two models, because the game needs two different things from one frame:

* **HandLandmarker** gives 21 landmarks per hand — the five finger chains the
  reference video draws, and the index fingertip (landmark 8) that is now the
  blade. Its handedness output assumes a mirrored (selfie) image, and the frame
  is mirrored here, so the label is the player's own hand.
* **ImageSegmenter** (selfie_segmenter) gives a person/background mask, which
  the window uses to draw the player as a translucent ghost over the game.

Cost on this CPU (i5-class, docs/M8): hand 8.8 ms + segmenter 6.3 ms at a
320x180 input. The camera only delivers a new frame every 60 ms in this room,
so both fit comfortably inside one frame.
"""
from __future__ import annotations

import math
import os
import sys
import threading
import time

import cv2
import numpy as np
from PySide6.QtCore import QThread

from .models import HAND_MODEL, SEG_MODEL, ensure_model
from .shared import MASK_H, MASK_W, PREVIEW_H, PREVIEW_W, BladePoint, HandFrame, SharedVisionState

CAMERA_W, CAMERA_H = 1280, 720
SEG_W, SEG_H = 320, 180  # segmenter input; the model resizes to 256x256 internally anyway
FIRST_FRAME_TIMEOUT_S = 1.5  # give a backend this long to deliver its first frame
DUP_FRAME_DIFF = 0.02  # 1/8-sampled mean |AB diff| below this = literally the same frame
MIN_ACCEPT_GAP = 0.025  # s — a real new frame cannot arrive faster than this

INDEX_TIP = 8  # MediaPipe hand landmark: tip of the index finger -> the blade
HAND_SMOOTH_ALPHA = 0.6  # EMA on the fingertip; landmark jitter would wobble the blade
MAX_TIP_JUMP = 0.35  # a fingertip cannot cross this much of the frame in one sample
_DEBUG_HANDS = os.environ.get("AIRFRUIT_DEBUG_HANDS", "").lower() in ("1", "true", "yes", "on")


class VisionThread(QThread):
    def __init__(
        self,
        shared: SharedVisionState,
        camera_index: int = 1,
        synthetic: bool = False,
    ) -> None:
        super().__init__()
        self.shared = shared
        self.camera_index = camera_index
        self.synthetic = synthetic
        self._stop = threading.Event()
        self._tips: dict[str, tuple[float, float]] = {}  # side -> smoothed fingertip

    # ---- public ----

    def stop(self) -> None:
        self._stop.set()
        self.wait(3000)

    # ---- setup helpers ----

    def _open_camera(self):
        """Open 1280x720@30, MSMF first then DSHOW.

        Order matters: on the reference machine DSHOW tops out at ~10 fps while
        MSMF reaches 30 fps on the same camera (docs/M0 report). A backend that
        opens but never delivers a frame inside FIRST_FRAME_TIMEOUT_S is dropped,
        so a broken MSMF stack still falls back to DSHOW.
        """
        for backend in (cv2.CAP_MSMF, cv2.CAP_DSHOW):
            t_backend = time.monotonic()
            cap = cv2.VideoCapture(self.camera_index, backend)
            if not cap.isOpened():
                cap.release()
                print(
                    f"[vision] backend {backend} unavailable ({time.monotonic() - t_backend:.1f}s)",
                    file=sys.stderr,
                    flush=True,
                )
                continue
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_W)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_H)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FPS, 30)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            deadline = time.monotonic() + FIRST_FRAME_TIMEOUT_S
            while time.monotonic() < deadline:
                ok, _ = cap.read()
                if ok:
                    print(
                        f"[vision] backend {backend} opened in {time.monotonic() - t_backend:.1f}s",
                        file=sys.stderr,
                        flush=True,
                    )
                    return cap
            cap.release()
            print(
                f"[vision] backend {backend} gave no frame in {FIRST_FRAME_TIMEOUT_S}s",
                file=sys.stderr,
                flush=True,
            )
        return None

    @staticmethod
    def _base_options(name: str):
        from mediapipe.tasks import python as mp_python

        # bytes, never a path: Chinese dirs break mediapipe's C++ layer (M0 report)
        return mp_python.BaseOptions(
            model_asset_buffer=ensure_model(name).read_bytes(),
            delegate=mp_python.BaseOptions.Delegate.CPU,
        )

    def _make_models(self):
        from mediapipe.tasks.python import vision

        hand = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=self._base_options(HAND_MODEL),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=0.55,
                min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        )
        seg = vision.ImageSegmenter.create_from_options(
            vision.ImageSegmenterOptions(
                base_options=self._base_options(SEG_MODEL),
                running_mode=vision.RunningMode.VIDEO,
                output_category_mask=True,
            )
        )
        return hand, seg

    # ---- per-frame extraction ----

    # Finger chains, Hand Landmarker order: (MCP, PIP, DIP, TIP).
    FINGER_CHAINS = (
        (1, 2, 3, 4),
        (5, 6, 7, 8),
        (9, 10, 11, 12),
        (13, 14, 15, 16),
        (17, 18, 19, 20),
    )
    PALM_MIN = 0.02  # wrist -> middle MCP, in frame-normalised units
    TIP_RATIO = (0.55, 3.0)  # |wrist -> tip| / palm, for every finger

    @classmethod
    def _plausible(cls, points) -> bool:
        """Reject hand-shaped garbage fitted onto a face or a sleeve.

        With 21 free points the landmarker will happily "find" a hand on a
        face when nobody is holding one up, and the skeleton then spans half
        the screen. Real hands obey two cheap invariants that junk does not:
        the palm has a sane length, and every knuckle sits further from the
        wrist than the joint before it (a fully curled finger may fold back,
        so only MCP -> PIP is required to extend, and the fingertip has to
        stay within a wide multiple of the palm).
        """
        wx, wy = points[0]
        palm = math.dist((wx, wy), points[9])
        if palm < cls.PALM_MIN:
            return False
        for chain in cls.FINGER_CHAINS:
            mcp = math.dist((wx, wy), points[chain[0]])
            pip = math.dist((wx, wy), points[chain[1]])
            tip = math.dist((wx, wy), points[chain[3]])
            if not mcp < pip:  # knuckle order broken: not a hand
                return False
            if not cls.TIP_RATIO[0] <= tip / palm <= cls.TIP_RATIO[1]:
                return False
        return True

    def _hands_from(self, result) -> tuple[list[HandFrame], list[BladePoint]]:
        """Turn a HandLandmarker result into hands + one blade per index tip."""
        hands: list[HandFrame] = []
        blades: list[BladePoint] = []
        for i, lms in enumerate(result.hand_landmarks or []):
            side = "right"
            score = 0.0
            if i < len(result.handedness or []) and result.handedness[i]:
                cat = result.handedness[i][0]
                score = float(cat.score)
                # the frame was mirrored before inference, and MediaPipe's
                # handedness assumes a mirrored selfie view: the label is the
                # player's own hand
                side = "left" if cat.category_name == "Left" else "right"
            points = tuple((float(p.x), float(p.y)) for p in lms)
            if not self._plausible(points):
                if _DEBUG_HANDS:
                    print(f"[hands] {side}: rejected (not hand-shaped)", file=sys.stderr, flush=True)
                continue
            hands.append(HandFrame(side=side, score=score, points=points))
            tip = points[INDEX_TIP]
            prev = self._tips.get(side)
            if prev is not None:
                if abs(tip[0] - prev[0]) + abs(tip[1] - prev[1]) > MAX_TIP_JUMP:
                    tip = prev  # a one-sample blip, not a real move
                else:
                    tip = (
                        prev[0] + (tip[0] - prev[0]) * HAND_SMOOTH_ALPHA,
                        prev[1] + (tip[1] - prev[1]) * HAND_SMOOTH_ALPHA,
                    )
            self._tips[side] = tip
            blades.append(BladePoint(x=tip[0], y=tip[1], visibility=score, side=side))
        for side in list(self._tips):
            if side not in {h.side for h in hands}:
                del self._tips[side]  # hand left: its trail fades out, no ghost tip
        hands.sort(key=lambda h: h.side)  # stable order: left first
        blades.sort(key=lambda b: b.side)
        return hands, blades

    @staticmethod
    def _fake_scene(i: int) -> tuple[list[HandFrame], list[BladePoint], bytes]:
        """Deterministic hand + person blob for --selftest (no camera, no person)."""
        t = i / 30.0
        cx = 0.5 + 0.16 * math.sin(t * 1.3)
        cy = 0.52 + 0.08 * math.sin(t * 0.9)
        wrist = (cx, cy + 0.12)
        pts: list[tuple[float, float]] = [wrist]
        for finger in range(5):  # 5 chains x 4 joints, fanning up from the wrist
            spread = (finger - 2) * 0.030
            for joint in range(1, 5):
                pts.append((cx + spread * joint, cy + 0.12 - 0.042 * joint))
        hands = [HandFrame(side="right", score=0.9, points=tuple(pts))]
        tip = pts[INDEX_TIP]
        blades = [BladePoint(x=tip[0], y=tip[1], visibility=0.9, side="right")]
        grid = np.zeros((MASK_H, MASK_W), dtype=np.uint8)
        cv2.ellipse(
            grid,
            (int(0.5 * MASK_W), int(0.92 * MASK_H)),
            (int(0.20 * MASK_W), int(0.45 * MASK_H)),
            0, 0, 360, 255, -1,
        )
        return hands, blades, grid.tobytes()

    @staticmethod
    def _person_mask(result) -> bytes | None:
        """selfie_segmenter category mask -> 1 byte per cell, 255 = person."""
        try:
            mask = result.category_mask.numpy_view()
        except Exception:  # noqa: BLE001 — a missing mask must not stop the game
            return None
        mask = np.squeeze(mask)
        person = (mask == 0).astype(np.uint8) * 255  # class 0 = person
        small = cv2.resize(person, (MASK_W, MASK_H), interpolation=cv2.INTER_AREA)
        return np.where(small > 100, 255, 0).astype(np.uint8).tobytes()

    # ---- main loop ----

    def run(self) -> None:  # QThread entry
        t_setup = time.monotonic()
        try:
            self.shared.publish_status("loading_model")
            hand_lm, segmenter = self._make_models()
        except Exception as exc:  # noqa: BLE001
            self.shared.publish_status(f"model_error: {type(exc).__name__}")
            print(f"[vision] model error: {exc}", file=sys.stderr, flush=True)
            return
        print(f"[vision] models ready in {time.monotonic() - t_setup:.1f}s", file=sys.stderr, flush=True)

        cap = None
        if not self.synthetic:
            self.shared.publish_status("opening_camera")
            t_cam = time.monotonic()
            cap = self._open_camera()
            print(f"[vision] camera open in {time.monotonic() - t_cam:.1f}s", file=sys.stderr, flush=True)
            if cap is None:
                self.shared.publish_status("camera_open_failed")
                return

        import mediapipe as mp

        self.shared.publish_status("starting")

        t_start = time.perf_counter()
        ts = 0
        frame_i = 0
        synth = np.zeros((CAMERA_H, CAMERA_W, 3), dtype=np.uint8)
        infer_ms = 0.0
        prev_small: np.ndarray | None = None
        last_accept_t = 0.0

        while not self._stop.is_set():
            t0 = time.perf_counter()
            if self.synthetic:
                # moving dot: frames differ, so no frame is mistaken for a repeat.
                # No hand, no person -- synthetic mode validates the loop, the
                # model cost and the plumbing, while the window scripts the blades.
                synth[:] = 26
                x = (frame_i * 9) % CAMERA_W
                cv2.circle(synth, (x, CAMERA_H // 2), 90, (200, 120, 60), -1)
                frame_bgr = synth
            else:
                ok, frame_bgr = cap.read()
                if not ok:
                    self.shared.publish_status("camera_read_failed")
                    break
                frame_bgr = cv2.flip(frame_bgr, 1)  # mirror: player view
                # The MSMF reader hands back the newest frame *immediately* when
                # the previous one was still queued, so this camera (16.6 fps in
                # a dim room) can reach the model ~30x/s with every other frame
                # the same one. Publishing those repeats would report a fake
                # 30 Hz, and BladeTrail's two-sample velocity would alternate
                # between 0 and 2x -- the reticle visibly stutters. Reject them
                # two ways: a real frame cannot arrive twice within 25 ms, and
                # a decoded repeat is bit-identical. (A still scene is NOT a
                # repeat: noise keeps consecutive real frames apart, and the
                # time gap already covers the 62 ms camera interval.)
                t_read = time.perf_counter()
                gap = t_read - last_accept_t
                small = frame_bgr[::8, ::8].astype(np.int16)
                identical = (
                    prev_small is not None
                    and float(np.abs(small - prev_small).mean()) < DUP_FRAME_DIFF
                )
                if gap < MIN_ACCEPT_GAP or (identical and gap < 0.045):
                    frame_i += 1
                    continue
                last_accept_t = t_read
                prev_small = small

            try:
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                ts += 33
                t1 = time.perf_counter()
                hand_result = hand_lm.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts
                )
                seg_rgb = cv2.cvtColor(
                    cv2.resize(frame_bgr, (SEG_W, SEG_H), interpolation=cv2.INTER_AREA),
                    cv2.COLOR_BGR2RGB,
                )
                seg_result = segmenter.segment_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=seg_rgb), ts
                )
                infer_ms = (time.perf_counter() - t1) * 1000.0

                if self.synthetic:
                    # the synthetic image contains no person, so supply a
                    # deterministic hand + torso: --selftest then covers the
                    # skeleton and ghost drawing code as well as the loop
                    hands, blades, mask = self._fake_scene(frame_i)
                else:
                    hands, blades = self._hands_from(hand_result)
                    mask = self._person_mask(seg_result)
                bg = cv2.resize(frame_bgr, (PREVIEW_W, PREVIEW_H), interpolation=cv2.INTER_AREA)
                self.shared.publish(blades, hands, bg.tobytes(), mask, infer_ms)
                if _DEBUG_HANDS and frame_i % 60 == 0:
                    names = ",".join(f"{h.side}:{h.score:.2f}" for h in hands) or "none"
                    print(f"[hands] frame {frame_i} hands={len(hands)} [{names}]", file=sys.stderr, flush=True)
            except Exception as exc:  # noqa: BLE001
                # one bad frame must not kill vision during play: log, cool down,
                # keep serving. publish_status carries the exception type so the
                # HUD shows it; a later successful publish restores normal data.
                import traceback

                traceback.print_exc()
                self.shared.publish_status(f"landmark_error: {type(exc).__name__}")
                self._stop.wait(0.2)
                frame_i += 1
                continue

            if self.synthetic:
                # model the real source: a camera self-paces at ~30 fps, and the
                # plan says sampling follows the source (not faster). Pure sleep:
                # Windows granularity ~15.6ms is fine at a 33ms target period.
                target = 1.0 / 30.0
                rem = target - (time.perf_counter() - t0)
                if rem > 0:
                    time.sleep(rem)
            frame_i += 1

        print(
            f"[vision] loop exit t={time.perf_counter() - t_start:6.1f}s"
            f" frames={frame_i} stop_flag={self._stop.is_set()}",
            file=sys.stderr,
            flush=True,
        )
        if cap is not None:
            cap.release()
        for model in (hand_lm, segmenter):
            try:
                model.close()
            except Exception:  # noqa: BLE001
                pass
        # never mask an error with "stopped": the HUD should keep showing the
        # last abnormal state after a silent exit (observed in M2 selftest).
        if not self.shared.status.startswith(("landmark_error", "camera_read_failed")):
            self.shared.publish_status("stopped")
