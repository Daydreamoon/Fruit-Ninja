"""Offline checks for the pieces of the vision layer that need no camera.

Runs in a fraction of a second and needs neither MediaPipe models nor a device:

    python tests/test_hand_rules.py        ->  ALL VISION RULES OK

What is covered:
  * vision/shared.py  the VisionFrame contract the render thread relies on
  * vision/thread.py  handingness -> side, blade = index fingertip, jitter rules,
                      person-mask semantics (class 0 = person, not background)
  * game/fruits.py    point-to-segment hit test used for slicing
  * game/trail.py     trail lifetime / collision segments / prediction bounds
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from game.fruits import segment_hits_circle  # noqa: E402
from game.trail import BladeTrail  # noqa: E402
from vision.shared import (  # noqa: E402
    MASK_H,
    MASK_W,
    BladePoint,
    HandFrame,
    SharedVisionState,
    VisionFrame,
)
from vision.thread import INDEX_TIP, MAX_TIP_JUMP, VisionThread  # noqa: E402


def _landmark(x: float, y: float):
    return types.SimpleNamespace(x=x, y=y)


def _hand(x0: float, y0: float):
    """21 landmarks laid out as a small but physically plausible hand.

    Wrist at (x0, y0); every chain reaches further from the wrist than the
    previous joint, which is what VisionThread._plausible() checks (it exists
    to reject the landmarker fitting a "hand" onto a face).
    """
    palm = 0.07  # wrist -> middle MCP
    knuckles = (-0.030, -0.015, 0.0, 0.015, 0.028)  # thumb .. pinky
    reach = (
        (0.55, 0.85, 1.05, 1.25),  # thumb is short
        (1.00, 1.35, 1.62, 1.90),
        (1.00, 1.35, 1.62, 1.90),
        (1.00, 1.35, 1.62, 1.90),
        (1.00, 1.35, 1.62, 1.90),
    )
    pts = [(x0, y0)]
    for finger, dx in enumerate(knuckles):
        for r in reach[finger]:
            pts.append((x0 + dx * r, y0 - palm * r))
    return [_landmark(x, y) for x, y in pts]


def _hand_result(*hands, labels=("Right", "Left")):
    return types.SimpleNamespace(
        hand_landmarks=[_hand(x, y) for x, y in hands],
        handedness=[
            [types.SimpleNamespace(category_name=labels[i], score=0.9 - 0.1 * i)]
            for i in range(len(hands))
        ],
    )


def test_frame_defaults() -> None:
    f = VisionFrame()
    assert f.blades == () and f.hands == () and f.status == "init"
    assert f.bg is None and f.mask is None and f.pub_t == 0.0
    # the render thread narrows the blade list with dataclasses.replace
    import dataclasses

    narrowed = dataclasses.replace(f, blades=(BladePoint(0.1, 0.2, 0.9, "right"),))
    assert len(narrowed.blades) == 1 and narrowed.status == f.status


def test_shared_publish_roundtrip() -> None:
    shared = SharedVisionState()
    shared.publish_status("opening_camera")
    assert shared.status == "opening_camera"
    hands = (HandFrame(side="right", score=0.9, points=tuple((0.5, 0.5) for _ in range(21))),)
    shared.publish([BladePoint(0.5, 0.4, 0.9, "right")], list(hands), b"bg", b"mask", 12.5)
    snap = shared.snapshot()
    assert snap.status == "ok", snap.status
    assert len(snap.hands) == 1 and len(snap.blades) == 1
    assert snap.infer_ms == 12.5 and snap.bg == b"bg" and snap.mask == b"mask"
    assert snap.pub_t > 0.0
    # a status-only publish must not wipe the last frame (the game keeps drawing)
    shared.publish_status("camera_read_failed")
    snap2 = shared.snapshot()
    assert snap2.status == "camera_read_failed"
    assert snap2.bg == b"bg" and len(snap2.hands) == 1


def test_blade_is_index_tip_and_side_follows_handedness() -> None:
    vt = VisionThread(SharedVisionState(), synthetic=True)
    hands, blades = vt._hands_from(_hand_result((0.30, 0.60), (0.70, 0.55)))
    assert len(hands) == 2 and len(blades) == 2
    # handedness Right -> the player's right hand; both lists are side-sorted
    assert [b.side for b in blades] == ["left", "right"], [b.side for b in blades]
    assert [h.side for h in hands] == ["left", "right"], "hands must be sorted"
    # the blade sits on landmark 8 exactly (first sample, no smoothing yet)
    right_hand = next(h for h in hands if h.side == "right")
    tip = right_hand.points[INDEX_TIP]
    right_blade = next(b for b in blades if b.side == "right")
    assert abs(right_blade.x - tip[0]) < 1e-9 and abs(right_blade.y - tip[1]) < 1e-9


def test_fingertip_jump_is_held_and_small_moves_are_smoothed() -> None:
    vt = VisionThread(SharedVisionState(), synthetic=True)
    vt._hands_from(_hand_result((0.40, 0.50)))
    first = vt._tips["right"]
    # a bogus one-sample teleport (the model hallucinating) -> held in place
    vt._hands_from(_hand_result((0.40 + MAX_TIP_JUMP * 2, 0.50)))
    assert vt._tips["right"] == first, "a teleport must not become the blade"
    # a real, small move is followed with smoothing (0 < moved < full step)
    vt._hands_from(_hand_result((0.45, 0.50)))
    moved = vt._tips["right"][0] - first[0]
    assert 0.0 < moved < 0.05, moved


def test_forgotten_hand_drops_its_tip() -> None:
    vt = VisionThread(SharedVisionState(), synthetic=True)
    vt._hands_from(_hand_result((0.30, 0.60), (0.70, 0.55)))
    assert set(vt._tips) == {"left", "right"}
    vt._hands_from(_hand_result((0.30, 0.60)))  # left hand leaves the frame
    assert set(vt._tips) == {"right"}


def test_person_mask_marks_the_person() -> None:
    # selfie_segmenter: category 0 is the person, 255 the background. Getting
    # this backwards paints the room as the player and the player as a hole.
    raw = np.full((12, 16, 1), 255, dtype=np.uint8)
    raw[:, :6] = 0
    result = types.SimpleNamespace(
        category_mask=types.SimpleNamespace(numpy_view=lambda: raw)
    )
    mask = np.frombuffer(VisionThread._person_mask(result), dtype=np.uint8)
    assert mask.shape == (MASK_H * MASK_W,)
    grid = mask.reshape(MASK_H, MASK_W)
    left = grid[:, : MASK_W // 2 - 2].mean()
    right = grid[:, MASK_W // 2 + 2 :].mean()
    assert left > 150 and right < 60, (left, right)


def test_segment_hits_circle() -> None:
    # straight through the middle
    assert segment_hits_circle(0, 0, 100, 0, 50, 0, 10)
    # grazing the rim
    assert segment_hits_circle(0, 0, 100, 0, 50, 9, 10)
    # misses by a hair
    assert not segment_hits_circle(0, 0, 100, 0, 50, 11, 10)
    # a zero-length segment (two identical samples) still tests the point
    assert segment_hits_circle(50, 50, 50, 50, 55, 50, 10)


def test_trail_lifetime_and_collision() -> None:
    trail = BladeTrail()
    trail.push(100, 100, 1.0)
    trail.push(200, 100, 1.03)
    tip = trail.tip(1.03)
    assert tip is not None and tip[0] > 200, "the tip is extrapolated ahead of the samples"
    segs = trail.collision_segments(1.03)
    assert segs, "a fresh trail must expose segments for slicing"
    # every point expires: nothing collides and the trail is no longer fresh
    assert trail.collision_segments(1.03 + 5.0) == []
    assert not trail.fresh(1.03 + 5.0)
    # out-of-order pushes are rejected instead of reordering the trail
    trail.push(50, 50, 0.5)
    assert trail.stats()["points"] == 2


def _synthetic_hand(top: float = 0.40, wrist_y: float = 0.80) -> tuple:
    """21 points in Hand Landmarker order: wrist, then 5 chains of 4 joints.

    Only the geometry matters here: knuckles further from the wrist than the
    palm, fingertips further again (and within a few palm lengths).
    """
    palm = wrist_y - 0.72  # 0.08
    pts: list[tuple[float, float]] = [(0.50, wrist_y)]
    for finger in range(5):
        x = 0.46 + 0.02 * finger
        pts.append((x, wrist_y - 1.0 * palm))  # MCP
        pts.append((x, wrist_y - 1.4 * palm))  # PIP
        pts.append((x, wrist_y - 1.7 * palm))  # DIP
        pts.append((x, wrist_y - 2.0 * palm - (0.02 if finger == 2 else 0.0)))  # TIP
    return tuple(pts)


def test_plausible_hand_is_accepted_and_garbage_is_rejected():
    good = _synthetic_hand()
    assert VisionThread._plausible(good), "a hand-shaped set must pass"

    # knuckle order broken: PIP closer to the wrist than MCP
    broken = list(good)
    broken[2] = (broken[2][0], good[0][1] - 0.5 * (good[0][1] - good[9][1]))
    assert not VisionThread._plausible(tuple(broken)), "inverted knuckle must be rejected"

    # fingertips kilometres away (the classic face-lock: a skeleton spanning
    # half the screen) -> ratio far outside the allowed band
    far = list(good)
    for chain in VisionThread.FINGER_CHAINS:
        x, y = far[chain[3]]
        far[chain[3]] = (x, y - 0.6)
    assert not VisionThread._plausible(tuple(far)), "over-long fingers must be rejected"

    # a degenerate point cloud (everything on one spot) has no palm at all
    dot = tuple((0.5, 0.5) for _ in range(21))
    assert not VisionThread._plausible(dot), "a dot has no palm"


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"\n{len(tests)} checks passed")
    print("ALL VISION RULES OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
