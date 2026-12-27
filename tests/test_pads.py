"""Tests for drum strike detection.

The interesting cases are all about the difference between a drum and a key:
resting on a pad must be silent, one swing must be one hit, and lifting back
out is what re-arms the stick.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "c04_air_drum"))

from pads import COOLDOWN, MIN_STRIKE_SPEED, DrumKit, Stick, build_pads  # noqa: E402

from common.percussion import KICK, SNARE  # noqa: E402

W, H = 1280, 720
FAST = MIN_STRIKE_SPEED + 400
SLOW = MIN_STRIKE_SPEED - 100


@pytest.fixture
def kit():
    return DrumKit(W, H)


def stick_at(pad, speed, name="0:8", offset=(0, 0)) -> Stick:
    point = np.array([pad.x + offset[0], pad.y + offset[1]], dtype=np.float32)
    return Stick(id=name, point=point, speed=speed)


def swing(kit, pad, speed=FAST, now=1.0, name="0:8"):
    return kit.update([stick_at(pad, speed, name)], now)


# -- layout --------------------------------------------------------------
def test_the_kit_has_eight_pads(kit):
    assert len(kit.pads) == 8


def test_pads_sit_inside_the_frame(kit):
    for pad in kit.pads:
        assert 0 < pad.x < W and 0 < pad.y < H
        assert pad.radius > 20


def test_pads_do_not_overlap(kit):
    """Overlapping pads would make one swing play two drums."""
    for i, a in enumerate(kit.pads):
        for b in kit.pads[i + 1:]:
            distance = np.hypot(a.x - b.x, a.y - b.y)
            assert distance > a.radius + b.radius - 4, f"{a.label} touches {b.label}"


def test_the_kick_is_the_biggest_target(kit):
    kick = next(p for p in kit.pads if p.sound == KICK)
    assert kick.radius == max(p.radius for p in kit.pads)


def test_pad_lookup_finds_the_right_drum(kit):
    snare = next(p for p in kit.pads if p.sound == SNARE)
    assert kit.pad_at(np.array(snare.center, dtype=np.float32)).sound == SNARE


def test_a_point_between_pads_hits_nothing(kit):
    assert kit.pad_at(np.array([5.0, 5.0])) is None


def test_layout_scales_with_the_frame():
    small = build_pads(640, 360)
    large = build_pads(1920, 1080)
    assert small[0].radius < large[0].radius


# -- striking ------------------------------------------------------------
def test_a_downward_swing_plays_the_drum(kit):
    pad = kit.pads[0]
    struck = swing(kit, pad)
    assert [p.sound for p, _ in struck] == [pad.sound]


def test_resting_on_a_pad_is_silent(kit):
    """The whole difference from a piano key: presence is not a hit."""
    pad = kit.pads[0]
    for frame in range(30):
        assert swing(kit, pad, speed=0.0, now=1.0 + frame * 0.02) == []
    assert kit.hits == 0


def test_a_slow_drift_downward_is_not_a_hit(kit):
    pad = kit.pads[0]
    assert swing(kit, pad, speed=SLOW) == []


def test_moving_upward_never_hits(kit):
    pad = kit.pads[0]
    assert swing(kit, pad, speed=-FAST) == []


def test_one_swing_makes_one_hit(kit):
    """Without the latch, a single swing through a pad is a drum roll."""
    pad = kit.pads[0]
    now = 1.0
    struck = swing(kit, pad, now=now)
    assert len(struck) == 1
    for frame in range(20):
        now += 0.02
        assert swing(kit, pad, now=now) == []
    assert kit.hits == 1


def test_lifting_out_re_arms_the_stick(kit):
    pad = kit.pads[0]
    swing(kit, pad, now=1.0)
    swing(kit, pad, speed=-200.0, now=1.1)          # lift back up
    assert len(swing(kit, pad, now=1.5)) == 1
    assert kit.hits == 2


def test_leaving_the_pad_re_arms_the_stick(kit):
    pad = kit.pads[0]
    swing(kit, pad, now=1.0)
    kit.update([Stick(id="0:8", point=np.array([5.0, 5.0]), speed=FAST)], 1.1)
    assert len(swing(kit, pad, now=1.5)) == 1


def test_a_pad_will_not_double_trigger_inside_the_cooldown(kit):
    """Two sticks arriving a millisecond apart is one hit, not two."""
    pad = kit.pads[0]
    kit.update([stick_at(pad, FAST, "left")], 1.0)
    struck = kit.update([stick_at(pad, FAST, "right")], 1.0 + COOLDOWN / 2)
    assert struck == []


def test_the_same_pad_can_be_hit_again_after_the_cooldown(kit):
    pad = kit.pads[0]
    kit.update([stick_at(pad, FAST, "left")], 1.0)
    struck = kit.update([stick_at(pad, FAST, "right")], 1.0 + COOLDOWN * 2)
    assert len(struck) == 1


def test_two_sticks_can_hit_two_pads_at_once(kit):
    first, second = kit.pads[0], kit.pads[1]
    struck = kit.update([stick_at(first, FAST, "left"),
                         stick_at(second, FAST, "right")], 1.0)
    assert {p.sound for p, _ in struck} == {first.sound, second.sound}


def test_a_swing_outside_every_pad_does_nothing(kit):
    assert kit.update([Stick(id="a", point=np.array([2.0, 2.0]), speed=FAST)],
                      1.0) == []


# -- how hard ------------------------------------------------------------
def test_a_harder_swing_is_louder(kit):
    pad = kit.pads[0]
    gentle = kit.velocity_for(MIN_STRIKE_SPEED + 20)
    hard = kit.velocity_for(MIN_STRIKE_SPEED + 1200)
    assert hard > gentle


def test_velocity_stays_inside_its_range(kit):
    assert kit.velocity_for(0.0) >= 0.3
    assert kit.velocity_for(99999.0) <= 1.0


def test_the_pad_remembers_how_hard_it_was_hit(kit):
    pad = kit.pads[0]
    swing(kit, pad, speed=FAST, now=2.0)
    assert pad.last_velocity > 0.3
    assert pad.last_hit == 2.0


def test_the_flash_fades_after_a_hit(kit):
    pad = kit.pads[0]
    swing(kit, pad, now=2.0)
    assert pad.glow(2.0) == pytest.approx(1.0)
    assert pad.glow(2.15) < 1.0
    assert pad.glow(5.0) == 0.0


def test_sensitivity_can_be_turned_down(kit):
    """Sitting far from the camera makes every swing slower in pixels."""
    pad = kit.pads[0]
    assert swing(kit, pad, speed=120.0) == []
    kit.min_speed = 80.0
    assert len(swing(kit, pad, speed=120.0, now=2.0)) == 1
