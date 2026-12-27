"""Drum pad layout and strike detection.

A drum is triggered by a *movement*, not by presence. That is the whole
difference from the piano in project 3: there, a finger sitting on a key should
keep sounding the note; here, a hand resting on a pad must be silent, and only
the downward swing counts.

So a hit needs three things to be true at once: the stick is inside the pad, it
is travelling downward faster than a threshold, and it has not already hit this
pad on the way down. That last condition is a latch, cleared only when the
stick leaves the pad or starts moving back up -- without it a single slow swing
registers as a drum roll.

Hitting harder plays louder, which is most of what makes a drum feel real.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from common.percussion import (CRASH, HAT, KICK, OPEN_HAT, RIDE, SNARE,
                               TOM_HIGH, TOM_LOW)

MIN_STRIKE_SPEED = 260.0    # pixels per second downward before it counts
RELEASE_SPEED = 60.0        # rising this fast re-arms the stick
COOLDOWN = 0.07             # seconds before the same pad can sound again

# A rough kit layout, in fractions of the frame.
LAYOUT = (
    (CRASH, 0.13, 0.24, 0.115, "CRASH"),
    (RIDE, 0.87, 0.26, 0.115, "RIDE"),
    (OPEN_HAT, 0.30, 0.22, 0.085, "OPEN HH"),
    (HAT, 0.20, 0.46, 0.095, "HI-HAT"),
    (TOM_HIGH, 0.44, 0.32, 0.090, "TOM 1"),
    (TOM_LOW, 0.62, 0.32, 0.090, "TOM 2"),
    (SNARE, 0.37, 0.64, 0.115, "SNARE"),
    (KICK, 0.65, 0.68, 0.130, "KICK"),
)


@dataclass
class Pad:
    """One drum, and the circle you have to hit to play it."""

    sound: str
    label: str
    x: int
    y: int
    radius: int
    last_hit: float = 0.0
    last_velocity: float = 0.0

    @property
    def center(self) -> tuple[int, int]:
        return self.x, self.y

    def contains(self, point) -> bool:
        dx = float(point[0]) - self.x
        dy = float(point[1]) - self.y
        return dx * dx + dy * dy <= self.radius * self.radius

    def glow(self, now: float, seconds: float = 0.25) -> float:
        """1 right after a hit, fading to 0 -- for drawing the flash."""
        if not self.last_hit:
            return 0.0
        return float(np.clip(1.0 - (now - self.last_hit) / seconds, 0.0, 1.0))


@dataclass
class Stick:
    """A tracked point that can hit pads -- a fingertip, usually."""

    id: str
    point: np.ndarray
    speed: float = 0.0          # downward pixels per second, negative is up


def build_pads(width: int, height: int) -> list[Pad]:
    scale = min(width, height)
    return [Pad(sound=sound, label=label, x=int(width * fx), y=int(height * fy),
                radius=int(scale * fr))
            for sound, fx, fy, fr, label in LAYOUT]


class DrumKit:
    """Turns moving sticks into drum hits."""

    def __init__(self, width: int, height: int,
                 min_speed: float = MIN_STRIKE_SPEED):
        self.pads = build_pads(width, height)
        self.min_speed = min_speed
        self.hits = 0
        self._armed: dict[tuple[str, str], bool] = {}

    def pad_at(self, point) -> Pad | None:
        for pad in self.pads:
            if pad.contains(point):
                return pad
        return None

    def velocity_for(self, speed: float) -> float:
        """How hard the hit was, 0.3 to 1, from how fast the stick was moving."""
        over = max(0.0, speed - self.min_speed)
        return float(np.clip(0.3 + over / 1400.0, 0.3, 1.0))

    def update(self, sticks: list[Stick], now: float) -> list[tuple[Pad, float]]:
        """Feed this frame's sticks; returns the pads struck, with velocities."""
        struck: list[tuple[Pad, float]] = []
        inside: set[tuple[str, str]] = set()

        for stick in sticks:
            pad = self.pad_at(stick.point)
            if pad is None:
                continue
            key = (stick.id, pad.sound)
            inside.add(key)

            # Moving back up re-arms this stick, so the next swing can land.
            if stick.speed < -RELEASE_SPEED:
                self._armed[key] = True
                continue

            if stick.speed < self.min_speed:
                continue
            if not self._armed.get(key, True):
                continue
            if now - pad.last_hit < COOLDOWN:
                continue

            velocity = self.velocity_for(stick.speed)
            pad.last_hit = now
            pad.last_velocity = velocity
            self._armed[key] = False
            self.hits += 1
            struck.append((pad, velocity))

        # Leaving a pad entirely re-arms the stick against it.
        for key in list(self._armed):
            if key not in inside:
                self._armed[key] = True

        return struck

    @property
    def counts(self) -> dict[str, int]:
        return {pad.sound: 0 for pad in self.pads}
