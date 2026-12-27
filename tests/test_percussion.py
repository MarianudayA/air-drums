"""Tests for drum synthesis and the drum mixer.

Each drum is checked for the property that actually makes it that drum -- a
kick is low, a hi-hat is high and short, a cymbal rings on -- plus the things
that make any sample safe to play: no DC offset, no clipping, silence at both
ends.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common.percussion import (CRASH, HAT, KICK, KIT_ORDER, OPEN_HAT,  # noqa: E402
                               SNARE, TOM_HIGH, TOM_LOW, DrumEngine, build_kit)

RATE = 44100


@pytest.fixture(scope="module")
def kit():
    return build_kit(RATE)


def peak_frequency(signal: np.ndarray, rate: int = RATE) -> float:
    spectrum = np.abs(np.fft.rfft(signal))
    return float(np.fft.rfftfreq(len(signal), 1 / rate)[int(np.argmax(spectrum))])


def energy_below(signal: np.ndarray, fraction: float = 0.85,
                 rate: int = RATE) -> float:
    """The frequency under which `fraction` of the energy sits."""
    power = np.abs(np.fft.rfft(signal)) ** 2
    freqs = np.fft.rfftfreq(len(signal), 1 / rate)
    return float(freqs[int(np.searchsorted(np.cumsum(power) / power.sum(), fraction))])


# -- every drum ----------------------------------------------------------
@pytest.mark.parametrize("name", KIT_ORDER)
def test_every_drum_is_playable(kit, name):
    sound = kit[name]
    assert len(sound) > 1000
    assert np.isfinite(sound).all()
    assert np.abs(sound).max() <= 1.0
    assert sound.dtype == np.float32


@pytest.mark.parametrize("name", KIT_ORDER)
def test_no_drum_carries_a_dc_offset(kit, name):
    """A decaying exponential with no oscillation pushes the speaker cone out
    and is felt rather than heard; it also eats headroom."""
    assert abs(float(kit[name].mean())) < 0.01


@pytest.mark.parametrize("name", KIT_ORDER)
def test_every_drum_ends_in_silence(kit, name):
    """A buffer cut off mid-swing clicks every time it is played."""
    assert np.abs(kit[name][-32:]).max() < 0.02


# -- each drum sounds like itself ----------------------------------------
def test_the_kick_is_low(kit):
    assert peak_frequency(kit[KICK]) < 120
    assert energy_below(kit[KICK]) < 400


def test_the_hat_is_high_and_short(kit):
    assert peak_frequency(kit[HAT]) > 4000
    assert len(kit[HAT]) / RATE < 0.2


def test_the_open_hat_rings_longer_than_the_closed_one(kit):
    assert len(kit[OPEN_HAT]) > len(kit[HAT])


def test_the_snare_has_both_a_tone_and_a_rattle(kit):
    """Tone alone is a tom; noise alone is a hiss."""
    assert peak_frequency(kit[SNARE]) < 500, "a tuned fundamental is present"
    assert energy_below(kit[SNARE]) > 5000, "and broadband noise on top of it"


def test_the_toms_are_tuned_apart(kit):
    assert peak_frequency(kit[TOM_HIGH]) > peak_frequency(kit[TOM_LOW])


def test_the_crash_rings_longest(kit):
    assert len(kit[CRASH]) > len(kit[SNARE]) * 3


def test_the_kick_falls_in_pitch(kit):
    """The pitch drop is what separates a kick from a low beep."""
    sound = kit[KICK]
    early = peak_frequency(sound[:2000])
    late = peak_frequency(sound[4000:12000])
    assert early > late


# -- the mixer -----------------------------------------------------------
def test_silence_until_something_is_triggered():
    engine = DrumEngine(RATE)
    assert np.abs(engine.render_seconds(0.1)).max() == 0.0


def test_a_trigger_makes_a_sound():
    engine = DrumEngine(RATE)
    engine.trigger(KICK)
    assert np.abs(engine.render_seconds(0.2)).max() > 0.05


def test_a_hit_finishes_and_frees_its_slot():
    engine = DrumEngine(RATE)
    engine.trigger(HAT)
    engine.render_seconds(0.5)
    assert engine.sounding == 0


def test_hitting_harder_is_louder():
    def peak(velocity):
        engine = DrumEngine(RATE)
        engine.trigger(SNARE, velocity)
        return float(np.abs(engine.render_seconds(0.3)).max())

    assert peak(1.0) > peak(0.3)


def test_a_drum_can_overlap_itself():
    """Fast hi-hat work retriggers before the previous hit has died away."""
    engine = DrumEngine(RATE)
    engine.trigger(OPEN_HAT)
    engine.render(256)
    engine.trigger(OPEN_HAT)
    engine.render(256)
    assert engine.sounding == 2


def test_a_whole_kit_at_once_does_not_clip():
    engine = DrumEngine(RATE)
    for name in KIT_ORDER:
        engine.trigger(name, 1.0)
    audio = engine.render_seconds(0.5)
    assert np.abs(audio).max() < 1.0
    assert np.isfinite(audio).all()


def test_too_many_hits_drops_the_oldest_rather_than_growing():
    engine = DrumEngine(RATE)
    for _ in range(60):
        engine.trigger(CRASH)
    engine.render(256)
    assert engine.sounding <= DrumEngine.MAX_PLAYING


def test_all_off_stops_everything():
    engine = DrumEngine(RATE)
    engine.trigger(CRASH)
    engine.render(256)
    engine.all_off()
    engine.render(256)
    assert engine.sounding == 0


def test_an_unknown_drum_is_ignored_quietly():
    engine = DrumEngine(RATE)
    engine.trigger("cowbell")
    assert np.abs(engine.render_seconds(0.1)).max() == 0.0


def test_render_returns_the_requested_block():
    engine = DrumEngine(RATE)
    block = engine.render(512)
    assert block.shape == (512,)
    assert block.dtype == np.float32
