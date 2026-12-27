"""Creative project 4 -- Air Drum.

A drum kit laid out in the air. Swing a hand down into a pad and it plays;
swing harder and it plays louder. Your index and middle fingertips are the sticks.

    python c04_air_drum/air_drum.py
    python c04_air_drum/air_drum.py --demo         # no camera, writes a WAV

Unlike the piano, resting a hand on a pad is silent -- only the downward swing
counts, and the pad will not fire again until you lift back out of it. Every
drum is synthesised: a kick is a sine whose pitch falls off a cliff, a snare is
noise and a tuned tone decaying together, hats are noise with the low end
stripped out.

Keys:  q / ESC quit  |  [ easier to hit  |  ] harder to hit  |  m mute
       |  h hide overlay  |  d debug
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pads import MIN_STRIKE_SPEED, DrumKit, Stick  # noqa: E402

from common.audio import Synth, write_wav  # noqa: E402
from common.camera import CameraStream  # noqa: E402
from common.hands import INDEX_TIP, MIDDLE_TIP, HandTracker  # noqa: E402
from common.hud import (AMBER, FpsMeter, GREEN, GREY, WHITE, lines, panel, save_shot,  # noqa: E402
                        status_bar, text)
from common.percussion import (CRASH, HAT, KICK, OPEN_HAT, SNARE,  # noqa: E402
                               TOM_HIGH, TOM_LOW, DrumEngine)

OUTPUT_DIR = Path(__file__).resolve().parent / "output"

PAD_COLORS = {
    KICK: (90, 90, 240), SNARE: (90, 220, 250), HAT: (200, 220, 120),
    OPEN_HAT: (180, 240, 160), TOM_HIGH: (240, 170, 90),
    TOM_LOW: (240, 130, 130), CRASH: (150, 200, 255), "ride": (200, 160, 255),
}

# The sticks: two fingertips per hand is enough for fast alternating hits.
STICK_TIPS = (INDEX_TIP, MIDDLE_TIP)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Play drums in the air")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--sensitivity", type=float, default=MIN_STRIKE_SPEED,
                    help="downward pixels per second needed to trigger a hit")
    ap.add_argument("--demo", action="store_true",
                    help="play a scripted beat without a camera and write a WAV")
    ap.add_argument("--bars", type=int, default=4, help="bars in the demo beat")
    ap.add_argument("--bpm", type=float, default=96.0)
    ap.add_argument("--out", help="where the demo WAV goes")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--selftest", type=int, default=0, metavar="N")
    ap.add_argument("--shot", metavar="PATH",
                    help="save one composed frame, overlay included, to PATH and exit")
    args = ap.parse_args(argv)
    # --shot reuses the selftest path, which builds exactly the frame imshow
    # would receive; 30 frames lets meters and state text settle first.
    if args.shot:
        args.selftest = args.selftest or 30
        if "camera" in vars(args):
            args.camera = -1     # synthetic backdrop: no webcam, nobody's room
    return args


def demo_beat(bars: int, bpm: float) -> list[tuple[float, str, float]]:
    """A plain backbeat: kick, snare, eighth-note hats, a crash to open."""
    beat = 60.0 / bpm
    events: list[tuple[float, str, float]] = []
    for bar in range(bars):
        origin = bar * 4 * beat
        events.append((origin, KICK, 1.0))
        events.append((origin + 2 * beat, KICK, 0.9))
        events.append((origin + 2.5 * beat, KICK, 0.55))
        events.append((origin + beat, SNARE, 0.95))
        events.append((origin + 3 * beat, SNARE, 1.0))
        for eighth in range(8):
            # Downbeats louder than offbeats is what makes it swing at all.
            loud = 0.75 if eighth % 2 == 0 else 0.42
            events.append((origin + eighth * beat / 2, HAT, loud))
        if bar == 0:
            events.append((origin, CRASH, 0.85))
        if bar == bars - 1:
            events.append((origin + 3.5 * beat, TOM_HIGH, 0.8))
            events.append((origin + 3.75 * beat, TOM_LOW, 0.9))
    return sorted(events)


def run_demo(args) -> int:
    engine = DrumEngine()
    events = demo_beat(args.bars, args.bpm)
    end = events[-1][0] + 2.5

    block = 256
    blocks = int(end * engine.sample_rate / block)
    pending = list(events)
    chunks = []
    for index in range(blocks):
        now = index * block / engine.sample_rate
        while pending and pending[0][0] <= now:
            _, sound, velocity = pending.pop(0)
            engine.trigger(sound, velocity)
        chunks.append(engine.render(block))

    audio = np.concatenate(chunks)
    out = Path(args.out) if args.out else OUTPUT_DIR / "air-drum-demo.wav"
    write_wav(out, audio, engine.sample_rate)
    print(f"rendered {len(audio) / engine.sample_rate:.1f}s, {len(events)} hits "
          f"at {args.bpm:.0f} bpm (peak {np.abs(audio).max():.2f}) -> {out}")
    print("hits by drum:", engine.triggered)
    return 0


def draw_pads(frame, kit: DrumKit, now: float) -> None:
    for pad in kit.pads:
        colour = PAD_COLORS.get(pad.sound, (200, 200, 200))
        glow = pad.glow(now)
        if glow > 0:
            # A struck pad flashes and swells briefly: the visual equivalent
            # of the sound, so you can see whether a swing registered.
            radius = int(pad.radius * (1.0 + 0.18 * glow))
            overlay = frame.copy()
            cv2.circle(overlay, pad.center, radius,
                       tuple(int(c) for c in colour), -1, cv2.LINE_AA)
            cv2.addWeighted(overlay, 0.45 * glow, frame, 1 - 0.45 * glow, 0, frame)
        cv2.circle(frame, pad.center, pad.radius,
                   tuple(int(c) for c in colour), 2 + int(2 * glow), cv2.LINE_AA)
        size = cv2.getTextSize(pad.label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0]
        text(frame, pad.label, (pad.x - size[0] // 2, pad.y + 6), 0.6, WHITE)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.demo:
        return run_demo(args)

    engine = DrumEngine()
    show_overlay = True
    debug = args.debug
    muted = False
    sensitivity = args.sensitivity
    fps_meter = FpsMeter()
    kit = None
    previous: dict[str, np.ndarray] = {}
    recent: list[str] = []
    last_time = time.time()

    synth = Synth(engine)
    try:
        synth.start()
        audio_ok = True
    except Exception as exc:
        print(f"audio unavailable ({exc}); running silently")
        audio_ok = False

    try:
        with CameraStream(args.camera, args.width, args.height) as cam, \
                HandTracker(max_hands=2) as tracker:
            window = "Air Drum"
            if not args.selftest:
                cv2.namedWindow(window, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(window, 1120, 630)

            rendered = 0
            while True:
                frame = cam.read()
                if frame is None:
                    continue
                h, w = frame.shape[:2]
                if kit is None:
                    kit = DrumKit(w, h, min_speed=sensitivity)

                now = time.time()
                dt = min(0.1, max(1e-3, now - last_time))
                last_time = now
                fps = fps_meter.tick()

                hands = tracker.process(frame)

                sticks: list[Stick] = []
                seen: set[str] = set()
                for slot, hand in enumerate(hands[:2]):
                    for tip in STICK_TIPS:
                        name = f"{slot}:{tip}"
                        seen.add(name)
                        point = hand.pts[tip].astype(np.float32)
                        last = previous.get(name)
                        speed = 0.0 if last is None else (point[1] - last[1]) / dt
                        previous[name] = point
                        sticks.append(Stick(id=name, point=point, speed=float(speed)))
                for stale in set(previous) - seen:
                    del previous[stale]

                kit.min_speed = sensitivity
                for pad, velocity in kit.update(sticks, now):
                    if not muted:
                        engine.trigger(pad.sound, velocity)
                    recent.append(f"{pad.label} {velocity:.2f}")
                    del recent[:-6]

                # -- draw ------------------------------------------------
                cv2.convertScaleAbs(frame, dst=frame, alpha=0.5)
                draw_pads(frame, kit, now)

                for stick in sticks:
                    x, y = int(stick.point[0]), int(stick.point[1])
                    swinging = stick.speed > sensitivity
                    cv2.circle(frame, (x, y), 10 if swinging else 7,
                               (120, 240, 255) if swinging else (160, 160, 160),
                               -1 if swinging else 2, cv2.LINE_AA)

                if show_overlay:
                    panel(frame, 0, 0, 300, 74, alpha=0.45)
                    text(frame, f"{kit.hits} hits", (16, 42), 0.9, WHITE, 2)
                    text(frame, f"swing speed to hit: {sensitivity:.0f} px/s"
                               f"{'   MUTED' if muted else ''}"
                               f"{'' if audio_ok else '   no audio device'}",
                         (16, 66), 0.45, AMBER if muted or not audio_ok else GREY)
                    if recent:
                        # Below the ride, which fills the top-right corner.
                        lines(frame, recent, x=w - 210, y=int(h * 0.46), scale=0.45,
                              line_h=18, color=GREY)
                    if not sticks or not kit.hits:
                        prompt = ("swing your fingers down into a circle" if sticks
                                  else "raise a hand to play")
                        tw = cv2.getTextSize(prompt, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 1)[0][0]
                        # The gap between the toms and the snare.
                        text(frame, prompt, ((w - tw) // 2, int(h * 0.48)), 0.9, WHITE)
                    if debug:
                        fastest = max((s.speed for s in sticks), default=0.0)
                        lines(frame, [
                            f"sticks    {len(sticks)}",
                            f"fastest   {fastest:6.0f} px/s",
                            f"sounding  {engine.sounding}",
                            f"underruns {synth.underruns}",
                        ], x=w - 230, y=h - 190, scale=0.45, line_h=18, color=GREY)
                    status_bar(frame, fps, "[ easier   ] harder   m mute   h overlay")

                rendered += 1
                if args.selftest:
                    if rendered >= args.selftest:
                        fastest = max((s.speed for s in sticks), default=0.0)
                        print(f"selftest ok: {rendered} frames, {fps:.1f} FPS, "
                              f"pads={len(kit.pads)}, sticks={len(sticks)}, "
                              f"hits={kit.hits}, fastest={fastest:.0f} px/s, "
                              f"audio={audio_ok}")
                        if args.shot:
                            save_shot(args.shot, frame)
                        break
                    continue

                cv2.imshow(window, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("["):
                    sensitivity = max(60.0, sensitivity - 40.0)
                if key == ord("]"):
                    sensitivity = min(1200.0, sensitivity + 40.0)
                if key == ord("m"):
                    muted = not muted
                if key == ord("h"):
                    show_overlay = not show_overlay
                if key == ord("d"):
                    debug = not debug
                if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        synth.stop()
        cv2.destroyAllWindows()

    print(f"{kit.hits if kit else 0} hits")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
