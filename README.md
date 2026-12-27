# Air Drums

A drum kit laid out in the air. Swing a hand down into a pad and it plays;
swing harder and it plays louder. Your index and middle fingertips are the sticks.

## Try it — no coding needed (Windows)

1. Install [Python 3.12](https://www.python.org/downloads/release/python-31210/).
   During install, tick **"Add python.exe to PATH"**.
2. On this page, click **Code → Download ZIP**, then unzip it.
3. Double-click **`Start.bat`**. The first run sets everything up (a few
   minutes, once); after that it opens straight away.

You need a webcam. Everything runs on your computer — nothing is uploaded.

## Setup for developers (any OS)

```
git clone https://github.com/MarianudayA/air-drums.git
cd air-drums
python -m venv .venv
.venv\Scripts\activate          # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
python setup_models.py hand_landmarker.task
python c04_air_drum/air_drum.py
```

Tests: `pip install pytest && pytest -q`

## About

    python c04_air_drum/air_drum.py
    python c04_air_drum/air_drum.py --demo         # no camera, writes a WAV

Unlike the piano, resting a hand on a pad is silent — only the downward swing
counts, and the pad will not fire again until you lift back out of it. Every
drum is synthesised: a kick is a sine whose pitch falls off a cliff, a snare is
noise and a tuned tone decaying together, hats are noise with the low end
stripped out.

Keys:  q / ESC quit  |  [ easier to hit  |  ] harder to hit  |  m mute
       |  h hide overlay  |  d debug

## The interface

<img src="c04_air_drum/output/ui.png" width="640" alt="Creative project 4 — Air Drum on screen">

Captured with `--shot`, which renders the real display over a
synthetic backdrop — no camera, and nobody's room in the frame.
Point it at a live session with `--camera 0 --shot mine.png`.

## Run

```
python c04_air_drum/air_drum.py
```

<details><summary>Options</summary>

```
usage: air_drum.py [-h] [--camera CAMERA] [--width WIDTH] [--height HEIGHT]
                   [--sensitivity SENSITIVITY] [--demo] [--bars BARS]
                   [--bpm BPM] [--out OUT] [--debug] [--selftest N]
                   [--shot PATH]

Play drums in the air

options:
  -h, --help            show this help message and exit
  --camera CAMERA
  --width WIDTH
  --height HEIGHT
  --sensitivity SENSITIVITY
                        downward pixels per second needed to trigger a hit
  --demo                play a scripted beat without a camera and write a WAV
  --bars BARS           bars in the demo beat
  --bpm BPM
  --out OUT             where the demo WAV goes
  --debug
  --selftest N
  --shot PATH           save one composed frame, overlay included, to PATH and
                        exit
```

</details>

## Files

| File | Role |
| --- | --- |
| `air_drum.py` | Creative project 4 — Air Drum |
| `pads.py` | Drum pad layout and strike detection |

## License

MIT — see [LICENSE](LICENSE).
