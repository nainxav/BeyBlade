# Beyblade

Video-based beyblade tracking for real-time visualization (e.g. TouchDesigner). Detects up to 3 beyblades in video, assigns stable IDs, and can stream positions via OSC.

## Features

- **Multi-object tracking** — Tracks up to 3 beyblades with persistent IDs (0, 1, 2)
- **Collision handling** — Hides markers during collisions/detection loss; V2 uses color histograms to reduce ID swapping
- **OSC output** — Sends positions to external apps (TouchDesigner, etc.) over UDP
- **Tunable** — Resolution scaling, contrast, stationary-object removal, and tracking parameters

## Requirements

- Python 3.8+
- [TouchDesigner](https://derivative.ca/) (optional, for visualization)

## Setup

```bash
# Clone and enter project
cd Beyblade

# Create virtual environment (recommended)
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
# source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

**Standard tracker (with OSC):**

```bash
python beyblade_tracker.py [video_source]
```

- `video_source`: path to a video file (e.g. `video.mp4`) or camera index (e.g. `0`). Omit for default camera.
- Sends OSC to `127.0.0.1:8000` by default (configurable in script).

**V2 tracker (color-based re-ID, no OSC in script):**

```bash
python beyblade_tracker_v2.py [video_source]
```

Use V2 when IDs tend to swap during collisions; it uses color to re-identify beyblades.

## OSC

When using `beyblade_tracker.py`, tracking data is sent as:

- **Address:** `/beyblades`
- **Arguments:** `x1, y1, active1, x2, y2, active2, x3, y3, active3`
  - `x`, `y`: position (pixel coordinates)
  - `active`: 1 if that ID is currently tracked, 0 if not

Configure IP and port in the script (e.g. `OSCSender(ip="127.0.0.1", port=8000)`). In TouchDesigner, use a **UDP In** CHOP or **OSC In** CHOP listening on the same port.

## Project structure

```
Beyblade/
├── beyblade_tracker.py    # Main tracker with OSC output
├── beyblade_tracker_v2.py # Tracker with color-based re-identification
├── requirements.txt
├── .gitignore
└── README.md
```

Video files (`.mp4`) and TouchDesigner project files (`.toe`) are not committed; add your own media and projects as needed.
