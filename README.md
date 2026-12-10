# SisFall Fall-Detection Showcase (minimal build)

Upload a raw SisFall `.txt` recording and the site validates it, cuts it into 5 s windows
(50 % overlap) and renders the two time-frequency mosaics used in the thesis. The full plan is in
[`docs/SisFall_Website_Build_Plan.md`](docs/SisFall_Website_Build_Plan.md).

**What works now:** upload and validation, windowing, mosaics copied from your original pipeline script,
ViT activity classification, PatchCore anomaly scores from the four memory banks, and the **thesis-pipeline**
fall flag per window (ViT picks the activity, one PatchCore bank scores it).

**Not built yet:** the "fall-safe fusion" layer, Grad-CAM/heatmaps, explanations, event grouping and alerts
(plan Phases 3 to 7). The pixel-parity check needs two raw files (see Known caveats).

## Model files (put in `weights/`)

```
weights/ViT/best_ema.pt
weights/PatchCore_new/   memory_bank_{Walking,Jogging,Sitting,Standing_GettingUp}.pt + patchcore_summary.csv (+ patchcore_bank_extras_*.pt, unused)
weights/PatchCore_old/   the same files for the first set of banks
```

Each PatchCore folder is self-contained (its thresholds come from the CSV beside its banks). The default is
`PatchCore_new`; run with `PATCHCORE_SET=old` to use the old set.

The memory banks must end in `.pt`. A `.pt` file is itself a zip archive, so **do not unzip it**; if it arrived
named `.zip`, just rename it to `.pt`. The first run also downloads torchvision's WideResNet-50-2 ImageNet
weights (about 130 MB, needs internet once).

## Requirements

**Python 3.11 or 3.12** (PyTorch has no wheels for 3.14 yet). No GPU needed. Check with `python3 --version` (Mac) or `python --version` (Windows).
Get Python from <https://www.python.org/downloads/> if missing (on Windows tick "Add python.exe to PATH").

## Run on macOS

```bash
cd Thesis_Site
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python backend/app.py
```

## Run on Windows (PowerShell)

```powershell
cd Thesis_Site
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python backend\app.py
```

If PowerShell refuses to run the activate script, run once:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, or use Command Prompt instead:
`.venv\Scripts\activate.bat`.

## Use it

1. Open <http://127.0.0.1:7860> in a browser.
2. Drop a SisFall `.txt` file onto the page. No real data yet? Create a real SisFall file from `samples/ADL/` or `samples/Fall/`, e.g. `samples/Fall/Walking/F01_SA01_R01.txt`.
3. Click **Analyse all windows** (or one window). Each window takes about 8 to 10 s on a laptop CPU; the first one is slower while models load.

Stop the server with `Ctrl+C`.

## Tests

```bash
python -m pytest -q      # parity tests are skipped until the D14 raw files are added
```

## Layout

```
backend/app.py        Flask server: static page + /api/analyze, /api/window/<job>/<i>, /api/health
web/index.html        single-page UI (no build step)
fallcore/             io_validate.py, mosaic.py, physics.py, pipeline.py
config/constants.py   every value from plan Section 2
scripts/make_sample.py synthetic demo file
tests/                validation, windowing, mosaic size tests
```

## Known caveats

- **Parity not yet proven.** `fallcore/mosaic.py` now copies the owner's functions verbatim, but the pixel check
  (`tests/test_parity.py`) needs the raw `D14_SA01_R01.txt` and `D14_SA01_R02.txt` in `samples/ADL/`
  (the provided parity PNGs are from these). Until it passes, treat results as unconfirmed.
- The Sitting and Standing_GettingUp banks flag most normal activity (plan Section 3), so thesis-pipeline flags from those banks are unreliable.
- Not a medical device.
