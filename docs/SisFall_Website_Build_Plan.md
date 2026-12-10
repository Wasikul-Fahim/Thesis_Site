# SisFall Fall-Detection Showcase Website: Build Plan for Claude Code

> **Who this file is for:** Claude Code, building the site across several sessions.
> **Owner:** Wasikul Hasan Fahim (CSE thesis: wearable-sensor fall detection on SisFall).
> **Put this file at:** `docs/BUILD_PLAN.md` in the new repository. Phase 0 creates a short `CLAUDE.md` that points here.

---

## 0. How to work with this plan (read first, every session)

1. At the start of **every** session, read `CLAUDE.md`, then this file, then `PROGRESS.md`. Continue from the first unchecked task in `PROGRESS.md`.
2. Work **one phase at a time**. Each phase ends at a **STOP POINT**: run its acceptance checks, update `PROGRESS.md` (what was done, what is next, any open questions), and commit with message `phase N: <summary>`.
3. If the session is about to run out, stop at the nearest clean point, update `PROGRESS.md` with the exact next step, and commit even if the phase is half done (prefix the commit message `WIP`).
4. **Never change the model math.** The mosaic generation, the ViT preprocessing and the PatchCore scoring must reproduce the training code exactly (Section 2). Anything new (the fusion decision layer, explanations, physics features) sits *on top of* the unchanged models and is clearly labelled as such in code and on the site.
5. When something in this plan contradicts what you find in the owner's files, **stop and ask the owner**. Do not guess.
6. Large binary files (weights, memory banks) are **never** committed to git. They are stored in a Hugging Face model repository and downloaded at start-up (Phase 0).
7. Prefer small, testable modules. Every phase adds tests to `tests/`.

---

## 1. What the website does (one paragraph)

A visitor uploads a raw SisFall-format `.txt` recording (accelerometer and gyroscope samples at 200 Hz). The site checks the file, cuts it into 5-second windows with 50 % overlap, turns every window into the same two time-frequency mosaic images used in training, runs the **ViT-B/16 activity classifier** on one mosaic and **four activity-specific PatchCore anomaly detectors** on the other, combines the results, and shows: the activity in every window (with an explanation of *why*), whether and *when* a fall happened (with an explanation of *why*), and an alert the moment a fall window appears.

---

## 2. Source of truth: facts extracted from the owner's code

These values come from `SisFall_RGB_Mosaic_images_Pipeline.py`, `vit-training.ipynb` and `sisfall-patchcore-train5.ipynb`. Reproduce them exactly.

### 2.1 Input format

| Item | Value |
|---|---|
| File | SisFall `.txt`, one sample per line, 9 comma-separated columns, lines end with `;` |
| Columns used | Acc1 (ADXL345) = columns 0,1,2 (X,Y,Z); Gyro (ITG3200) = columns 3,4,5. Acc2 (columns 6,7,8) is read but **not used** |
| Sampling rate | 200 Hz (assumed, cannot be read from the file) |
| Parser | `read_df()` from the pipeline: tries separators `[,\s]+`, `,`, `\s+`; strips `;`; drops all-empty columns. Require at least 9 columns (`MIN_COLS = 9`) |
| Filename pattern (optional) | `D01_SA01_R01.txt` (ADL) or `F05_SE06_R03.txt` (fall). If present, used **only** to show ground truth |

### 2.2 Mosaic generation (port `SisFall_RGB_Mosaic_images_Pipeline.py` verbatim)

| Setting | Value |
|---|---|
| Normalisation | `normalize()` on the **whole file**, once per axis: subtract mean, divide by max abs (peak to [-1, 1]) |
| Windows | `build_segments()`: 5.0 s, 50 % overlap (hop 2.5 s), **full-length windows only** |
| Context pad | 3.0 s each side (`get_context_slice`) |
| CWT | Morlet `'morl'`, scales 1..128, `pywt.cwt(..., sampling_period=1/200)`, magnitude |
| STFT | Hann, nperseg 256, noverlap 128, nfft 256, `scaling='spectrum'`, `10*log10(Sxx+1e-12)`, edge-frame insertion (Bug-4/5 fixes) |
| Kurtogram | Sliding excess kurtosis over CWT magnitude rows `scales[8:]`, window 128, step 64, `scipy.stats.kurtosis(fisher=False, bias=False) - 3` |
| Colour maps | scalogram `viridis`, spectrogram `inferno`, kurtogram `cividis` |
| Colour bounds (HARDCODED, used for training) | scalogram (3.787852656958628e-05, 3.6432822492929433); spectrogram (-110.90984930891089, -16.119357656447107); kurtogram (-7.1396121267864565, 7.1396121267864565) |
| Rendering | matplotlib Agg, figure 8.0 x 4.5 in, 150 dpi, black background, no axes; PNG to memory; PIL `.convert('RGB').resize((224,224), LANCZOS)`; then `.convert('L')` (BT.601 luma) |
| RGB packing | each representation: X axis -> R, Y -> G, Z -> B (three grayscale renders stacked) |
| `Mosaic_ADL_2x2` (ViT input) | rows [Acc1, Gyro] x cols [scalogram, spectrogram]; each 224 cell LANCZOS-resized to 188; 8 px black gutters; canvas **384 x 384** |
| `Mosaic_PatchCore_2x2` (PatchCore input) | rows [Acc1, Gyro] x cols [scalogram, kurtogram]; 224 cells; 8 px gutters; canvas **456 x 456** |

Note: images in training went through a PNG save and reload. PNG is lossless, so in-memory PIL images are identical; the parity test (Phase 1) confirms this.

### 2.3 ViT-B/16 activity classifier (from `vit-training.ipynb`)

| Item | Value |
|---|---|
| Architecture | `torchvision.models.vit_b_16(weights=None, image_size=384)`; head replaced by `nn.Sequential(OrderedDict(dropout=nn.Dropout(0.2), head=nn.Linear(768, 15)))` |
| Checkpoint to use | `checkpoints/best_ema.pt` (selected by validation accuracy: EMA, 98.13 %, epoch 23, stage C_all). File is a dict `{"model": state_dict, "meta", "classes", "config"}`; weights were saved from `ema.module`, so keys have no `module.` prefix (strip it defensively anyway, and drop `n_averaged` if present) |
| Input | the 384 x 384 ADL mosaic; `Resize((384,384))` (a no-op), `ToTensor()`, `Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225))` |
| TTA | training reported 3-crop TTA (100 %, 95 %, 90 % centre crops, softmax averaged). **No-TTA was as good**: test accuracy 98.14 % without TTA vs 98.06 % with it. Default **TTA off** (3x cheaper); keep it as an option |
| Classes (index order, read from the checkpoint and assert it matches) | 0 Walking_Slow, 1 Walking_Fast, 2 Jogging, 3 Stairs_Slow, 4 Stairs_Fast, 5 Sitting, 6 Collapse_Into_Chair, 7 Lying_Slow_SitAgain, 8 Lying_Fast_SitAgain, 9 Back_Lateral_Change, 10 Standing_KneeBend, 11 Standing_NoKneeBend, 12 Car_InOut, 13 Stumble_Walking, 14 Gentle_Jump |
| D-code merge | D03+D04 -> Jogging; D07..D10 -> Sitting; the rest one class each |
| Grad-CAM | hook `encoder.layers[-1].ln_1`; drop the class token; weights = gradient averaged over the 576 tokens; ReLU of the weighted sum; reshape 24 x 24; bilinear upsample to 384; divide by max |
| Reported test metrics | accuracy 98.06 % (TTA), macro-F1 0.9754, 95 % CI (trial-clustered bootstrap) 97.39 to 98.60 %; 48 errors of 2,470, 34 of them in the sit/stand/lying/car "weak group" |
| Grad-CAM region share (200 test windows) | Acc1-Scalogram 37.9 %, Acc1-Spectrogram 28.4 %, Gyro-Spectrogram 23.9 %, Gyro-Scalogram 8.9 %, gutters 1.0 % |
| Known confusions (test) | Standing_KneeBend -> Sitting (7), Sitting -> Standing_NoKneeBend (5), Lying_Fast -> Lying_Slow (5), Sitting -> Collapse_Into_Chair (4) |

### 2.4 PatchCore (from `sisfall-patchcore-train5.ipynb`)

| Item | Value |
|---|---|
| Backbone | `torchvision.models.wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1)`, frozen, `eval()` |
| Input | the 456 x 456 PatchCore mosaic; `Resize((224,224))`, `ToTensor()`, ImageNet normalisation |
| Patch features | forward hooks on `layer2` and `layer3`; each passed through `AvgPool2d(3, stride=1, padding=1)`; `layer3` bilinearly resized (align_corners=False) to `layer2`'s 28 x 28; concatenated -> 1536-dim; 784 patches per image |
| Score | `torch.cdist(patches, memory_bank)` -> min over bank per patch -> **max over patches** = image anomaly score |
| Heatmap | the 784 per-patch min distances as 28 x 28, bilinear upsample to 224; colour scale fixed to the bank's calibration range (never per-image auto-scaling) |
| Memory banks (owner's `.pt` files) | `memory_bank_Walking.pt` (1600 x 1536), `memory_bank_Jogging.pt` (1600), `memory_bank_Sitting.pt` (3200), `memory_bank_Standing_GettingUp.pt` (800) |
| Decision | `score >= threshold` -> anomaly (fall) |
| Fall-type routing used in training | Walking: F01-F04, F06, F07; Jogging: F05; Sitting: F10-F15; Standing_GettingUp: F08, F09 |
| Normal ("good") data per bank | Walking: D01, D02; Jogging: D03, D04; Sitting: D07-D10; Standing_GettingUp: D11 (Collapse_Into_Chair) |

**Thresholds and calibration ranges** (from `patchcore_summary.csv`; prefer the CSV itself if the owner provides it):

| Bank | threshold | calib_min | calib_max | recall | specificity (ADL test) | pre-fall specificity | ROC-AUC |
|---|---|---|---|---|---|---|---|
| Walking | 2.356942 | 2.090263 | 3.461264 | 99.86 % | 91.97 % | 12.0 % | 0.9996 |
| Jogging | 2.310135 | 2.051750 | 3.404443 | 100 % | 90.14 % | 19.2 % | 0.9992 |
| Sitting | 2.312291 | 2.280744 | 2.845489 | 99.86 % | **3.56 %** | 5.9 % | **0.807** |
| Standing_GettingUp | 2.450673 | 2.380295 | 3.063773 | 100 % | **14.04 %** | 22.0 % | **0.757** |

GPU numerics: PatchCore was scored on a T4 (no TF32). On any Ampere-or-newer GPU set `torch.backends.cudnn.allow_tf32 = False` and `torch.backends.cuda.matmul.allow_tf32 = False` so scores near a threshold do not flip.

---

## 3. The routing problem: analysis and the design decision

The owner's concern: a fall window might be classified by the ViT as "Sitting" (with low confidence), then checked by the Sitting PatchCore, causing errors. The notebook outputs show the situation is different from that, and in some ways worse.

### 3.1 What the evidence shows

1. **The ViT cannot say "fall".** It was trained on 15 daily activities only, and softmax always picks one of them. Every fall window will be labelled as *some* daily activity. Low confidence is a useful hint, but softmax confidence is not a reliable "this is something new" detector: a fall can be labelled confidently as `Stumble_Walking`, `Lying_Fast_SitAgain` or `Back_Lateral_Change`, which genuinely look similar.

2. **Routing to the Sitting bank does not cause missed falls, it causes false alarms.** The Sitting bank's threshold (2.312) sits almost at the bottom of its calibration range (2.281 to 2.845). It flags **96 % of normal sitting windows** as falls (specificity 3.56 %, ROC-AUC 0.81). So a fall routed there will almost certainly be flagged, but so will ordinary sitting. Standing_GettingUp has the same problem (specificity 14 %, ROC-AUC 0.76). Walking and Jogging banks are excellent (ROC-AUC above 0.999, specificity about 90 %).

3. **The real cause of missed falls is routing to a class with no bank.** Only 5 of the 15 ViT classes map to a bank (Walking_Slow, Walking_Fast, Jogging, Sitting, Collapse_Into_Chair). If a fall window is labelled `Stairs_*`, `Lying_*`, `Back_Lateral_Change`, `Car_InOut`, `Standing_*`, `Stumble_Walking` or `Gentle_Jump`, the notebook's integration sketch has no detector to send it to, and the fall is silently missed.

4. **Pre-fall windows light up too.** On calm windows taken from *before* the impact in fall recordings, specificity is only 6 to 22 % for all four banks. On the website this would paint most of a fall recording red, not just the impact. Two likely causes, which the Phase 4 harness should confirm:
   - *Threshold choice.* Each threshold is the minimum anomaly score in the calibration half ("100 % recall by construction"). Those anomaly labels came from a heuristic (the top-2 kurtogram-intensity windows of each trial, about 40 % of all fall windows), so one calm window mislabelled as "impact" drags the threshold down.
   - *Whole-file normalisation.* `normalize()` divides each axis by its peak over the **whole file**. In a fall file the peak is the impact, which is far larger than any step, so every pre-fall window is scaled down relative to ADL recordings. The scalogram colours use fixed absolute bounds, so these windows look darker than any normal window the memory bank has seen. (The kurtogram is scale-invariant; the scalogram is not.)

5. **Overlap and timing.** A 15 s fall recording gives 5 windows (0-5, 2.5-7.5, 5-10, 7.5-12.5, 10-15 s). An impact at about 7 s appears in two windows. Windows after the impact show a person lying still: never seen by the ViT (it will say Lying or Back_Lateral) and excluded from PatchCore calibration, so their behaviour is undefined.

6. **Honesty note for the site.** The ViT used a window-wise split: every subject is in train, validation and test, and 96.8 % of test windows share a recording with training windows. SisFall ADL files uploaded to the demo were therefore mostly seen in training, so activity accuracy on them is optimistic for new people. Fall files were never seen by the ViT.

### 3.2 Design decision: "fall-safe fusion" on top of the unchanged models

The site keeps the thesis pipeline exactly as trained and adds a separately labelled decision layer.

| Step | What it does | Why |
|---|---|---|
| A. Score every window against **all four** banks | One WideResNet forward pass per window, then four nearest-neighbour searches (cheap) | Routing can no longer cause a missed fall; every bank's opinion is available for explanation |
| B. Normalised margins | `m_g = (score_g - threshold_g) / (calib_max_g - calib_min_g)`; positive = anomalous for bank g | Puts the four banks on a comparable scale |
| C. **Soft routing** | Map **all 15** ViT classes to a bank (table below); `w_g` = sum of ViT probabilities of the classes mapped to g; fused margin `M = sum_g w_g * m_g` | Low-confidence windows are judged by several banks in proportion to the ViT's belief, instead of a hard top-1 choice |
| D. Uncertainty fallback | If ViT top-1 probability < `uncertain_conf` (default 0.5), also report `M_min = min_g m_g` ("is this window normal for *any* learned activity?") and use the stricter of the two rules set in config | Covers out-of-distribution windows (a fall) without trusting a misleading label |
| E. Physical impact gate (enabled after Phase 4) | Peak Acc1 magnitude in g within the window must reach `impact_g`; optionally posture change / stillness after the impact | Stops calm pre-fall windows and the low-specificity banks from raising alarms; a fall without an impact is physically implausible |
| F. Temporal events | Merge consecutive flagged windows into one **fall event**; impact time = time of peak acceleration inside the event | One alert per fall, with a time, instead of a run of red windows |
| G. Two decisions shown side by side | "Thesis pipeline" (hard route, the 5-class mapping, `score >= threshold`) and "Fall-safe fusion" (A-F) | The site demonstrates the problem and the fix, both defensible in the viva |

**Default class-to-bank map (for soft routing).** Phase 4 replaces it with a data-driven map (each ADL class goes to the bank under which its own windows score lowest). Entries marked `~` are approximate and are shown as such on the site.

| Bank | ViT classes |
|---|---|
| Walking | Walking_Slow, Walking_Fast, ~Stairs_Slow, ~Stairs_Fast, ~Stumble_Walking |
| Jogging | Jogging, ~Gentle_Jump |
| Sitting | Sitting, ~Lying_Slow_SitAgain, ~Lying_Fast_SitAgain, ~Back_Lateral_Change, ~Car_InOut |
| Standing_GettingUp | Collapse_Into_Chair, ~Standing_KneeBend, ~Standing_NoKneeBend |

**Thesis-mode map** (as in the notebook): Walking_Slow/Fast -> Walking, Jogging -> Jogging, Sitting -> Sitting, Collapse_Into_Chair -> Standing_GettingUp, every other class -> "no detector for this activity" (shown explicitly, never silently "normal").

Until Phase 4 runs, the site uses `config/decision_config.default.json` (soft routing, original thresholds, impact gate off) and shows a small "fusion not yet calibrated" note. After Phase 4, `config/decision_config.json` holds the calibrated values and the note disappears.

---

## 4. Architecture and free deployment

### 4.1 Hosting reality (checked December 2026; re-check at deployment time)

- Hugging Face now says Gradio and Docker Spaces running on compute need a paid plan, while Static Spaces stay free. **Exception:** free personal accounts (verified email, account older than 30 days) can host up to 2 **Gradio** Spaces on **ZeroGPU**. ZeroGPU is Gradio-only, gives free users about 5 minutes of GPU time per day per visitor account, and supports PyTorch 2.8+ with Python 3.10 or 3.12.
- Free general-purpose hosts with 512 MB RAM (Render, Koyeb free tiers) are too small: ViT-B/16 (about 330 MB of weights) plus WideResNet-50-2 (about 130 MB) plus PyTorch need roughly 1.5 to 2 GB.

### 4.2 Chosen architecture

```
 Browser (static React app)  ──@gradio/client──►  Backend: Gradio app on HF ZeroGPU Space
   - free host: HF Static Space,                    - CPU: validation + mosaic generation
     GitHub Pages or Netlify                        - GPU (@spaces.GPU): ViT + Grad-CAM + PatchCore
   - "Demo mode": precomputed results               - weights pulled from a HF *model* repo
     bundled as JSON, works even if                 - results cached by file hash
     the backend is asleep
```

- **One backend codebase** (`fallcore` Python package + `backend/app.py` Gradio app). The same app runs on a laptop CPU (`python backend/app.py`), in Docker, or on ZeroGPU. On ZeroGPU, `@spaces.GPU` only wraps the inference function; it has no effect elsewhere.
- **ZeroGPU rules to follow:** load models at module level and move them to `cuda` there (ZeroGPU emulates CUDA outside decorated functions); generate all mosaics on CPU first, then make **one** GPU call for all windows; give `@spaces.GPU(duration=...)` a callable that scales with the number of windows.
- **Fallbacks if ZeroGPU is unavailable on the owner's account:** (a) run the backend on the owner's laptop and expose it with a free Cloudflare quick tunnel (`cloudflared tunnel --url http://localhost:7860`) for the defence day; (b) Google Cloud Run (has a free monthly allowance, needs a billing account); (c) Oracle Cloud Always Free ARM VM. Demo mode keeps the site usable in all cases.

### 4.3 Repository layout

```
sisfall-fall-demo/
├── CLAUDE.md                      # 3 lines: read docs/BUILD_PLAN.md and PROGRESS.md first
├── PROGRESS.md                    # phase checklist + "next step" (kept up to date)
├── docs/BUILD_PLAN.md             # this file
├── reference/                     # owner's original files, read-only
│   ├── SisFall_RGB_Mosaic_images_Pipeline.py
│   ├── vit-training.ipynb
│   └── sisfall-patchcore-train5.ipynb
├── config/
│   ├── constants.py               # every value from Section 2 (single source)
│   ├── decision_config.default.json
│   ├── decision_config.json       # written by Phase 4 (optional)
│   └── class_profiles.json        # written by Phase 4 (optional)
├── fallcore/                      # framework-free Python package
│   ├── io_validate.py             # parsing + validation report (Section 7.1)
│   ├── mosaic.py                  # verbatim port of the pipeline (in-memory)
│   ├── physics.py                 # unit conversion + impact/cadence/posture features
│   ├── models/vit.py              # build, load, predict, Grad-CAM
│   ├── models/patchcore.py        # extractor, 4 banks, scores, heatmaps
│   ├── decision.py                # thesis rule, fusion rule, events
│   ├── explain.py                 # deterministic explanation text
│   ├── pipeline.py                # analyze(file) -> result dict (+ progress callback)
│   ├── assets.py                  # download/verify weights from HF model repo
│   └── cli.py                     # python -m fallcore.cli analyze file.txt
├── backend/app.py                 # Gradio app (API + minimal fallback UI)
├── frontend/                      # React + Vite + TypeScript + Tailwind
├── calibration/harness.ipynb      # Phase 4, run on Kaggle
├── scripts/                       # convert_vit_checkpoint.py, precompute_demo.py, ...
├── samples/                       # a few SisFall .txt files for tests/demo
└── tests/
```

---

## 5. Assets the owner must provide (Phase 0 checklist)

| # | File | Where it is | Notes |
|---|---|---|---|
| 1 | `best_ema.pt` | ViT run output: `sisfall_vit_output/vit_b16_384_swag_e2e_384_window/checkpoints/` | 328.5 MB. Not `last.pt` (contains optimiser state) |
| 2 | `memory_bank_Walking.pt`, `memory_bank_Jogging.pt`, `memory_bank_Sitting.pt`, `memory_bank_Standing_GettingUp.pt` | PatchCore notebook output: `/kaggle/working/patchcore_models/` | These are the four `.pt` files the owner has |
| 3 | `patchcore_summary.csv` | same folder | If missing, use the table in Section 2.4 |
| 4 | Original pipeline script + both notebooks | owner | Copy into `reference/` |
| 5 | 6 to 10 raw SisFall `.txt` files | SisFall dataset | Include at least: D01 (walking, 100 s), D04 (jogging), D07 (sitting), D11, D17, F01, F05, F09, F13. Check SisFall's terms before putting raw files in a **public** repo |
| 6 | **Parity set:** for 3 of those files, the matching training PNGs from `Generated_Images_Mosaic/Mosaic_ADL_2x2/...` and `.../Mosaic_PatchCore_2x2/...` | owner's generated dataset | Needed to prove the website makes identical images (Phase 1) |
| 7 | (optional) `results/test_metrics.json`, `test_confusion_matrix.csv`, `gradcam_region_mass.csv`, `test_per_class_metrics.csv` from the ViT run | ViT run output | Shown on the "Method" page |

---

## 6. Phases

Each phase lists **Goal**, **Tasks**, **Acceptance checks** and a **STOP POINT**. Phases 0 to 3 give a working offline engine; 5 to 8 the website; 4 improves accuracy and can run any time after Phase 2; 9 deploys; 10 polishes.

### Phase 0: Repository, assets and model loading

**Goal:** a repo that can load every model and prints a health report.

Tasks:
1. Create the layout in Section 4.3, a Python 3.11 (or 3.12) virtual environment, `pyproject.toml`, `.gitignore` (ignore `*.pt`, `weights/`, `cache/`, `node_modules/`).
2. Write `CLAUDE.md`:
   ```
   Read docs/BUILD_PLAN.md, then PROGRESS.md, before doing anything.
   Never change preprocessing or model math (BUILD_PLAN Section 2). Ask the owner when unsure.
   Update PROGRESS.md and commit at every STOP POINT.
   ```
3. Write `PROGRESS.md` with a checkbox per phase task.
4. Pin dependencies: `torch`, `torchvision` (CPU wheels locally), `numpy`, `scipy`, `pandas`, `PyWavelets`, `matplotlib`, `pillow`, `gradio`, `huggingface_hub`, `pytest`. Record exact versions in `requirements.txt`. Ask the owner which `matplotlib`, `pillow` and `PyWavelets` versions generated the training images; if unknown, rely on the parity test.
5. `scripts/convert_vit_checkpoint.py`: load `best_ema.pt` with `weights_only=False` (the owner's own trusted file), strip any `module.` prefix, drop `n_averaged`, assert the class list equals Section 2.3, save `vit_b16_sisfall.pt` = `{"state_dict", "classes", "source": "best_ema.pt", "val_acc"}`.
6. Create a Hugging Face **model** repo (for example `<owner>/sisfall-fall-models`) and upload: `vit_b16_sisfall.pt`, the four memory banks, `patchcore_summary.csv`, and `wide_resnet50_2-95faca4d.pth` (torchvision's file, so start-up does not depend on PyTorch's download server). `fallcore/assets.py` downloads them with `huggingface_hub.hf_hub_download` into `weights/`, checks SHA-256 against `config/assets_manifest.json`, and reads the repo id from an environment variable.
7. `fallcore/models/vit.py` and `patchcore.py`: build models, load weights, `eval()`, no gradients by default. Memory banks loaded with `torch.load(..., weights_only=True)` (plain tensors); assert shapes (N x 1536).
8. `python -m fallcore.cli health` prints: device, versions, ViT parameter count (86.1 M), class list, bank shapes, thresholds.

Acceptance: `health` runs on CPU with no errors; `pytest tests/test_assets.py` passes (shapes, class order, thresholds parsed).

**STOP POINT 0.**

### Phase 1: Input validation and exact mosaic generation

**Goal:** `.txt` in, validation report plus per-window ADL and PatchCore mosaics out, pixel-identical to training.

Tasks:
1. `fallcore/mosaic.py`: copy the pipeline functions **verbatim** (`read_df`, `normalize`, `get_context_slice`, `build_segments`, `render_to_grayscale`, `_cwt_matrix`, `_stft_matrix`, `_kurtogram_matrix`, `gen_rgb_scalogram`, `gen_rgb_spectrogram`, `gen_rgb_kurtogram`, `build_mosaic`). Remove only disk writes and folder logic. All constants come from `config/constants.py`. Hardcoded bounds as in Section 2.2.
2. Public function `make_mosaics(df) -> list[Window]` where `Window = {index, t0, t1, adl_mosaic: PIL 384x384, pc_mosaic: PIL 456x456, raw_slice}`. Compute each device's three representations once per window and reuse them for both mosaics, as the original does.
3. Window naming must match the original: `_T{t0:.1f}-{t1:.1f}s` only when there is more than one window.
4. `fallcore/io_validate.py`: produce a structured report (Section 7.1) **before** any heavy work. Hard errors stop the job with a clear message; warnings continue.
5. Speed: rendering is the bottleneck (18 matplotlib renders per window). Use a `ProcessPoolExecutor` over windows (one figure per process at a time; matplotlib is not thread-safe). Do **not** lower DPI or skip steps: that breaks parity. Measure seconds per window on the laptop and record it in `PROGRESS.md`.
6. Progress callback: `on_progress(stage, done, total, message)`.
7. **Parity test** `tests/test_parity.py`: for the parity set (asset 6), generate the mosaics for the same files and windows and compare with the training PNGs. Pass criterion: identical arrays; if not identical, report max and mean absolute pixel difference and the share of differing pixels. If the difference is more than 1 grey level on more than 0.1 % of pixels, **stop and tell the owner** (likely library-version or pipeline-version mismatch: the PatchCore notebook mentions `..._FINAL_v5.py`, the provided script is labelled v2).
8. Unit tests for validation (Section 7.1 codes), segment counts (15 s -> 5 windows; 100 s -> 39; 4.9 s -> error E005).

Acceptance: parity test passes (or the owner has accepted a documented difference); `python -m fallcore.cli mosaics samples/F05_SA01_R01.txt --out /tmp/x` writes the mosaics for inspection.

**STOP POINT 1.**

### Phase 2: Model inference and per-model explanations

**Goal:** for each window: ViT probabilities and Grad-CAM; PatchCore scores, margins and heatmaps for all four banks.

Tasks:
1. ViT: batch all windows; preprocessing per Section 2.3; optional TTA flag. Output 15 probabilities, top-3, entropy.
2. Grad-CAM exactly as Section 2.3 for the top-1 class (and on request for another class). Return the **24 x 24** map (small, sent to the browser) plus quadrant shares using the training mask logic: cell 188, gutter 8 on a 384 canvas -> regions Acc1-Scalogram, Acc1-Spectrogram, Gyro-Scalogram, Gyro-Spectrogram, gutters.
3. PatchCore: one WideResNet forward per window; for each bank compute the image score, the 28 x 28 per-patch map and the peak quadrant (split at 114 px on the 224 image, as in the heatmap notebook: Acc1/Gyro by row, Scalogram/Kurtogram by column). Compute margins `m_g`. Disable TF32 (Section 2.4).
4. `fallcore/physics.py` (new, labelled "signal descriptors, not part of the trained models"):
   - Unit conversion (verify against the SisFall `Readme.pdf`; these are the values commonly given there): Acc1 ADXL345 13-bit, ±16 g -> `g = raw * 32 / 8192`; Gyro ITG3200 16-bit, ±2000 °/s -> `dps = raw * 4000 / 65536`. If the median Acc1 magnitude is not near 1 g, report warning W104 and try "already in g" or "already in m/s²".
   - Per window: peak and mean Acc1 magnitude (g), peak gyro magnitude (°/s), dominant rhythm frequency of the detrended Acc1 magnitude in 0.5 to 4 Hz (Welch), posture change in degrees between the mean gravity direction of the first and last second, stillness (std of magnitude) in the 2 s after the peak.
   - Note in the code: the models are insensitive to units because `normalize()` rescales each file; only the physics descriptors need units.
5. CLI: `python -m fallcore.cli infer file.txt` prints a per-window table.
6. Tests: a golden test on one sample file stores top-1 class and the four scores (tolerance 1e-3) to catch accidental changes.

Acceptance: on samples, the activity of ADL files matches the D-code for most windows; on the Walking and Jogging banks, falls score above threshold near the impact; runtime per window recorded.

**STOP POINT 2.**

### Phase 3: Decision layer, events and explanation text

**Goal:** a complete, framework-free `analyze(file) -> result` that the website will call.

Tasks:
1. `fallcore/decision.py` implementing Section 3.2:
   - `thesis_decision(window)`: hard top-1 route with the thesis map; `NO_DETECTOR` for unmapped classes.
   - `fusion_decision(window, cfg)`: soft routing, uncertainty fallback, optional impact gate, returns `{fall: bool, fused_margin, min_margin, weights, reasons: [...]}`.
   - `group_events(windows, cfg)`: merge consecutive fusion-flagged windows (allow a gap of `event_merge_gap` windows), compute impact time = argmax Acc1 magnitude within the event, a 0 to 1 event confidence (squash of the largest fused margin), and the windows involved.
   - Config schema in Section 7.3. Load `decision_config.json` if present, else the default.
2. Activity smoothing for display only: a "recording-level activity" = majority of top-1 labels over windows not inside a fall event. Per-window labels stay raw.
3. `fallcore/explain.py`: deterministic text (no LLM), templates in Section 7.4. Inputs: probabilities, Grad-CAM quadrant shares, physics descriptors, known confusion pairs (Section 2.3), and `class_profiles.json` if present (Phase 4) to compare a window's cadence and intensity with the typical values of the predicted class.
4. If the filename matches the SisFall pattern, add ground truth: activity class for D files; for F files, "fall recording" plus the fall-type description (F01 to F15, from the PatchCore notebook docstring) and the bank it belongs to.
5. `fallcore/pipeline.py`: `analyze(path, options, on_progress) -> dict` following the result schema in Section 7.2. Results cached under `cache/<sha256 of file bytes + config hash>.json`.

Acceptance: `python -m fallcore.cli analyze samples/F01_*.txt --json out.json` produces a valid result (validate with a JSON schema in `tests/`); for at least 3 fall samples the fusion event covers the impact; the thesis decision is shown alongside.

**STOP POINT 3. The engine is done; the site can now be built even if Phase 4 is skipped.**

### Phase 4: Offline calibration and evaluation harness (Kaggle, owner runs it)

**Goal:** replace guesses with measured values; produce numbers the owner can report in the thesis.

Claude Code writes `calibration/harness.ipynb`; the owner runs it on Kaggle (GPU T4) with the existing mosaic dataset (needs `Mosaic_ADL_2x2` and `Mosaic_PatchCore_2x2`, both with `Daily Living/` and `Fall/`), the raw SisFall `.txt` dataset, the ViT checkpoint, the four banks, and (if still available) the `PatchCore_Ready/` folder and the ViT `split_assignments.csv`.

Tasks inside the notebook:
1. For every window of every file: ViT probabilities (no TTA), the four PatchCore scores, and the physics descriptors from the raw file. Save one table `windows.parquet` (about 25,000 rows).
2. **Fall labels by physics, not by kurtogram heuristic:** impact time `t*` = time of peak Acc1 magnitude in each fall file. Window label: `impact` if `t0 <= t* <= t1`; `pre_fall` if `t1 < t* - 0.5 s`; `post_fall` if `t0 > t*`.
3. **Leakage control:** ADL windows: use only the ViT **test** split (from `split_assignments.csv`); for the four bank-feeding ADL classes also drop windows listed in `PatchCore_Ready/*/train/good/` (memory-bank windows). If those lists are unavailable, mark those metrics "optimistic". Fall recordings: split by **subject** (seed 42) into a tuning half and a reporting half.
4. Diagnostics (save plots and print a short text summary):
   - score distributions per bank for ADL vs pre-fall vs impact vs post-fall windows (tests the normalisation hypothesis in Section 3.1 item 4);
   - confusion of ViT labels on fall windows (which ADL classes falls are routed to, with confidence);
   - data-driven class-to-bank map: for each ViT class, the bank with the lowest median margin on that class's ADL windows.
5. Evaluate decision rules on the tuning half, report on the reporting half:
   - R0 thesis (hard route, 5-class map);
   - R1 soft routing;
   - R2 min over banks;
   - R3 = R1 or R2 + impact gate (grid search `impact_g` from 1.5 to 4.0 g);
   - optional per-bank re-thresholds at a target event recall (for example 98 %) instead of "minimum anomaly score".
   Metrics: **event sensitivity** (fall recordings with at least one flagged window overlapping `t*`), detection delay, ADL window false-positive rate, false alarms per hour of ADL, pre-fall false-positive rate. Selection rule: highest ADL specificity subject to event sensitivity of at least 98 % on the tuning half.
6. Write `decision_config.json` (chosen rule, thresholds, `impact_g`, class-to-bank map) and `class_profiles.json` (per class: median and IQR of cadence, mean magnitude, gyro peak, posture change) and `harness_report.md` with the reporting-half numbers. The owner copies the three files into `config/`.

Acceptance: the site loads the calibrated config and the "not yet calibrated" note disappears; `harness_report.md` exists.

**STOP POINT 4.**

### Phase 5: Backend API (Gradio app)

**Goal:** a backend usable locally, in Docker and on ZeroGPU, with streaming progress.

Tasks:
1. `backend/app.py` with `gr.Blocks`:
   - API endpoint `analyze(file, mode, tta)`: a **generator**. Steps: validate (yield report) -> generate mosaics on CPU (yield progress per window) -> one GPU-decorated call `infer_all(windows)` -> decisions -> yield the final result (Section 7.2). Images are **not** inside the main result.
   - API endpoint `window_assets(job_id, index)`: returns ADL mosaic and PatchCore mosaic as WebP base64, the 24 x 24 Grad-CAM map, the four 28 x 28 PatchCore maps, and the window's raw 6-axis signal (decimated to 50 Hz) for plotting. Loaded lazily when a user opens a window.
   - API endpoint `health`: versions, model ids, config hash, calibration status.
   - A minimal Gradio UI on the same app (upload + JSON + gallery) as a fallback when the static frontend is unavailable.
2. `@spaces.GPU(duration=lambda windows, *a: min(120, 10 + 2 * len(windows)))` on `infer_all` (import `spaces` only if available). Models are created and moved to `cuda` at module level when a GPU environment is detected.
3. Job store: in-memory dict + on-disk cache (Phase 3). Limit to one running job (queue the rest with Gradio's queue, `default_concurrency_limit=1`). Upload limits: 10 MB and `max_duration_s` (default 120 s, about 47 windows), both in config, enforced with error codes E006/E009.
4. CORS: allow the frontend's origin (environment variable).
5. Logging: one structured log line per job (file hash, duration, n windows, timings per stage, errors). No raw data in logs.

Acceptance: `python backend/app.py` runs; a small Python script using `gradio_client` uploads a sample and receives streamed progress and the final JSON; `window_assets` returns images for window 0.

**STOP POINT 5.**

### Phase 6: Frontend, part 1: upload, progress, summary, timeline

**Goal:** a clean site that answers "what happened in this recording?" at a glance.

Stack: React + Vite + TypeScript + Tailwind; charts with a light library (Recharts or uPlot); `@gradio/client` to call the backend (`Client.connect(SPACE_ID or URL)`, `submit()` for streaming). Read `BACKEND_URL` from build-time environment.

Pages and components (spec in Section 7.5):
1. **Home:** title, one-line pitch, upload card (drag and drop, `.txt` only, size shown), "Try a sample" buttons (from demo mode), a 4-step "How it works" strip.
2. **Analysis view:**
   - Validation panel (errors block the run; warnings collapsible, with codes and plain-language fixes).
   - Progress: stage name, "window k of n", elapsed time.
   - **Verdict banner:** red "Fall detected at about 7.3 s" with event confidence, or green "No fall detected". Icon + text, never colour alone.
   - **Timeline:** Acc1 magnitude (g) and gyro magnitude (°/s) over the whole recording; window bands underneath coloured by activity; fall events as red bands with an impact marker; click a window to open its detail.
   - **Window strip:** one card per window: time range, activity + confidence bar, fall status chip (fusion), small thesis-mode chip.
   - Recording summary: dominant activity, number of windows, ground truth (if filename known) with a match/mismatch tick.
3. Mode switch: "Fall-safe fusion (recommended)" / "Thesis pipeline". Switching re-renders from the same result (both decisions are already in the JSON).

Acceptance: works against the local backend for the sample files; mobile layout usable at 380 px wide; Lighthouse accessibility score of at least 90.

**STOP POINT 6.**

### Phase 7: Frontend, part 2: window detail, explanations, alerts, playback

Tasks:
1. **Window detail drawer** with three tabs:
   - *Activity:* ADL mosaic with quadrant labels (Acc1/Gyro x Scalogram/Spectrogram); Grad-CAM overlay drawn client-side on a canvas from the 24 x 24 map (toggle, opacity slider); top-3 probability bars; quadrant-share bars; the explanation text; signal descriptors; "often confused with" line.
   - *Fall check:* PatchCore mosaic (Acc1/Gyro x Scalogram/Kurtogram) with heatmap overlay using the **fixed** calibration colour scale of the selected bank; peak marked with a circle and named; a gauge per bank (score, threshold, margin); routing weights; thesis decision vs fusion decision with reasons.
   - *Raw signal:* the 6 axes of the window (Acc1 X/Y/Z in g, Gyro X/Y/Z in °/s) with the impact time marked.
2. **Alerts:** when the first window of a fall event arrives (streaming or playback): a red toast, a sticky banner, an optional short beep (off by default, toggle), and a browser notification if the user granted permission. One alert per event.
3. **Playback mode:** "Replay as if live" plays the recording at 1x / 4x / 10x, revealing windows as their end time passes, the timeline cursor moving, and alerts firing at the right moment. This shows real-time behaviour without needing a live sensor.
4. **Download:** result JSON and a one-page PNG/PDF report (summary + timeline + event details) via `html-to-image` or the browser's print-to-PDF.

Acceptance: every element in Section 7.5 present; alerts fire exactly once per event in both live and replay modes.

**STOP POINT 7.**

### Phase 8: Demo mode and "Method" page

Tasks:
1. `scripts/precompute_demo.py`: run `analyze` on the curated sample files and write `frontend/public/demo/<name>.json` plus window assets (WebP and maps) so demo mode needs no backend.
2. Frontend detects backend availability (`health` with a timeout). If unavailable: show "Live analysis is offline; showing precomputed demos" and keep samples working.
3. **Method page** (for the viva): pipeline diagram (raw signal -> windows -> two mosaics -> ViT -> routing -> PatchCore -> fusion -> events); the three representations explained with one example image each; ViT metrics and confusion matrix (asset 7); PatchCore table from Section 2.4; the routing analysis from Section 3 in plain language; Phase 4 results if available; **limitations** (Section 8).

Acceptance: with the backend stopped, all demo samples open and play back; Method page renders on mobile.

**STOP POINT 8.**

### Phase 9: Deployment

Tasks:
1. Backend Space (Gradio SDK, ZeroGPU hardware): `README.md` front-matter (`sdk: gradio`, `app_file: backend/app.py`, Python version), `requirements.txt` with a ZeroGPU-supported PyTorch, secrets `HF_TOKEN` (only if the model repo is private) and `MODEL_REPO_ID`. Verify that weights download once and are cached.
2. Frontend: build and deploy to a Static Space (or GitHub Pages / Netlify). Set `BACKEND_URL` to the Space id. Check CORS.
3. Warm-up: a cron is not available for free; instead the frontend calls `health` on page load and shows "waking the server (about 1 minute)" if the Space is asleep.
4. Docker fallback: `Dockerfile` (python slim, CPU torch) running the same `backend/app.py` on port 7860, for laptop + Cloudflare tunnel use. Document both in `DEPLOY.md`.
5. Measure on the deployed Space: time for a 15 s fall file and a 100 s ADL file (capped). Record in `PROGRESS.md`.

Acceptance: the public URL analyses a sample end to end; demo mode works if the backend is stopped.

**STOP POINT 9.**

### Phase 10: Hardening and polish

- Error-path tests for every code in Section 7.1 (malformed files in `tests/fixtures/`).
- Concurrency: two uploads at once queue correctly.
- Security: accept only `.txt` under the size limit, parse as text with a decode fallback, never execute or echo raw content into HTML, set a request timeout.
- Accessibility: keyboard navigation, alt text on mosaics, colour-blind-safe palettes (red/green states always with icons and words).
- Performance: cache hits instant; lazy-load window assets; WebP quality 85.
- Final screenshots for the thesis.

**STOP POINT 10. Done.**

---

## 7. Reference specifications

### 7.1 Validation report (errors stop the job; warnings do not)

| Code | Level | Condition | Message to the user (plain language) |
|---|---|---|---|
| E001 | error | not decodable as text (try UTF-8, then Latin-1) | "This file is not a text file." |
| E002 | error | none of the separators parses it | "Could not read rows; expected comma-separated numbers like SisFall files." |
| E003 | error | fewer than 9 columns after cleaning | "Found N columns; SisFall files have 9 (Acc1 x3, Gyro x3, Acc2 x3)." |
| E004 | error | more than 1 % non-numeric values in columns 0-5 | "N values in the accelerometer/gyroscope columns are not numbers (first at line L)." |
| E005 | error | fewer than 1000 valid samples (5 s at 200 Hz) | "Recording is X s; at least 5 s is needed for one window." |
| E006 | error | longer than `max_duration_s` | "Recording is X s; this server accepts up to Y s. Crop the file or use the local version." |
| E007 | error | an axis used by the models is constant | "Axis A of the accelerometer/gyroscope never changes; the sensor may be disconnected." |
| E008 | error | the file is empty | "The file is empty." |
| E009 | error | file larger than the size limit | "File is X MB; limit is Y MB." |
| W101 | warning | more than 9 columns | "Extra columns were ignored." |
| W102 | warning | some rows dropped (non-numeric or NaN) | "N rows were skipped (lines ...)." Rows are dropped across all 6 used axes together to keep them aligned |
| W103 | warning | values at the ADC limits (Acc1 at ±4095/4096 counts) | "The accelerometer saturated at T s; impact strength may be underestimated." |
| W104 | warning | median Acc1 magnitude far from 1 g after conversion | "Values do not look like raw SisFall counts; units were guessed as ..., which affects only the signal descriptors, not the models." |
| W105 | info | always | "Sampling rate assumed to be 200 Hz (SisFall)." |
| W106 | info | trailing seconds not covered by a full window | "The last X s are not analysed (windows are 5 s, every 2.5 s)." |
| W107 | info | filename not in SisFall pattern | "No ground truth (filename is not like D01_SA01_R01.txt)." |
| W108 | warning | duration much shorter than typical SisFall recordings | "Short recordings are normalised differently from training files (the whole file is scaled by its peak), so results may be less reliable." |

### 7.2 Analysis result (JSON, main fields)

```json
{
  "job_id": "sha256-prefix",
  "file": {"name": "F01_SA01_R01.txt", "duration_s": 15.0, "n_samples": 3000, "ground_truth": {"type": "fall", "code": "F01", "description": "Fall forward while walking caused by a slip", "bank": "Walking"}},
  "validation": {"errors": [], "warnings": [{"code": "W105", "message": "..."}]},
  "config": {"mode_default": "fusion", "decision_config": "calibrated|default", "config_hash": "...", "tta": false},
  "windows": [{
    "index": 0, "t0": 0.0, "t1": 5.0,
    "activity": {"top1": "Walking_Slow", "p": 0.91, "top3": [["Walking_Slow", 0.91], ["Walking_Fast", 0.06], ["Stairs_Slow", 0.01]], "entropy": 0.4, "uncertain": false,
                 "gradcam_quadrants": {"Acc1-Scalogram": 0.41, "Acc1-Spectrogram": 0.27, "Gyro-Scalogram": 0.09, "Gyro-Spectrogram": 0.22, "gutters": 0.01}},
    "patchcore": {"scores": {"Walking": 2.21, "Jogging": 2.30, "Sitting": 2.35, "Standing_GettingUp": 2.48},
                  "margins": {"Walking": -0.107, "...": 0},
                  "peak_quadrant": {"Walking": "Acc1-Kurtogram", "...": "..."}},
    "physics": {"acc_peak_g": 1.6, "acc_mean_g": 1.0, "gyro_peak_dps": 85, "rhythm_hz": 1.8, "posture_change_deg": 4, "stillness_after_peak_g": null},
    "thesis": {"route": "Walking", "fall": false, "reason": "score 2.21 < threshold 2.357"},
    "fusion": {"fall": false, "fused_margin": -0.09, "min_margin": -0.107, "weights": {"Walking": 0.98, "...": 0}, "impact_gate": "not_reached", "reasons": ["..."]},
    "explanation": {"activity": "...", "fall": "..."}
  }],
  "events": [{"id": 1, "t_impact": 7.3, "t_start": 5.0, "t_end": 12.5, "windows": [2, 3], "confidence": 0.86, "banks_triggered": ["Walking", "Sitting"]}],
  "summary": {"fall_detected": true, "first_alert_window": 2, "dominant_activity": "Walking_Slow", "ground_truth_match": true},
  "timing_s": {"validate": 0.1, "mosaics": 18.2, "inference": 3.1, "total": 21.6}
}
```

### 7.3 `decision_config.json`

```json
{
  "status": "default | calibrated",
  "rule": "soft_route | min_bank | soft_route_with_gate | min_bank_with_gate",
  "banks": {
    "Walking": {"threshold": 2.356942, "calib_min": 2.090263, "calib_max": 3.461264},
    "Jogging": {"threshold": 2.310135, "calib_min": 2.051750, "calib_max": 3.404443},
    "Sitting": {"threshold": 2.312291, "calib_min": 2.280744, "calib_max": 2.845489},
    "Standing_GettingUp": {"threshold": 2.450673, "calib_min": 2.380295, "calib_max": 3.063773}
  },
  "class_to_bank": {"Walking_Slow": "Walking", "...": "..."},
  "uncertain_conf": 0.5,
  "fused_margin_threshold": 0.0,
  "impact_gate": {"enabled": false, "impact_g": null, "require_posture_change_deg": null},
  "event_merge_gap": 1,
  "source": "BUILD_PLAN defaults | harness run <date>"
}
```

### 7.4 Explanation templates (deterministic)

**Activity (per window):**
> "**{top1_pretty}** ({p:.0%} confidence). Runner-up: {top2_pretty} ({p2:.0%}).
> The model relied most on the **{top quadrant}** ({share:.0%} of its attention){, and {second quadrant} ({share2:.0%})}.
> In the signal: {rhythm sentence}; {intensity sentence}; {posture sentence}.
> {profile sentence, if class_profiles.json exists: 'A rhythm of 1.9 Hz and mean intensity 1.2 g are typical of Walking_Fast (typical: 1.8 to 2.1 Hz).'}
> {confusion sentence, if top1 in a known confusion pair: 'This activity is sometimes confused with {other} (ViT test set: {n} cases).'}
> {uncertainty sentence, if uncertain: 'Confidence is low, so this window was checked against all four fall detectors.'}"

Rhythm sentence examples: "a regular rhythm at 1.9 Hz (about 114 steps per minute)"; "no regular rhythm". Intensity: "peak acceleration 1.6 g"; Posture: "the body orientation changed by 65° (for example from upright to reclined)".

Quadrant meaning glossary (shown on hover): Scalogram = how energy at different time scales changes over the 5 s (good for steps and impacts); Spectrogram = which frequencies are present over time (good for rhythm/cadence); Kurtogram = how "spiky" each scale is over time (near zero = steady, high = sudden impulse such as an impact).

**Fall check (per window):**
> "Compared with normal **{bank}** patterns, the most unusual part of this window is in the **{peak quadrant}**: its anomaly score is {score:.3f}, {above/below} the threshold {thr:.3f} (margin {m:+.2f}).
> {fusion sentence: 'Weighted by the activity model's belief ({weights}), the combined margin is {M:+.2f}.'}
> {gate sentence: 'Peak acceleration {g:.1f} g {meets/does not meet} the impact level of {impact_g} g.'}
> Decision: **{FALL / no fall}**. Thesis pipeline: {thesis decision and reason}."

Event card: "Fall at about {t_impact:.1f} s. Peak acceleration {g:.1f} g, body orientation changed by {deg}°, then {still / moving} for the next 2 s. Detected in windows {list}."

### 7.5 UI checklist

- Verdict banner, timeline with activity bands and event markers, window strip, window drawer (3 tabs), mode switch, validation panel, progress, alerts (toast + banner + optional sound + browser notification), playback controls, downloads, demo samples, Method page, backend status indicator, "fusion calibrated / not calibrated" badge.
- Visual style: calm, clinical, readable. Neutral background, one accent colour, red reserved for falls, green for "no fall", amber for warnings/uncertain. Large numbers for the verdict. Mosaics shown with labelled quadrants.
- Every number has a unit and a tooltip saying where it comes from.

---

## 8. Limitations to state on the Method page (and in the thesis)

1. The ViT was trained and tested with a window-wise split (every subject in every part); accuracy on new people is likely lower. SisFall ADL demo files were mostly seen in training.
2. The ViT has no "fall" class; it labels fall windows as the most similar daily activity.
3. The Sitting and Standing_GettingUp PatchCore banks separate falls from normal activity poorly (ROC-AUC 0.81 and 0.76; specificity 4 % and 14 % at the trained thresholds). The fusion layer reduces their false alarms but cannot add information they lack.
4. Whole-file peak normalisation makes each window depend on the rest of the recording (a strong impact elsewhere makes calm windows look quieter). This matches training, so it is kept, but it is a design limitation (future work: normalise in physical units).
5. The fusion layer, physics descriptors and explanation text are additions for the demonstration, built on top of the trained models; Phase 4 metrics (if run) are the ones to report for them.
6. Sampling rate (200 Hz) and column order are assumed from the SisFall format and cannot be verified from the file.
7. Not a medical device.
