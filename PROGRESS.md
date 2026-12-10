# Progress

Plan: docs/SisFall_Website_Build_Plan.md (plan expects it at docs/BUILD_PLAN.md; file kept under its original name).

## Deviations from the plan (minimal build)
- Flask + a single static HTML page instead of Gradio + React/Vite. Reason: no Node toolchain step, easy on Windows/Mac. Revisit at Phase 5/6.
- Python 3.11 venv (torch has no 3.14 wheels); numpy<2 pinned for the Intel-mac torch build.
- Memory banks were delivered as .zip: they are native torch files, renamed to .pt (no unzip).
- Weights are now `weights/ViT/`, `weights/PatchCore_old/`, `weights/PatchCore_new/` (default; env `PATCHCORE_SET=old|new`). Each PatchCore folder holds its own `patchcore_summary.csv`.

## Phase 0
- [x] Layout, .gitignore, requirements.txt, CLAUDE.md
- [ ] pyproject.toml, `fallcore/assets.py`, HF model repo, `convert_vit_checkpoint.py`, `cli health`
- [x] `models/vit.py`, `models/patchcore.py` (load + score verified on real samples; ViT 86.1 M params, classes and bank shapes match plan)
## Phase 1
- [x] io_validate, windowing, mosaic.py = verbatim copy of reference pipeline, tests
- [x] tests/test_parity.py written, **skipped: need raw D14_SA01_R01.txt and D14_SA01_R02.txt** (owner)
- [ ] ProcessPool speed-up (currently ~7 s/window render + ~1 s inference, sequential)
## Phase 2
- [x] ViT probabilities + 4 PatchCore scores per window, thesis decision, wired into the site
- [x] Grad-CAM, PatchCore patch maps + flagged patches, all 15 class probabilities, "why" text (window detail view)
- [ ] (remaining Phase 2:) physics descriptors (partly: peak g), golden test, TTA option
## Phase 3-10
- [ ] Not started (fusion layer is next)

## Open
- PatchCore threshold "fix": awaiting owner's choice (see chat). Sitting/Standing banks have ROC-AUC ~0.79/0.76 so no threshold fixes them fully.
- Not a git repository, so no commit was made.

## Next step
Owner: add D14_SA01_R01.txt and D14_SA01_R02.txt to samples/ADL/ and run the parity test. Then Phase 3 (fusion, events, explanations).
