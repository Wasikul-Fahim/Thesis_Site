# Model weights (not in git)

The `.pt` files are too large for GitHub. Download them from the shared Drive folder:

<https://drive.google.com/drive/folders/1zUx4aUUxohDkeuygCm_b2LzWlFd1ZM_-?usp=sharing>

Then paste each one into the matching folder, so the tree looks like this:

```
weights/
├── ViT/
│   └── best_ema.pt                              (~329 MB)
└── PatchCore_new/
    ├── memory_bank_Walking.pt
    ├── memory_bank_Jogging.pt
    ├── memory_bank_Sitting.pt
    ├── memory_bank_Standing_GettingUp.pt
    └── patchcore_summary.csv                    (already in git)
```

Do not unzip the `.pt` files; a `.pt` file is itself a zip archive. The first run also downloads torchvision's
WideResNet-50-2 ImageNet weights (about 130 MB), so it needs internet once.

Do not paste the `patchcore_bank_extras_*.pt` files; the site does not use them.
