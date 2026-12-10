"""Pixel parity with the training PNGs in tests/parity_data/.
Needs the raw SisFall files D14_SA01_R01.txt / D14_SA01_R02.txt in samples/ADL/ (skipped otherwise)."""
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fallcore import io_validate, mosaic  # noqa: E402

DATA = ROOT / "tests" / "parity_data"
CASES = [(variant, p) for variant in ("Mosaic_ADL_2x2", "Mosaic_PatchCore_2x2")
         for p in sorted((DATA / variant).glob("*.png"))]


@pytest.mark.parametrize("variant,png", CASES, ids=[p.name + ":" + v[7:10] for v, p in CASES])
def test_parity(variant, png):
    m = re.match(r"(.+)_T([\d.]+)-([\d.]+)s", png.stem)
    base, t0, t1 = m.group(1), float(m.group(2)), float(m.group(3))
    raw = next((ROOT / "samples").rglob(base + ".txt"), None)
    if raw is None:
        pytest.skip(f"raw file {base}.txt not in samples/")
    df, _, _ = io_validate.validate(raw.read_bytes(), raw.name)
    adl, pc = mosaic.make_window_mosaics(mosaic.normalise_file(df), t0, t1)
    got = np.asarray(adl if variant == "Mosaic_ADL_2x2" else pc).astype(int)
    want = np.asarray(Image.open(png).convert("RGB")).astype(int)
    assert got.shape == want.shape
    diff = np.abs(got - want)
    share = float((diff > 1).mean())
    print(f"max {diff.max()} mean {diff.mean():.4f} share>1 {share:.5f}")
    assert share <= 0.001
