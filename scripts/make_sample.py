"""Write a SYNTHETIC SisFall-format file (walking + one impact) for trying the site.
It is not real data and not a real fall. Usage: python scripts/make_sample.py"""
from pathlib import Path

import numpy as np

fs, dur = 200, 15
t = np.arange(fs * dur) / fs
rng = np.random.default_rng(0)
acc = np.stack([40 * np.sin(2 * np.pi * 1.8 * t), 30 * np.sin(2 * np.pi * 1.8 * t + 1),
                256 + 60 * np.sin(2 * np.pi * 3.6 * t)], axis=1)
gyro = 200 * np.stack([np.sin(2 * np.pi * 0.9 * t + k) for k in range(3)], axis=1)
i = int(7.3 * fs)
acc[i:i + 10] += [900, -600, 1500]
gyro[i:i + 20] += 4000
data = np.hstack([acc, gyro, acc * 0.9]) + rng.normal(0, 6, (len(t), 9))
out = Path(__file__).resolve().parent.parent / "samples" / "SYNTHETIC_demo.txt"
out.write_text("\n".join(",".join(str(int(v)) for v in r) + ";" for r in data) + "\n")
print("wrote", out)
