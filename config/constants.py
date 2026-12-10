"""Single source for every value from BUILD_PLAN Section 2."""

FS = 200
MIN_COLS = 9
WINDOW_S = 5.0
HOP_S = 2.5
CONTEXT_S = 3.0
MIN_SAMPLES = int(WINDOW_S * FS)

CWT_SCALES = range(1, 129)
STFT = dict(nperseg=256, noverlap=128, nfft=256)
KURT_WIN, KURT_STEP, KURT_ROW_START = 128, 64, 8

CMAPS = {"scalogram": "viridis", "spectrogram": "inferno", "kurtogram": "cividis"}
BOUNDS = {
    "scalogram": (3.787852656958628e-05, 3.6432822492929433),
    "spectrogram": (-110.90984930891089, -16.119357656447107),
    "kurtogram": (-7.1396121267864565, 7.1396121267864565),
}

FIG_SIZE_IN, DPI, CELL_PX = (8.0, 4.5), 150, 224
GUTTER = 8
ADL_CELL = 188      # ViT mosaic: 2*188 + 8 = 384
PC_CELL = 224       # PatchCore mosaic: 2*224 + 8 = 456

# Unit conversion (SisFall Readme): ADXL345 13-bit +-16 g, ITG3200 16-bit +-2000 dps
ACC_G_PER_COUNT = 32 / 8192
GYRO_DPS_PER_COUNT = 4000 / 65536

MAX_BYTES = 10 * 1024 * 1024
MAX_DURATION_S = 120
