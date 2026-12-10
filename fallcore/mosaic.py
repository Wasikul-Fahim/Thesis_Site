"""Mosaic generation: verbatim copy of reference/SisFall_RGB_Mosaic_images_Pipeline.py.

Function bodies below are sliced unchanged from the owner's script (lines 301-341,
349-591). Only this header (constants, imports) and the two helpers at the bottom
are new. Do not edit the copied functions; run tests/test_parity.py after any change.
"""
import io
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pywt
from PIL import Image
from scipy import signal as sps, stats

from config import constants as C

FS = float(C.FS)
SPLIT_WINDOW_S, SPLIT_OVERLAP = C.WINDOW_S, 1.0 - C.HOP_S / C.WINDOW_S
TIME_START_S = TIME_END_S = None
CONTEXT_S = C.CONTEXT_S
CWT_WAVELET, CWT_SCALES = "morl", np.arange(1, 129)
STFT_NPERSEG, STFT_NOVERLAP, STFT_NFFT = C.STFT["nperseg"], C.STFT["noverlap"], C.STFT["nfft"]
KURT_WINDOW, KURT_STEP, KURT_MIN_SCALE_IDX = C.KURT_WIN, C.KURT_STEP, C.KURT_ROW_START
CMAP_SCALOGRAM, CMAP_SPECTROGRAM, CMAP_KURTOGRAM_MODEL = (C.CMAPS[k] for k in ("scalogram", "spectrogram", "kurtogram"))
DPI, FIG_W, FIG_H = C.DPI, C.FIG_SIZE_IN[0], C.FIG_SIZE_IN[1]
BASE_CELL_SIZE = (C.CELL_PX, C.CELL_PX)
RESIZE_TO = {"Mosaic_ADL_2x2": (C.ADL_CELL,) * 2, "Mosaic_PatchCore_2x2": (C.PC_CELL,) * 2}
MOSAIC_ROW_DEVICES = ["Acc1", "Gyro"]
MOSAIC_VARIANTS = {"Mosaic_ADL_2x2": ["scalogram", "spectrogram"],
                   "Mosaic_PatchCore_2x2": ["scalogram", "kurtogram"]}
MOSAIC_GUTTER_PX, MOSAIC_GUTTER_COLOR = C.GUTTER, (0, 0, 0)
SAVE_INDIVIDUAL_REPRESENTATIONS = False
REPRESENTATIONS_DIRNAME = "Representations"
GLOBAL_BOUNDS = dict(C.BOUNDS)
DEVICES = {"Acc1": [0, 1, 2], "Gyro": [3, 4, 5], "Acc2": [6, 7, 8]}


# ---- copied verbatim from the owner's pipeline -------------------------------

def normalize(arr: np.ndarray) -> np.ndarray:
    """
    Zero-mean + peak-normalise to [-1, +1].
    Bug-1 fix: called ONCE on the FULL signal, not per window (Step 1).
    """
    arr = arr.astype(float) - np.nanmean(arr)
    m   = np.nanmax(np.abs(arr))
    return arr / m if (np.isfinite(m) and m > 0) else arr


def get_context_slice(full_arr: np.ndarray,
                       t0: float, t1: float) -> Tuple[np.ndarray, float]:
    """
    Return (ctx_array, ctx_t0_seconds).
    Bug-2/4/5 fix: context drawn from SAME full_arr for overlapping windows.
    (3s context pad on both sides, kills edge bleedback.)
    """
    n      = len(full_arr)
    ctx_t0 = max(0.0, t0 - CONTEXT_S)
    ctx_t1 = min(n / FS, t1 + CONTEXT_S)
    i0     = int(np.floor(ctx_t0 * FS))
    i1     = int(np.ceil(ctx_t1 * FS))
    i0, i1 = max(0, i0), min(n, i1)
    return full_arr[i0:i1], i0 / FS


def build_segments(n_samples: int) -> List[Tuple[float, float]]:
    """Sliding window -- emits ONLY full-length windows (Bug-10 fix, Step 2)."""
    dur   = n_samples / FS
    start = float(TIME_START_S) if TIME_START_S is not None else 0.0
    end   = min(float(TIME_END_S), dur) if TIME_END_S is not None else dur
    if end <= start:
        return []
    w   = float(SPLIT_WINDOW_S)
    hop = w * (1.0 - float(SPLIT_OVERLAP))
    segs, s = [], start
    while s + w <= end + 1e-9:
        segs.append((round(s, 6), round(s + w, 6)))
        s += hop
    return segs



def render_to_grayscale(render_fn) -> np.ndarray:
    """
    Render onto a borderless black-bg matplotlib figure, capture to an
    in-memory PNG buffer (no disk write), resize LANCZOS -> 224x224,
    and return gray_arr. Grayscale uses PIL's .convert('L') which applies
    ITU-R BT.601 luma:  Y = 0.299*R + 0.587*G + 0.114*B
    """
    fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor='black')
    ax  = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor('black')

    render_fn(ax)

    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.patch.set_visible(False)

    buf = io.BytesIO()
    fig.savefig(buf, dpi=DPI, bbox_inches=None, pad_inches=0,
                facecolor='black', format='png')
    plt.close(fig)
    buf.seek(0)

    colour_img = Image.open(buf).convert('RGB').resize(BASE_CELL_SIZE, Image.LANCZOS)
    gray_arr   = np.array(colour_img.convert('L'), dtype=np.uint8)
    return gray_arr


# ─────────────────────────────────────────────────────────────────────────────
#  CORE MATRIX COMPUTATIONS (per single-axis signal)
# ─────────────────────────────────────────────────────────────────────────────

def _cwt_matrix(full_sig: np.ndarray, t0: float, t1: float) -> np.ndarray:
    """CWT magnitude, context-padded then cropped to [t0, t1].
    Full scale range (1..128) -- used as-is for the scalogram, and trimmed
    internally by _kurtogram_matrix() for the kurtogram (FIX A)."""
    ctx, ctx_t0 = get_context_slice(full_sig, t0, t1)
    coeffs, _   = pywt.cwt(ctx, CWT_SCALES, CWT_WAVELET, sampling_period=1.0 / FS)
    mag         = np.abs(coeffs)
    t_ctx    = ctx_t0 + np.arange(mag.shape[1]) / FS
    col_mask = (t_ctx >= t0 - 0.5 / FS) & (t_ctx <= t1 + 0.5 / FS)
    return mag[:, col_mask]


def _stft_matrix(full_sig: np.ndarray, t0: float, t1: float
                  ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """STFT power (dB), context-padded, time-masked with Bug-4/5 synthetic-
    frame edge fixes so the image always spans [t0, t1]."""
    ctx, ctx_t0 = get_context_slice(full_sig, t0, t1)
    f, t_seg, Sxx = sps.spectrogram(
        ctx, fs=FS, window='hann',
        nperseg=STFT_NPERSEG, noverlap=STFT_NOVERLAP,
        nfft=STFT_NFFT, scaling='spectrum')
    Sxx_db = 10.0 * np.log10(Sxx + 1e-12)
    t_abs  = t_seg + ctx_t0

    mask  = (t_abs >= t0 - 1e-9) & (t_abs <= t1 + 1e-9)
    t_win = t_abs[mask]
    S_win = Sxx_db[:, mask]

    if t_win.size > 0 and t_win[0] > t0 + 1e-9:        # Bug-4 fix
        t_win = np.insert(t_win, 0, t0)
        S_win = np.hstack([S_win[:, [0]], S_win])
    if t_win.size > 0 and t_win[-1] < t1 - 1e-9:        # Bug-5 fix
        t_win = np.append(t_win, t1)
        S_win = np.hstack([S_win, S_win[:, [-1]]])
    if t_win.size < 2:
        t_win = np.array([t0, t1])
        S_win = np.hstack([S_win, S_win]) if S_win.size else np.zeros((len(f), 2))
    return f, t_win, S_win


def _kurtogram_matrix(mag_win: np.ndarray) -> np.ndarray:
    """Sliding-window excess kurtosis per CWT scale row, computed ONLY over
    scales[KURT_MIN_SCALE_IDX:] (FIX A -- excludes noise-dominated top/high-
    frequency scales that were rendering as a flat white band).
    K near 0 = Gaussian/steady-state; K >> 0 = impulsive (fall impact);
    K << 0 = very regular/sinusoidal.
    Scale-invariant by construction: kurtosis(a*X) = kurtosis(X) for any
    positive constant a, so this is unaffected by normalize()'s per-file
    peak scaling."""
    trimmed = mag_win[KURT_MIN_SCALE_IDX:, :]
    n_scales, n_times = trimmed.shape
    ws        = max(3, KURT_WINDOW)
    positions = list(range(0, max(1, n_times - ws + 1), KURT_STEP))
    if not positions:
        positions = [0]
    K = np.zeros((n_scales, len(positions)))
    for si in range(n_scales):
        for pi, p in enumerate(positions):
            w = trimmed[si, p: p + ws]
            K[si, pi] = (stats.kurtosis(w, fisher=False, bias=False) - 3.0
                         if w.size >= 3 else 0.0)
    return K


# ─────────────────────────────────────────────────────────────────────────────
#  STEP A -- RGB SCALOGRAM   (X=R, Y=G, Z=B)  -- full CWT scale range
# ─────────────────────────────────────────────────────────────────────────────

def gen_rgb_scalogram(x_sig, y_sig, z_sig, t0, t1, vmin, vmax
                       ) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Returns (rgb_array, [mag_X, mag_Y, mag_Z]) -- mags are reused by the
    kurtogram so the CWT is never recomputed."""
    grays, mags = [], []
    for sig in (x_sig, y_sig, z_sig):
        mag = _cwt_matrix(sig, t0, t1)

        def render(ax, _mag=mag):
            ax.imshow(_mag, aspect='auto', origin='upper',
                      extent=[t0, t1, float(CWT_SCALES[-1]), float(CWT_SCALES[0])],
                      vmin=vmin, vmax=vmax, cmap=CMAP_SCALOGRAM,
                      interpolation='bilinear')
            ax.set_xlim(t0, t1)

        gray = render_to_grayscale(render)
        grays.append(gray); mags.append(mag)

    rgb_arr = np.stack(grays, axis=-1)   # R=X, G=Y, B=Z
    return rgb_arr, mags


# ─────────────────────────────────────────────────────────────────────────────
#  STEP B -- RGB SPECTROGRAM   (X=R, Y=G, Z=B)
# ─────────────────────────────────────────────────────────────────────────────

def gen_rgb_spectrogram(x_sig, y_sig, z_sig, t0, t1, vmin, vmax) -> np.ndarray:
    grays = []
    for sig in (x_sig, y_sig, z_sig):
        f, t_win, S_win = _stft_matrix(sig, t0, t1)

        def render(ax, _f=f, _t=t_win, _S=S_win):
            ax.pcolormesh(_t, _f, _S, shading='gouraud',
                          vmin=vmin, vmax=vmax, cmap=CMAP_SPECTROGRAM)
            ax.set_xlim(t0, t1)
            ax.set_ylim(0, FS / 2)

        grays.append(render_to_grayscale(render))

    return np.stack(grays, axis=-1)


# ─────────────────────────────────────────────────────────────────────────────
#  STEP C -- RGB KURTOGRAM   (X=R, Y=G, Z=B)  -- reuses CWT mags from Step A
#  FIX A: computed/rendered only over scales[KURT_MIN_SCALE_IDX:].
#  Colour Option 2: rendered ONCE per axis using CMAP_KURTOGRAM_MODEL
#  (cividis, monotonic luminance -- sign-preserving through grayscale).
# ─────────────────────────────────────────────────────────────────────────────

def gen_rgb_kurtogram(mags: List[np.ndarray], t0, t1, vmin, vmax) -> np.ndarray:
    grays = []
    y_top    = float(CWT_SCALES[-1])
    y_bottom = float(CWT_SCALES[KURT_MIN_SCALE_IDX])   # FIX A -- trimmed extent

    for mag in mags:
        K = _kurtogram_matrix(mag)

        def render(ax, _K=K):
            ax.imshow(_K, aspect='auto', origin='upper',   # Bug-7 fix
                      extent=[t0, t1, y_top, y_bottom],
                      vmin=vmin, vmax=vmax, cmap=CMAP_KURTOGRAM_MODEL,
                      interpolation='bilinear')
            ax.set_xlim(t0, t1)   # Bug-6 fix -- stretch to exactly t1

        grays.append(render_to_grayscale(render))

    return np.stack(grays, axis=-1)


# ─────────────────────────────────────────────────────────────────────────────
#  MOSAIC ASSEMBLY -- generic over any row/col subset (FIX C)
# ─────────────────────────────────────────────────────────────────────────────

def build_mosaic(rgb_by_device_rep: Dict[str, Dict[str, np.ndarray]],
                  row_devices: List[str], col_reps: List[str],
                  variant_name: str) -> Image.Image:
    """
    Assemble one mosaic variant for one window. Shape is entirely driven by
    row_devices x col_reps -- canvas size and cell placement adapt
    automatically to whatever subset of devices/representations is passed.

    Each cached representation array is BASE_CELL_SIZE (224x224), computed
    once per window and shared across all variants. Here, each cell is
    resized (LANCZOS) from BASE_CELL_SIZE down to this specific variant's
    target size (RESIZE_TO[variant_name]) before pasting -- this is the only
    per-variant-specific step; the expensive CWT/STFT/kurtosis + matplotlib
    render is never repeated. 8px neutral gutters separate all cells.

    rgb_by_device_rep: {device: {representation: uint8 (224,224,3) array}}
    """
    cell_w, cell_h = RESIZE_TO[variant_name]
    g = MOSAIC_GUTTER_PX
    n_rows = len(row_devices)
    n_cols = len(col_reps)

    canvas_w = n_cols * cell_w + (n_cols - 1) * g
    canvas_h = n_rows * cell_h + (n_rows - 1) * g
    canvas = Image.new('RGB', (canvas_w, canvas_h), color=MOSAIC_GUTTER_COLOR)

    for r, device in enumerate(row_devices):
        for c, rep in enumerate(col_reps):
            arr = rgb_by_device_rep.get(device, {}).get(rep)
            if arr is None:
                continue
            cell_img = Image.fromarray(arr, mode='RGB')
            if cell_img.size != (cell_w, cell_h):
                cell_img = cell_img.resize((cell_w, cell_h), Image.LANCZOS)
            x = c * (cell_w + g)
            y = r * (cell_h + g)
            canvas.paste(cell_img, (x, y))

    return canvas


# ─────────────────────────────────────────────────────────────────────────────
#  PER-DEVICE, PER-WINDOW PROCESSING  (computes all 3 reps ONCE per device)
# ─────────────────────────────────────────────────────────────────────────────

def process_device_window(
        device: str, x_full, y_full, z_full, t0: float, t1: float,
        bounds: Dict[str, Tuple],
        output_root: Path, stem: str) -> Dict[str, np.ndarray]:
    """
    Generate the 3 individual RGB representation arrays for ONE device at
    ONE window, IN MEMORY ONLY. These are reused by every mosaic variant --
    the CWT/STFT/kurtosis transforms are never recomputed per variant.
    """
    sc_rgb, mags = gen_rgb_scalogram(
        x_full, y_full, z_full, t0, t1, *bounds['scalogram'])
    sp_rgb = gen_rgb_spectrogram(
        x_full, y_full, z_full, t0, t1, *bounds['spectrogram'])
    ku_rgb = gen_rgb_kurtogram(
        mags, t0, t1, *bounds['kurtogram'])

    if SAVE_INDIVIDUAL_REPRESENTATIONS:
        reps_dir = output_root / REPRESENTATIONS_DIRNAME / device
        for name, arr in (('scalogram', sc_rgb), ('spectrogram', sp_rgb), ('kurtogram', ku_rgb)):
            d = reps_dir / name
            d.mkdir(parents=True, exist_ok=True)
            Image.fromarray(arr, mode='RGB').save(d / f"{stem}.png")

    return {'scalogram': sc_rgb, 'spectrogram': sp_rgb, 'kurtogram': ku_rgb}


# ---- new glue ----------------------------------------------------------------

def normalise_file(df: pd.DataFrame) -> Dict[str, Dict[str, np.ndarray]]:
    """Same per-device, per-axis normalisation as process_file() (once, whole file)."""
    out = {}
    for device in MOSAIC_ROW_DEVICES:
        cols = DEVICES[device]
        out[device] = {ax: normalize(pd.to_numeric(df.iloc[:, cols[i]], errors="coerce").values[
            np.isfinite(pd.to_numeric(df.iloc[:, cols[i]], errors="coerce").values)]) for i, ax in enumerate("XYZ")}
    return out


def make_window_mosaics(signals, t0, t1):
    """The two mosaics for one window, exactly as process_file() builds them."""
    reps = {d: process_device_window(d, s["X"], s["Y"], s["Z"], t0, t1, GLOBAL_BOUNDS, None, "")
            for d, s in signals.items()}
    return tuple(build_mosaic(reps, MOSAIC_ROW_DEVICES, cols, name) for name, cols in MOSAIC_VARIANTS.items())
