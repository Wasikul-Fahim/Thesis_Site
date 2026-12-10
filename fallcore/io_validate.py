"""Parsing + validation report (BUILD_PLAN Section 7.1)."""
import io
import re

import numpy as np
import pandas as pd

from config import constants as C

NAME_RE = re.compile(r"^([DF])(\d{2})_(S[AE]\d{2})_R(\d{2})", re.I)


class ValidationError(Exception):
    def __init__(self, code, message):
        super().__init__(f"{code}: {message}")
        self.code, self.message = code, message


def read_df(text):
    """Try the separators used by the original pipeline; strip ';'."""
    text = text.replace(";", "")
    for sep in (r"[,\s]+", ",", r"\s+"):
        try:
            df = pd.read_csv(io.StringIO(text), header=None, sep=sep, engine="python")
        except Exception:
            continue
        df = df.dropna(axis=1, how="all")
        if df.shape[1] >= 2:
            return df
    raise ValidationError("E002", "Could not read rows; expected comma-separated numbers like SisFall files.")


def decode(raw: bytes):
    if not raw.strip():
        raise ValidationError("E008", "The file is empty.")
    if len(raw) > C.MAX_BYTES:
        raise ValidationError("E009", f"File is {len(raw)/1e6:.1f} MB; limit is {C.MAX_BYTES/1e6:.0f} MB.")
    if b"\x00" in raw[:4096]:
        raise ValidationError("E001", "This file is not a text file.")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def ground_truth(name):
    m = NAME_RE.match(name or "")
    if not m:
        return None
    kind, num = m.group(1).upper(), m.group(2)
    return {"type": "fall" if kind == "F" else "adl", "code": f"{kind}{num}"}


def validate(raw: bytes, name: str):
    """Return (df[6 used columns, raw counts], report). Raises ValidationError."""
    text = decode(raw)
    df = read_df(text)
    if df.shape[1] < C.MIN_COLS:
        raise ValidationError("E003", f"Found {df.shape[1]} columns; SisFall files have 9 (Acc1 x3, Gyro x3, Acc2 x3).")
    warnings = []
    if df.shape[1] > C.MIN_COLS:
        warnings.append(("W101", "Extra columns were ignored."))
    used = df.iloc[:, :6].apply(pd.to_numeric, errors="coerce")
    bad = used.isna().any(axis=1)
    if bad.mean() > 0.01:
        raise ValidationError("E004", f"{int(bad.sum())} rows in the accelerometer/gyroscope columns are not numbers "
                                      f"(first at line {int(bad.idxmax()) + 1}).")
    if bad.any():
        warnings.append(("W102", f"{int(bad.sum())} rows were skipped."))
        used = used[~bad]
    used = used.reset_index(drop=True)
    used.columns = ["ax", "ay", "az", "gx", "gy", "gz"]
    dur = len(used) / C.FS
    if len(used) < C.MIN_SAMPLES:
        raise ValidationError("E005", f"Recording is {dur:.1f} s; at least 5 s is needed for one window.")
    if dur > C.MAX_DURATION_S:
        raise ValidationError("E006", f"Recording is {dur:.0f} s; this server accepts up to {C.MAX_DURATION_S} s.")
    for col in used.columns:
        if used[col].nunique() < 2:
            raise ValidationError("E007", f"Axis {col} never changes; the sensor may be disconnected.")
    acc_g = np.linalg.norm(used[["ax", "ay", "az"]].to_numpy() * C.ACC_G_PER_COUNT, axis=1)
    if not 0.5 < float(np.median(acc_g)) < 1.6:
        warnings.append(("W104", "Values do not look like raw SisFall counts; this affects only the "
                                 "signal descriptors, not the mosaics."))
    if np.abs(used[["ax", "ay", "az"]].to_numpy()).max() >= 4095:
        warnings.append(("W103", "The accelerometer saturated; impact strength may be underestimated."))
    warnings.append(("W105", "Sampling rate assumed to be 200 Hz (SisFall)."))
    n_win = int((dur - C.WINDOW_S) // C.HOP_S) + 1
    tail = dur - ((n_win - 1) * C.HOP_S + C.WINDOW_S)
    if tail > 0.05:
        warnings.append(("W106", f"The last {tail:.1f} s are not analysed (windows are 5 s, every 2.5 s)."))
    gt = ground_truth(name)
    if gt is None:
        warnings.append(("W107", "No ground truth (filename is not like D01_SA01_R01.txt)."))
    if dur < 20:
        warnings.append(("W108", "Short recordings are normalised differently from training files "
                                 "(the whole file is scaled by its peak), so results may be less reliable."))
    report = {"errors": [], "warnings": [{"code": c, "message": m} for c, m in warnings]}
    return used, report, gt
