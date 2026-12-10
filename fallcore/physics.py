"""Signal descriptors (not part of the trained models). Needs physical units."""
import numpy as np

from config import constants as C


def acc_mag_g(df):
    return np.linalg.norm(df[["ax", "ay", "az"]].to_numpy() * C.ACC_G_PER_COUNT, axis=1)


def gyro_mag_dps(df):
    return np.linalg.norm(df[["gx", "gy", "gz"]].to_numpy() * C.GYRO_DPS_PER_COUNT, axis=1)


def window_descriptors(acc_g, gyro, s, e):
    a, g = acc_g[s:e], gyro[s:e]
    return {"acc_peak_g": round(float(a.max()), 2), "acc_mean_g": round(float(a.mean()), 2),
            "gyro_peak_dps": round(float(g.max()), 1)}
