"""analyze(): validate + window + descriptors. Model stages are not wired yet (Phase 2)."""
import base64
import hashlib
import io
import threading

from config import constants as C
from config import models as M
from fallcore import io_validate, mosaic, physics
from fallcore.models import patchcore, vit


def analyze(raw: bytes, name: str):
    """Return (public result dict, private state needed to render window images lazily)."""
    df, report, gt = io_validate.validate(raw, name)
    acc, gyro = physics.acc_mag_g(df), physics.gyro_mag_dps(df)
    segs = mosaic.build_segments(len(df))
    windows = [{"index": i, "t0": t0, "t1": t1,
                "physics": physics.window_descriptors(acc, gyro, int(t0 * C.FS), int(t1 * C.FS))}
               for i, (t0, t1) in enumerate(segs)]
    step = 4  # 200 Hz -> 50 Hz for the browser
    result = {
        "job_id": hashlib.sha256(raw).hexdigest()[:16],
        "file": {"name": name, "duration_s": len(df) / C.FS, "n_samples": len(df), "ground_truth": gt},
        "validation": report,
        "windows": windows,
        "signal": {"fs": C.FS // step, "acc_g": [round(float(v), 3) for v in acc[::step]],
                   "gyro_dps": [round(float(v), 1) for v in gyro[::step]]},
        "models": {"status": "ready" if models_available() else "missing",
                   "note": "Thesis pipeline only (hard routing). Fall-safe fusion is not built yet." if models_available()
                   else "Model weights not found. Paste the .pt files into weights/ViT/ and weights/PatchCore_new/ (see weights/README.md).",
                   "banks": M.BANK_DIR.name},
    }
    state = {"signals": mosaic.normalise_file(df), "segs": segs}
    return result, state


def _b64(img):
    buf = io.BytesIO()
    img.save(buf, format="WEBP", quality=85)
    return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode()


_LOCK = threading.Lock()
_MODELS = {}


def _models():
    if not _MODELS:
        _MODELS["vit"] = vit.load_vit()
        _MODELS["pc"] = patchcore.PatchCore()
    return _MODELS


def models_available():
    return M.VIT_CKPT.exists() and all((M.BANK_DIR / f"memory_bank_{b}.pt").exists() for b in M.BANKS)


def thesis_decision(top1, scores, cfg):
    """Hard route with the notebook's 5-class map; unmapped classes are reported, never 'normal'."""
    bank = M.THESIS_ROUTE.get(top1)
    if bank is None:
        return {"route": None, "fall": None, "reason": f"no detector for {top1}"}
    sc, thr = scores[bank], cfg[bank]["threshold"]
    return {"route": bank, "fall": sc >= thr, "reason": f"{bank} score {sc:.3f} {'>=' if sc >= thr else '<'} threshold {thr:.3f}"}


def _explain(act, pc, thesis, cfg):
    """Deterministic 'why' lines for debugging: what each model saw and how it reached the decision."""
    sh = act["gradcam"]["shares"]
    q = sorted(((v, k) for k, v in sh.items() if k != "gutters"), reverse=True)
    top, run = act["top3"][0], act["top3"][1]
    vit = [f"ViT picked {top[0]} ({top[1]:.0%}); runner-up {run[0]} ({run[1]:.0%}).",
           f"Grad-CAM: it looked mostly at {q[0][1]} ({q[0][0]:.0%} of attention), then {q[1][1]} ({q[1][0]:.0%}).",
           "The ViT only knows the 15 daily activities; it cannot answer 'fall'."]
    route = thesis["route"]
    if route is None:
        pcl = [f"Thesis routing: {act['top1']} has no PatchCore bank, so no fall check was made (this is not 'normal')."]
    else:
        c = cfg[route]
        pcl = [f"Thesis routing: {act['top1']} -> {route} bank. {thesis['reason']}.",
               f"Most unusual patch is in the {pc['peak_quadrant'][route]} quadrant.",
               f"Margin {pc['margins'][route]:+.2f} (0 = threshold, 1 = top of the calibration range)."]
        if c["roc_auc"] < 0.9:
            pcl.append(f"Caution: the {route} bank separates falls from normal poorly (ROC-AUC {c['roc_auc']:.2f}, "
                       f"specificity {c['specificity']:.0%} on its own test), so a flag here is weak evidence.")
    return {"vit": vit, "patchcore": pcl}


def window_assets(state, index):
    """Mosaics + ViT + PatchCore for one window (cached in state)."""
    cache = state.setdefault("assets", {})
    if index in cache:
        return cache[index]
    adl, pc_img = mosaic.make_window_mosaics(state["signals"], *state["segs"][index])
    out = {"adl_mosaic": _b64(adl), "patchcore_mosaic": _b64(pc_img)}
    if models_available():
        with _LOCK:
            m = _models()
            p = vit.predict(m["vit"], [adl])[0]
            maps = {b: v[0] for b, v in m["pc"].score_maps([pc_img]).items()}
            cam, _, shares = vit.gradcam(m["vit"], adl, int(p.argmax()))
            cfg = m["pc"].cfg
        sc = {b: float(v.max()) for b, v in maps.items()}
        top = p.topk(3)
        top1 = M.CLASSES[int(top.indices[0])]
        out["activity"] = {"top1": top1, "p": float(top.values[0]),
                           "top3": [[M.CLASSES[int(i)], float(v)] for v, i in zip(top.values, top.indices)],
                           "probs": [[c, float(v)] for c, v in zip(M.CLASSES, p)],
                           "gradcam": {"map": [[round(float(v), 3) for v in r] for r in cam], "shares": shares}}
        out["patchcore"] = {"scores": sc, "thresholds": {b: cfg[b]["threshold"] for b in sc},
                            "calib": {b: [cfg[b]["calib_min"], cfg[b]["calib_max"]] for b in sc},
                            "margins": {b: (sc[b] - cfg[b]["threshold"]) / (cfg[b]["calib_max"] - cfg[b]["calib_min"]) for b in sc},
                            "peak_quadrant": {b: patchcore.peak_quadrant(maps[b]) for b in sc},
                            "maps": {b: [[round(float(v), 3) for v in r] for r in maps[b]] for b in sc},
                            "bank_quality": {b: {"roc_auc": cfg[b]["roc_auc"], "specificity": cfg[b]["specificity"]} for b in sc}}
        out["thesis"] = thesis_decision(top1, sc, cfg)
        out["explain"] = _explain(out["activity"], out["patchcore"], out["thesis"], cfg)
    cache[index] = out
    return out
