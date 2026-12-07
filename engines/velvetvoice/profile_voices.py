"""Measure every preset voice (pitch, range, pace, brightness) and store it in engine.json as voice_info.

Run: .venv/bin/python profile_voices.py   (temporary audio is deleted afterwards)
     .venv/bin/python profile_voices.py --relabel   (only recompute labels)
"""
import json, os, shutil, tempfile
import numpy as np, soundfile as sf
import compat
from velvet_tts import VelvetVoice

HERE = os.path.dirname(os.path.abspath(__file__))
TEXT = ("I walked down to the old harbor this morning, watched the fishing boats come in, "
        "and wondered quietly whether tomorrow would bring better weather for everyone.")
WORDS = len(TEXT.split())


def f0_track(y, sr):
    fr, out = int(.04 * sr), []
    lo, hi = int(sr / 450), int(sr / 65)
    for i in range(0, len(y) - fr, fr // 2):
        x = y[i:i + fr] - y[i:i + fr].mean()
        if np.sqrt((x ** 2).mean()) < 0.02:
            continue
        c = np.correlate(x, x, "full")[fr - 1:]
        k = lo + np.argmax(c[lo:hi])
        if c[k] > 0.45 * c[0]:
            out.append(sr / k)
    return np.array(out)


def profile(path):
    y, sr = sf.read(path)
    y = y if y.ndim == 1 else y.mean(1)
    f0 = f0_track(y, sr)
    med = float(np.median(f0))
    st = 12 * np.log2(f0 / med)                      # semitones around the median
    spread = float(np.percentile(st, 90) - np.percentile(st, 10))
    voiced = np.where(np.abs(y) > 0.02)[0]
    dur = (voiced[-1] - voiced[0]) / sr
    spec = np.abs(np.fft.rfft(y * np.hanning(len(y))))
    freqs = np.fft.rfftfreq(len(y), 1 / sr)
    centroid = float((spec * freqs).sum() / spec.sum())
    return med, spread, WORDS / dur, centroid


def relabel(info):
    """Gender/register from absolute pitch; pace and tone ranked against the other voices."""
    w = np.array([i["words_per_sec"] for i in info.values()])
    b = np.array([i["brightness_hz"] for i in info.values()])
    w1, w2 = np.percentile(w, [33, 67]); b1, b2 = np.percentile(b, [33, 67])
    for i in info.values():
        med = i["pitch_hz"]
        g = i["gender"] = "male" if med < 145 else "female" if med > 170 else "androgynous"
        reg = ("deep" if med < 105 else "low" if med < 125 else "mid") if g == "male" else \
              ("low" if med < 185 else "mid" if med < 225 else "high")
        i["pitch_range_st"] = min(i["pitch_range_st"], 12.0)  # >12 st = octave-jump artefact of the estimator
        sp = i["pitch_range_st"]
        expr = "flat" if sp < 4 else "lively" if sp > 7 else "natural"
        pace = "slower" if i["words_per_sec"] < w1 else "faster" if i["words_per_sec"] > w2 else "average pace"
        tone = "warm" if i["brightness_hz"] < b1 else "crisp" if i["brightness_hz"] > b2 else "neutral tone"
        i["summary"] = f"{reg} · {expr} · {pace} · {tone}"
    return info


def main():
    eng_path = os.path.join(HERE, "engine.json")
    eng = json.load(open(eng_path))
    v = VelvetVoice(bundle="small", device="cpu", cache_dir=compat.MODELS_DIR)
    tmp = tempfile.mkdtemp(dir=HERE)
    info = {}
    try:
        for name in eng["voices"]:
            p = os.path.join(tmp, f"{name}.wav")
            v.gen(TEXT, voice=name, output_path=p)
            med, spread, wps, cen = profile(p)
            info[name] = {"pitch_hz": round(med), "pitch_range_st": round(spread, 1),
                          "words_per_sec": round(wps, 2), "brightness_hz": round(cen)}
            print(f"{name:15s} {med:4.0f}Hz  range {spread:4.1f}st  {wps:.2f} w/s  {cen:5.0f}Hz")
    finally:
        shutil.rmtree(tmp)
    eng["voice_info"] = relabel(info)
    json.dump(eng, open(eng_path, "w"), indent=2)


if __name__ == "__main__":
    import sys
    if "--relabel" in sys.argv:  # recompute labels from stored measurements, no audio generation
        p = os.path.join(HERE, "engine.json"); e = json.load(open(p))
        e["voice_info"] = relabel(e["voice_info"]); json.dump(e, open(p, "w"), indent=2)
    else:
        main()
