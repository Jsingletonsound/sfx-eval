"""Spectrogram strips for the Part A listening player.

Same settings as the paper's spectrograms (code/figures_spectrograms.py in the paper folder):
the audio exactly as raters heard it (media/partA_rated), 2048 sample window with 3/4 overlap,
left and right channels averaged, one fixed dBFS colour scale from -120 to 0, and a Mel
frequency axis that runs up to the highest cutoff among the three files for each prompt.

The strips carry no axes. The page draws the axes, so every strip for one prompt shares one
time axis (the longest of the three files) and one frequency axis.

Run:  <python with numpy, scipy, matplotlib, soundfile, pillow> tools/make_partA_strips.py <paper folder>
Writes figures/partA/*.webp and data/partA.json, next to this tools folder.
"""
import json
import os
import sys

import numpy as np
import soundfile as sf
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
from scipy.signal import stft

VMIN, VMAX = -120, 0
CUT_DB = -110
NPER = 2048
PX_PER_S = 160          # strip width: 10 s of audio is 1600 px
HEIGHT = 360
RX = LinearSegmentedColormap.from_list(
    "rx", ["#000000", "#140c4a", "#4a1a86", "#a3245a", "#e2531f", "#f9a21b", "#fde56a", "#fffbe0"])

PROMPTS = [
    ("door", "DOOR", "Door", "Heavy wooden door slowly creaks closed, then shuts with medium force and a clean, solid impact. Close perspective, dry room.", "Mono"),
    ("footsteps", "STEPS", "Footsteps", "High heel footsteps walking on clean concrete, close perspective, dry room.", "Mono"),
    ("campfire", "FIRE", "Campfire", "Campfire crackling and popping, crisp crackles over a soft roar of burning wood, close perspective.", "Mono"),
    ("car", "CAR", "Car", "Stereo car pass by, right to left, medium speed, pavement, close perspective.", "Stereo"),
    ("birds", "BIRDS", "Birds", "Forest birds, light insects, quiet leaves rustling, daytime, stereo.", "Stereo"),
    ("city", "CITY", "City", "Busy city street, traffic, distant police siren, crowd walla, stereo.", "Stereo"),
]
SOURCES = [("library", "JS"), ("elevenlabs", "ELEVEN"), ("stableaudio", "SA3")]


def mel(f):
    return 2595 * np.log10(1 + np.asarray(f) / 700)


def imel(m):
    return 700 * (10 ** (np.asarray(m) / 2595) - 1)


def spec_dbfs(path):
    x, fs = sf.read(path, always_2d=True)
    P = []
    for ch in range(x.shape[1]):
        f, t, Z = stft(x[:, ch], fs, nperseg=NPER, noverlap=NPER * 3 // 4)
        P.append(np.abs(Z) ** 2)
    return f, t, 4 * np.mean(P, axis=0), fs, len(x) / fs


def cutoff(f, S, fs):
    q = np.percentile(10 * np.log10(S + 1e-30), 90, axis=1)
    idx = np.where(q > CUT_DB)[0]
    return min(fs / 2, np.ceil(f[idx.max()] / 100) * 100) if len(idx) else fs / 2


def strip(f, t, S, dur, top):
    width = max(2, int(round(dur * PX_PER_S)))
    # rows: Mel spaced from top (row 0) down to 0 Hz; each row averages the bins in its band
    edges = imel(np.linspace(mel(top), 0, HEIGHT + 1))
    rows = np.empty((HEIGHT, S.shape[1]))
    for r in range(HEIGHT):
        hi, lo = edges[r], edges[r + 1]
        sel = (f >= lo) & (f < hi)
        if sel.any():
            rows[r] = S[sel].mean(axis=0)
        else:
            rows[r] = S[np.argmin(np.abs(f - (lo + hi) / 2))]
    # columns: average the frames that fall in each pixel
    cols = np.clip((t / dur * width).astype(int), 0, width - 1)
    img = np.zeros((HEIGHT, width))
    cnt = np.bincount(cols, minlength=width).astype(float)
    for c in range(width):
        if cnt[c]:
            img[:, c] = rows[:, cols == c].mean(axis=1)
    # fill any empty pixel column from its neighbour
    for c in range(width):
        if not cnt[c]:
            img[:, c] = img[:, c - 1] if c else img[:, c + 1]
    db = 10 * np.log10(img + 1e-30)
    rgba = RX(np.clip((db - VMIN) / (VMAX - VMIN), 0, 1), bytes=True)
    return Image.fromarray(rgba[:, :, :3])


def main(paper):
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_img = os.path.join(here, "figures", "partA")
    os.makedirs(out_img, exist_ok=True)
    os.makedirs(os.path.join(here, "data"), exist_ok=True)
    data = {"settings": {"vmin_dbfs": VMIN, "vmax_dbfs": VMAX, "window": NPER, "axis": "mel"}, "prompts": []}
    for key, code, name, text, ch in PROMPTS:
        clips = {s: spec_dbfs(os.path.join(paper, "media", "partA_rated", f"{c}_{code}.wav")) for s, c in SOURCES}
        top = max(cutoff(f, S, fs) for f, t, S, fs, dur in clips.values())
        longest = max(dur for *_, dur in clips.values())
        ticks = [{"hz": h, "label": l, "y": float(1 - mel(h) / mel(top))}
                 for h, l in [(100, "100"), (500, "500"), (1000, "1k"), (2000, "2k"), (5000, "5k"), (10000, "10k"), (20000, "20k")] if h <= top]
        entry = {"key": key, "name": name, "prompt": text, "channels": ch, "top_hz": top,
                 "longest_s": round(longest, 3), "yticks": ticks, "clips": {}}
        for s, (f, t, S, fs, dur) in clips.items():
            strip(f, t, S, dur, top).save(os.path.join(out_img, f"{key}_{s}.webp"), "WEBP", quality=86, method=6)
            entry["clips"][s] = {"duration_s": round(dur, 3), "img": f"figures/partA/{key}_{s}.webp",
                                 "audio": f"audio/partA/{key}_{s}.mp4"}
        data["prompts"].append(entry)
        print(name, "top", top, "longest", round(longest, 2))
    with open(os.path.join(here, "data", "partA.json"), "w") as fh:
        json.dump(data, fh, indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
