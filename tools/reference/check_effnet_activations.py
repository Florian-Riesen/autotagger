"""Is the EffNet ONNX's own 'activations' output the same as the genre_discogs400 head?"""

import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

models, ref = Path(sys.argv[1]), Path(sys.argv[2])
eff = ort.InferenceSession(str(models / "discogs-effnet-bsdynamic-1.onnx"))
labels_eff = json.loads((models / "discogs-effnet-bsdynamic-1.json").read_text(encoding="utf-8"))["classes"]
labels_gen = json.loads((models / "genre_discogs400-discogs-effnet-1.json").read_text(encoding="utf-8"))["classes"]
print("same label list:", labels_eff == labels_gen)
for tid in sorted(p.name for p in ref.iterdir() if p.is_dir()):
    mel = np.load(ref / tid / "mel.npy")
    n = 1 + (len(mel) - 128) // 62
    x = np.stack([mel[i * 62 : i * 62 + 128] for i in range(n)]).astype(np.float32)
    act = eff.run(["activations"], {"melspectrogram": x})[0]
    g_ref = np.load(ref / tid / "genre_act.npy")
    top_a = list(np.argsort(act.mean(0))[::-1][:3])
    top_r = list(np.argsort(g_ref.mean(0))[::-1][:3])
    mean_diff = np.abs(act.mean(0) - g_ref.mean(0)).max()
    print(f"{tid} max|diff|={np.abs(act - g_ref).max():.3e} mean-diff={mean_diff:.3e} top3 same={top_a == top_r}")
