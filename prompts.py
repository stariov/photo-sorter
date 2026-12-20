# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 stariov
"""
Your descriptions of what to keep and what to remove, as SigLIP text vectors.

SigLIP puts photos and sentences into the same vector space: a photo of mould
on a wall ends up close to the sentence "a photo of damage or mould on a wall".
analyze.py saved every photo's vector, so comparing your lines with all your
photos is one matrix multiplication: instant, and no need to analyze again.

Turning a line into a vector needs SigLIP's text half, which takes a while to
load. So vectors are cached in prompts.json next to the CSV, together with
the lines themselves; SigLIP is only loaded when you write a new line.
"""
import json
import threading

import numpy as np

SIGLIP_MODEL = "google/siglip-so400m-patch14-384"  # must be the model analyze.py used
TEMPLATE = "a photo of {}"  # SigLIP was trained on captions; "a photo of ..." matches best

_model = None  # loaded on first use, see encode()
_processor = None
_lock = threading.Lock()  # two requests at once (e.g. search while typing) share one model


def encode(lines):
    """SigLIP text vectors (length 1) for a list of lines."""
    with _lock:
        return _encode_locked(lines)


def _encode_locked(lines):
    global _model, _processor
    import torch  # imported here: review.py starts fast when nothing new has to be encoded
    from transformers import AutoModel, AutoProcessor
    if _model is None:
        print("Loading SigLIP to read your descriptions (the first time takes a moment) ...")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        _model = AutoModel.from_pretrained(SIGLIP_MODEL, dtype=dtype).to(device).eval()
        _processor = AutoProcessor.from_pretrained(SIGLIP_MODEL)
    texts = [TEMPLATE.format(line) for line in lines]
    with torch.inference_mode():
        # padding="max_length": SigLIP was trained with text padded to a fixed length
        inputs = _processor(text=texts, padding="max_length", return_tensors="pt").to(_model.device)
        out = _model.get_text_features(**inputs)
        out = out if isinstance(out, torch.Tensor) else out.pooler_output  # differs between versions
    v = out.float().cpu().numpy()
    return v / np.linalg.norm(v, axis=1, keepdims=True)


class Prompts:
    def __init__(self, path):
        self.path = path
        saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        self.keep = saved.get("keep", [])
        self.remove = saved.get("remove", [])
        self.cache = {line: np.array(v, dtype=np.float32) for line, v in saved.get("vectors", {}).items()}

    def set(self, keep, remove):
        """New lists: clean them up, encode what's new, save."""
        clean = lambda lines: list(dict.fromkeys(l.strip() for l in lines if l.strip()))  # no blanks, no repeats
        self.keep, self.remove = clean(keep), clean(remove)
        new = [l for l in self.keep + self.remove if l not in self.cache]
        if new:
            self.cache.update(zip(new, encode(new)))
        used = set(self.keep + self.remove)
        self.cache = {l: v for l, v in self.cache.items() if l in used}  # forget lines you deleted
        self.path.write_text(json.dumps({
            "keep": self.keep, "remove": self.remove,
            "vectors": {l: [round(float(x), 5) for x in v] for l, v in self.cache.items()},
        }, indent=1), encoding="utf-8")

    def vectors(self, kind):
        """Matrix with one row per line of the "keep" or "remove" list."""
        lines = self.keep if kind == "keep" else self.remove
        if lines and any(l not in self.cache for l in lines):  # e.g. prompts.json edited by hand
            self.set(self.keep, self.remove)
        return np.stack([self.cache[l] for l in lines]) if lines else np.zeros((0, 1152), dtype=np.float32)
