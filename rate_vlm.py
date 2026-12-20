# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 stariov
"""
Step 2: the score. A vision-language model (Qwen3-VL) looks at each photo and
answers: how worth keeping is this photo in a personal library, 1-9, and why
(one short sentence). The score isn't just the digit the model writes: we read
how likely it found each digit and take the average (30 % "6" and 70 % "7"
-> 6.7). That gives finer and steadier scores.

Writes <results>.vlm.csv next to the CSV (path, vlm_score, vlm_reason), which
review.py reads. Photos you answered in the Test Set are rated first, then the
rest in random order, and at the end it prints how well the scores rank your
test answers. Run it again and it continues where it stopped, so Ctrl+C is
safe, and after adding photos it only rates the new ones. Close ComfyUI first:
the model needs the VRAM. It picks the biggest model your graphics card fits.

Usage:
  python rate_vlm.py /path/to/photos --limit 50   # 50 photos in total, to try it out
  python rate_vlm.py /path/to/photos              # all photos (roughly 1 s each)
  python rate_vlm.py /path/to/photos --big        # 8B model in 4-bit (pip install bitsandbytes)
  (a folder means its photo-sorter.csv; you can also give a CSV path)

review.py calls rate() directly instead, in the background.
"""
import argparse
import csv
import json
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from analyze import DEFAULT_CSV, load_photo, print_progress  # load_photo opens HEIC, turns it upright, shrinks it

SMALL_MODEL = "Qwen/Qwen3-VL-2B-Instruct"  # 4.3 GB: for cards with 6-10 GB
MODEL = "Qwen/Qwen3-VL-4B-Instruct"        # 8.9 GB: fits a 12 GB card as it is
BIG_MODEL = "Qwen/Qwen3-VL-8B-Instruct"    # 17.5 GB: only fits in 4-bit (--big)
IMAGE_SIZE = 512   # longest side the model sees; more = slower, rarely better for this question
BATCH_SIZE = 4

PROMPT = """This photo is from someone's phone. How worth keeping is it in their personal photo library?
9 = a great memory or a beautiful photo
5 = an ordinary photo
1 = worthless: accidental, blurry, a record of something (damage, a receipt, a product, a label), or a screenshot
Answer as JSON: {"score": <1-9>, "reason": "<one short sentence>"}"""
PREFILL = '{"score": '  # we write the start of the answer, so the very next token is the score digit


def choose_model():
    """The biggest model the graphics card fits, or None without a suitable card."""
    if not torch.cuda.is_available():
        return None
    vram = torch.cuda.get_device_properties(0).total_memory / 1e9  # in GB
    if vram >= 11:
        return MODEL
    if vram >= 6:
        return SMALL_MODEL
    return None


def load_model(name):
    print(f"Loading {name} (the first run downloads it) ...")
    processor = AutoProcessor.from_pretrained(name)
    processor.tokenizer.padding_side = "left"  # batches: pad in front, so every answer starts at the end
    if name == BIG_MODEL:
        from transformers import BitsAndBytesConfig
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModelForImageTextToText.from_pretrained(name, quantization_config=quant, device_map="cuda")
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        model = AutoModelForImageTextToText.from_pretrained(name, dtype=dtype).to(device)
    return model.eval(), processor


@torch.inference_mode()
def rate_batch(images, model, processor, digit_ids):
    """(score, reason) per image."""
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) + PREFILL # turns it all into one string
    inputs = processor(text=[text] * len(images), images=images, padding=True, return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=60, do_sample=False, pad_token_id=processor.tokenizer.pad_token_id,
                         output_scores=True, return_dict_in_generate=True)

    # out.scores[0]: the model's preference for every possible first token. We
    # only look at the digits 1-9: how likely is each, and what's the average?
    probs = out.scores[0][:, digit_ids].float().softmax(dim=-1).cpu().numpy()
    scores = probs @ np.arange(1, 10)

    answers = processor.batch_decode(out.sequences[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    reasons = []
    for answer in answers:
        found = re.search(r'"reason"\s*:\s*"([^"]*)', answer)
        reasons.append(found.group(1).strip() if found else answer.strip()[:120])
    return [(round(float(s), 2), r) for s, r in zip(scores, reasons)]


def auc(scores, keep):
    """Chance that a photo you'd keep scores higher than one you'd remove (0.5 = guessing)."""
    scores, keep = np.asarray(scores, dtype=float), np.asarray(keep, dtype=bool)
    pos, neg = scores[keep], scores[~keep] # bool masking
    if len(pos) == 0 or len(neg) == 0:
        return None
    
    return float((pos[:, None] > neg[None, :]).mean() + (pos[:, None] == neg[None, :]).mean() / 2) # means of bool matrix 


def report(rows, rated, test_labels):
    print(f"\n{sum(r['path'] in rated for r in rows)} of {len(rows)} photos rated.")
    tested = [r for r in rows if r["path"] in rated and r["path"] in test_labels]
    if tested:
        keep = [test_labels[r["path"]] == "keep" for r in tested]
        result = auc([rated[r["path"]][0] for r in tested], keep)
        print(f"Ranking quality on your {len(tested)} test answers: "
              + (f"{result:.2f} (0.5 = coin flip, 1.0 = perfect)" if result is not None
                 else "needs some keep and some remove answers"))

def read_ratings(out_path):
    """path -> (score, reason), from earlier runs."""
    if not out_path.exists():
        return {}
    with open(out_path, newline="", encoding="utf-8") as f:
        return {r["path"]: (float(r["vlm_score"]), r["vlm_reason"]) for r in csv.DictReader(f)}


def rate(csv_path, model_name, limit=None, progress=print_progress, should_stop=lambda: False):
    """Rate the photos in csv_path that have no score yet. progress(done, total,
    text) is called after every batch; should_stop() is asked before every batch,
    and True stops early (every finished batch is already saved). Returns the
    ratings, path -> (score, reason)."""
    csv_path = Path(csv_path)
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out_path = csv_path.with_suffix(".vlm.csv")
    test_file = csv_path.with_name("testset.json")
    test_labels = json.loads(test_file.read_text(encoding="utf-8")) if test_file.exists() else {}
    rated = read_ratings(out_path)

    # What to rate: photos you answered in the Test Set first (so the comparison
    # is ready soon), then the rest in random order (so --limit gives a fair sample).
    todo = [r for r in rows if r["path"] not in rated and Path(r["path"]).exists()]
    random.Random(1).shuffle(todo)
    todo.sort(key=lambda r: r["path"] not in test_labels)  # stable sort: test photos to the front
    if limit is not None:
        todo = todo[:max(0, limit - len(rated))]
    print(f"{len(rated)} already rated, {len(todo)} to go")
    if not todo:
        return rated

    progress(0, len(todo), "loading the model")  # the total is known now, the model takes a while
    model, processor = load_model(model_name)
    digit_ids = processor.tokenizer.convert_tokens_to_ids([str(d) for d in range(1, 10)])

    new_file = not out_path.exists()
    with open(out_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["path", "vlm_score", "vlm_reason"])
        start = time.perf_counter()
        for i in range(0, len(todo), BATCH_SIZE):
            if should_stop():
                break
            batch = todo[i:i + BATCH_SIZE]
            images = []
            for r in batch:
                img, _ = load_photo(Path(r["path"]))
                img.thumbnail((IMAGE_SIZE, IMAGE_SIZE))
                images.append(img)
            for r, (score, reason) in zip(batch, rate_batch(images, model, processor, digit_ids)):
                writer.writerow([r["path"], score, reason])
                rated[r["path"]] = (score, reason)
            f.flush()  # written right away: Ctrl+C loses at most one batch
            done = min(i + BATCH_SIZE, len(todo))
            per_photo = (time.perf_counter() - start) / done
            last = batch[-1]
            progress(done, len(todo), f"{per_photo:.1f} s/photo  {Path(last['path']).name}: "
                                      f"{rated[last['path']][0]:.1f}  {rated[last['path']][1]}")
    return rated


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", type=Path, help="the results CSV, or the photo folder (uses its photo-sorter.csv)")
    parser.add_argument("--limit", type=int, help="stop once this many photos have a score in total; earlier runs count, so the same "
                             "command again continues up to this number (test-set photos first, then random)")
    parser.add_argument("--big", action="store_true", help="use the 8B model in 4-bit")
    args = parser.parse_args()

    if args.csv.is_dir():  # the photo folder: use the results file analyze.py left in it
        args.csv = args.csv / DEFAULT_CSV
    model_name = BIG_MODEL if args.big else choose_model()
    if model_name is None:
        print("No graphics card with at least 6 GB found: rating on the CPU with the small model. "
              "That works, but is very slow.")
        model_name = SMALL_MODEL

    rated = rate(args.csv, model_name, args.limit)
    with open(args.csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    test_file = args.csv.with_name("testset.json")
    report(rows, rated, json.loads(test_file.read_text(encoding="utf-8")) if test_file.exists() else {})


if __name__ == "__main__":
    main()
