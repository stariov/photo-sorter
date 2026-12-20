# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 stariov
"""
Step 1: preprocessing. Look at every photo once and write what we measure into a CSV.

For each photo we store:
  date        when it was taken (from EXIF, else the file's date)
  sharpness   how much fine detail there is (low = blurry)
  brightness  average brightness 0-255 (very low = pocket shot)
  dhash       a tiny fingerprint; near-identical photos get near-identical ones
  category    selfie, screenshot, document or other, chosen by SigLIP

Next to the CSV it saves each photo's SigLIP vector (results.csv -> results.npy,
one row per CSV line). review.py uses them to find photos of the same scene
and to match your descriptions.

There's no score here: rate_vlm.py (step 2) gives each photo its score.
review.py only reads these files, so you can change its thresholds without
rerunning anything.

Run it again after adding photos and it only analyzes the new ones. Results
are saved every minute, so Ctrl+C loses at most the last minute.

Usage:  python analyze.py <photo folder> [results.csv]
        Without results.csv it writes photo-sorter.csv into the photo folder.
        The other files (.npy, ratings, your marks...) always go next to the CSV.

photo_sorter.py calls analyze() directly instead.
"""
import csv
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener
from transformers import AutoModel, AutoProcessor

register_heif_opener()  # from now on Image.open() also understands .HEIC

IMAGE_EXTENSIONS = {".heic", ".heif", ".jpg", ".jpeg", ".png"}
DEFAULT_CSV = "photo-sorter.csv"  # name of the results file when you give only the photo folder
COLUMNS = ["path", "date", "sharpness", "brightness", "dhash", "category"]
SAVE_EVERY = 60  # seconds between saves while analyzing
BATCH_SIZE = 32  # photos opened in parallel, then sent to the GPU together
SIGLIP_MODEL = "google/siglip-so400m-patch14-384"

# (category, sentence) pairs. SigLIP compares every photo with every sentence
# and the photo gets the category of the closest one. A category may have
# several sentences: "other" needs a few, because SigLIP has to choose one of
# them, and "a selfie" alone would otherwise win too often. A short
# descriptive sentence works better than a single word.
CATEGORIES = [
    ("selfie",     "a selfie"),
    ("selfie",     "a close-up photo of a person's face"),
    ("screenshot", "a screenshot of a phone screen"),
    ("document",   "a photo of a document, receipt, sign or whiteboard"),
    ("other",      "a photo of a group of people"),
    ("other",      "a photo of a landscape or a place"),
    ("other",      "a photo of an object, food or an animal"),
]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if DEVICE == "cuda" else torch.float32  # bf16: half the VRAM, same results


def find_photos(folder):
    """All image files in the folder and its subfolders, except those review.py removed."""
    return sorted(p for p in Path(folder).rglob("*")
                  if p.suffix.lower() in IMAGE_EXTENSIONS and "_removed" not in p.parts)


def taken_date(img, path):
    """Date the photo was taken, read from EXIF. Falls back to the file's date."""
    exif = img.getexif()
    # EXIF stores values under number tags: 0x8769 is the "Exif" sub-section,
    # 36867 in it is DateTimeOriginal; 306 in the main section is DateTime.
    raw = exif.get_ifd(0x8769).get(36867) or exif.get(306)
    if raw:
        try:
            return datetime.strptime(str(raw).strip(), "%Y:%m:%d %H:%M:%S")
        except ValueError:
            pass
    return datetime.fromtimestamp(path.stat().st_mtime)


def load_photo(path):
    """Open a photo, turn it upright, and shrink it to at most 1024 px."""
    # `with` closes the file as soon as we have our copy. An open file can't
    # really be deleted, and on some drives it lingers as a .fuse_hidden file.
    with Image.open(path) as original:
        date = taken_date(original, path)             # read EXIF before we change the image
        img = ImageOps.exif_transpose(original)       # rotate it the way the phone shows it
        img = img.convert("RGB")                      # a copy in memory, independent of the file
    # The models only look at 384x384 anyway; a smaller image makes everything
    # faster and gives every photo the same scale for the sharpness measure.
    img.thumbnail((1024, 1024))
    return img, date


def sharpness_and_brightness(img):
    """Take average of greyscale image for brightness and 
    compare each pixel with its neighbors to notice big jumps which indicate a sharp image.""" 
    g = np.asarray(img.convert("L"), dtype=np.float32)  # greyscale, as numbers
    # Laplacian: compare each pixel with its 4 neighbours. Sharp edges give big
    # values, blur gives values near 0. Their variance sums it up in one number.
    lap = g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4 * g[1:-1, 1:-1]
    return float(lap.var()), float(g.mean()) # variance and mean


def dhash(img):
    """64-bit fingerprint. Two photos of the same scene differ in only a few bits."""
    # Shrink to 9x8 grey pixels, then ask for each pixel: brighter than its
    # right neighbour? 8 rows x 8 comparisons = 64 yes/no bits.
    g = np.asarray(img.convert("L").resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def vectors(features):
    """The plain vectors from get_text_features / get_image_features.
    Older transformers versions return them directly; newer ones wrap them in an
    output object, where they sit in .pooler_output."""
    return features if isinstance(features, torch.Tensor) else features.pooler_output


def load_models():
    print(f"Loading SigLIP on {DEVICE} (the first run downloads about 2 GB) ...")
    siglip = AutoModel.from_pretrained(SIGLIP_MODEL, dtype=DTYPE).to(DEVICE).eval()
    # use_fast=False: resize exactly the way the models were trained with
    processor = AutoProcessor.from_pretrained(SIGLIP_MODEL, use_fast=False)
    return siglip, processor # image neural network, image format preparer


@torch.inference_mode()  # we only predict, never train: skip gradient bookkeeping
def embed_categories(siglip, processor):
    """Turn each category sentence into a vector (done once, reused for every photo)."""
    # SigLIP was trained with text padded to a fixed length, so padding="max_length" matters.
    inputs = processor(text=[sentence for _, sentence in CATEGORIES], padding="max_length", return_tensors="pt")
    text = vectors(siglip.get_text_features(**inputs.to(DEVICE)))
    return text / text.norm(dim=-1, keepdim=True)  # length 1, so a dot product = cosine similarity


@torch.inference_mode()
def analyze_batch(images, siglip, processor, text_vectors):
    """Turns each vector into a normalized vector and """
    pixels = processor(images=images, return_tensors="pt").pixel_values.to(DEVICE, DTYPE)

    # Category: put the photos into the same vector space as the sentences and
    # pick, for each photo, the sentence it is most similar to.
    img = vectors(siglip.get_image_features(pixel_values=pixels))
    img = img / img.norm(dim=-1, keepdim=True)
    similarity = img @ text_vectors.T  # table: one row per photo, one column per category
    names = [category for category, _ in CATEGORIES]
    categories = [names[i] for i in similarity.argmax(dim=-1).tolist()] # (dim=-1) last axis -> horizontal, max value per row
    return categories, img.float().cpu().numpy() # category per image, image itself


def prepare(path):
    """The CPU part for one photo: open it, measure it, fingerprint it.
    Returns (row, image), or None if the file can't be read."""
    try:
        img, date = load_photo(path)
    except Exception as e:  # a broken file shouldn't stop the whole run
        print(f"  skipped {path}: {e}")
        return None
    sharpness, brightness = sharpness_and_brightness(img)
    row = {
        "path": str(path.resolve()),
        "date": date.isoformat(),
        "sharpness": round(sharpness, 1),
        "brightness": round(brightness, 1),
        "dhash": f"{dhash(img):016x}",  # as 16 hex digits
    }
    return row, img


def read_results(out_csv):
    """Rows and vectors from an earlier run, or ([], None) if there's none we can use."""
    vectors_file = out_csv.with_suffix(".npy")
    if not (out_csv.exists() and vectors_file.exists()):
        return [], None
    with open(out_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    vectors = np.load(vectors_file)
    if len(vectors) != len(rows):  # don't belong together (e.g. a crash between the two saves)
        return [], None
    return rows, vectors


def save_results(out_csv, rows, vectors):
    """Write the CSV and the vectors. Each goes to a temporary file first and then
    replaces the old one, so a crash mid-write never leaves a half-written file."""
    vectors_file = out_csv.with_suffix(".npy")
    with open(f"{vectors_file}.tmp", "wb") as f:
        np.save(f, vectors.astype(np.float16))  # float16: half the size, plenty precise
    with open(f"{out_csv}.tmp", "w", newline="", encoding="utf-8") as f:
        # extrasaction="ignore": rows from older versions may have columns we no longer use
        writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(f"{vectors_file}.tmp", vectors_file)
    os.replace(f"{out_csv}.tmp", out_csv)


def print_progress(done, total, text=""):
    print(f"  {done}/{total}  {text}")


def analyze(folder, out_csv=None, progress=print_progress, should_stop=lambda: False):
    """Analyze the photos in `folder` that out_csv doesn't have yet (the first time:
    all of them). progress(done, total, text) is called after every batch;
    should_stop() is asked before every batch, and True stops early (what's done
    is saved). Returns the path of the CSV."""
    folder = Path(folder)
    out_csv = Path(out_csv) if out_csv else folder / DEFAULT_CSV
    rows, vectors = read_results(out_csv)
    known = {r["path"] for r in rows}
    # Photos that are gone (e.g. moved to _removed) keep their row: review.py
    # needs it to show them as removed and to put them back.
    paths = [p for p in find_photos(folder) if str(p.resolve()) not in known]
    print(f"{len(rows)} photos analyzed before, {len(paths)} new")
    if not paths:
        return out_csv

    progress(0, len(paths), "loading SigLIP")  # the total is known now, the model takes a moment
    siglip, processor = load_models()
    text_vectors = embed_categories(siglip, processor)
    new_vectors = [vectors] if vectors is not None else []  # one array per batch, joined when saving
    last_save = time.perf_counter()

    # Decoding a HEIC takes far longer than the GPU needs for it, so several
    # threads open photos at the same time, one per CPU core.
    with ThreadPoolExecutor() as pool:
        for start in range(0, len(paths), BATCH_SIZE):
            if should_stop():
                break
            t0 = time.perf_counter()
            prepared = [r for r in pool.map(prepare, paths[start:start + BATCH_SIZE]) if r]
            t1 = time.perf_counter()
            if prepared:
                images = [img for _, img in prepared]
                categories, image_vectors = analyze_batch(images, siglip, processor, text_vectors)
                for (row, _), category in zip(prepared, categories):
                    row["category"] = category
                    rows.append(row)
                new_vectors.append(image_vectors)
            t2 = time.perf_counter()
            # Where the time goes: opening photos (CPU) vs. the models (GPU).
            progress(min(start + BATCH_SIZE, len(paths)), len(paths),
                     f"opening {t1 - t0:.1f} s, models {t2 - t1:.1f} s")
            if t2 - last_save > SAVE_EVERY:
                save_results(out_csv, rows, np.concatenate(new_vectors))
                last_save = t2

    if new_vectors:
        save_results(out_csv, rows, np.concatenate(new_vectors)) # ValueError if new_vectors []
    return out_csv


def main():
    if len(sys.argv) not in (2, 3):
        print(__doc__)
        sys.exit(1)
    out_csv = analyze(sys.argv[1], sys.argv[2] if len(sys.argv) == 3 else None)
    next_arg = out_csv if len(sys.argv) == 3 else sys.argv[1]  # your CSV, or just the folder
    print(f"Done. Results are in {out_csv} and {out_csv.with_suffix('.npy')}. Next: python rate_vlm.py {next_arg}")


if __name__ == "__main__":
    main()
