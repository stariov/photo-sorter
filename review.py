# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 stariov
"""
Step 3: a small web page to look through the results of analyze.py (the
measurements) and rate_vlm.py (the scores).

  - Every photo gets an automatic verdict, good or bad (see verdict()). Photos
    rate_vlm.py hasn't rated yet have no score: they're never bad for a "low
    score", only for the other reasons.
  - Photos of the same scene form a group: near-identical shots (bursts,
    retakes) and photos SigLIP finds very similar, taken within a few minutes.
    Only the best photo of a group can be good; the others are copies.
  - You can overrule the verdict: mark a photo keep or reject. Marks are saved
    in marks.json next to the CSV, so they survive a restart.
  - Clean up: every photo that isn't kept is moved into a _removed folder at
    the top of your photo folder, together with its Live Photo video (.MOV)
    and edit file (.AAE). _removed/removed.json remembers where each file came
    from, so "Put them back" can undo it. Nothing is ever deleted: empty the
    _removed folder yourself once you're sure.
  - Your descriptions (prompts.py): short lines like "pets" to keep and
    "damage or mould on a wall" to remove. A photo clearly like a Remove line is
    removed; one clearly like a Keep line is kept even with a low score. Saved in
    prompts.json next to the CSV.
  - Test set: a fixed random sample of 100 photos that you answer once (keep or
    remove). Only used to measure how well the sorting agrees with you, with and
    without your descriptions. Saved in testset.json next to the CSV.
  - "Copy kept photos" copies every kept photo into the export folder. It only
    adds files: if you reject a photo after exporting it, delete it there yourself.

  - Opening a folder (in the page, or as the argument below) brings it up to
    date in the background: new photos are analyzed, unrated ones get scores
    (jobs.py). You can look at the photos meanwhile; scores fill in as they come.

Usage:  python review.py                      a start page to choose a folder
        python review.py <photo folder>       open that folder right away
        python review.py <results.csv>        only show what's there, no background work
        An export folder can follow as a second argument. Without it, "Copy
        kept photos" copies into "<photo folder> kept" next to the photo folder.
        The page opens in your browser at http://127.0.0.1:5000
"""
import csv
import io
import json
import os
import random
import shutil
import subprocess
import sys
import threading
import webbrowser
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
from flask import Flask, abort, jsonify, request, send_file
from PIL import Image, ImageOps

from jobs import Worker
from pillow_heif import register_heif_opener

from prompts import Prompts, encode

register_heif_opener()

DEFAULT_CSV = "photo-sorter.csv"  # same name as in analyze.py (not imported: that would load PyTorch)
RECENT_FILE = Path(__file__).with_name("recent.json")  # the folders you opened last, for the start page
PORT = 5000

# Tune these, restart, and see what moves between Good and Bad.
BAD_PERCENT = 30         # the lowest 30 % of scores count as bad
BAD_SELFIE_PERCENT = 50  # selfies are only compared with other selfies; the lower half counts as bad
MIN_SHARPNESS = 40       # below this: blurry (careful: blurred-background portraits score low too)
MIN_BRIGHTNESS = 25      # 0-255; below this: dark (pocket shots, black frames)
JUNK_CATEGORIES = {"screenshot", "document"}

# Same scene: what counts as a copy of another photo.
DUPLICATE_MAX_BITS = 6   # fingerprints differing in at most 6 of 64 bits: near-identical
SIMILAR_MIN = 0.92       # SigLIP similarity (up to 1) from which two photos show the same scene.
                         # Lower it to group more, raise it if different photos land in one group.
SAME_SCENE_MINUTES = 15  # only photos taken at most 15 minutes apart can be the same scene

# Highlights: the best photos of each "moment" (a day out, a party, a trip day).
MOMENT_GAP_HOURS = 3     # a longer gap between two photos starts a new moment
PHOTOS_PER_EXTRA = 25    # a moment gets 1 highlight, plus 1 more for every 25 photos in it
HIGHLIGHT_PERCENT = 70   # and a highlight must beat 70 % of your photos (selfies: of your selfies)

# Your descriptions: when a photo counts as "like" one of your lines.
MATCH_MIN = 0.08         # SigLIP similarity a photo needs with a line at all (most photos: 0.03-0.11)
MATCH_MARGIN = 0.02      # and by how much it must beat the best line of the other list
# Search: how far a photo must stand out from the typical photo for that search
# (the median). Not a fixed minimum: every search has its own baseline, from
# about -0.04 to 0.06 on real photos, so nonsense text would find 100 photos.
SEARCH_MARGIN = 0.07
SEARCH_MAX = 500         # at most this many results

# Measuring: the test set.
TEST_SIZE = 100          # photos in the test set
TEST_SEED = 7            # which ones: another number gives another random sample

SIDECAR_SUFFIXES = [".MOV", ".mov", ".AAE", ".aae"]  # files that belong to the photo with the same name

app = Flask(__name__)

# Filled by load(), then used by the request handlers below.
csv_path = None    # the results file of the folder that's open
version = 0        # counts up whenever the data changes, so the page knows to reload
photos = []        # one dict per photo; photos[i]["id"] == i
groups = []        # lists of photo ids showing the same scene, best photo first
marks_file = None
export_dir = None
library_root = None  # the folder all photos are in; _removed goes there
removed_dir = None
low_cutoffs = None   # "low score" cutoffs, see score_cutoffs()
prompts = None       # your Keep / Remove descriptions, see prompts.py
features = None      # all photo vectors as one matrix (None without result.npy)
test_ids = []        # the photos in the test set
test_labels = {}     # path -> "keep" / "remove", your test answers
test_file = None
worker = Worker()  # analyzes and rates in the background, see jobs.py


# ---------------------------------------------------------------- loading

def read_ratings(csv_path):
    """The scores from rate_vlm.py: path -> (score, reason). Photos it hasn't
    rated yet are missing here."""
    ratings_file = csv_path.with_suffix(".vlm.csv")
    if not ratings_file.exists():
        return {}
    with open(ratings_file, newline="", encoding="utf-8") as f:
        return {r["path"]: (float(r["vlm_score"]), r["vlm_reason"]) for r in csv.DictReader(f)}


def load(path, export=None):
    """Load a results CSV and work out every verdict. Raises ValueError with a
    message for you if that's not possible."""
    global csv_path, version, photos, groups, marks_file, export_dir, library_root, removed_dir
    global low_cutoffs, features, test_ids, test_labels, test_file, prompts
    path = Path(path).resolve()  # absolute, so the page can show where it is
    if not path.exists():
        raise ValueError(f"{path} doesn't exist. Run analyze.py first.")
    new_photos = load_photos(path)
    if not new_photos:
        raise ValueError("There are no photos in this folder.")
    try:
        root = Path(os.path.commonpath([p["path"] for p in new_photos]))
    except ValueError:  # Windows: photos on different drives (C: and D:) share no folder
        raise ValueError("Your photos are on different drives. Open each drive's folder on its own.")
    if root.is_file():  # only one photo: commonpath is the photo itself
        root = root.parent

    csv_path, photos, library_root = path, new_photos, root
    removed_dir = library_root / "_removed"
    # Next to the photo folder, not inside it: otherwise the copies would count as new photos.
    export_dir = Path(export) if export else csv_path.parent.parent / f"{csv_path.parent.name} kept"
    groups = group_similar(photos)
    jpeg_bytes.cache_clear()  # previews of the folder that was open before

    marks_file = csv_path.with_name("marks.json")
    saved = json.loads(marks_file.read_text(encoding="utf-8")) if marks_file.exists() else {}
    test_file = csv_path.with_name("testset.json")
    test_labels = json.loads(test_file.read_text(encoding="utf-8")) if test_file.exists() else {}
    test_ids = pick_test_set()
    low_cutoffs = score_cutoffs(photos, BAD_SELFIE_PERCENT, BAD_PERCENT)
    features = None
    if all(p["vector"] is not None for p in photos):
        features = np.stack([p["vector"] for p in photos])  # all photo vectors as one matrix
    prompts = Prompts(csv_path.with_name("prompts.json"))
    for p in photos:
        p["mark"] = saved.get(p["path"])
        p["removed"] = not Path(p["path"]).exists()  # moved to _removed, or deleted by you
    match_prompts()
    update_verdicts()
    version += 1
    print_summary()


def refresh_scores():
    """Read the scores again (rating in the background adds some) and update
    everything that depends on them."""
    global low_cutoffs, version
    ratings = read_ratings(csv_path)
    for p in photos:
        p["score"], p["score_reason"] = ratings.get(p["path"], (None, None))
    for g in groups:
        g.sort(key=best_first)  # the best photo of a stack may change
    low_cutoffs = score_cutoffs(photos, BAD_SELFIE_PERCENT, BAD_PERCENT)
    update_verdicts()
    version += 1


def print_summary():
    good = sum(p["good"] for p in photos)
    copies = sum(p["reason"] in ("duplicate", "similar") for p in photos)
    print(f"{len(photos)} photos in {len(groups)} groups ({copies} copies): {good} good, "
          f"{sum(p['highlight'] for p in photos)} highlights")
    if prompts.keep or prompts.remove:
        matched = sum(p["match"] is not None for p in photos)
        print(f"Your descriptions: {len(prompts.keep)} keep, {len(prompts.remove)} remove lines; {matched} photos match one")
    rated = sum(p["score"] is not None for p in photos)
    print(f"Scores: {rated} of {len(photos)} photos rated (unrated ones are never removed for a low score)")
    print(f"Test set: {sum(photos[i]['path'] in test_labels for i in test_ids)} of {len(test_ids)} labeled")


def load_photos(csv_path):
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # The vectors file has one row per CSV line, in the same order, so attach
    # them before sorting. Without it (an older analyze.py run), grouping
    # falls back to the fingerprints only.
    vectors_file = csv_path.with_suffix(".npy")
    vectors = np.load(vectors_file).astype(np.float32) if vectors_file.exists() else None
    if vectors is None or len(vectors) != len(rows):
        print(f"No matching {vectors_file.name}: run analyze.py again to group similar photos.")
        vectors = None

    ratings = read_ratings(csv_path)
    for i, row in enumerate(rows):  # the CSV gives us text; turn it back into numbers
        row["sharpness"] = float(row["sharpness"])
        row["brightness"] = float(row["brightness"])
        row["dhash"] = int(row["dhash"], 16)
        row["time"] = datetime.fromisoformat(row["date"])
        row["vector"] = vectors[i] if vectors is not None else None
        row["score"], row["score_reason"] = ratings.get(row["path"], (None, None))

    rows.sort(key=lambda r: r["date"])
    for i, row in enumerate(rows):
        row["id"] = i
    return rows


# ---------------------------------------------------------------- grouping

def hamming(a, b):
    """Number of bits in which two fingerprints differ."""
    return bin(a ^ b).count("1")


def similarity(a, b):
    """How alike SigLIP finds two photos: about 1 = same scene, much lower = unrelated."""
    if a["vector"] is None:
        return 0.0
    return float(a["vector"] @ b["vector"])  # both have length 1, so this is the cosine


def near_identical(a, b):
    return hamming(a["dhash"], b["dhash"]) <= DUPLICATE_MAX_BITS


def same_scene(a, b):
    return near_identical(a, b) or similarity(a, b) >= SIMILAR_MIN


def group_similar(photos):
    """Put photos of the same scene into groups and set each photo's "group" index."""
    groups = []
    for p in photos:
        p["group"] = None
        # Walk back through the photos of the last few minutes, newest first
        # (photos is sorted by date).
        j = p["id"] - 1
        while j >= 0 and (p["time"] - photos[j]["time"]).total_seconds() <= SAME_SCENE_MINUTES * 60:
            group = groups[photos[j]["group"]]
            # Join only if p matches *every* photo of the group. Matching just
            # one would let a group creep along, photo by photo, through a long
            # walk until it swallowed an hour of different views.
            if all(same_scene(p, photos[i]) for i in group):
                p["group"] = photos[j]["group"]
                group.append(p["id"])
                break
            j -= 1
        if p["group"] is None:  # nothing matched: start a new group
            p["group"] = len(groups)
            groups.append([p["id"]])
    for g in groups:
        g.sort(key=best_first)
    return groups


def best_first(photo_id):
    """Sort key for a group: the highest score first. Rated photos go before
    unrated ones, and sharpness decides between equals (or when none is rated)."""
    p = photos[photo_id]
    return (p["score"] is None, -(p["score"] or 0), -p["sharpness"])


# ---------------------------------------------------------------- verdicts

def percentile(values, percent):
    """The value that `percent` % of the values are below (percentile(x, 50) = median)."""
    if not values:
        return float("-inf")  # nothing to compare with: nothing counts as low
    values = sorted(values)
    return values[round((len(values) - 1) * percent / 100)]


def score_cutoffs(photos, selfie_percent, other_percent):
    """Score cutoffs relative to *your* photos rather than fixed numbers.
    Selfies get their own, so a selfie competes only with selfies and not with
    holiday landscapes. Screenshots and documents count in neither, and
    unrated photos don't count at all."""
    rated = [p for p in photos if p["score"] is not None]
    selfies = [p["score"] for p in rated if p["category"] == "selfie"]
    others = [p["score"] for p in rated if p["category"] == "other"]
    return {"selfie": percentile(selfies, selfie_percent), "other": percentile(others, other_percent)}


def cutoff_for(p, cutoffs):
    return cutoffs.get(p["category"], cutoffs["other"]) # default: cutoffs other


def verdict(p, use_prompts=True):
    """(good, reason): the automatic verdict. reason says why a photo is bad.
    use_prompts=False ignores your descriptions (to compare in the test set)."""
    if p["category"] in JUNK_CATEGORIES:
        return False, p["category"]
    # The best photo of the group that's still there: if you delete the best one,
    # the next best takes its place instead of all copies going with it.
    best = next((photos[i] for i in groups[p["group"]] if not photos[i]["removed"]), p)
    if best is not p:
        return False, "duplicate" if near_identical(p, best) else "similar"
    if p["sharpness"] < MIN_SHARPNESS:
        return False, "blurry"
    if p["brightness"] < MIN_BRIGHTNESS:
        return False, "dark"
    if use_prompts and p["match"]:
        kind, line = p["match"]
        return (True, "") if kind == "keep" else (False, "remove list")
    if p["score"] is not None and p["score"] <= cutoff_for(p, low_cutoffs):
        return False, "low score"
    return True, ""


def split_into_moments(photos):
    """Photos taken close together in time form a moment. `photos` is sorted by date."""
    moments = []
    previous = None
    for p in photos:
        if previous is None or (p["time"] - previous["time"]).total_seconds() > MOMENT_GAP_HOURS * 3600:
            moments.append([])  # a long gap: start a new moment
        moments[-1].append(p)
        previous = p
    return moments


def mark_highlights(photos, floors):
    """Set p["highlight"]: the best good photos of every moment. Picking per
    moment spreads the highlights over your whole year, instead of filling
    them with 40 shots of the same sunset. Returns the number of moments."""
    for p in photos:
        p["highlight"] = False
    moments = split_into_moments(photos)
    for moment in moments:
        candidates = [p for p in moment
                      if p["good"] and p["score"] is not None and p["score"] >= cutoff_for(p, floors)]
        candidates.sort(key=lambda p: p["score"], reverse=True)
        for p in candidates[:1 + len(moment) // PHOTOS_PER_EXTRA]: # "1 + moment photos // 25" per moment are allowed to be highlighted
            p["highlight"] = True
    return len(moments)


def update_verdicts():
    """(Re)compute every verdict and the highlights. Returns the number of moments."""
    for p in photos:
        p["good"], p["reason"] = verdict(p) # bool verdict, reason as string
    return mark_highlights(photos, score_cutoffs(photos, HIGHLIGHT_PERCENT, HIGHLIGHT_PERCENT))


# ---------------------------------------------------------------- your descriptions

def line_similarities():
    """How similar every photo is to every line: (K, R), one row per photo and one
    column per Keep / Remove line. (None, None) without lines or vectors."""
    keep, remove = prompts.vectors("keep"), prompts.vectors("remove")
    if features is None or len(keep) + len(remove) == 0:
        return None, None
    return features @ keep.T, features @ remove.T


def match_prompts():
    """Set p["match"] to ("keep" or "remove", line) where a photo is clearly like one
    of your lines, else None. Returns line_similarities().
    Every photo gets its new value in one step, never None in between: the page
    may be loading the photo list at this very moment (another thread)."""
    K, R = line_similarities() # photo : prompt -> similarity value
    if K is None:
        for p in photos:
            p["match"] = None
        return K, R
    n = len(photos)
    best_keep = K.max(axis=1) if K.shape[1] else np.full(n, -1.0) # value of highest column entry per row (similarity to prompt)
    best_remove = R.max(axis=1) if R.shape[1] else np.full(n, -1.0)
    keep_line = K.argmax(axis=1) if K.shape[1] else np.zeros(n, dtype=int) # index of highest column value per row (prompt index)
    remove_line = R.argmax(axis=1) if R.shape[1] else np.zeros(n, dtype=int)
    for p, k, r, ki, ri in zip(photos, best_keep, best_remove, keep_line, remove_line):
        if r >= MATCH_MIN and r >= k + MATCH_MARGIN:
            p["match"] = ("remove", prompts.remove[ri])
        elif k >= MATCH_MIN and k >= r + MATCH_MARGIN:
            p["match"] = ("keep", prompts.keep[ki])
        else:
            p["match"] = None
    return K, R


def prompt_summary(K, R):
    """Per line: how many photos it decides, and the closest ones as examples."""
    def lines(kind, names, M):
        result = []
        for j, line in enumerate(names):
            matched = [p["id"] for p in photos if p["match"] == (kind, line) and not p["removed"]]
            matched.sort(key=lambda i: -M[i, j])
            result.append({"line": line, "count": len(matched), "examples": matched[:200]})
        return result
    return {"keep": lines("keep", prompts.keep, K) if K is not None else [], # (count of p which match, max 200 ps) per line
            "remove": lines("remove", prompts.remove, R) if R is not None else []} 


def apply_prompts():
    K, R = match_prompts()
    update_verdicts()
    return prompt_summary(K, R) # per line in remove and keep -> number of matches, max 200 matches


def auc(scores, keep):
    """Ranking quality: the chance that a random photo you'd keep scores higher than
    a random photo you'd remove. 0.5 = guessing, 1.0 = perfect. None without both kinds."""
    scores, keep = np.asarray(scores, dtype=float), np.asarray(keep, dtype=bool)
    pos, neg = scores[keep], scores[~keep]
    if len(pos) == 0 or len(neg) == 0:
        return None
    return float((pos[:, None] > neg[None, :]).mean() + (pos[:, None] == neg[None, :]).mean() / 2)


def pick_test_set():
    """A fixed random sample: the same photos every time, as long as the CSV doesn't change.
    Only the best photo of each group: copies are the grouping's job."""
    candidates = sorted((photos[g[0]] for g in groups), key=lambda p: p["path"])
    chosen = random.Random(TEST_SEED).sample(candidates, min(TEST_SIZE, len(candidates)))
    return [p["id"] for p in chosen]


def is_kept(p):
    """Your mark wins; without one, the automatic verdict decides."""
    if p["mark"]:
        return p["mark"] == "keep"
    return p["good"]


# ---------------------------------------------------------------- the web page

@app.get("/")
def page():
    if not photos:  # no folder open yet: the start page
        return send_file(Path(__file__).with_name("start.html"))
    return send_file(Path(__file__).with_name("index.html"))


@app.get("/start")
def start_page():
    return send_file(Path(__file__).with_name("start.html"))


@app.get("/api/photos")
def list_photos():
    # Everything the page needs, without paths, fingerprints and vectors.
    fields = ["id", "date", "score", "score_reason", "category", "group", "good", "reason", "mark", "highlight",
              "removed", "match"]
    return jsonify(
        photos=[{**{k: p[k] for k in fields}, "name": Path(p["path"]).name, "test": test_labels.get(p["path"])}
                for p in photos],
        groups=groups,
        removed_folder=str(removed_dir),
        can_undo=len(read_removal_log()),
        test_ids=test_ids,
        version=version,
    )


@app.get("/image/<int:photo_id>/<int:size>")
def image(photo_id, size):
    if photo_id >= len(photos) or size not in (400, 1600):  # grid tiles and the big view
        abort(404)
    return send_file(io.BytesIO(jpeg_bytes(photo_id, size)), mimetype="image/jpeg")


@app.get("/image/<int:photo_id>/full")
def full_image(photo_id):
    """The whole photo at full resolution as a JPEG download: for "Save as JPEG…".
    Not cached: at 12 megapixels these are a few MB each."""
    if photo_id >= len(photos) or photos[photo_id]["removed"]:
        abort(404)
    with Image.open(photos[photo_id]["path"]) as original:
        img = ImageOps.exif_transpose(original).convert("RGB")
    buffer = io.BytesIO()
    img.save(buffer, "JPEG", quality=92)
    buffer.seek(0)
    return send_file(buffer, mimetype="image/jpeg", as_attachment=True,
                     download_name=Path(photos[photo_id]["path"]).stem + ".jpg")


@lru_cache(maxsize=500)  # remember the last 500 images, so going back is instant
def jpeg_bytes(photo_id, size):
    """The photo as a JPEG, made in memory because browsers can't show HEIC. Nothing is saved."""
    with Image.open(photos[photo_id]["path"]) as original:  # `with` closes the file right away
        img = ImageOps.exif_transpose(original).convert("RGB")
    img.thumbnail((size, size))
    buffer = io.BytesIO()
    img.save(buffer, "JPEG", quality=85) # saves the img into the buffer
    return buffer.getvalue()


@app.post("/api/mark/<int:photo_id>")
def set_mark(photo_id):
    mark = request.json["mark"]
    if photo_id >= len(photos) or mark not in ("keep", "reject", None):
        abort(400)
    photos[photo_id]["mark"] = mark
    # Saved by path, not id: ids change when analyze.py runs again, paths don't.
    saved = {p["path"]: p["mark"] for p in photos if p["mark"]}
    marks_file.write_text(json.dumps(saved, indent=1), encoding="utf-8")
    return jsonify(ok=True)


@app.post("/api/test/<int:photo_id>")
def set_test_label(photo_id):
    label = request.json["label"]
    if photo_id >= len(photos) or label not in ("keep", "remove", None):
        abort(400)
    path = photos[photo_id]["path"]
    if label:
        test_labels[path] = label
    else:
        test_labels.pop(path, None)
    test_file.write_text(json.dumps(test_labels, indent=1), encoding="utf-8")
    return jsonify(ok=True)


@app.get("/api/prompts")
def get_prompts():
    return jsonify(keep=prompts.keep, remove=prompts.remove, summary=prompt_summary(*line_similarities()))


@app.post("/api/prompts")
def set_prompts():
    """New descriptions: encode them (loads SigLIP if a line is new), then re-sort everything."""
    prompts.set(request.json["keep"], request.json["remove"])
    summary = apply_prompts()
    return jsonify(keep=prompts.keep, remove=prompts.remove, summary=summary)


@app.get("/api/evaluate")
def evaluate():
    """How well the sorting agrees with your test answers: the score rules alone, and with your descriptions."""
    labeled = [photos[i] for i in test_ids if photos[i]["path"] in test_labels]
    keep = np.array([test_labels[p["path"]] == "keep" for p in labeled], dtype=bool)

    def summary(decisions, scores):
        decisions = np.array(decisions, dtype=bool)
        return {
            "agree": float((decisions == keep).mean()) if len(keep) else None,
            "wrongly_removed": int((keep & ~decisions).sum()),  # you'd keep it, the sorting removes it
            "wrongly_kept": int((~keep & decisions).sum()),     # you'd remove it, the sorting keeps it
            "auc": auc(scores, keep),                           # how well the score ranks them
        }

    # An unrated photo counts as 5, "an ordinary photo" on the rating scale.
    scores = [p["score"] if p["score"] is not None else 5 for p in labeled]
    result = {"labeled": len(labeled), "keeps": int(keep.sum()), "removes": int((~keep).sum()),
              "rules": summary([verdict(p, use_prompts=False)[0] for p in labeled], scores)}
    if prompts.keep or prompts.remove:
        # Ranking with descriptions: a Keep match counts as top, a Remove match as bottom.
        bonus = {"keep": 100, "remove": -100, None: 0}
        result["prompts"] = summary([verdict(p)[0] for p in labeled],
                                    [s + bonus[p["match"][0] if p["match"] else None] for s, p in zip(scores, labeled)])
    return jsonify(result)


# ---------------------------------------------------------------- search

@lru_cache(maxsize=200)  # the same words again (e.g. going back) need no model at all
def search_vector(text):
    return encode([text])[0]


@app.get("/api/search")
def search():
    """Photos that look like the text, best match first. The same idea as your
    descriptions: the text becomes a SigLIP vector and is compared with every
    photo's vector. The first search loads SigLIP's text half (a few seconds)."""
    if features is None:
        abort(409)  # no vectors: analyze the folder again
    text = request.args.get("q", "").strip()
    if not text:
        return jsonify(ids=[])
    similarity = features @ search_vector(text)  # one number per photo
    # A photo must stand out from the typical photo for this search (the median).
    minimum = np.median(similarity) + SEARCH_MARGIN
    ids = [int(i) for i in np.argsort(-similarity)[:SEARCH_MAX]  # best match first
           if similarity[i] >= minimum and not photos[i]["removed"]]
    print(f'Search "{text}": {len(ids)} photos')
    return jsonify(ids=ids)


# ---------------------------------------------------------------- clean up

def read_removal_log():
    """One entry per removed photo: {"photo": path, "moves": [[from, to], ...]}."""
    log_file = removed_dir / "removed.json"
    return json.loads(log_file.read_text(encoding="utf-8")) if log_file.exists() else []


def write_removal_log(log):
    (removed_dir / "removed.json").write_text(json.dumps(log, indent=1), encoding="utf-8")


def files_of(photo_path):
    """The photo and the files that belong to it: same name, .MOV or .AAE."""
    sidecars = [photo_path.with_suffix(s) for s in SIDECAR_SUFFIXES]
    return [photo_path] + [f for f in sidecars if f.exists()]


def move_to_removed(p):
    """Move one photo and its sidecar files into _removed. Returns its log entry."""
    moves = []
    for src in files_of(Path(p["path"])):
        # Same subfolders inside _removed as in your photo folder, so
        # IMG_0001 from two different folders can't collide.
        dest = removed_dir / src.relative_to(library_root)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(src, dest)  # on the same disk this is just a rename: instant
        moves.append([str(src), str(dest)])
    p["removed"] = True
    return {"photo": p["path"], "moves": moves}


def put_back(entry):
    """Undo one log entry: move its files back where they came from."""
    for src, dest in entry["moves"]:
        if Path(dest).exists() and not Path(src).exists():
            Path(src).parent.mkdir(parents=True, exist_ok=True)
            shutil.move(dest, src)


def tidy_removed_folder():
    """Delete the folders in _removed that are empty now (deepest first)."""
    for folder in sorted(removed_dir.rglob("*"), reverse=True):
        if folder.is_dir() and not any(folder.iterdir()):
            folder.rmdir()


@app.post("/api/remove")
def remove():
    """Move every photo that isn't kept into the _removed folder."""
    log = read_removal_log()
    count = 0
    for p in photos:
        if p["removed"] or is_kept(p):
            continue
        log.append(move_to_removed(p))
        write_removal_log(log)  # after every photo, so even a crash leaves a complete record
        count += 1
    update_verdicts()
    return jsonify(removed=count)


@app.post("/api/undo")
def undo():
    """Put every removed file back where it came from."""
    log = read_removal_log()
    for entry in reversed(log):
        put_back(entry)
    write_removal_log([])
    tidy_removed_folder()
    for p in photos:
        p["removed"] = not Path(p["path"]).exists()
    update_verdicts()
    return jsonify(restored=len(log))


@app.post("/api/delete/<int:photo_id>")
def delete(photo_id):
    """Delete one photo (right-click menu). Like the iPhone's "Recently Deleted":
    it only moves to _removed, and "Put Back" or the Undo button brings it back."""
    if photo_id >= len(photos) or photos[photo_id]["removed"]:
        abort(400)
    log = read_removal_log()
    log.append(move_to_removed(photos[photo_id]))
    write_removal_log(log)
    update_verdicts()  # if it was the best of its group, the next best takes over
    return jsonify(ok=True)


@app.post("/api/restore/<int:photo_id>")
def restore(photo_id):
    """Put one removed photo back (the Undo after a delete)."""
    if photo_id >= len(photos):
        abort(400)
    p = photos[photo_id]
    log = read_removal_log()
    entries = [e for e in log if e["photo"] == p["path"]]
    for entry in entries:
        put_back(entry)
    write_removal_log([e for e in log if e["photo"] != p["path"]])
    tidy_removed_folder()
    p["removed"] = not Path(p["path"]).exists()
    update_verdicts()
    return jsonify(ok=not p["removed"])


def try_command(command):
    """Start a program; None if that worked, else a short reason why not."""
    if shutil.which(command[0]) is None:
        return "not installed"
    try:
        process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        _, error = process.communicate(timeout=3)
    except subprocess.TimeoutExpired:
        return None  # still running after 3 s: that's a file manager window staying open
    except OSError as e:
        return str(e)
    if process.returncode == 0:
        return None
    lines = error.strip().splitlines()
    return lines[-1] if lines else f"exit code {process.returncode}"


@app.post("/api/reveal/<int:photo_id>")
def reveal(photo_id):
    """Show the photo in the file manager, selected if possible. Tries the ways
    your system offers, best first, and reports what went wrong if none works."""
    if photo_id >= len(photos) or photos[photo_id]["removed"]:
        abort(400)
    path = Path(photos[photo_id]["path"])

    if sys.platform == "win32":
        # Explorer opens the folder with the photo selected. It reports exit
        # code 1 even when it worked, so we don't check the result.
        subprocess.Popen(["explorer", f"/select,{path}"])
        return jsonify(ok=True)
    if sys.platform == "darwin":
        attempts = [["open", "-R", str(path)]]  # -R: reveal in Finder
    else:  # Linux and other Unix desktops
        if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            # Started over SSH, from a service, or in a container: no screen to open a window on.
            return jsonify(ok=False, error="review.py can't reach your desktop (no DISPLAY). "
                                           "Start it from a terminal on your desktop.")
        uri = path.as_uri()  # file:///... with special characters escaped, so the quoting below is safe
        attempts = [
            # 1. The freedesktop way: Nautilus, Dolphin, Nemo... open the folder with the photo selected.
            ["gdbus", "call", "--session", "--dest", "org.freedesktop.FileManager1",
             "--object-path", "/org/freedesktop/FileManager1",
             "--method", "org.freedesktop.FileManager1.ShowItems", f"['{uri}']", ""],
            # 2. Ask Nautilus directly.
            ["nautilus", "--select", str(path)],
            # 3. Just open the folder in whatever opens folders.
            ["xdg-open", str(path.parent)],
        ]
    errors = []
    for command in attempts:
        error = try_command(command)
        if error is None:
            return jsonify(ok=True)
        errors.append(f"{command[0]}: {error}")
    print("Show in File Manager failed:", *errors, sep="\n  ")
    return jsonify(ok=False, error="No file manager answered. Details are in the review.py terminal.")


@app.get("/file/<int:photo_id>")
def original_file(photo_id):
    """The original file (HEIC), as a download: for "Save As…"."""
    if photo_id >= len(photos) or photos[photo_id]["removed"]:
        abort(404)
    return send_file(photos[photo_id]["path"], as_attachment=True)


# ---------------------------------------------------------------- export

def copy_once(src, folder):
    """Copy src into folder, unless an earlier export already did. Returns True if it copied."""
    dest, n = folder / src.name, 1
    while dest.exists():  # iPhones reuse names like IMG_0001 after a while
        if dest.stat().st_size == src.stat().st_size:
            return False  # same name and size: already copied
        dest = folder / f"{src.stem}_{n}{src.suffix}"
        n += 1
    shutil.copy2(src, dest)  # copy2 also keeps the file's dates
    return True


@app.post("/api/export")
def export():
    export_dir.mkdir(parents=True, exist_ok=True)
    copied = skipped = 0
    for p in photos:
        if is_kept(p) and not p["removed"]:
            if copy_once(Path(p["path"]), export_dir):
                copied += 1
            else:
                skipped += 1
    return jsonify(copied=copied, skipped=skipped, folder=str(export_dir.resolve()))


# ---------------------------------------------------------------- opening folders

def recent_folders():
    """The folders you opened last that still exist, newest first."""
    saved = json.loads(RECENT_FILE.read_text(encoding="utf-8")) if RECENT_FILE.exists() else []
    return [f for f in saved if Path(f).is_dir()]


def remember_folder(folder):
    recent = [str(folder)] + [f for f in recent_folders() if f != str(folder)]
    RECENT_FILE.write_text(json.dumps(recent[:8], indent=1), encoding="utf-8")


def open_folder(folder, export=None):
    """Show the folder right away if it was analyzed before, and bring it up to
    date in the background (new photos, missing scores)."""
    folder = Path(folder).expanduser().resolve()
    remember_folder(folder)
    if (folder / DEFAULT_CSV).exists():
        try:
            load(folder / DEFAULT_CSV, export)
        except ValueError:
            pass  # e.g. all photos gone: the background work will tell
    worker.start(folder, on_analyzed=lambda path: load(path, export), on_scores=refresh_scores)


def pick_folder():
    """Show the system's folder dialog. Returns the folder, "" if you cancelled,
    or None if there's no dialog program. Each dialog runs as its own small
    program: dialogs want to be the main thread, and the server's isn't free."""
    tk = ("import tkinter, tkinter.filedialog as d; root = tkinter.Tk(); root.withdraw(); "
          "root.attributes('-topmost', True); print(d.askdirectory(title='Choose your photo folder'))")
    dialogs = [[sys.executable, "-c", tk]]  # Windows and macOS: the system's own dialog
    if sys.platform.startswith("linux"):    # Linux: the desktop's dialog looks nicer than tkinter's
        dialogs = [["zenity", "--file-selection", "--directory", "--title=Choose your photo folder"],
                   ["kdialog", "--getexistingdirectory"]] + dialogs
    for command in dialogs:
        if shutil.which(command[0]) is None:
            continue
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=900)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if result.returncode == 0:
            return result.stdout.strip()  # tkinter prints "" when you cancel
        if command[0] in ("zenity", "kdialog") and result.returncode == 1:
            return ""  # you pressed Cancel
        # Anything else: this dialog doesn't work here (e.g. no tkinter), try the next.
    return None


@app.get("/api/app")
def app_state():
    return jsonify(folder=str(csv_path.parent) if csv_path else None, job=worker.state,
                   version=version, recent=recent_folders())


@app.post("/api/app/choose")
def choose_folder():
    return jsonify(folder=pick_folder())


@app.post("/api/app/open")
def open_folder_request():
    folder = Path(request.json["folder"].strip().strip('"')).expanduser()  # Windows "Copy as path" adds quotes
    if not folder.is_dir():
        return jsonify(ok=False, error="That folder doesn't exist.")
    # Start in a thread: stopping a job that's still running can take a few seconds.
    worker.state = {**worker.state, "step": "opening", "done": 0, "total": 0, "eta": None}
    threading.Thread(target=open_folder, args=(folder,), daemon=True).start()
    return jsonify(ok=True)


@app.post("/api/app/stop")
def stop_job():
    worker.stop_flag.set()  # stops after the current batch; everything done so far is saved
    return jsonify(ok=True)


# ---------------------------------------------------------------- start

def main():
    if len(sys.argv) > 3 or (len(sys.argv) > 1 and sys.argv[1] in ("-h", "--help")):
        print(__doc__)
        sys.exit(1)
    if len(sys.argv) > 1:
        target = Path(sys.argv[1])
        export = sys.argv[2] if len(sys.argv) == 3 else None
        if target.is_dir():
            open_folder(target, export)
        else:  # a results CSV: show it as it is
            try:
                load(target, export)
            except ValueError as e:
                sys.exit(str(e))

    url = f"http://127.0.0.1:{PORT}"
    print(f"Photo Sorter runs at {url} (it opens in your browser). Close this window to quit.")
    threading.Timer(1, webbrowser.open, args=(url,)).start()  # once the server is up
    app.run(port=PORT)  # only reachable from this computer


if __name__ == "__main__":
    main()
