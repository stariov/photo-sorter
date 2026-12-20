# Photo sorter

Finds the good photos among phone photos (HEIC/JPG/PNG): spots selfies, screenshots
and documents with SigLIP, groups near-identical shots, and has Qwen3-VL rate how worth
keeping each photo is. A small web page then lets you look through them and copy
the keepers into a folder. Nothing is ever deleted: cleaning up only moves photos
into a `_removed` folder, and one click puts them back.

![Photo Sorter: scrolling through the library and opening a photo with its AI rating](docs/demo.gif)

<sub>Demo with photos from [Unsplash](https://unsplash.com); the AI ratings in it are made up.</sub>

## Installation

Download the project: [download the ZIP](https://github.com/stariov/photo-sorter/releases/latest)
(under **Assets**, click **Source code (zip)**) and unpack it, or with git:

```bash
git clone https://github.com/stariov/photo-sorter.git
```

Then start it:

- **Windows:** double-click `Start Photo Sorter.bat`.
- **Linux:** run `./start.sh` (or double-click it and choose "Run").

If this tool is useful to you, please ⭐ star the project. Would make me happy.

The first start sets up everything by itself: it gets [uv](https://docs.astral.sh/uv/),
which installs Python and the packages into `.photo-sorter-env` in this folder. That's a
few GB and takes a while; after that it starts in seconds. The page opens in your browser.

For the scores you need an NVIDIA graphics card with at least 6 GB of memory (12 GB for
the better model, which it picks by itself). Without one, everything else still works;
your photos just stay unrated.

## Use

Choose your photo folder. The first time, every photo gets measured, then rated by an AI
model. You can look through your photos as soon as measuring is done; the scores fill in
while you do. Both steps save as they go: stop them (or close the window) whenever you
like, and opening the folder again continues where they stopped. Later, it only works
on photos that are new.

Close other AI tools (e.g. ComfyUI) while it rates: the model needs the graphics card's
memory.

Photo Sorter keeps its results in the photo folder: `photo-sorter.csv`, and next to it
`.npy`, `.vlm.csv`, `marks.json`, `prompts.json` and `testset.json`. "Copy kept photos"
copies into a folder next to the photo folder, named `<photo folder> kept`.

In the page, the sidebar has **All Photos**, **Highlights** (the best of each day out,
party or trip) and **Best Selfies**; **Filter** narrows any of them down. Near-identical
shots sit in one stack, showing the best one. Click a photo to open it: ← → browse,
Keep | Remove (or K / X; U goes back to the suggestion), Esc back. Your choices are
saved in `marks.json` next to the CSV.

**Search** (top of the sidebar, or Ctrl+F): describe what's in the photo, in English,
like "dog on the beach" or "receipt". Results come best match first; Filter narrows them
down, and Esc goes back. It finds photos by what they show, not by file names, and the
first search takes a few seconds to load the model.

**Similar Photos** shows every stack. **Clean Up** shows what would go: copies only as
a number (the best photo of each stack stays), everything else as photos; click one to
keep it. "Remove" moves the rest, with their `.MOV`/`.AAE` files, into `_removed/` at the
top of your photo folder; "Put Back" undoes it. Nothing is deleted: empty `_removed/`
yourself once you're sure.

**Descriptions**: write what to keep ("pets", "travel and landscapes") and what to remove
("damage or mould on a wall"), one per line. Photos clearly like a Remove line go; photos
clearly like a Keep line stay even with a low score. Each line shows the photos it
decides, so you can reword it until the right ones turn up. The first Apply loads SigLIP
(takes a moment); after that, lines are cached in `prompts.json`.

**Test Set** (optional): answer "keep or remove?" for 100 fixed random photos once. It
then shows how often the sorting agrees with you, with and without your descriptions.
The answers don't change what's kept. Saved in `testset.json`.

Right-click a photo for **Open**, **Show in File Manager**, **Save As…** (the original
HEIC), **Save as JPEG…** and **Delete** (moves it to `_removed/`, with Undo). In the viewer,
the Delete key does the same.

The thresholds are at the top of `review.py` (good/bad, what counts as the same
scene, highlights, how closely a photo must match a description); change them and
restart Photo Sorter. To change the categories, edit `CATEGORIES` in `analyze.py` and run it again.

## Command line and manual setup

The three steps are separate scripts that also run on their own. To install by hand,
use a venv of its own (not one of another AI tool like ComfyUI, so neither breaks the other):

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
# PyTorch with CUDA: take the exact command for your system from pytorch.org, e.g.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126   # both from here, or they mismatch
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"   # must print True
```

```bash
python analyze.py /path/to/photos     # 1. measure the photos (new ones only)
python rate_vlm.py /path/to/photos    # 2. score them (unrated ones only)
python review.py /path/to/photos      # 3. the page; does 1 and 2 in the background too
python review.py                      #    or start with the folder chooser
```

1. `analyze.py` measures every photo (date, sharpness, brightness, fingerprint, selfie /
   screenshot / document) and saves its SigLIP vector in `photo-sorter.npy`. That's what
   stacks of similar photos and your descriptions are built on. A CSV path as second
   argument puts the results there instead of into the photo folder; then give that
   path to the other two scripts.
2. `rate_vlm.py` gives each photo its score, 1–9, with a short reason, in
   `photo-sorter.vlm.csv`. `--limit 50` stops once 50 photos have a score in total:
   earlier runs count, so running it again continues up to 50 instead of adding 50
   more (`--limit 100` rates the next 50). `--big` uses the 8B model in 4-bit
   (`pip install bitsandbytes` first). Photos without a score are never removed
   for a low score, only for being copies, blurry, dark, screenshots or like your
   Remove list.
3. `review.py` shows everything. Given a CSV instead of a folder, it shows just that,
   without background work. An export folder can follow as second argument.

Works on Linux and Windows. The result files store full paths, so run everything on the
same system: a `photo-sorter.csv` made on Linux won't find the photos on Windows.

## License

Copyright (C) 2026 stariov

This program is free software: you can redistribute it and/or modify it under the
terms of the GNU General Public License version 3 (see [LICENSE](LICENSE)). It comes
with no warranty: check what Clean Up moves before you empty `_removed/`.

Want to use it in a closed-source product? That isn't allowed under the GPL, but I offer
commercial licenses: open an issue titled "Commercial license".
