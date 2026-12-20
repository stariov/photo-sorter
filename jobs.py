# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 stariov
"""
Background work for review.py: bring a photo folder up to date while you
already look at it.

  1. analyze.py: measure the photos that are new (the first time: all of them)
  2. rate_vlm.py: score the photos that have no score yet

One job runs at a time, in a thread, so the page stays usable. The page asks
for `state` every few seconds to show the progress. Both steps save as they
go, so stopping (or closing the program) never loses more than a minute.
"""
import threading
import time
import traceback


def free_gpu():
    """Give the graphics card's memory back after a step, so the next model fits."""
    import gc
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class Worker:
    def __init__(self):
        self.thread = None
        self.stop_flag = threading.Event()
        # What the page shows. step: idle, analyzing, rating, done, stopped or error.
        self.state = {"step": "idle", "done": 0, "total": 0, "eta": None, "message": ""}

    def start(self, folder, on_analyzed, on_scores):
        """Analyze and rate `folder`. on_analyzed(csv_path) is called once the
        photos are measured (review.py loads them, the page can show them);
        on_scores() every 20 seconds while rating, so new scores show up."""
        self.stop()
        self.stop_flag.clear()
        self.thread = threading.Thread(target=self._run, args=(folder, on_analyzed, on_scores), daemon=True)
        self.thread.start()

    def stop(self):
        """Ask the job to stop after its current batch, and wait for it."""
        self.stop_flag.set()
        if self.thread is not None:
            self.thread.join()

    def _set(self, step, message=""):
        self.state = {"step": step, "done": 0, "total": 0, "eta": None, "message": message}
        self.step_start = time.perf_counter()

    def _progress(self, done, total, text=""):
        elapsed = time.perf_counter() - self.step_start
        eta = elapsed / done * (total - done) if done else None  # seconds left, at the speed so far
        self.state = {**self.state, "done": done, "total": total, "eta": eta}
        print(f"  {self.state['step']} {done}/{total}  {text}")

    def _run(self, folder, on_analyzed, on_scores):
        try:
            # Imported here, not at the top: they load PyTorch, which takes a
            # few seconds, and review.py should start instantly.
            from analyze import analyze
            from rate_vlm import choose_model, rate

            self._set("analyzing")
            csv_path = analyze(folder, progress=self._progress, should_stop=self.stop_flag.is_set)
            free_gpu()
            if self.stop_flag.is_set():
                return self._set("stopped")
            on_analyzed(csv_path)

            model = choose_model()
            if model is None:
                return self._set("done", "No graphics card with at least 6 GB: photos stay unrated.")
            self._set("rating")
            last_update = time.perf_counter()

            def progress(done, total, text):
                nonlocal last_update
                self._progress(done, total, text)
                if time.perf_counter() - last_update > 20:
                    on_scores()
                    last_update = time.perf_counter()

            rate(csv_path, model, progress=progress, should_stop=self.stop_flag.is_set)
            free_gpu()
            on_scores()
            self._set("stopped" if self.stop_flag.is_set() else "done")
        except Exception as e:  # show it in the page instead of dying silently
            traceback.print_exc()
            self._set("error", str(e))
