#!/bin/sh
# SPDX-License-Identifier: GPL-3.0-only
# Photo Sorter for Linux: run this file (double-click, or ./start.sh).
# The first start installs everything it needs into .photo-sorter-env next to
# this file (a few GB, takes a while). After that it starts in seconds.
cd "$(dirname "$0")" || exit 1

# uv installs Python and all packages for us. Get it if it's not there yet.
PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
    echo "Installing uv (it sets up Python and everything else for Photo Sorter) ..."
    curl -LsSf https://astral.sh/uv/install.sh | sh || { echo "Installing uv failed."; exit 1; }
fi

# A separate environment, so it never touches one you set up yourself.
export UV_PROJECT_ENVIRONMENT=.photo-sorter-env
exec uv run --python 3.12 review.py "$@"
