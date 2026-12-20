@echo off
rem SPDX-License-Identifier: GPL-3.0-only
rem Photo Sorter for Windows: double-click this file.
rem The first start installs everything it needs into .photo-sorter-env next to
rem this file (a few GB, takes a while). After that it starts in seconds.
cd /d "%~dp0"

rem uv installs Python and all packages for us. Get it if it is not there yet.
set "PATH=%USERPROFILE%\.local\bin;%PATH%"
where uv >nul 2>nul
if errorlevel 1 (
    echo Installing uv ^(it sets up Python and everything else for Photo Sorter^) ...
    powershell -NoProfile -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
)

rem A separate environment, so it never touches one you set up yourself.
set UV_PROJECT_ENVIRONMENT=.photo-sorter-env
uv run --python 3.12 review.py %*

rem Keep the window open if something went wrong, so you can read why.
if errorlevel 1 pause
