# Curve Fit Project

This repository contains a small script to fit a parametric curve to (x,y) data.

Files
- `fits_params.py` — main script (refactored so import is safe; heavy computation runs under `main()`).
- `xy_data.csv` — example input data (keep this file in the repo or provide your own CSV).

Quickstart

1. Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Run the fitter (this runs a global search and local refinement; it may take time):

```powershell
python fits_params.py
```

Notes
- `fits_params.py` expects `xy_data.csv` in the same folder. If the CSV has three columns `(t, x, y)`, the script will use those t values; otherwise it assumes uniformly-sampled t between 6 and 60.
- Running the full fitting routine can be computationally intensive. For CI we only run a quick smoke test that installs dependencies and runs tests.

Pushing to GitHub

1. Initialize git, add files, commit and push to a new remote repository you create on GitHub:

```powershell
git init
git add .
git commit -m "Initial commit"
# Create a new repo on GitHub (via web UI) and then:
git remote add origin https://github.com/<your-username>/<repo>.git
git branch -M main
git push -u origin main
```

If you prefer, use the GitHub CLI (`gh repo create`) to create and push in one step.
