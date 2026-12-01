# Planning Risk Checker (dashboard)

Static site, no build step. Files: `index.html`, `data/` (model and results), `img/` (figures), `vendor/` (Chart.js).

## Deploy on Vercel
1. Commit this folder to the repo as `dashboard/`.
2. In Vercel: Add New > Project > import the GitHub repo.
3. Set **Root Directory** to `dashboard`, **Framework Preset** to `Other`, leave Build Command and Output Directory empty.
4. Deploy. Every push to the branch you choose redeploys it.

Or from this folder: `npx vercel --prod`.

## Run locally
`python -m http.server 8000` inside this folder, then open http://localhost:8000

## Rebuild the data
`python build_data.py` (needs the cleaned dataset at `../data/processed/`). The in-browser model is a compact Logistic Regression
(test ROC-AUC 0.75, PR-AUC 0.285); the full notebook model is 0.77 / 0.30.
