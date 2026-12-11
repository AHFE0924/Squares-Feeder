# Squares-Feeder
This is used to pull latest code from the Squares in Squares competition in Kaggle.

- `latest_public.csv` – best valid packing for every n (1..1000) found in public notebooks, your
  own notebooks and the `live`, `live-1`, `live-2` and `live-3` branches. Safe to submit as is: ids run 0..500499, angles are in
  radians, and every pair of squares is at least 1e-10 apart.
- `scrapescrapescrape.py` – the harvester; GitHub Actions runs it every 2 hours. It reads every
  notebook of the competition (all pages) and related Kaggle datasets, downloads only their CSV
  outputs, and skips anything unchanged since the last run (`harvest_manifest.json`; a full
  re-download once a week or with `--full`). The schedule is in `.github/workflows/feed.yml`.
  `python scrapescrapescrape.py --merge-only --extra file.csv` merges local files without
  touching Kaggle.
- `kaggle_live_sync.py` – call this from the Kaggle optimizer notebook instead of pushing
  `latest_public.csv` to main. Each of the three shard notebooks force-pushes one commit to its own
  branch (`live-1`, `live-2`, `live-3`), at most every 30 minutes, so the repo stops growing by 28 MB
  per push.
- `auto_submit.py` – runs after each scrape. It scores `latest_public.csv` with the official
  competition metric (copy from Sergio Fernández Rubio (GeiserX),
  https://github.com/GeiserX/squares-in-squares) and submits it to Kaggle only if no puzzle is
  rejected, the score beats the last automatic submission, and fewer than 5 went in that day.
  `submit_state.json` records what was submitted.
- `sources.tsv` – for every n: its side, where the packing came from (notebook, dataset or live
  branch) and that source's licence, so you can check what your submission is built on.
