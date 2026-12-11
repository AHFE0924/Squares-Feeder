"""Squares-Feeder: harvest every public (and your own) Kaggle result for the Squares in Squares
competition, keep the best valid packing for each n in latest_public.csv, and record where each
one came from in sources.tsv.

  python scrapescrapescrape.py                               # harvest from Kaggle, then merge
  python scrapescrapescrape.py --full                        # re-download everything, ignore the manifest
  python scrapescrapescrape.py --merge-only                  # re-merge what is already on disk
  python scrapescrapescrape.py --merge-only --extra a.csv    # ... plus extra files (repeatable)

What it reads
  * every notebook of the competition (all pages, several sort orders) and your own notebooks;
    only their CSV / CSV.GZ / ZIP outputs are downloaded
  * Kaggle datasets found by a few search terms (zip archives are unpacked)
  * the four live branches pushed by the optimizer notebooks (the workflow puts them in downloads/)
  A notebook or dataset that has not changed since the last run is skipped (harvest_manifest.json).
  That is safe because latest_public.csv already holds the best of everything read before. Once a
  week, or with --full, everything is downloaded again.

latest_public.csv is always safe to submit as it is:
  * columns id,n,square_id,x,y,angle; id runs 0..500499; angles in radians
  * all 1000 puzzles present (a plain grid for any n no source covers)
  * every pair of squares is at least CLEARANCE apart.  Packings whose squares touch exactly or
    overlap by round-off are scaled up by the smallest factor that opens that gap, so the Kaggle
    grader cannot reject a puzzle for it (a rejected puzzle is scored as a grid).
"""
import os
import re
import sys
import glob
import json
import math
import shutil
import zipfile
import argparse
import subprocess
from datetime import datetime, timezone, timedelta
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

sys.stdout.reconfigure(line_buffering=True)

COMPETITION = "squares-in-squares"
OUT = "latest_public.csv"
SOURCES = "sources.tsv"
MANIFEST = "harvest_manifest.json"
N_MAX = 1000
CLEARANCE = 1e-10            # minimum gap between any two squares in the output
MIN_GAIN = 1e-10             # a packing replaces the current one only if its side is this much smaller

# what to list: (sort order, pages of 100 notebooks)
KERNEL_SORTS = (("dateRun", 10), ("dateCreated", 10), ("scoreAscending", 2), ("voteCount", 2), ("hotness", 2))
DATASET_QUERIES = ("squares in squares", "squares-in-squares", "square packing", "unit squares packing")
DATASET_PAGES = 3
DATASET_MAX_BYTES = 500e6
FULL_REFRESH_DAYS = 7
DOWNLOAD_WORKERS = 6
BATCH = 24                   # downloads merged (then deleted) in batches, so the disk never fills
KERNEL_TIMEOUT = 150         # seconds per notebook output
DATASET_TIMEOUT = 300        # seconds per dataset
OUTPUT_PATTERN = r".*\.(csv|csv\.gz|zip)$"
KERNEL_LICENSE = "Apache 2.0 (Kaggle notebook default)"

ANGLE_COLS = ("angle", "deg", "degrees", "angle_deg", "theta", "rotation", "rot", "r")
DEGREE_COLS = ("deg", "degrees", "angle_deg")


# ------------------------------------------------------------------------------ Kaggle harvest

def _attr(obj, *names):
    for name in names:
        v = getattr(obj, name, None)
        if v not in (None, ""):
            return v
    return None


def _source_dir(kind, ref):
    return os.path.join("downloads", kind + "_" + re.sub(r"[^A-Za-z0-9._-]+", "_", ref))


def harvest(best, full=False):
    from kaggle.api.kaggle_api_extended import KaggleApi    # only needed when downloading

    print("Authenticating with Kaggle API...")
    api = KaggleApi()
    api.authenticate()

    manifest = {"items": {}, "full_at": None}
    if os.path.exists(MANIFEST):
        with open(MANIFEST, encoding="utf-8") as f:
            manifest = json.load(f)
    now = datetime.now(timezone.utc)
    full_at = manifest.get("full_at")
    if full_at is None or now - datetime.fromisoformat(full_at) > timedelta(days=FULL_REFRESH_DAYS):
        full = True

    jobs, seen = [], set()      # (kind, ref, version, licence)

    def add_kernels(kernels):
        added = 0
        for k in kernels or []:
            if k.ref in seen:
                continue
            seen.add(k.ref)
            jobs.append(("kernel", k.ref, str(_attr(k, "last_run_time", "lastRunTime") or ""), KERNEL_LICENSE))
            added += 1
        return added

    for page in range(1, 6):
        try:
            ks = api.kernels_list(mine=True, competition=COMPETITION, page=page, page_size=100)
        except Exception as e:
            print(f"Listing your own notebooks failed: {e}")
            break
        if not ks:
            break
        add_kernels(ks)
    for sort_mode, pages in KERNEL_SORTS:
        for page in range(1, pages + 1):
            try:
                ks = api.kernels_list(competition=COMPETITION, sort_by=sort_mode, page=page, page_size=100)
            except Exception as e:
                print(f"Listing notebooks by {sort_mode}, page {page} failed: {e}")
                break
            if not ks:
                break
            add_kernels(ks)
            if len(ks) < 100:
                break
    n_kernels = len(jobs)

    for query in DATASET_QUERIES:
        for page in range(1, DATASET_PAGES + 1):
            try:
                ds = api.dataset_list(search=query, sort_by="updated", page=page)
            except Exception as e:
                print(f"Searching datasets for '{query}' failed: {e}")
                break
            if not ds:
                break
            for d in ds:
                key = "dataset:" + d.ref
                size = _attr(d, "total_bytes", "totalBytes")
                if key in seen or (size is not None and float(size) > DATASET_MAX_BYTES):
                    continue
                seen.add(key)
                jobs.append(("dataset", d.ref, str(_attr(d, "last_updated", "lastUpdated") or ""),
                             str(_attr(d, "license_name", "licenseName") or "unknown")))
    print(f"Found {n_kernels} notebooks and {len(jobs) - n_kernels} datasets.")

    items = manifest.get("items", {})
    todo = [j for j in jobs if full or not j[2] or items.get(f"{j[0]}:{j[1]}") != j[2]]
    print(f"{'Full refresh: ' if full else ''}{len(todo)} new or changed, {len(jobs) - len(todo)} unchanged and skipped.")

    def fetch(job):
        kind, ref, version, licence = job
        out_dir = _source_dir(kind, ref)
        os.makedirs(out_dir, exist_ok=True)
        if kind == "kernel":
            cmd = ["kaggle", "kernels", "output", ref, "-p", out_dir, "-q", "--file-pattern", OUTPUT_PATTERN]
            timeout = KERNEL_TIMEOUT
        else:
            cmd = ["kaggle", "datasets", "download", "-d", ref, "-p", out_dir, "--unzip", "-q"]
            timeout = DATASET_TIMEOUT
        try:
            ok = subprocess.run(cmd, timeout=timeout, check=False, capture_output=True).returncode == 0
        except subprocess.TimeoutExpired:
            ok = False
        if ok:
            with open(os.path.join(out_dir, "_source.json"), "w", encoding="utf-8") as f:
                json.dump({"kind": kind, "ref": ref, "license": licence}, f)
        print(f"  {'ok     ' if ok else 'failed '} {kind:7s} {ref}")
        return job, ok

    n_ok = 0
    with ThreadPoolExecutor(DOWNLOAD_WORKERS) as pool:
        for start in range(0, len(todo), BATCH):
            results = list(pool.map(fetch, todo[start:start + BATCH]))
            dirs = [_source_dir(j[0], j[1]) for j, _ in results]
            unpack_zips(dirs)
            merge(files_in(dirs), best)
            for d in dirs:
                shutil.rmtree(d, ignore_errors=True)
            for (kind, ref, version, _), ok in results:
                if ok and version:
                    items[f"{kind}:{ref}"] = version
                n_ok += ok
    print(f"Downloaded and merged {n_ok}/{len(todo)}.")
    manifest = {"items": items, "full_at": now.isoformat(timespec="seconds") if full else full_at}
    with open(MANIFEST, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=0, sort_keys=True)


def files_in(dirs):
    found = []
    for d in dirs:
        for pattern in ("**/*.csv", "**/*.csv.gz"):
            found += glob.glob(os.path.join(d, pattern), recursive=True)
    return sorted(set(found))


def unpack_zips(dirs):
    for z in [z for d in dirs for z in glob.glob(os.path.join(d, "**", "*.zip"), recursive=True)]:
        target = z[:-4] + "_unzipped"
        if os.path.isdir(target):
            continue
        try:
            with zipfile.ZipFile(z) as zf:
                for m in zf.namelist():
                    if m.lower().endswith((".csv", ".csv.gz")) and not m.startswith(("/", "..")) and ".." not in m:
                        zf.extract(m, target)
        except Exception as e:
            print(f"Could not unpack {z}: {type(e).__name__}")


def source_of(path):
    """(kind, ref, licence) for a downloaded file, from the _source.json of its download folder."""
    parts = os.path.normpath(path).split(os.sep)
    if len(parts) >= 2 and parts[0] == "downloads":
        meta = os.path.join("downloads", parts[1], "_source.json")
        if os.path.exists(meta):
            with open(meta, encoding="utf-8") as f:
                m = json.load(f)
            return m["kind"], m["ref"], m["license"]
        if parts[1] == "_live":
            return "live", os.path.splitext(parts[-1])[0], "own work"
    if path in EXTRA_PATHS:
        return "extra", path, "unknown"
    return "file", os.path.basename(path), "unknown"


# ------------------------------------------------------------------------------ geometry

def half_extent(a):
    return 0.5 * (np.abs(np.cos(a)) + np.abs(np.sin(a)))


def side_length(x, y, a):
    h = half_extent(a)
    return float(max((x + h).max() - (x - h).min(), (y + h).max() - (y - h).min()))


def _pair_gaps(x, y, a):
    """Separating-axis gap of every pair whose centres are close enough to touch."""
    dx = x[None, :] - x[:, None]
    dy = y[None, :] - y[:, None]
    I, J = np.nonzero(np.triu(dx * dx + dy * dy < 2.01, 1))   # centres >= sqrt(2) apart never touch
    if len(I) == 0:
        return None, None
    c, s = np.cos(a), np.sin(a)
    rx, ry = x[J] - x[I], y[J] - y[I]
    ci, si, cj, sj = c[I], s[I], c[J], s[J]
    ext = 0.5 + 0.5 * (np.abs(ci * cj + si * sj) + np.abs(si * cj - ci * sj))
    proj = np.max(np.abs(np.stack([rx * ci + ry * si, -rx * si + ry * ci,
                                   rx * cj + ry * sj, -rx * sj + ry * cj])), axis=0)
    return proj, ext


def make_safe(x, y, a):
    """Scale the centres so that every gap is >= CLEARANCE. Returns (x, y, L) or None if impossible."""
    if len(x) == 1:
        return x, y, side_length(x, y, a)
    proj, ext = _pair_gaps(x, y, a)
    if proj is None:
        return x, y, side_length(x, y, a)
    if proj.min() < 1e-9:                       # two centres on top of each other
        return None
    need = float(((ext + CLEARANCE) / proj).max())
    if need > 1.0:
        f = need * (1.0 + 4e-16)
        cx, cy = x.mean(), y.mean()
        x = cx + (x - cx) * f
        y = cy + (y - cy) * f
        proj, ext = _pair_gaps(x, y, a)
        if proj is not None and (proj - ext).min() < 0.9 * CLEARANCE:
            return None
    return x, y, side_length(x, y, a)


# ------------------------------------------------------------------------------ merge

def puzzle_key(df, cols):
    if "n" in cols:
        return pd.to_numeric(df[cols["n"]], errors="coerce")
    if "puzzle" in cols:
        return pd.to_numeric(df[cols["puzzle"]], errors="coerce")
    if "id" in cols:
        sample = str(df[cols["id"]].iloc[0])
        if "_" in sample or "-" in sample:
            sep = "_" if "_" in sample else "-"
            return pd.to_numeric(df[cols["id"]].astype(str).str.split(sep).str[0], errors="coerce")
    return None


def merge(paths, best):
    """Updates best: n -> (L, x, y, angle_in_radians, source) with every better packing in paths."""

    for path in paths:
        if not os.path.exists(path) or os.path.getsize(path) < 1000:
            continue
        try:
            df = pd.read_csv(path)
        except Exception as e:
            print(f"Skipped {path}: {type(e).__name__}: {e}")
            continue
        cols = {str(c).lower().strip(): c for c in df.columns}
        a_key = next((k for k in ANGLE_COLS if k in cols), None)
        key = puzzle_key(df, cols)
        if "x" not in cols or "y" not in cols or a_key is None or key is None:
            continue
        df = df.assign(_n=key).dropna(subset=["_n"])
        ang = pd.to_numeric(df[cols[a_key]], errors="coerce")
        if ang.isna().all():
            continue
        amax = float(np.nanmax(np.abs(ang.to_numpy(dtype=np.float64))))
        # Unit is decided per file. Values up to 2*pi can be radians or small degree tilts: try both.
        if a_key in DEGREE_COLS or amax > 2 * math.pi + 1e-6:
            units = ("deg",)
        else:
            units = ("rad", "deg")

        upgrades = 0
        src = "previous" if path == OUT else source_of(path)
        for n_val, g in df.groupby("_n", sort=False):
            n = int(n_val)
            if n < 1 or n > N_MAX or len(g) != n:
                continue
            if "square_id" in cols:
                g = g.sort_values(cols["square_id"])
            x = pd.to_numeric(g[cols["x"]], errors="coerce").to_numpy(dtype=np.float64)
            y = pd.to_numeric(g[cols["y"]], errors="coerce").to_numpy(dtype=np.float64)
            raw = pd.to_numeric(g[cols[a_key]], errors="coerce").to_numpy(dtype=np.float64)
            if not (np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(raw).all()):
                continue
            for unit in units:
                a = np.deg2rad(raw) if unit == "deg" else raw
                cur = best.get(n, (math.inf,))[0]
                if side_length(x, y, a) >= cur - MIN_GAIN:   # making it safe can only make it larger
                    continue
                safe = make_safe(x, y, a)
                if safe is not None and safe[2] < cur - MIN_GAIN:
                    best[n] = (safe[2], safe[0], safe[1], a.copy(), src)
                    upgrades += 1
        if upgrades or path == OUT:
            print(f"Parsed {path} -> {upgrades} puzzle upgrades")
    return best


def grid(n):
    k = math.ceil(math.sqrt(n))
    i = np.arange(n)
    return float(k), 0.5 + (i % k), 0.5 + (i // k), np.zeros(n), "grid"


EXTRA_PATHS = set()


def load_sources(path=SOURCES):
    if not path or not os.path.exists(path):
        return {}
    try:
        df = pd.read_csv(path, sep="\t", dtype=str)
        return {int(r["n"]): r for r in df.to_dict("records")}
    except Exception:
        return {}


def write_output(best, extra_rows=None):
    missing = [n for n in range(1, N_MAX + 1) if n not in best]
    for n in missing:
        best[n] = grid(n)
    old = load_sources()
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    ns, sids, xs, ys, angs, rows = [], [], [], [], [], []
    for n in range(1, N_MAX + 1):
        L, x, y, a, src = best[n]
        ns.append(np.full(n, n)); sids.append(np.arange(n))
        xs.append(x); ys.append(y); angs.append(a)
        if src == "previous":                                 # unchanged: keep where it came from
            r = dict(old.get(n, {"n": n, "kind": "earlier", "source": "earlier run", "license": "see history", "since": ""}))
            r["L"] = repr(L)
        elif src == "grid":
            r = {"n": n, "L": repr(L), "kind": "grid", "source": "grid", "license": "-", "since": today}
        elif src[0] == "extra" and extra_rows and n in extra_rows:   # re-merge after a push race
            r = dict(extra_rows[n]); r["L"] = repr(L)
        else:
            kind, ref, licence = src
            r = {"n": n, "L": repr(L), "kind": kind, "source": ref, "license": licence, "since": today}
        rows.append(r)
    x = np.concatenate(xs); y = np.concatenate(ys); a = np.concatenate(angs)
    out = pd.DataFrame({
        "id": np.arange(len(x)),
        "n": np.concatenate(ns),
        "square_id": np.concatenate(sids),
        "x": [repr(float(v)) for v in x],          # shortest exact round-trip of each double
        "y": [repr(float(v)) for v in y],
        "angle": [repr(float(v)) for v in a],
    })
    tmp = OUT + ".tmp"
    out.to_csv(tmp, index=False)
    os.replace(tmp, OUT)
    pd.DataFrame(rows, columns=["n", "L", "kind", "source", "license", "since"]).to_csv(SOURCES, sep="\t", index=False)
    score = sum(best[n][0] / math.sqrt(n) - 1.0 for n in range(1, N_MAX + 1))
    fresh = sum(1 for n in range(1, N_MAX + 1) if best[n][4] not in ("previous", "grid"))
    note = f" | {len(missing)} puzzles filled with a grid" if missing else ""
    print(f"SUCCESS: wrote {OUT} | Kaggle score {score:.10f} | {fresh} puzzles improved this run{note}")
    return [n for n in range(1, N_MAX + 1) if best[n][4] not in ("previous", "grid")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merge-only", action="store_true", help="skip the Kaggle download")
    ap.add_argument("--full", action="store_true", help="download everything, ignoring the manifest")
    ap.add_argument("--extra", action="append", default=[], help="additional CSV to merge (repeatable)")
    ap.add_argument("--extra-sources", help="sources.tsv that goes with the --extra files")
    args = ap.parse_args()
    EXTRA_PATHS.update(args.extra)

    # current file first: it already holds the best known packings, so most others are skipped fast
    best = {}
    local = sorted(glob.glob("downloads/*"))            # e.g. downloads/_live from the workflow
    unpack_zips(local)
    paths = [OUT] + args.extra + files_in(local)
    print(f"Merging {len(paths)} local CSV files...")
    merge(paths, best)
    if not args.merge_only:
        harvest(best, full=args.full)
    if not best:
        print(f"Nothing could be parsed; leaving {OUT} untouched.")
        return
    write_output(best, load_sources(args.extra_sources))


if __name__ == "__main__":
    main()
