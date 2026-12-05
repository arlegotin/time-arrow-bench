"""Fetch the pinned Dieball et al. archive, resuming incomplete transfers."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def verify(path, entry):
    md5, sha = hashlib.md5(), hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 << 20), b""):
            md5.update(chunk)
            sha.update(chunk)
    if (path.stat().st_size != entry["bytes"] or md5.hexdigest() != entry["md5"]
            or (entry.get("sha256") and sha.hexdigest() != entry["sha256"])):
        raise ValueError(f"{path.name}: size or source checksum differs from manifest")
    return sha.hexdigest()


def fetch(entry, cache):
    name = entry["name"]
    if name != Path(name).name or name in {"", ".", ".."}:
        raise ValueError("invalid source filename")
    url = f"https://zenodo.org/api/records/13908799/files/{name}/content"
    if entry["url"] != url:
        raise ValueError("unexpected record URL")
    final = cache / name
    if final.exists():
        return verify(final, entry)
    partial = cache / (name + ".part")
    if not partial.exists() or partial.stat().st_size < entry["bytes"]:
        subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error",
                        "--retry", "5", "--connect-timeout", "45", "--continue-at", "-",
                        "--output", str(partial), url], check=True)
    try:
        sha = verify(partial, entry)
    except ValueError:
        partial.rename(cache / f"{name}.rejected-{time.time_ns()}")
        raise
    partial.replace(final)
    return sha


def default_cache():
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "time-arrow-bench" / "13908799"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("inputs/colloids_13908799.json"))
    parser.add_argument("--cache", type=Path, default=default_cache(),
                        help="Override the local source cache directory (default: %(default)s)")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--write-sha256", action="store_true",
                        help="also save the computed digests in the manifest after all files verify")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    args.cache.mkdir(parents=True, exist_ok=True)
    def priority(entry):
        return (entry["kind"] == "trajectory",
                entry.get("recording") not in {"462", "463a"},
                entry.get("date") != "2811",
                entry.get("date") not in {"2911", "3011", "0112"},
                entry["name"])
    def download(entry):
        sha = fetch(entry, args.cache)
        print(f"{entry['name']} {sha}", flush=True)
        return entry, sha
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for entry, sha in pool.map(download, sorted(manifest["files"], key=priority)):
            entry["sha256"] = sha
    if args.write_sha256:
        updated = args.manifest.with_suffix(".json.tmp")
        updated.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
        updated.replace(args.manifest)


if __name__ == "__main__":
    main()
