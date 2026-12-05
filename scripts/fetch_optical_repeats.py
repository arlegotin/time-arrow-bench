"""Fetch or verify the 11 fixed-drive optical-trap files in Zenodo record 17201161."""

import argparse
import json
from pathlib import Path
import tempfile

if __package__:
    from . import fetch_optical_drive as source
else:
    import fetch_optical_drive as source


MANIFEST = Path(__file__).resolve().parents[1] / "inputs" / "optical_fixed_drive_repeats.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=source.default_cache(),
                        help="Directory holding the Protocols/ files (default: %(default)s)")
    parser.add_argument("--check-only", action="store_true", help="Verify every file offline")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    if manifest["doi"] != source.DOI or manifest["archive"]["url"] != source.ARCHIVE_URL:
        raise ValueError("unexpected source DOI or archive URL")
    if len(manifest["files"]) != 11:
        raise ValueError("expected versions 0 through 10 of the fixed-drive condition")

    for version, member in enumerate(manifest["files"]):
        name = f"Protocols/LinearProtocol_deltalambda=10lambdai_duration=0.1taur_version={version}.npy"
        if (member["amplitude"], member["duration_tau_r"], member["version"], member["name"]) != (
                10, 0.1, version, name):
            raise ValueError(f"unexpected manifest entry for version {version}")
        final = args.cache / name
        if not source.verified(final, member):
            if args.check_only:
                raise ValueError(f"{name}: missing or failed SHA-256 verification")
            final.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=final.parent) as tmp:
                temp = Path(tmp)
                partial = temp / "array.npy"
                source.download_member(member, partial, temp)
                if not source.verified(partial, member):
                    raise ValueError(f"{name}: downloaded member failed SHA-256 verification")
                partial.replace(final)
        print(f"{member['sha256']}  {final}", flush=True)


if __name__ == "__main__":
    main()
