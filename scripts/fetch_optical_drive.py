"""Fetch four verified raw optical-trap recordings from Zenodo record 17201161."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import zipfile
import zlib


RECORD = "17201161"
DOI = f"10.5281/zenodo.{RECORD}"
ARCHIVE_URL = f"https://zenodo.org/api/records/{RECORD}/files/Data.zip/content"
MANIFEST = Path(__file__).resolve().parents[1] / "inputs" / "optical_drive_17201161.json"
BLOCK = 1024 * 1024


def verified(path, member):
    if not path.is_file() or path.stat().st_size != member["bytes"]:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(BLOCK), b""):
            digest.update(chunk)
    return digest.hexdigest() == member["sha256"]


def download_member(member, destination, temp):
    start = member["zip_offset"]
    size = member["zip_header_bytes"] + member["compressed_bytes"]
    end = start + size - 1
    packed = temp / "compressed"
    # Identify the range in the query as well for intermediaries that cache by URL.
    url = f"{ARCHIVE_URL}?range={start}-{end}"
    response = subprocess.run([
        "curl", "--fail", "--location", "--silent", "--show-error", "--retry", "3",
        "--connect-timeout", "45", "--max-filesize", str(size), "--range", f"{start}-{end}",
        "--output", str(packed), "--write-out", "%{http_code}", url,
    ], check=True, stdout=subprocess.PIPE, text=True)
    if response.stdout != "206" or packed.stat().st_size != size:
        raise ValueError(f"{member['name']}: server did not return the requested ZIP range")

    with packed.open("rb") as source, destination.open("wb") as target:
        signature, _, flags, method, _, _, crc, compressed, length, nlen, xlen = (
            struct.unpack("<4s5H3I2H", source.read(30))
        )
        name = source.read(nlen).decode("ascii")
        source.read(xlen)
        if ((signature, flags, method, name, source.tell(), compressed, length, f"{crc:08x}")
                != (b"PK\x03\x04", 0, zipfile.ZIP_DEFLATED, member["name"],
                    member["zip_header_bytes"], member["compressed_bytes"],
                    member["bytes"], member["archive_crc32"])):
            raise ValueError(f"{member['name']}: wrong ZIP local header")
        decoder = zlib.decompressobj(-zlib.MAX_WBITS)
        for block in iter(lambda: source.read(BLOCK), b""):
            data = decoder.decompress(block, length - target.tell() + 1)
            if len(data) > length - target.tell():
                raise ValueError(f"{name}: decompressed payload is too large")
            target.write(data)
        if not decoder.eof or decoder.unused_data or target.tell() != length:
            raise ValueError(f"{name}: incomplete or trailing DEFLATE data")


def default_cache():
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "time-arrow-bench" / RECORD


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=default_cache(),
                        help="Directory holding the Protocols/ files (default: %(default)s)")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--archive", type=Path, help="Read these members from a local Data.zip")
    source.add_argument("--check-only", action="store_true", help="Verify existing cached arrays offline")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    if manifest["doi"] != DOI or manifest["archive"]["url"] != ARCHIVE_URL:
        raise ValueError("unexpected source DOI or archive URL")
    for member in manifest["files"]:
        name = member["name"]
        expected = (f"Protocols/LinearProtocol_deltalambda={member['amplitude']}lambdai_"
                    f"duration={member['duration_tau_r']}taur_version={member['version']}.npy")
        if name != expected or Path(name).parts != ("Protocols", Path(name).name):
            raise ValueError(f"unexpected archive path: {name}")
        final = args.cache / name
        if not verified(final, member):
            if args.check_only:
                raise ValueError(f"{name}: missing or failed SHA-256 verification")
            final.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=final.parent) as tmp:
                temp = Path(tmp)
                partial = temp / "array.npy"
                if args.archive:
                    with zipfile.ZipFile(args.archive) as archive:
                        info = archive.getinfo(name)
                        if info.file_size != member["bytes"] or f"{info.CRC:08x}" != member["archive_crc32"]:
                            raise ValueError(f"{name}: local ZIP metadata differs from published member")
                        with archive.open(info) as raw, partial.open("wb") as target:
                            shutil.copyfileobj(raw, target, BLOCK)
                else:
                    download_member(member, partial, temp)
                if not verified(partial, member):
                    raise ValueError(f"{name}: downloaded member failed SHA-256 verification")
                partial.replace(final)
        print(f"{member['sha256']}  {final}", flush=True)


if __name__ == "__main__":
    main()
