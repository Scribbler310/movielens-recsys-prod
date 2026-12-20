"""Download MovieLens 25M into data/raw and check it against GroupLens' published MD5.

TLS is verified with Mozilla's CA bundle (certifi): files.grouplens.org chains to an emSign root
that the Windows certificate store lacks (docs/TROUBLESHOOTING.md T6).
"""

import hashlib
import ssl
import sys
import urllib.request
import zipfile
from pathlib import Path

import certifi

BASE = "https://files.grouplens.org/datasets/movielens/"
NAME = "ml-25m.zip"
RAW = Path("data/raw")
CTX = ssl.create_default_context(cafile=certifi.where())


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, context=CTX, timeout=120) as r:
        return r.read()


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    expected = fetch(BASE + NAME + ".md5").decode().split()[0]
    zpath = RAW / NAME
    if not zpath.exists() or hashlib.md5(zpath.read_bytes()).hexdigest() != expected:
        print("downloading", BASE + NAME)
        zpath.write_bytes(fetch(BASE + NAME))
    got = hashlib.md5(zpath.read_bytes()).hexdigest()
    if got != expected:
        sys.exit(f"MD5 mismatch: {got} != {expected}")
    print(f"{NAME}: {zpath.stat().st_size:,} bytes, md5 {got} OK")
    with zipfile.ZipFile(zpath) as z:
        z.extractall(RAW)
        for i in z.infolist():
            print(f"  {i.filename:40s} {i.file_size:>13,}")


if __name__ == "__main__":
    main()
