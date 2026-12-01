#!/usr/bin/env python3
"""Batch wheel fetcher for the throttled network.

Index pages (small) are fetched with urllib (HTTP/1.1 is fine for ~KB pages);
wheel files (large) are downloaded with curl --http2 (not throttled).

Usage: python3 fetch_wheels.py "dill<0.4.2" "multiprocess<0.70.20" tqdm ...
Writes wheels into ~/AKA/wheelhouse/.
"""

from __future__ import annotations

import html
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

MIRROR = "https://mirrors.aliyun.com/pypi"
WHEELHOUSE = Path.home() / "AKA" / "wheelhouse"
PY_TAG = "cp312"


def parse_version(s: str) -> tuple:
    parts = re.split(r"[.\-+_]", s)
    out = []
    for p in parts:
        m = re.match(r"(\d+)(.*)", p)
        if m:
            out.append((0, int(m.group(1)), m.group(2)))
        else:
            out.append((1, 0, p))
    return tuple(out)


def satisfies(version: str, spec: str) -> bool:
    if not spec:
        return True
    for clause in spec.split(","):
        clause = clause.strip()
        for op in ("==", ">=", "<=", "!=", ">", "<"):
            if clause.startswith(op):
                ref = clause[len(op):].strip()
                v, r = parse_version(version), parse_version(ref)
                if op == "==" and v != r: return False
                if op == "!=" and v == r: return False
                if op == ">=" and v < r: return False
                if op == "<=" and v > r: return False
                if op == ">" and v <= r: return False
                if op == "<" and v >= r: return False
                break
    return True


def split_req(req: str) -> tuple[str, str]:
    req = req.split(";")[0].strip()          # drop env markers
    req = re.sub(r"\[.*?\]", "", req)        # drop extras
    m = re.match(r"^([A-Za-z0-9_.\-]+)(.*)$", req)
    return m.group(1).strip(), m.group(2).strip()


def compatible(fname: str) -> bool:
    if not fname.endswith(".whl"):
        return False
    if "py3-none-any" in fname or "py2.py3-none-any" in fname:
        return True
    return PY_TAG in fname and "x86_64" in fname and "manylinux" in fname


def fetch_index(name: str) -> list[tuple[str, str]]:
    url = f"{MIRROR}/simple/{name}/"
    with urllib.request.urlopen(url, timeout=60) as r:
        page = r.read().decode()
    links = re.findall(r'href="([^"]+)"[^>]*>([^<]+)</a>', page)
    return [(href, html.unescape(text.strip())) for href, text in links]


def resolve(name: str, spec: str) -> tuple[str, str]:
    best = None
    for href, fname in fetch_index(name):
        if not compatible(fname):
            continue
        m = re.match(r"[A-Za-z0-9_.]+?-([0-9][A-Za-z0-9.\-+]*?)-", fname.replace("-", "-", 1))
        # filename: {dist}-{version}-{python tag}-...
        m = re.match(r"[^-]+-([0-9][0-9A-Za-z.]*(?:\.post\d+)?)-", fname)
        if not m:
            continue
        version = m.group(1)
        if not satisfies(version, spec):
            continue
        if best is None or parse_version(version) > parse_version(best[0]):
            best = (version, href, fname)
    if best is None:
        raise RuntimeError(f"no compatible wheel for {name}{spec}")
    return best[2], best[1]


def main() -> None:
    reqs = sys.argv[1:]
    WHEELHOUSE.mkdir(parents=True, exist_ok=True)
    for req in reqs:
        name, spec = split_req(req)
        fname, href = resolve(name, spec)
        dest = WHEELHOUSE / fname
        if dest.exists():
            print(f"have  {fname}")
            continue
        url = href
        if url.startswith("../../"):
            url = f"{MIRROR}/{href[6:]}"
        print(f"fetch {fname}")
        subprocess.run(
            ["curl", "-sfL", "--http2", "--max-time", "600", "-o", str(dest), url],
            check=True,
        )
    print("all done")


if __name__ == "__main__":
    main()
