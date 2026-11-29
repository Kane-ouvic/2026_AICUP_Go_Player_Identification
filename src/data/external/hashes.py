#!/usr/bin/env python3
"""sha256 (+ optional git blob sha1 check against a GitHub listing) for downloaded files.
usage: hashes.py OUT.tsv ROOT [--git-tsv fox_files.tsv] FILE...   (paths relative to ROOT)"""
import argparse
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor


def one(root, rel):
    p = os.path.join(root, rel)
    size = os.path.getsize(p)
    h = hashlib.sha256()
    g = hashlib.sha1(f"blob {size}\0".encode())
    with open(p, "rb") as f:
        while True:
            b = f.read(8 << 20)
            if not b:
                break
            h.update(b)
            g.update(b)
    return rel, size, h.hexdigest(), g.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("root")
    ap.add_argument("--git-tsv")
    ap.add_argument("--combined", action="store_true", help="also hash the concatenation of FILEs in the given order")
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    expect = {}
    if a.git_tsv:
        for line in open(a.git_tsv):
            u, p, s, sha = line.rstrip("\n").split("\t")
            expect[p] = sha
    with ThreadPoolExecutor(4) as ex:
        rows = list(ex.map(lambda r: one(a.root, r), a.files))
    bad = 0
    with open(a.out, "w") as f:
        f.write("path\tbytes\tsha256\tgit_blob_sha1\tgit_check\n")
        for rel, size, s256, gsha in sorted(rows):
            chk = ""
            if expect:
                chk = "ok" if expect.get(rel) == gsha else "MISMATCH"
                bad += chk != "ok"
            f.write(f"{rel}\t{size}\t{s256}\t{gsha}\t{chk}\n")
        if a.combined:
            h = hashlib.sha256()
            n = 0
            for rel in a.files:
                with open(os.path.join(a.root, rel), "rb") as fh:
                    while True:
                        b = fh.read(8 << 20)
                        if not b:
                            break
                        h.update(b)
                        n += len(b)
            f.write(f"COMBINED\t{n}\t{h.hexdigest()}\t\tconcatenation of {' + '.join(a.files)}\n")
    print(f"hashed {len(rows)} files, git mismatches: {bad}")


if __name__ == "__main__":
    main()
