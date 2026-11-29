#!/usr/bin/env python3
"""Build task lists (one task per archive) for sgfcons.py run.  Only lists files; reads no archive data.
usage: make_tasks.py kgs|fox|<src> ROOT OUT.json"""
import json
import os
import re
import sys


def kgs(root):
    tasks = []
    for grp, sub, kind in (("kgs7d", "raw/kgs/7d", "zip"), ("kgs4d", "raw/kgs/4d", "tar")):
        d = os.path.join(root, sub)
        for f in sorted(os.listdir(d)):
            if kind == "zip" and f.endswith(".zip") or kind == "tar" and f.endswith(".tar.gz"):
                label = re.sub(r"\.(zip|tar\.gz)$", "", f)
                tasks.append({"label": label, "kind": kind, "paths": [os.path.join(d, f)], "group": grp})
    return tasks


def fox(root):
    d = os.path.join(root, "raw/fox")
    tasks = []
    for folder in sorted(os.listdir(d)):
        fd = os.path.join(d, folder)
        if not os.path.isdir(fd):
            continue
        arch = {}
        for f in sorted(os.listdir(fd)):
            m = re.fullmatch(r"(.+\.7z)(?:\.(\d{3}))?", f)
            if not m:
                continue
            arch.setdefault(m.group(1), []).append((int(m.group(2) or 0), f))
        for a in sorted(arch):
            vols = sorted(arch[a])
            nums = [v[0] for v in vols]
            if nums != [0] and nums != list(range(1, len(nums) + 1)):
                raise SystemExit(f"volume gap in {folder}/{a}: {nums}")
            paths = [os.path.join(fd, v[1]) for v in vols]
            tasks.append({"label": f"{folder}/{a[:-3]}", "kind": "7z", "paths": paths, "group": folder})
    return tasks


def _ls(d, pred=lambda f: True):
    return [os.path.join(d, f) for f in sorted(os.listdir(d)) if pred(f) and os.path.isfile(os.path.join(d, f))]


def tygem(root):
    ip = _ls(os.path.join(root, "raw/tygem/index"), lambda f: f.endswith((".zip", ".index")))
    kp = _ls(os.path.join(root, "raw/tygem/Kifu"), lambda f: f.endswith(".zip"))
    return [{"label": "tygem", "kind": "kifuidx", "layout": "tygem", "index_paths": ip, "kifu_paths": kp,
             "paths": ip + kp, "group": "tygem9d"}]


def tom(root):
    ip = [os.path.join(root, "raw/tom/Kifu.index")]
    kp = _ls(os.path.join(root, "raw/tom/kifu"))
    return [{"label": "tom", "kind": "kifuidx", "layout": "tom", "index_paths": ip, "kifu_paths": kp,
             "paths": ip + kp, "group": "tom9d"}]


def ogs(root):
    d = os.path.join(root, "raw/ogs")
    segs = sorted(f for f in os.listdir(d) if re.fullmatch(r"sgfs-by-date\.tar\.gz\.seg\d+", f))
    segs.sort(key=lambda f: int(f.rsplit("seg", 1)[1]))
    if [int(f.rsplit("seg", 1)[1]) for f in segs] != list(range(len(segs))):
        raise SystemExit(f"segment gap: {segs}")
    return [{"label": "ogs", "kind": "tar_par", "paths": [os.path.join(d, f) for f in segs], "gid": "numeric_prefix",
             "group": "ogs-2013_to_2025-05-by-date"}]


def nngs(root):
    # members carry no .sgf extension -> accept any member whose content starts with '('; README: comments may hold
    # unescaped ']' -> one lenient re-parse with comment values removed
    return [{"label": "nngs", "kind": "7z", "paths": [os.path.join(root, "raw/nngs/NNGS_all_SGF_files_packed_with_PPMd_in7zip.7z")],
             "group": "nngs", "sniff": True, "lenient_comments": True, "backend": "libarchive"}]


def cwi(root):
    # The CWI page says the Shusai and Go Seigen collections were "probably derived from GoGoD" (commercial):
    # games found in shusai.tgz / go_seigen.tgz (by member path or by identical move sequence) are excluded.
    d = os.path.join(root, "raw/cwi")
    return [{"label": "cwi", "kind": "tar", "paths": [os.path.join(d, "games.tgz")], "group": "cwi",
             "exclude_from": [os.path.join(d, "shusai.tgz"), os.path.join(d, "go_seigen.tgz")]}]


if __name__ == "__main__":
    src, root, out = sys.argv[1:4]
    t = {"kgs": kgs, "fox": fox, "tygem": tygem, "tom": tom, "ogs": ogs, "nngs": nngs, "cwi": cwi}[src](root)
    with open(out, "w") as f:
        json.dump(t, f, indent=1)
    print(f"{len(t)} tasks -> {out}")
