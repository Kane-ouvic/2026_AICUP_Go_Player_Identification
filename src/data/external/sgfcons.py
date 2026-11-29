#!/usr/bin/env python3
"""Consolidate public Go game-record archives into the fixed intermediate jsonl.gz format.

Reads archive members as byte streams only (never extracts to disk), parses SGF main lines,
applies the keep-filters, hashes player names, and writes consolidated/<src>/part-XXXXX.jsonl.gz
(<= 200,000 games per part) + stats.json.  Run with `python -I` (archives are untrusted data).

Record (exact keys, this order):
  {"src","gid","pb","pw","br","wr","dt","re","km","ha","n","mv"}
  pb/pw = sha256("<src>:<raw player name>")[:16]  (name = SGF-unescaped, stripped text)

Subcommands
  probe  --archive A [--archive B ...]          redacted structural summary (no names) of a few members
  task   --src S --spec task.json --out tmp.jsonl.gz   process one archive (used by `run`)
  run    --src S --tasks tasks.json --out DIR --work WORKDIR --workers N
"""
import argparse
import codecs
import collections
import gzip
import hashlib
import io
import json
import os
import re
import sys
import tarfile
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed

PART_GAMES = 200_000
MIN_MOVES = 80
MAX_MEMBER_BYTES = 4 << 20           # an SGF bigger than 4 MiB is not a single plain game record
COORD_OK = frozenset(b"abcdefghijklmnopqrs")
COORD_RE = re.compile(rb"(?:[a-s][a-s])*")
DROP_ORDER = ["unmatched_index", "parse_error", "excluded_subcollection", "not_19x19", "handicap", "setup_stones", "bad_coord",
              "not_alternating", "inner_pass", "too_short", "missing_name", "same_name", "duplicate"]
THRESH = [1, 5, 10, 20, 50, 100, 200, 500]
# Default (the agreed format): keep only HA absent / HA[] / HA[0].  SGF_HA_ACCEPT=1 builds the optional side set of
# Fox "HA[1]" games (no setup stones; Fox marks no-komi games this way) and then keeps ONLY games whose HA is listed.
HA_ACCEPT = frozenset(x.encode() for x in os.environ.get("SGF_HA_ACCEPT", ",0").split(","))
HA_ACCEPT_REQUIRES_FIELD = "SGF_HA_ACCEPT" in os.environ

# --------------------------------------------------------------------------- SGF parsing
# Every non-whitespace character is consumed by one alternative; group 4 catches anything else
# (=> parse error).  Values may contain escaped characters (backslash + any byte, incl. ']').
TOK = re.compile(rb"\s*(?:;\s*([BW])\[([^\]\\]{0,2})\](?!\s*\[)"     # 1,2: fast path, node + single move
                 rb"|([;()])"                                                 # 3: punctuation
                 rb"|([A-Za-z]+)\s*((?:\[(?:[^\]\\]|\\.)*\]\s*)+)"         # 4,5: property id + values
                 rb"|(\S))", re.S)                                           # 6: anything else
VAL = re.compile(rb"\[((?:[^\]\\]|\\.)*)\]", re.S)
ROOT_KEYS = {b"SZ", b"PB", b"PW", b"BR", b"WR", b"DT", b"RE", b"KM", b"HA", b"CA"}
SETUP_KEYS = {b"AB", b"AW", b"AE"}


class SGFError(Exception):
    pass


def _norm_id(i):
    if i.isupper():
        return i
    return bytes(c for c in i if 65 <= c <= 90)   # FF[1-3] long ids, e.g. "AddBlack" -> "AB"


def parse_collection(data):
    """Yield one dict per top-level game tree: {'root': {id: [raw values]}, 'moves': [(color, raw)],
    'setup': bool, 'both': bool}.  Only the main line (first variation at every branch) is kept.
    Raises SGFError on a malformed stream (the whole member is then counted as one parse error)."""
    games = []
    stack = []          # frames: [on_main, child_seen]
    cur = None          # current game
    moves = None
    node_open = False   # inside a main-line node
    on_main = False     # top frame is on the main line
    node_idx = -1
    node_has_move = False
    for m in TOK.finditer(data):
        li = m.lastindex
        if li == 2:                                  # ';' + B/W move in one token
            if not stack:
                raise SGFError("node outside tree")
            if on_main:
                if stack[-1][1]:
                    raise SGFError("node after variation")
                node_idx += 1
                node_open = True
                node_has_move = True
                moves.append((m.group(1), m.group(2)))
            continue
        if li == 5:                                  # property
            if not node_open:
                if not stack or not on_main:
                    continue   # junk outside any tree, or a property inside an ignored variation
                raise SGFError("property outside node")
            pid = m.group(4)
            if pid == b"B" or pid == b"W":
                if node_has_move:
                    cur["both"] = True
                node_has_move = True
                g3 = m.group(5).rstrip()
                if len(g3) == 4 and 93 not in g3[1:3] and 92 not in g3[1:3]:
                    moves.append((pid, g3[1:3]))
                else:
                    vals = VAL.findall(g3)
                    if len(vals) != 1:
                        raise SGFError("multi-valued move")
                    moves.append((pid, vals[0]))
                continue
            if not pid.isupper():
                pid = _norm_id(pid)
                if pid == b"B" or pid == b"W":
                    if node_has_move:
                        cur["both"] = True
                    node_has_move = True
                    vals = VAL.findall(m.group(5))
                    if len(vals) != 1:
                        raise SGFError("multi-valued move")
                    moves.append((pid, vals[0]))
                    continue
            if pid in SETUP_KEYS:
                cur["setup"] = True
            elif node_idx == 0 and pid in ROOT_KEYS:
                cur["root"].setdefault(pid, VAL.findall(m.group(5)))
            continue
        if li == 3:
            p = m.group(3)
            if p == b";":
                if not stack:
                    raise SGFError("node outside tree")
                if on_main:
                    if stack[-1][1]:
                        raise SGFError("node after variation")
                    node_idx += 1
                    node_open = True
                    node_has_move = False
            elif p == b"(":
                if not stack:
                    cur = {"root": {}, "moves": [], "setup": False, "both": False}
                    moves = cur["moves"]
                    node_idx = -1
                    stack.append([True, False])
                    on_main = True
                else:
                    fr = stack[-1]
                    on_main = fr[0] and not fr[1]
                    fr[1] = True
                    stack.append([on_main, False])
                node_open = False
            else:  # ')'
                if not stack:
                    raise SGFError("unbalanced )")
                stack.pop()
                node_open = False
                if stack:
                    on_main = stack[-1][0]
                else:
                    on_main = False
                    if node_idx < 0:
                        raise SGFError("empty tree")
                    games.append(cur)
                    cur = None
            continue
        # li == 6: any other non-space character
        if stack:
            raise SGFError("stray character")
        # junk before the first tree (e.g. a BOM) or after a complete tree is tolerated
    if stack:
        raise SGFError("unterminated tree")
    return games


def _unescape(b):
    if b"\\" not in b:
        return b
    out = bytearray()
    i, n = 0, len(b)
    while i < n:
        c = b[i]
        if c == 0x5C and i + 1 < n:          # backslash
            nx = b[i + 1]
            if nx == 0x0A:                    # soft line break \<LF>
                i += 2
                if i < n and b[i] == 0x0D:
                    i += 1
                continue
            if nx == 0x0D:                    # soft line break \<CR>[LF]
                i += 2
                if i < n and b[i] == 0x0A:
                    i += 1
                continue
            out.append(nx)
            i += 2
            continue
        out.append(c)
        i += 1
    return bytes(out)


def _codec_ok(name):
    try:
        codecs.lookup(name)
        return True
    except LookupError:
        return False


def decode_text(b, ca):
    """bytes -> str.  Order: declared CA charset (strict) if it is a known codec, else UTF-8 (strict),
    then GB18030 (strict), then Latin-1.  Returns (text, codec_used)."""
    b = _unescape(b)
    tried = []
    if ca:
        tried.append(ca)
    tried += ["utf-8", "gb18030"]
    for enc in tried:
        try:
            return b.decode(enc), enc
        except (UnicodeDecodeError, LookupError):
            continue
    return b.decode("latin-1"), "latin-1"


def root_text(root, key, ca):
    v = root.get(key)
    if not v:
        return "", None
    t, enc = decode_text(v[0], ca)
    return t.strip(), enc


def player_hash(src, name):
    return hashlib.sha256(f"{src}:{name}".encode("utf-8")).hexdigest()[:16]


def evaluate(src, game):
    """Return (reason, record_or_None, meta).  reason is None when the game is kept."""
    root = game["root"]
    ca = None
    if b"CA" in root and root[b"CA"]:
        c = root[b"CA"][0].decode("ascii", "ignore").strip()
        if c and _codec_ok(c):
            ca = c
    sz = root.get(b"SZ")
    if sz:
        s = sz[0].strip()
        if s not in (b"19", b"19:19"):
            return "not_19x19", None, None
    ha = root.get(b"HA")
    hval = 0
    if ha:
        h = ha[0].strip()
        if h not in HA_ACCEPT:
            return "handicap", None, {"ha": h.decode("ascii", "replace")[:6], "ab": game["setup"]}
        hval = int(h) if h.isdigit() else 0
    elif HA_ACCEPT_REQUIRES_FIELD:
        return "handicap", None, {"ha": "absent", "ab": game["setup"]}
    if game["setup"]:
        return "setup_stones", None, None
    moves = game["moves"]
    vals = [v for _, v in moves]
    end = len(vals)
    while end and vals[end - 1].strip() in (b"", b"tt"):
        end -= 1
    body = b"".join(vals[:end])
    cols = [c for c, _ in moves]
    ev_, od_ = cols[0::2], cols[1::2]
    if (len(body) == 2 * end and COORD_RE.fullmatch(body) and not game["both"]
            and ev_.count(b"B") == len(ev_) and od_.count(b"W") == len(od_)):
        n = end                                   # fast path: clean game
        if n < MIN_MOVES:
            return "too_short", None, None
        mv = body.decode("ascii")
    else:
        seq = []
        for col, v in moves:
            v = v.strip()
            if v == b"" or v == b"tt":
                seq.append((col, None))
                continue
            if len(v) != 2 or v[0] not in COORD_OK or v[1] not in COORD_OK:
                return "bad_coord", None, None
            seq.append((col, v))
        if game["both"]:
            return "not_alternating", None, None
        for i, (col, _) in enumerate(seq):
            if col != (b"B" if i % 2 == 0 else b"W"):
                return "not_alternating", None, None
        while seq and seq[-1][1] is None:
            seq.pop()
        for _, v in seq:
            if v is None:
                return "inner_pass", None, None
        if len(seq) < MIN_MOVES:
            return "too_short", None, None
        n = len(seq)
        mv = b"".join(v for _, v in seq).decode("ascii")
    pbn, encb = root_text(root, b"PB", ca)
    pwn, encw = root_text(root, b"PW", ca)
    if not pbn or not pwn:
        return "missing_name", None, None
    if pbn == pwn:
        return "same_name", None, None
    rec = {
        "src": src, "gid": None,
        "pb": player_hash(src, pbn), "pw": player_hash(src, pwn),
        "br": root_text(root, b"BR", ca)[0], "wr": root_text(root, b"WR", ca)[0],
        "dt": root_text(root, b"DT", ca)[0], "re": root_text(root, b"RE", ca)[0],
        "km": root_text(root, b"KM", ca)[0], "ha": hval,
        "n": n, "mv": mv,
    }
    return None, rec, {"enc": encb if encb == encw else f"{encb}/{encw}"}


# --------------------------------------------------------------------------- archive readers
def iter_zip(path):
    with zipfile.ZipFile(path) as zf:
        for idx, info in enumerate(zf.infolist()):
            if info.is_dir():
                continue
            if info.file_size > MAX_MEMBER_BYTES:
                yield idx, info.filename, None
                continue
            with zf.open(info) as f:
                yield idx, info.filename, f.read(MAX_MEMBER_BYTES + 1)


def iter_tar(path):
    with tarfile.open(path, mode="r|*") as tf:     # streaming; members are only read, never extracted
        for idx, m in enumerate(tf):
            if not m.isfile():
                continue
            if m.size > MAX_MEMBER_BYTES:
                yield idx, m.name, None
                continue
            f = tf.extractfile(m)
            yield idx, m.name, f.read()


SEVENZ_BACKEND = os.environ.get("SEVENZ_BACKEND", "py7zr")


class ConcatReader(io.RawIOBase):
    """Read-only, seekable view of byte-split volumes (x.7z.001, x.7z.002, ...) as one stream."""

    def __init__(self, paths):
        super().__init__()
        self._f = [open(p, "rb") for p in paths]
        self._start = []
        pos = 0
        for p in paths:
            self._start.append(pos)
            pos += os.path.getsize(p)
        self._size = pos
        self._pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self._pos

    def seek(self, offset, whence=0):
        if whence == 0:
            p = offset
        elif whence == 1:
            p = self._pos + offset
        elif whence == 2:
            p = self._size + offset
        else:
            raise ValueError(whence)
        if p < 0:
            raise ValueError("negative seek")
        self._pos = p
        return p

    def readinto(self, b):
        if self._pos >= self._size:
            return 0
        mv = memoryview(b).cast("B")
        want = len(mv)
        got = 0
        while got < want and self._pos < self._size:
            k = len(self._start) - 1
            while self._start[k] > self._pos:
                k -= 1
            f = self._f[k]
            f.seek(self._pos - self._start[k])
            end = self._start[k + 1] if k + 1 < len(self._start) else self._size
            n = f.readinto(mv[got:got + min(want - got, end - self._pos)])
            if not n:
                break
            got += n
            self._pos += n
        return got

    def read(self, size=-1):
        if size is None or size < 0:
            size = max(0, self._size - self._pos)
        buf = bytearray(size)
        n = self.readinto(buf)
        return bytes(buf[:n])

    def close(self):
        for f in self._f:
            f.close()
        super().close()


def _open_volumes(paths):
    if len(paths) == 1:
        return open(paths[0], "rb")
    return ConcatReader(paths)


def iter_7z_libarchive(paths, sink):
    """Same contract as iter_7z, via libarchive (C) reading a seekable stream; members are only read."""
    import libarchive
    i = 0
    with _open_volumes(paths) as fobj:
        with libarchive.stream_reader(fobj, format_name="7zip") as arc:
            for entry in arc:
                if not entry.isfile:
                    continue
                name = entry.pathname
                size = entry.size
                if size is not None and size > MAX_MEMBER_BYTES:
                    sink(i, name, None)
                else:
                    sink(i, name, b"".join(entry.get_blocks()))
                i += 1


def iter_7z(paths, sink):
    """paths: list of volume files in order (one for a plain .7z).  Calls sink(idx, name, bytes) per
    member as py7zr finishes it (close() hook); nothing touches the filesystem."""
    import py7zr
    from py7zr.io import Py7zIO, WriterFactory

    counter = [0]

    class Mem(Py7zIO):
        def __init__(self, fname):
            self.fname = fname
            self.buf = bytearray()
            self.over = False

        def write(self, s):
            if not self.over:
                if len(self.buf) + len(s) > MAX_MEMBER_BYTES:
                    self.over = True
                    self.buf = bytearray()
                else:
                    self.buf += s
            return len(s)

        def read(self, size=None):
            return b""

        def seek(self, offset, whence=0):
            return 0

        def flush(self):
            return None

        def size(self):
            return len(self.buf)

        def close(self):
            i = counter[0]
            counter[0] += 1
            sink(i, self.fname, None if self.over else bytes(self.buf))
            self.buf = bytearray()

    class Factory(WriterFactory):
        def create(self, filename):
            return Mem(filename)

    fobj = _open_volumes(paths)
    try:
        with py7zr.SevenZipFile(fobj, mode="r") as z:
            z.extractall(path=None, factory=Factory())
    finally:
        fobj.close()



NUM_PREFIX = re.compile(r"(\d+)")


def make_gid(label, gid_mode, idx, name, k):
    if gid_mode == "numeric_prefix":                 # e.g. OGS "<game_id>-<black>-<white>.sgf" -> "<game_id>"
        m = NUM_PREFIX.match(os.path.basename(name))
        base = m.group(1) if m else f"{label}/{idx:08d}"
    else:
        base = f"{label}/{idx:07d}"
    return base + (f"#{k}" if k else "")


def _excl_suffix(name):
    return "/".join(name.replace("\\", "/").lower().split("/")[-2:])


def _moves_key(game):
    return b"".join(v.strip() for _, v in game["moves"])


def load_exclusions(paths):
    """Games to exclude (e.g. sub-collections a publisher says were derived from a commercial database):
    returns (member path suffixes, main-line move sequences) read from the given .tgz archives."""
    suffixes, moves = set(), set()
    for p in paths or ():
        for _, name, data in iter_tar(p):
            if not name.lower().endswith(".sgf") or data is None:
                continue
            suffixes.add(_excl_suffix(name))
            try:
                for g in parse_collection(data):
                    k = _moves_key(g)
                    if k:
                        moves.add(k)
            except (SGFError, RecursionError):
                pass
    return suffixes, moves


EXCLUDE = {}
SPEC_OPTS = {}
LENIENT_C = re.compile(rb"(?<![A-Za-z])C\[.*?\](?=\s*(?:[;()]|[A-Z]{1,2}\[))", re.S)


def handle_member(src, label, gid_mode, idx, name, data, cnt, enc, hav):
    """Parse one archive member; update counters; return the kept records as json lines."""
    cnt["members"] += 1
    if not name.lower().endswith(".sgf"):
        ctx = SPEC_OPTS.get(label, {})
        if ctx.get("sniff"):
            ext = os.path.splitext(name)[1].lower()
            cnt["member_ext:" + (ext if ext in (".sgf", ".mgt", ".txt", ".gam", "") else "other")] += 1
        if not (ctx.get("sniff") and data is not None and data.lstrip(b"\xef\xbb\xbf \t\r\n")[:1] == b"("):
            cnt["members_non_sgf"] += 1
            return ()
        cnt["members_sniffed_sgf"] += 1
    if data is None:
        cnt["games_read"] += 1
        cnt["drop:parse_error"] += 1
        cnt["members_oversize"] += 1
        return ()
    try:
        games = parse_collection(data)
    except (SGFError, RecursionError):
        games = None
        if SPEC_OPTS.get(label, {}).get("lenient_comments"):
            # NNGS records may contain unescaped ']' inside comments: drop C[...] values (a C[ up to the first ']'
            # that is followed by a node/variation/property start) and require the full strict parse to succeed.
            try:
                games = parse_collection(LENIENT_C.sub(b"", data))
                cnt["lenient_comment_reparse_ok"] += 1
            except (SGFError, RecursionError):
                games = None
        if games is None:
            cnt["games_read"] += 1
            cnt["drop:parse_error"] += 1
            return ()
    if not games:
        cnt["games_read"] += 1
        cnt["drop:parse_error"] += 1
        return ()
    lines = []
    ex = EXCLUDE.get(label)
    for k, g in enumerate(games):
        cnt["games_read"] += 1
        if ex is not None:
            by_path = _excl_suffix(name) in ex[0]
            by_moves = _moves_key(g) in ex[1]
            if by_path or by_moves:
                cnt["drop:excluded_subcollection"] += 1
                cnt["excluded_by_path"] += by_path
                cnt["excluded_by_moves_only"] += (by_moves and not by_path)
                continue
        reason, rec, meta = evaluate(src, g)
        if reason:
            cnt["drop:" + reason] += 1
            if meta:
                hav[f"HA={meta['ha']} setup={'yes' if meta['ab'] else 'no'}"] += 1
            continue
        rec["gid"] = make_gid(label, gid_mode, idx, name, k)
        enc[meta["enc"]] += 1
        lines.append(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
        cnt["kept_pre_dedup"] += 1
    return lines


# ---------------------------------------------------------------- index + kifu-line sources (TYGEM, Tom)
def _text_lines(path):
    """Yield raw lines (bytes) of a plain text file or of every file member of a .zip (read as streams)."""
    if path.endswith(".zip"):
        with zipfile.ZipFile(path) as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                with zf.open(info) as f:
                    for line in io.BufferedReader(f):
                        yield line
    else:
        with open(path, "rb") as f:
            for line in f:
                yield line


def _sgf_escape(b):
    return b.replace(b"\\", b"\\\\").replace(b"]", b"\\]")


def iter_kifuidx(src, spec, cnt, enc, hav, out):
    """spec: layout tygem|tom, index_paths, kifu_paths.  Index line (tab separated):
       tygem: id, date, white_nick, white_id, white_nation, black_nick, black_id, black_nation, result, moves, time
       tom:   id, date, white, black, komi, result, moves, time
    The player identifier is the account id (tygem: *_id field, falling back to the nickname when empty;
    tom: the only name field).  Kifu line: '<id>\\t;B[..];W[..]...'."""
    layout = spec["layout"]
    index = {}
    for p in spec["index_paths"]:
        for line in _text_lines(p):
            f = line.rstrip(b"\r\n").split(b"\t")
            if layout == "tygem":
                if len(f) < 9:
                    cnt["index_lines_bad"] += 1
                    continue
                gid, dt, wn, wi, bn, bi, re_, km = f[0].strip(), f[1], f[2], f[3], f[5], f[6], f[8], b""
                pw = wi.strip() or wn.strip()
                pb = bi.strip() or bn.strip()
            else:
                if len(f) < 6:
                    cnt["index_lines_bad"] += 1
                    continue
                gid, dt, pw, pb, km, re_ = f[0].strip(), f[1], f[2], f[3], f[4], f[5]
            if gid in index:
                cnt["index_dup_ids"] += 1
                continue
            index[gid] = (pb, pw, dt, re_, km)
    cnt["index_entries"] = len(index)
    seen_ids = set()
    for p in spec["kifu_paths"]:
        for line in _text_lines(p):
            line = line.rstrip(b"\r\n")
            if not line.strip():
                continue
            cnt["games_read"] += 1
            gid, sep, mv = line.partition(b"\t")
            gid = gid.strip()
            meta_row = index.get(gid)
            if not sep or meta_row is None or gid in seen_ids:
                cnt["drop:unmatched_index"] += 1
                continue
            seen_ids.add(gid)
            pb, pw, dt, re_, km = meta_row
            root = b"(;GM[1]SZ[19]PB[" + _sgf_escape(pb) + b"]PW[" + _sgf_escape(pw) + b"]DT[" + _sgf_escape(dt) + \
                b"]RE[" + _sgf_escape(re_) + b"]KM[" + _sgf_escape(km) + b"]"
            try:
                games = parse_collection(root + mv.strip() + b")")
            except (SGFError, RecursionError):
                cnt["drop:parse_error"] += 1
                continue
            if len(games) != 1:
                cnt["drop:parse_error"] += 1
                continue
            reason, rec, meta = evaluate(src, games[0])
            if reason:
                cnt["drop:" + reason] += 1
                continue
            rec["gid"] = gid.decode("ascii", "replace")
            enc[meta["enc"]] += 1
            out.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
            cnt["kept_pre_dedup"] += 1


# ---------------------------------------------------------------- one huge archive, parsed by a worker pool
def _iter_members_libarchive(paths, kind):
    import libarchive
    fmt = "7zip" if kind == "7z_par" else "all"
    with _open_volumes(paths) as fobj:
        with libarchive.stream_reader(fobj, format_name=fmt) as arc:
            i = 0
            for entry in arc:
                if not entry.isfile:
                    continue
                name = entry.pathname
                size = entry.size
                if size is not None and size > MAX_MEMBER_BYTES:
                    yield i, name, None
                else:
                    yield i, name, b"".join(entry.get_blocks())
                i += 1


_PAR_CTX = {}


def _par_init(src, label, gid_mode):
    _PAR_CTX.update(src=src, label=label, gid_mode=gid_mode)


def _par_work(batch):
    cnt = collections.Counter()
    enc = collections.Counter()
    hav = collections.Counter()
    lines = []
    for idx, name, data in batch:
        lines.extend(handle_member(_PAR_CTX["src"], _PAR_CTX["label"], _PAR_CTX["gid_mode"], idx, name, data, cnt, enc, hav))
    return "".join(lines), cnt, enc, hav


PAR_BATCH = 4000
PAR_INFLIGHT = 64


def iter_parallel(src, spec, cnt, enc, hav, out):
    """Single reader (libarchive, C) streams members; batches are parsed by a process pool; results are
    written strictly in archive order (deterministic).  Members whose root SZ is clearly not 19 are counted
    as not_19x19 by the reader without being shipped to a worker."""
    import multiprocessing as mp
    import threading
    workers = int(spec.get("workers") or os.environ.get("PAR_WORKERS") or 8)
    sem = threading.BoundedSemaphore(PAR_INFLIGHT)
    pre = collections.Counter()

    def batches():
        b = []
        for idx, name, data in _iter_members_libarchive(spec["paths"], spec["kind"]):
            if data is not None and name.lower().endswith(".sgf"):
                head = data[:2000]
                if b"SZ[" in head and b"SZ[19]" not in head and b"SZ[19:19]" not in head and b"SZ[ 19" not in head:
                    pre["members"] += 1
                    pre["games_read"] += 1
                    pre["drop:not_19x19"] += 1
                    pre["prefilter_not_19x19"] += 1
                    continue
            b.append((idx, name, data))
            if len(b) >= PAR_BATCH:
                sem.acquire()
                yield b
                b = []
        if b:
            sem.acquire()
            yield b

    ctx = mp.get_context("fork")
    t0 = time.time()
    nb = 0
    with ctx.Pool(workers, initializer=_par_init, initargs=(src, spec["label"], spec.get("gid", "index"))) as pool:
        for text, c, e, h in pool.imap(_par_work, batches(), chunksize=1):
            sem.release()
            out.write(text)
            cnt.update(c)
            enc.update(e)
            hav.update(h)
            nb += 1
            if nb % 500 == 0:
                print(f"  [{spec['label']}] {time.time()-t0:7.1f}s batches={nb} read={cnt['games_read']+pre['games_read']} "
                      f"kept={cnt['kept_pre_dedup']}", flush=True)
    cnt.update(pre)

# --------------------------------------------------------------------------- task processing
def process_archive(src, spec, out_path):
    """7z: try the requested backend; if libarchive fails on an archive, redo it with py7zr."""
    if spec["kind"] == "7z" and spec.get("backend", SEVENZ_BACKEND) == "libarchive":
        try:
            return _process_archive(src, spec, out_path)
        except Exception as e:  # noqa: BLE001
            sys.stderr.write(f"libarchive failed on {spec['label']} ({type(e).__name__}: {e}); retrying with py7zr\n")
            r = _process_archive(src, dict(spec, backend="py7zr"), out_path)
            r["backend_fallback"] = f"{type(e).__name__}: {e}"
            with open(out_path + ".json", "w") as f:
                json.dump(r, f)
            return r
    return _process_archive(src, spec, out_path)


def _process_archive(src, spec, out_path):
    """spec: {"label": str, "kind": "zip|tar|7z", "paths": [..]}.  Writes kept records (gid set) to
    out_path (gzip level 1, temp) and returns per-task counters."""
    label = spec["label"]
    gid_mode = spec.get("gid", "index")
    if spec.get("exclude_from"):
        EXCLUDE[label] = load_exclusions(spec["exclude_from"])
    SPEC_OPTS[label] = {k: spec[k] for k in ("sniff", "lenient_comments") if k in spec}
    cnt = collections.Counter()
    enc = collections.Counter()
    hav = collections.Counter()
    t0 = time.time()
    tmp = out_path + ".partial"
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=1) as out:
        def handle(idx, name, data):
            for line in handle_member(src, label, gid_mode, idx, name, data, cnt, enc, hav):
                out.write(line)

        kind = spec["kind"]
        if kind == "zip":
            for a in iter_zip(spec["paths"][0]):
                handle(*a)
        elif kind == "tar":
            for a in iter_tar(spec["paths"][0]):
                handle(*a)
        elif kind == "kifuidx":
            iter_kifuidx(src, spec, cnt, enc, hav, out)
        elif kind in ("tar_par", "7z_par"):
            iter_parallel(src, spec, cnt, enc, hav, out)
        elif kind == "7z":
            if spec.get("backend", SEVENZ_BACKEND) == "libarchive":
                iter_7z_libarchive(spec["paths"], handle)
            else:
                iter_7z(spec["paths"], handle)
        else:
            raise ValueError(kind)
    os.replace(tmp, out_path)
    if label in EXCLUDE:
        cnt["exclusion_list_paths"] = len(EXCLUDE[label][0])
        cnt["exclusion_list_move_sequences"] = len(EXCLUDE[label][1])
    res = {"label": label, "counts": dict(cnt), "name_encodings": dict(enc), "handicap_values": dict(hav),
           "seconds": round(time.time() - t0, 1),
           "backend": spec.get("backend", SEVENZ_BACKEND) if spec["kind"] == "7z" else spec["kind"]}
    with open(out_path + ".json", "w") as f:
        json.dump(res, f)
    return res


def _spec_key(src, spec):
    blob = json.dumps({"src": src, "spec": spec, "ha": sorted(x.decode() for x in HA_ACCEPT),
                       "code": hashlib.sha256(open(__file__, "rb").read()).hexdigest()}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _task_entry(args):
    """Reuse a finished task output only if it was produced from the same spec and the same code."""
    src, spec, out_path = args
    key = _spec_key(src, spec)
    if os.path.exists(out_path) and os.path.exists(out_path + ".json"):
        with open(out_path + ".json") as f:
            r = json.load(f)
        if r.get("spec_key") == key:
            r["resumed"] = True
            return r
    r = process_archive(src, spec, out_path)
    r["spec_key"] = key
    with open(out_path + ".json", "w") as f:
        json.dump(r, f)
    return r


def _write_part(path, lines):
    tmp = path + ".partial"
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=6) as f:
        f.writelines(lines)
    os.replace(tmp, path)
    return path, len(lines)


def year_of(dt):
    m = re.search(r"(19|20)\d\d", dt)
    return m.group(0) if m else "unknown"


def run(args):
    src = args.src
    tasks = json.load(open(args.tasks))
    os.makedirs(args.work, exist_ok=True)
    os.makedirs(args.out, exist_ok=True)
    jobs = []
    for i, spec in enumerate(tasks):
        jobs.append((src, spec, os.path.join(args.work, f"task-{i:04d}.jsonl.gz")))
    # biggest archives first for load balance
    order = sorted(range(len(jobs)), key=lambda i: -sum(os.path.getsize(p) for p in jobs[i][1]["paths"]))
    results = {}
    t0 = time.time()
    for i in [i for i in order if jobs[i][1]["kind"] in ("tar_par", "7z_par")]:
        os.environ["PAR_WORKERS"] = str(max(1, args.workers - 1))
        try:
            results[i] = _task_entry(jobs[i])
        except Exception as e:  # noqa: BLE001
            results[i] = {"label": jobs[i][1]["label"], "error": f"{type(e).__name__}: {e}"}
        r = results[i]
        print(f"[{time.time()-t0:7.1f}s] task {i} {r.get('label')} "
              f"{'ERROR ' + r['error'] if 'error' in r else r['counts'].get('kept_pre_dedup', 0)}", flush=True)
    order = [i for i in order if i not in results]
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(order)))) as ex:
        futs = {ex.submit(_task_entry, jobs[i]): i for i in order}
        for fu in as_completed(futs):
            i = futs[fu]
            try:
                results[i] = fu.result()
            except Exception as e:  # noqa: BLE001 - report and fail the run below
                results[i] = {"label": jobs[i][1]["label"], "error": f"{type(e).__name__}: {e}"}
            r = results[i]
            print(f"[{time.time()-t0:7.1f}s] task {i} {r.get('label')} "
                  f"{'ERROR ' + r['error'] if 'error' in r else r['counts'].get('kept_pre_dedup', 0)}",
                  flush=True)
    errors = [r for r in results.values() if "error" in r]
    if errors:
        print("TASK ERRORS:", json.dumps(errors), flush=True)
        if not args.allow_task_errors:
            sys.exit(3)

    # ---- merge in task order with content dedup, write parts, accumulate stats
    for f in os.listdir(args.out):
        if f.startswith("part-") and f.endswith(".jsonl.gz"):
            os.remove(os.path.join(args.out, f))
    seen = set()
    gids = set()
    n_gidcol = 0
    per_player = collections.Counter()
    rank_hist = collections.Counter()
    year_hist = collections.Counter()
    n_dup = 0
    kept = 0
    buf = []
    part_futs = []
    part_no = 0
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, 8))) as ex:
        for i in range(len(jobs)):
            if "error" in results[i]:
                continue
            with gzip.open(jobs[i][2], "rt", encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    key = hashlib.blake2b(f"{r['pb']}|{r['pw']}|{r['dt']}|{r['mv']}".encode(), digest_size=10).digest()
                    if key in seen:
                        n_dup += 1
                        continue
                    seen.add(key)
                    if r["gid"] in gids:          # same gid, different content: make it unique, count it
                        n_gidcol += 1
                        j = 2
                        while f"{r['gid']}~{j}" in gids:
                            j += 1
                        r["gid"] = f"{r['gid']}~{j}"
                        line = json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n"
                    gids.add(r["gid"])
                    kept += 1
                    per_player[r["pb"]] += 1
                    per_player[r["pw"]] += 1
                    rank_hist[r["br"]] += 1
                    rank_hist[r["wr"]] += 1
                    year_hist[year_of(r["dt"])] += 1
                    buf.append(line)
                    if len(buf) >= PART_GAMES:
                        part_futs.append(ex.submit(_write_part, os.path.join(args.out, f"part-{part_no:05d}.jsonl.gz"), buf))
                        part_no += 1
                        buf = []
            print(f"[{time.time()-t0:7.1f}s] merged task {i} kept so far {kept} dups {n_dup}", flush=True)
        if buf:
            part_futs.append(ex.submit(_write_part, os.path.join(args.out, f"part-{part_no:05d}.jsonl.gz"), buf))
            part_no += 1
            buf = []
        written = sum(fu.result()[1] for fu in part_futs)
    assert written == kept, (written, kept)

    tot = collections.Counter()
    enc = collections.Counter()
    hav = collections.Counter()
    per_set = {}
    for i in range(len(jobs)):
        r = results[i]
        if "error" in r:
            continue
        tot.update(r["counts"])
        enc.update(r.get("name_encodings", {}))
        hav.update(r.get("handicap_values", {}))
        grp = jobs[i][1].get("group", "all")
        g = per_set.setdefault(grp, collections.Counter())
        g.update({k: v for k, v in r["counts"].items() if k in ("games_read", "kept_pre_dedup")})
    drops = {k: tot.get("drop:" + k, 0) for k in DROP_ORDER}
    drops["duplicate"] = n_dup
    stats = {
        "src": src,
        "archives": len(jobs),
        "archives_failed": [r["label"] for r in errors],
        "members": tot.get("members", 0),
        "members_non_sgf": tot.get("members_non_sgf", 0),
        "members_oversize": tot.get("members_oversize", 0),
        "games_read": tot.get("games_read", 0),
        "games_kept": kept,
        "drops": drops,
        "distinct_players": len(per_player),
        "players_with_at_least_k_games": {str(k): sum(1 for v in per_player.values() if v >= k) for k in THRESH},
        "games_per_player_max": max(per_player.values()) if per_player else 0,
        "rank_hist_raw": dict(sorted(rank_hist.items(), key=lambda kv: -kv[1])),
        "year_hist": dict(sorted(year_hist.items())),
        "parts": part_no,
        "gid_collisions_renamed": n_gidcol,
        "games_per_part_max": PART_GAMES,
        "name_decoding": dict(enc),
        "handicap_drop_values": dict(hav.most_common(30)),
        "per_set": {k: dict(v) for k, v in per_set.items()},
        "min_moves": MIN_MOVES,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    assert stats["games_read"] == kept + sum(drops.values()), "accounting mismatch"
    with open(os.path.join(args.out, "stats.json"), "w") as f:
        json.dump(stats, f, indent=1, ensure_ascii=False)
    print(json.dumps({k: stats[k] for k in ("games_read", "games_kept", "distinct_players",
                                            "players_with_at_least_k_games", "parts", "drops")}), flush=True)


# --------------------------------------------------------------------------- probe (redacted)
def _shape(s):
    """Redacted description of a string: length + character classes, never the content."""
    cls = set()
    for ch in s:
        if ch.isascii() and ch.isalpha():
            cls.add("ascii_alpha")
        elif ch.isdigit():
            cls.add("digit")
        elif ch.isascii():
            cls.add("ascii_punct" if not ch.isspace() else "space")
        else:
            cls.add("non_ascii")
    return f"<len {len(s)} {'+'.join(sorted(cls))}>"


def _name_shape(name):
    return "".join("9" if c.isdigit() else "a" if c.isalpha() else c if c.isascii() else "X" for c in name)


def probe(args):
    for a in args.archive:
        kind = "zip" if a.endswith(".zip") else "7z" if ".7z" in a else "tar"
        print(f"=== {os.path.basename(a)} kind={kind}")
        samples = []
        nmembers = [0]
        names_shapes = collections.Counter()

        def sink(idx, name, data):
            nmembers[0] += 1
            names_shapes[_name_shape(os.path.basename(name))[:40]] += 1
            if len(samples) < args.n and data is not None and name.lower().endswith(".sgf"):
                samples.append((name, data))

        if kind == "zip":
            for t in iter_zip(a):
                sink(*t)
        elif kind == "tar":
            for t in iter_tar(a):
                sink(*t)
                if nmembers[0] >= args.max_members:
                    break
        else:
            iter_7z([a], sink)
        print(f"members={nmembers[0]}  top member-basename shapes (letters->a, digits->9):")
        for s, c in names_shapes.most_common(5):
            print(f"   {c:8d}  {s}")
        for name, data in samples:
            print(f"--- member #{name.count('/')}-deep, ext={os.path.splitext(name)[1]}, bytes={len(data)}")
            print("    starts with:", repr(data[:12]))
            try:
                utf8 = True
                data.decode("utf-8")
            except UnicodeDecodeError:
                utf8 = False
            print("    whole member valid UTF-8:", utf8)
            try:
                games = parse_collection(data)
            except SGFError as e:
                print("    PARSE ERROR", e)
                continue
            for g in games[:1]:
                root = g["root"]
                ca = root.get(b"CA", [b""])[0].decode("ascii", "ignore")
                for k in sorted(root):
                    v = root[k][0]
                    if k in (b"PB", b"PW"):
                        t, enc = decode_text(v, ca if ca and _codec_ok(ca) else None)
                        print(f"    {k.decode()}: {_shape(t.strip())} decoded-as={enc} name-in-member-path={t.strip() in name if t.strip() else False}")
                    elif k in (b"BR", b"WR", b"DT", b"RE", b"KM", b"HA", b"SZ", b"CA"):
                        t, enc = decode_text(v, None)
                        print(f"    {k.decode()}: {t!r}")
                print(f"    moves={len(g['moves'])} setup={g['setup']} first={[c.decode() for c, _ in g['moves'][:4]]}")
                reason, rec, meta = evaluate("probe", g)
                print(f"    filter result: {'KEEP' if reason is None else reason}")


def bench(args):
    """Run both 7z backends on the same archive and compare their outputs record by record."""
    os.makedirs(args.work, exist_ok=True)
    for a in args.archive:
        outs = {}
        for be in ("libarchive", "py7zr"):
            spec = {"label": "bench", "kind": "7z", "paths": [a], "backend": be}
            op = os.path.join(args.work, f"bench-{be}-{os.path.basename(a)}.jsonl.gz")
            try:
                r = _process_archive("bench", spec, op)
            except Exception as e:  # noqa: BLE001
                print(f"BENCH {os.path.basename(a)} {be}: ERROR {type(e).__name__}: {e}", flush=True)
                continue
            with gzip.open(op, "rt", encoding="utf-8") as f:
                outs[be] = f.read()
            print(f"BENCH {os.path.basename(a)} {be}: {r['seconds']}s members={r['counts'].get('members')} "
                  f"kept={r['counts'].get('kept_pre_dedup')}", flush=True)
        if len(outs) == 2:
            print(f"BENCH {os.path.basename(a)} identical_output={outs['libarchive'] == outs['py7zr']}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe")
    p.add_argument("--archive", action="append", required=True)
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--max-members", type=int, default=50)
    r = sub.add_parser("run")
    r.add_argument("--src", required=True)
    r.add_argument("--tasks", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--work", required=True)
    r.add_argument("--workers", type=int, default=8)
    r.add_argument("--allow-task-errors", action="store_true")
    b = sub.add_parser("bench")
    b.add_argument("--archive", action="append", required=True)
    b.add_argument("--work", required=True)
    a = ap.parse_args()
    if a.cmd == "probe":
        probe(a)
    elif a.cmd == "bench":
        bench(a)
    else:
        run(a)


if __name__ == "__main__":
    main()
