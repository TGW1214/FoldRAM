"""FoldRAM. Seekable, writable compressed files with a bounded two-level cache."""
import argparse
import hashlib
import io
import json
import os
import sqlite3
import struct
import sys
import threading
import time
import zlib
from collections import OrderedDict
from compression import zstd
from contextlib import closing, contextmanager
from pathlib import Path

MIB = 1024**2
DEFAULT_CACHE = 16 * MIB
VERSION = "FoldRAM/1"
SCHEMA = """
CREATE TABLE meta (format TEXT, size INTEGER, block_size INTEGER, root BLOB);
CREATE TABLE blocks (id INTEGER PRIMARY KEY AUTOINCREMENT, digest BLOB UNIQUE,
                     length INTEGER, crc INTEGER);
CREATE TABLE data (id INTEGER PRIMARY KEY, content BLOB);
CREATE TABLE pages (pos INTEGER PRIMARY KEY, id INTEGER);
CREATE INDEX by_block ON pages(id);
"""


def _check(ok):
    if not ok:
        raise ValueError("Damaged or unsupported FoldRAM file")


def _block_size(n):
    return 4096 <= n <= MIB and n & (n - 1) == 0


@contextmanager
def _new(path):
    path = Path(path)
    with path.open("xb"):
        pass
    try:
        yield path
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def _connect(path, writable):
    uri = Path(path).resolve().as_uri() + ("?mode=rw" if writable else "?mode=ro")
    db = sqlite3.connect(uri, uri=True, timeout=3, isolation_level=None)
    try:
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA cache_size=-1024")
        db.execute("PRAGMA mmap_size=0")
        if writable:
            db.execute("PRAGMA synchronous=FULL")
            db.execute("PRAGMA locking_mode=EXCLUSIVE")
        return db
    except BaseException:
        db.close()
        raise


def _layout(db, size, block_size):
    # Only metadata is read on open. The payload table is separate.
    _check(size >= 0 and _block_size(block_size))
    ids = []
    root = hashlib.sha256(struct.pack("<QI", size, block_size))
    for pos, key, length, digest in db.execute(
            "SELECT pos,p.id,b.length,b.digest FROM pages p LEFT JOIN blocks b ON p.id=b.id ORDER BY pos"):
        _check(pos == len(ids) and length == min(block_size, size - pos * block_size)
               and length > 0 and len(digest) == 32)
        root.update(digest)
        ids.append(key)
    _check(len(ids) == (size + block_size - 1) // block_size)
    return ids, root.digest()


def _decode(frame, length):
    if len(frame) == length:
        return frame
    _check(0 < len(frame) < length)
    dec = zstd.ZstdDecompressor(options={zstd.DecompressionParameter.window_log_max: 20})
    raw = dec.decompress(frame, length + 1)
    _check(dec.eof and not dec.unused_data and len(raw) == length)
    return raw


def _intern(db, raw):
    digest = hashlib.sha256(raw).digest()
    found = db.execute("SELECT id FROM blocks WHERE digest=?", (digest,)).fetchone()
    if found:
        key = found[0]
        frame, = db.execute("SELECT content FROM data WHERE id=?", (key,)).fetchone()
        _check(_decode(frame, len(raw)) == raw)
        return key
    frame = zstd.compress(raw, level=3)
    if len(frame) >= len(raw):
        frame = raw
    key = db.execute("INSERT INTO blocks(digest,length,crc) VALUES (?,?,?)",
                     (digest, len(raw), zlib.crc32(raw))).lastrowid
    db.execute("INSERT INTO data VALUES (?,?)", (key, frame))
    return key


def _steps(progress, total):
    """Wrap progress(done, total) so that it runs about once per MiB of data."""
    done = 0

    def advance(count, last=False):
        nonlocal done
        before, done = done, done + count
        if progress is not None and (last or not before or before >> 20 != done >> 20):
            progress(done, max(total, done))

    return advance


def _build(chunks, target, block_size, progress=None, total=0):
    if not _block_size(block_size):
        raise ValueError("Use a power of two from 4096 to 1048576 for block_size")
    with _new(target) as path, closing(_connect(path, True)) as db:
        db.execute("PRAGMA auto_vacuum=FULL")
        db.executescript(SCHEMA)
        db.execute("BEGIN EXCLUSIVE")
        size = 0
        advance = _steps(progress, total)
        advance(0)
        for pos, block in enumerate(chunks):
            key = _intern(db, block)
            db.execute("INSERT INTO pages VALUES (?,?)", (pos, key))
            size += len(block)
            advance(len(block))
        _, root = _layout(db, size, block_size)
        db.execute("INSERT INTO meta VALUES (?,?,?,?)", (VERSION, size, block_size, root))
        db.commit()
        advance(0, True)


def create(source, target, block_size=65536, *, progress=None):
    """Create a new store. The source file is never modified.

    progress(done, total) is called about once per MiB of source. An exception
    raised there stops the work and removes the partial target.
    """
    with Path(source).open("rb") as f:
        _build(iter(lambda: f.read(block_size), b""), target, block_size, progress,
               os.fstat(f.fileno()).st_size)


def import_fold(source, target, block_size=65536):
    """Reblock an earlier Fold archive without making a full-size temporary copy."""
    from fold import Archive

    def blocks(archive):
        digest = hashlib.sha256()
        buf = bytearray()
        for piece in archive.chunks():
            digest.update(piece)
            buf.extend(piece)
            while len(buf) >= block_size:
                yield bytes(buf[:block_size])
                del buf[:block_size]
        if buf:
            yield bytes(buf)
        _check(digest.digest() == archive.digest)

    with Archive(source) as archive:
        _build(blocks(archive), target, block_size)


class Store(io.RawIOBase):
    """Single-thread file object. flush commits, exceptional context exit discards pending changes."""

    def __init__(self, path, cache_bytes=DEFAULT_CACHE, writable=False):
        super().__init__()
        self._db = None
        self._owner = threading.current_thread()
        if isinstance(cache_bytes, bool) or not isinstance(cache_bytes, int) or cache_bytes < 0:
            raise ValueError("Invalid cache budget")
        self._writer = writable
        self._budget = cache_bytes
        self._cursor = 0
        self._failed = self._changed = False
        self._old = set()
        self._hot, self._warm, self._dirty = OrderedDict(), OrderedDict(), OrderedDict()
        self._hot_n = self._warm_n = self._dirty_n = 0
        self._counts = dict(hot_hits=0, warm_hits=0, disk_reads=0, dirty_hits=0,
                            promotions=0, staged_pages=0, commits=0)
        db = _connect(path, writable)
        try:
            db.execute("BEGIN EXCLUSIVE" if writable else "BEGIN")
            rows = db.execute("SELECT format,size,block_size,root FROM meta").fetchall()
            _check(len(rows) == 1 and rows[0][0] == VERSION)
            _, self.size, self.block_size, root = rows[0]
            self._ids, actual = _layout(db, self.size, self.block_size)
            _check(root == actual)
            self._db = db
        except BaseException:
            db.close()
            raise

    def _check_owner(self):
        # A cache hit can bypass SQLite entirely. Check before touching even
        # the cursor, dirty pages or the connection reference in close().
        if threading.current_thread() is not self._owner:
            raise sqlite3.ProgrammingError("Use Store only on the thread that opened it")

    def _ready(self):
        self._check_owner()
        if self._db is None or self._failed:
            raise ValueError("Store is closed or transaction failed")

    def stats(self):
        self._ready()
        return dict(**self._counts, hot_bytes=self._hot_n, warm_bytes=self._warm_n,
                    dirty_bytes=self._dirty_n, cache_bytes=self._budget, size=self.size,
                    block_size=self.block_size, pages=len(self._ids),
                    unique_stored_blocks=self._db.execute("SELECT count(*) FROM blocks").fetchone()[0])

    def _fetch(self, key):
        row = self._db.execute(
            "SELECT content,length,crc,digest FROM data JOIN blocks USING(id) WHERE id=?",
            (key,)).fetchone()
        _check(row is not None)
        self._counts["disk_reads"] += 1
        return row

    def _trim(self):
        # Once-read data cannot evict the most frequently revisited decoded pages.
        room = self._budget - self._dirty_n
        hot_limit = min(room, max(self.block_size, room * 2 // 3))
        while self._hot_n > hot_limit:
            _, raw = self._hot.popitem(last=False)
            self._hot_n -= len(raw)
        while self._warm_n + self._hot_n > room or len(self._warm) > self._budget // 256:
            _, record = self._warm.popitem(last=False)
            self._warm_n -= len(record[0])

    def _page(self, pos):
        if pos in self._dirty:
            self._dirty.move_to_end(pos)
            self._counts["dirty_hits"] += 1
            return self._dirty[pos]
        key = self._ids[pos]
        if key in self._hot:
            self._hot.move_to_end(key)
            self._counts["hot_hits"] += 1
            return self._hot[key]
        record = self._warm.pop(key, None)
        seen = record is not None
        if seen:
            self._warm_n -= len(record[0])
            self._counts["warm_hits"] += 1
        else:
            record = self._fetch(key)
        frame, length, crc, _ = record
        raw = _decode(frame, length)
        _check(zlib.crc32(raw) == crc)
        if seen and length <= self._budget - self._dirty_n:
            self._hot[key] = raw
            self._hot_n += length
            self._counts["promotions"] += 1
        elif len(frame) <= self._budget:
            self._warm[key] = record
            self._warm_n += len(frame)
        else:
            return raw
        self._trim()
        return raw

    def read_at(self, offset, length):
        self._ready()
        if offset < 0 or length < 0 or offset + length > self.size:
            raise ValueError("Read outside logical file")
        if not length:
            return b""
        pos, start = divmod(offset, self.block_size)
        if start + length <= self.block_size:
            return bytes(self._page(pos)[start:start + length])
        parts = []
        while length:
            count = min(length, self.block_size - start)
            parts.append(self._page(pos)[start:start + count])
            pos, start, length = pos + 1, 0, length - count
        return b"".join(parts)

    def _stage(self):
        # Staging after eviction is part of the same uncommitted transaction.
        pos, buf = self._dirty.popitem(last=False)
        self._dirty_n -= len(buf)
        key = _intern(self._db, buf)
        old = self._ids[pos]
        if old is not None and old != key:
            self._old.add(old)
        self._ids[pos] = key
        self._db.execute("INSERT OR REPLACE INTO pages VALUES (?,?)", (pos, key))
        self._counts["staged_pages"] += 1

    def write_at(self, offset, data):
        self._ready()
        if not self._writer:
            raise io.UnsupportedOperation("Read-only store")
        if not 0 <= offset <= self.size:
            raise ValueError("Writing past the end would create a hole")
        view = memoryview(data).cast("B")
        done = 0
        try:
            while done < len(view):
                pos, start = divmod(offset + done, self.block_size)
                n = min(len(view) - done, self.block_size - start)
                if pos in self._dirty:
                    raw = self._dirty.pop(pos)
                    self._dirty_n -= len(raw)
                elif pos == len(self._ids):
                    self._ids.append(None)
                    raw = bytearray()
                elif n == self.block_size:
                    raw = bytearray()
                else:
                    raw = bytearray(self._page(pos))
                raw[start:start+n] = view[done:done+n]
                self._dirty[pos] = raw
                self._dirty_n += len(raw)
                self._changed = True
                done += n
                self.size = max(self.size, offset + done)
                while self._dirty_n > self._budget:
                    self._stage()
                self._trim()
            return done
        except BaseException:
            self._failed = True
            raise

    def flush(self):
        if self._db is None:
            return
        self._check_owner()
        if not self._changed:
            return
        self._ready()
        try:
            while self._dirty:
                self._stage()
            for old in self._old:
                if not self._db.execute("SELECT 1 FROM pages WHERE id=? LIMIT 1", (old,)).fetchone():
                    self._db.execute("DELETE FROM data WHERE id=?", (old,))
                    self._db.execute("DELETE FROM blocks WHERE id=?", (old,))
            self._old.clear()
            ids, root = _layout(self._db, self.size, self.block_size)
            _check(ids == self._ids)
            self._db.execute("UPDATE meta SET size=?, root=?", (self.size, root))
            self._db.commit()
            self._counts["commits"] += 1
            self._changed = False
            self._db.execute("BEGIN EXCLUSIVE")
        except BaseException:
            self._failed = True
            raise

    def _stream(self, out=None, progress=None):
        self._ready()
        digest = hashlib.sha256()
        advance = _steps(progress, self.size)
        advance(0)
        for pos, key in enumerate(self._ids):
            if pos in self._dirty:
                raw = self._dirty[pos]
            else:
                frame, length, crc, expected = self._fetch(key)
                raw = _decode(frame, length)
                _check(zlib.crc32(raw) == crc and hashlib.sha256(raw).digest() == expected)
            digest.update(raw)
            if out is not None:
                out.write(raw)
            advance(len(raw))
        advance(0, True)
        return digest.hexdigest()

    def verify(self, progress=None):
        """Check every block. progress(done, total) runs about once per MiB."""
        return self._stream(None, progress)

    def export(self, target, progress=None):
        self._ready()
        with _new(target) as path, path.open("wb") as out:
            return self._stream(out, progress)

    def readable(self):
        return True

    def writable(self):
        return self._writer

    def seekable(self):
        return True

    def tell(self):
        self._ready()
        return self._cursor

    def seek(self, offset, whence=0):
        self._ready()
        if whence not in (0, 1, 2):
            raise ValueError("Bad seek mode")
        position = (0, self._cursor, self.size)[whence] + offset
        if position < 0:
            raise ValueError("Negative position")
        self._cursor = position
        return position

    def read(self, size=-1):
        self._ready()
        if self._cursor >= self.size:
            return b""
        left = self.size - self._cursor
        data = self.read_at(self._cursor, left if size is None or size < 0 else min(size, left))
        self._cursor += len(data)
        return data

    def readinto(self, buf):
        view = memoryview(buf).cast("B")
        data = self.read(len(view))
        view[:len(data)] = data
        return len(data)

    def write(self, data):
        count = self.write_at(self._cursor, data)
        self._cursor += count
        return count

    def __exit__(self, typ, value, tb):
        self._check_owner()
        if typ is not None:
            self._failed = True
        self.close()

    def close(self):
        db = self._db
        if db is None:
            return
        self._check_owner()
        try:
            if not self._failed:
                self.flush()
        finally:
            self._db = None
            db.close()  # Uncommitted transactions roll back on close.
            self._dirty.clear()
            self._hot.clear()
            self._warm.clear()
            self._ids.clear()
            super().close()


def _meter(label):
    """Return a progress callback that redraws one line on an interactive terminal."""
    if not sys.stderr.isatty():
        return None
    started = shown = time.monotonic()

    def show(done, total):
        nonlocal shown
        now = time.monotonic()
        if done < total and now - shown < 0.2:
            return
        shown = now
        speed = done / MIB / max(now - started, 1e-9)
        print(f"\r{label}  {100 * done / total if total else 100:5.1f}%   "
              f"{done / MIB:,.0f} / {total / MIB:,.0f} MiB   {speed:,.0f} MiB/s  ",
              end="\n" if done >= total else "", file=sys.stderr, flush=True)

    return show


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("create", "import-fold", "info", "verify", "export", "read", "edit"):
        p = commands.add_parser(action)
        p.add_argument("source", type=Path)
        if action in ("read", "edit"):
            p.add_argument("offset", type=int)
        if action == "read":
            p.add_argument("length", type=int)
        if action == "edit":
            p.add_argument("patch", type=Path, help="Replace bytes from the offset, or append at EOF")
        if action in ("create", "import-fold", "export", "read"):
            p.add_argument("target", type=Path)
        if action in ("create", "import-fold"):
            p.add_argument("--block-kib", type=int, default=64)
        else:
            p.add_argument("--cache-mib", type=int, default=16)
    args = parser.parse_args()
    try:
        if args.action == "create":
            create(args.source, args.target, args.block_kib * 1024, progress=_meter("create"))
            return
        if args.action == "import-fold":
            import_fold(args.source, args.target, args.block_kib * 1024)
            return
        with Store(args.source, args.cache_mib * MIB, writable=args.action == "edit") as s:
            if args.action == "verify":
                print(s.verify(_meter("verify")))
            elif args.action == "export":
                print(s.export(args.target, _meter("export")))
            elif args.action == "read":
                with _new(args.target) as path, path.open("wb") as out:
                    if args.length < 0 or args.offset < 0 or args.offset + args.length > s.size:
                        raise ValueError("Invalid read range")
                    for i in range(0, args.length, MIB):
                        out.write(s.read_at(args.offset + i, min(MIB, args.length - i)))
            elif args.action == "edit":
                if args.patch.samefile(args.source):
                    raise ValueError("The patch cannot be the store itself")
                with args.patch.open("rb") as patch:
                    s.seek(args.offset)
                    while data := patch.read(MIB):
                        s.write(data)
            else:
                print(json.dumps(s.stats(), indent=2))
    except KeyboardInterrupt:
        parser.exit(130, "\nStopped. Changes since the last commit were discarded.\n")
    except (OSError, ValueError, zstd.ZstdError, sqlite3.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
