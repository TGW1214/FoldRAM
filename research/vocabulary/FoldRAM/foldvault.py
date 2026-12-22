"""Bounded opt-in local store of raw FRX dictionaries.

Treat both the store and any FRX that embeds a reused dictionary as private
to the series. Dictionaries can contain verbatim fragments of previous data.
Series hashes partition lookups. The checksum detects corruption, not forgery.
"""
from compression import zstd
import hashlib
import os
from pathlib import Path
import stat
import struct
import tempfile

from foldfast import DICTIONARY, DICT_HEADER
from foldlearn import _alias

MAGIC = b"FRVAULT1"
HEADER = struct.Struct("<8s32s")
# Records are oldest first: series digest, FRX cost, bytes saved, raw dictionary.
ENTRY = struct.Struct(f"<32sII{DICTIONARY}s")
MAX_SERIES = 8
MAX_BYTES = HEADER.size + MAX_SERIES * ENTRY.size
MAX_SAVING = 8 << 20


def _valid_raw(raw):
    return (isinstance(raw, bytes) and len(raw) == DICTIONARY
            and not raw.startswith(b"\x37\xa4\x30\xec"))


def _cost(raw):
    return DICT_HEADER.size + len(zstd.compress(raw, level=6))


def _read(path):
    try:
        meta = path.lstat()
    except FileNotFoundError:
        return {}, 0
    if not stat.S_ISREG(meta.st_mode) or not HEADER.size < meta.st_size <= MAX_BYTES:
        raise ValueError("Invalid vault size or type")
    with path.open("rb") as f:
        data = f.read(meta.st_size+1)
    if len(data) != meta.st_size or (len(data)-HEADER.size) % ENTRY.size:
        raise ValueError("Invalid vault length")
    magic, digest = HEADER.unpack_from(data)
    payload = memoryview(data)[HEADER.size:]
    if magic != MAGIC or hashlib.sha256(payload).digest() != digest:
        raise ValueError("Invalid vault checksum or version")
    entries = {}
    for key, cost, saving, raw in ENTRY.iter_unpack(payload):
        if (key in entries or not _valid_raw(raw) or saving > MAX_SAVING
                or not 0 < cost-DICT_HEADER.size <= DICTIONARY+1024):
            raise ValueError("Invalid vault record")
        entries[key] = (cost, saving, raw)
    return entries, len(data)


def _replace(path, entries):
    payload = b"".join(ENTRY.pack(key, *entry) for key, entry in entries.items())
    header = HEADER.pack(MAGIC, hashlib.sha256(payload).digest())
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            temporary = Path(f.name)
            f.write(header)
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return len(header)+len(payload)


class Vault:
    """A read snapshot for workers. Only save after successful FRX publication."""

    def __init__(self, history_path, series, source, target):
        if not isinstance(series, str) or not series.strip():
            raise ValueError("An explicit nonempty series is required")
        self._key = hashlib.sha256(series.encode("utf8")).digest()
        history = Path(history_path).absolute()
        if history.drive.startswith("\\\\"):
            raise ValueError("Use a local history file")
        self.path = history.with_name(history.name+".dicts")
        self.lock = self.path.with_name(self.path.name+".lock")
        protected = (Path(source), Path(target), history)
        for name in protected:
            for path in (self.path, self.lock):
                if _alias(path, name) or _alias(path, name.with_name(name.name+".lock")):
                    raise ValueError("Keep vault, source, target, history and locks separate")
        self.raw = None
        self.cost = self.saved_bytes = self.size = 0
        try:
            entries, self.size = _read(self.path)
            if self._key in entries:
                _, self.saved_bytes, self.raw = entries[self._key]
                # Price with the active codec, even after a Zstandard upgrade.
                self.cost = _cost(self.raw)
                self.status = "ready"
            else:
                self.status = "domain_mismatch" if entries else "no_vault"
        except (OSError, ValueError, zstd.ZstdError):
            self._disable()

    def _disable(self):
        self.raw = None
        self.cost = self.saved_bytes = 0
        self.status = "invalid"
        try:
            self.size = self.path.lstat().st_size
        except OSError:
            self.size = 0

    def save(self, raw, saved_bytes):
        if (self.status == "invalid" or not _valid_raw(raw)
                or type(saved_bytes) is not int or not 0 <= saved_bytes <= MAX_SAVING):
            return "invalid"
        try:
            with self.lock.open("xb"):
                pass
        except FileExistsError:
            return "busy"
        except OSError:
            return "not_saved"
        try:
            try:
                entries, self.size = _read(self.path)
            except (ValueError, OSError):
                self._disable()
                return "invalid"
            cost = _cost(raw)
            entries.pop(self._key, None)
            entries[self._key] = (cost, saved_bytes, raw)
            if len(entries) > MAX_SERIES:
                del entries[next(iter(entries))]
            self.size = _replace(self.path, entries)
            self.raw, self.cost, self.saved_bytes = raw, cost, saved_bytes
            self.status = "ready"
            return "saved"
        except (OSError, zstd.ZstdError):
            return "not_saved"
        finally:
            try:
                self.lock.unlink(missing_ok=True)
            except OSError:
                # A stale lock disables future writes; never remove another lock.
                pass
