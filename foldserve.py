"""Expose one FoldRAM file to local players with seekable HTTP GET and HEAD."""

import argparse
import re
import secrets
import socket
import threading
import time
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import quote


_MIME = {
    ".mp4": "video/mp4", ".m4v": "video/mp4", ".webm": "video/webm",
    ".mov": "video/quicktime", ".mkv": "video/x-matroska", ".avi": "video/x-msvideo",
    ".mp3": "audio/mpeg", ".m4a": "audio/mp4", ".wav": "audio/wav",
    ".flac": "audio/flac", ".ogg": "audio/ogg", ".opus": "audio/ogg",
    ".txt": "text/plain", ".log": "text/plain", ".csv": "text/plain",
    ".md": "text/plain", ".json": "text/plain", ".pdf": "application/pdf",
}
_CHUNK = 256 * 1024


def _open(path, budget, low_memory=False):
    if path.suffix.lower() == ".frx":
        from foldfast import Image
        return Image(path, cache_bytes=budget, low_memory=low_memory)
    if path.suffix.lower() == ".fram":
        from foldram import Store
        return Store(path, cache_bytes=budget)
    raise ValueError("指定できるファイルは .frx と .fram です。")


def _range(header, size):
    """Return a nonempty half-open interval for a single byte-range request."""
    match = re.fullmatch(r"bytes=([0-9]{0,20})-([0-9]{0,20})", header.strip(), re.I)
    if not match:
        raise ValueError
    left, right = match.groups()
    if left:
        start = int(left)
        stop = min(int(right) + 1, size) if right else size
    else:
        start, stop = max(0, size - int(right or 0)), size
    if start >= stop:
        raise ValueError
    return start, stop


class _Reader(BaseHTTPRequestHandler):
    # No persistent connections. A player can close one request and seek with another.
    protocol_version = "HTTP/1.0"

    def log_message(self, *args):
        pass  # A request line contains the temporary access token.

    def _headers(self, status, length, content_range=None):
        self.close_connection = True
        self.send_response_only(status)
        self.send_header("Connection", "close")
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy",
                         "sandbox; default-src 'none'; media-src 'self'; frame-ancestors 'none'")
        if status in (200, 206, 416):
            self.send_header("Accept-Ranges", "bytes")
        if content_range:
            self.send_header("Content-Range", content_range)
        if status in (200, 206):
            self.send_header("Content-Type", self.server.mime or "application/octet-stream")
            if not self.server.mime:
                self.send_header("Content-Disposition", 'attachment; filename="download.bin"')
        self.end_headers()

    def send_error(self, code, message=None, explain=None):
        self._headers(code, 0)  # Never echo paths or render an HTML error page.

    def do_HEAD(self):
        self._serve(False)

    def do_GET(self):
        self._serve(True)

    def _serve(self, body):
        server = self.server
        if self.headers.get_all("Host") != [server.host]:
            return self.send_error(403)
        if self.headers.get_all("Origin", []) not in ([], ["http://" + server.host]):
            return self.send_error(403)
        if not secrets.compare_digest(self.path.encode("latin1"), server.route.encode("ascii")):
            return self.send_error(404)
        size = server.stream.size
        start, stop = 0, size
        content_range = None
        ranges = self.headers.get_all("Range", [])
        if ranges and "If-Range" not in self.headers:
            try:
                if len(ranges) != 1:
                    raise ValueError
                start, stop = _range(ranges[0], size)
            except ValueError:
                return self._headers(416, 0, f"bytes */{size}")
            content_range = f"bytes {start}-{stop - 1}/{size}"

        # Check the first chunk before committing a successful HTTP response.
        sent = False
        while body and start < stop and not server.stopping.is_set():
            n = min(stop - start, _CHUNK)
            try:
                data = server.stream.read_at(start, n)
                if len(data) != n:
                    raise OSError("Short read")
            except Exception:
                if not sent:
                    self.send_error(500)
                return  # A truncated body signals failure after headers were sent.
            if not sent:
                self._headers(206 if content_range else 200, stop - start, content_range)
                sent = True
            # sendall() cannot report how much was transferred on timeout. Preserve
            # the remaining bytes across short waits so a paused player can resume.
            pending = memoryview(data)
            last_progress = time.monotonic()
            while pending and not server.stopping.is_set():
                try:
                    count = self.connection.send(pending)
                except TimeoutError:
                    if time.monotonic() - last_progress >= 4:
                        return
                    continue
                if not count:
                    return
                pending = pending[count:]
                last_progress = time.monotonic()
            start += n
        if not sent:
            self._headers(206 if content_range else 200, stop - start, content_range)


class _Loopback(HTTPServer):
    allow_reuse_address = False
    timeout = 0.05
    active = None

    def __init__(self, path, stream, stopping):
        self.stream = stream
        self.stopping = stopping
        self.mime = _MIME.get(Path(path.stem).suffix.lower())
        name = quote(path.stem, safe="") if self.mime else "download.bin"
        self.route = "/" + secrets.token_urlsafe(32) + "/" + name
        super().__init__(("127.0.0.1", 0), _Reader)
        self.host = "127.0.0.1:" + str(self.server_port)

    def finish_request(self, request, client_address):
        self.active = request
        try:
            # On Windows shutdown() alone need not wake a pending socket select().
            request.settimeout(0.5)
            if not self.stopping.is_set():
                super().finish_request(request, client_address)
        except OSError:
            pass  # Players routinely abandon a range request to jump to a new position.
        finally:
            self.active = None

    def interrupt(self):
        # Wake both a stalled upload of request headers and a blocked response write.
        conn = self.active
        if conn is not None:
            with suppress(OSError):
                conn.shutdown(socket.SHUT_RDWR)


class LocalFile:
    """One read-only capability URL. The worker owns both the file and the server."""

    def __init__(self, path, cache_bytes=16 * 1024**2, *, low_memory=False):
        self.path = Path(path).absolute()
        self.cache_bytes = cache_bytes
        self.low_memory = low_memory
        self._lock = threading.RLock()
        self._ready = threading.Event()
        self._stopping = threading.Event()
        self._thread = self._server = self.url = None

    def _run(self):
        try:
            with _open(self.path, self.cache_bytes, self.low_memory) as stream:
                with _Loopback(self.path, stream, self._stopping) as server:
                    self._server = server
                    self.url = "http://" + server.host + server.route
                    self._ready.set()
                    while not self._stopping.is_set():
                        server.handle_request()
        except Exception as exc:
            self._error = exc
        finally:
            self._ready.set()

    def start(self):
        with self._lock:
            if self._thread and self._thread.is_alive():
                return self.url
            self._ready.clear()
            self._stopping.clear()
            self._error = self._server = self.url = None
            self._thread = threading.Thread(target=self._run, name="FoldRAM HTTP", daemon=True)
            self._thread.start()
            try:
                self._ready.wait()
                if self._error is not None:
                    raise self._error
                return self.url
            except BaseException:
                self.close()
                raise

    def close(self):
        with self._lock:
            self._stopping.set()
            if self._server:
                self._server.interrupt()
            if self._thread:
                self._thread.join()
            self._thread = self._server = self.url = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--cache-mib", type=int, default=16)
    parser.add_argument("--low-memory", action="store_true")
    args = parser.parse_args()
    if args.cache_mib < 0:
        parser.error("--cache-mib must be nonnegative")
    try:
        with LocalFile(args.file, args.cache_mib << 20, low_memory=args.low_memory) as service:
            print(service.url, flush=True)
            input("このPCの対応アプリでURLを開けます。配信を停止するにはEnterを押してください。")
    except (EOFError, KeyboardInterrupt):
        pass
    except Exception as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
