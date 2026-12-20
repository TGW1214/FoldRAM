"""Expose one FoldRAM file to local players with seekable HTTP GET and HEAD.

Each connection has its own thread, so a paused player no longer delays a seek
that arrives on a second connection. One reader thread owns the file.
"""

import argparse
import re
import secrets
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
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
_CONNECTIONS = 8    # Kept without question. Beyond that a new one replaces an idle one.
_IDLE = 1.0         # Seconds without progress before a connection may be replaced.
_WAIT = 0.5         # Socket timeout, so every thread notices a stop request.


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
        # Scripts, forms and plug-ins stay off. Keeping the origin lets the page a
        # browser builds around a video fetch this same URL. Without an origin that
        # request is refused and nothing plays, as seen in a Chromium-based browser.
        self.send_header("Content-Security-Policy", "sandbox allow-same-origin; default-src 'none'; "
                                                    "media-src 'self'; frame-ancestors 'none'")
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
        size = server.size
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
                data = server.read(start, n)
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
            # A stalled connection waits here without holding up the others. It
            # ends when the player closes it, the server stops or its slot is reused.
            pending = memoryview(data)
            while pending and not server.stopping.is_set():
                try:
                    count = self.connection.send(pending)
                except TimeoutError:
                    # On Windows a socket shut down with a full send buffer keeps
                    # timing out instead of failing, so ask whether the slot is still ours.
                    if not server.holds(self.connection):
                        return
                    continue
                if not count or not server.progress(self.connection):
                    return
                pending = pending[count:]
            start += n
        if not sent:
            self._headers(206 if content_range else 200, stop - start, content_range)


class _Loopback(HTTPServer):
    allow_reuse_address = False
    timeout = 0.05

    def __init__(self, path, size, read, stopping):
        self.size = size
        self.read = read
        self.stopping = stopping
        self.mime = _MIME.get(Path(path.stem).suffix.lower())
        name = quote(path.stem, safe="") if self.mime else "download.bin"
        self.route = "/" + secrets.token_urlsafe(32) + "/" + name
        self._guard = threading.Lock()
        self._active = {}       # connection -> time of its last progress
        self._workers = set()
        super().__init__(("127.0.0.1", 0), _Reader)
        self.host = "127.0.0.1:" + str(self.server_port)

    @staticmethod
    def _wake(connection):
        # Wake both a stalled upload of request headers and a blocked response write.
        with suppress(OSError):
            connection.shutdown(socket.SHUT_RDWR)

    def process_request(self, request, client_address):
        """Give the connection its own thread. Called by the accepting thread only."""
        now = time.monotonic()
        with self._guard:
            # A dropped connection's thread may take up to _WAIT to end.
            if self.stopping.is_set() or len(self._workers) >= 8 * _CONNECTIONS:
                return self.shutdown_request(request)
            while len(self._active) >= _CONNECTIONS:
                idle = min(self._active, key=self._active.get)
                if now - self._active[idle] < _IDLE and len(self._active) < 4 * _CONNECTIONS:
                    break  # Everything is moving. Allow a burst rather than cut a transfer.
                del self._active[idle]
                self._wake(idle)
            self._active[request] = now
            worker = threading.Thread(target=self._work, args=(request, client_address),
                                      name="FoldRAM HTTP client", daemon=True)
            self._workers.add(worker)
        try:
            worker.start()
        except BaseException:
            # A thread that never ran would keep drain() waiting for it.
            with self._guard:
                self._active.pop(request, None)
                self._workers.discard(worker)
            raise

    def _work(self, request, client_address):
        try:
            # On Windows shutdown() alone need not wake a pending socket select().
            request.settimeout(_WAIT)
            self.finish_request(request, client_address)
        except OSError:
            pass  # Players routinely abandon a range request to jump to a new position.
        except Exception:
            self.handle_error(request, client_address)
        finally:
            with self._guard:
                self._active.pop(request, None)
            self.shutdown_request(request)
            with self._guard:
                self._workers.discard(threading.current_thread())

    def holds(self, connection):
        """False once the connection's slot has gone to a newer one."""
        with self._guard:
            return connection in self._active

    def progress(self, connection):
        """Note that a connection moved. Returns what holds() would."""
        with self._guard:
            if connection in self._active:
                self._active[connection] = time.monotonic()
                return True
        return False

    def interrupt(self):
        with self._guard:
            for connection in self._active:
                self._wake(connection)

    def drain(self):
        """Stop every connection and wait for its thread. The file is closed afterwards."""
        while True:
            self.interrupt()
            with self._guard:
                workers = list(self._workers)
            if not workers:
                return
            for worker in workers:
                worker.join(_WAIT)


class LocalFile:
    """One read-only capability URL. The worker owns the server, a second thread the file."""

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
            # SQLite and the page cache expect one thread, so every read of every
            # connection runs on this pool's single thread, which also opens the file.
            with ThreadPoolExecutor(1, thread_name_prefix="FoldRAM reader") as reader:
                stream = reader.submit(_open, self.path, self.cache_bytes, self.low_memory).result()
                try:
                    def read(offset, length):
                        return reader.submit(stream.read_at, offset, length).result()

                    with _Loopback(self.path, stream.size, read, self._stopping) as server:
                        self._server = server
                        self.url = "http://" + server.host + server.route
                        self._ready.set()
                        try:
                            while not self._stopping.is_set():
                                server.handle_request()
                        finally:
                            self._stopping.set()
                            server.drain()
                finally:
                    reader.submit(stream.close).result()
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
