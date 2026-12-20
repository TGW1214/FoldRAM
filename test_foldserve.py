"""Loopback-only integration tests using generated fixtures."""

import http.client
import importlib.util
import random
import socket
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit

from foldram import create
from foldserve import LocalFile


def fetch(url, *, method="GET", path=None, headers=None):
    parts = urlsplit(url)
    conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=3)
    try:
        conn.request(method, path or parts.path, headers=headers or {})
        response = conn.getresponse()
        return response.status, response.headers, response.read()
    finally:
        conn.close()


class LocalFileTests(unittest.TestCase):
    data = random.Random(52).randbytes(613853)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "input"

    def fixture(self, name="動画 #1.mp4.fram", data=None):
        self.source.write_bytes(self.data if data is None else data)
        path = self.root / name
        if path.suffix == ".frx":
            from foldfast import build
            build(self.source, path)
        else:
            create(self.source, path)
        service = LocalFile(path, cache_bytes=131072)
        self.addCleanup(service.close)
        return service

    def check_reads(self, service):
        url = service.start()
        self.assertEqual(service.start(), url)
        self.assertEqual(urlsplit(url).hostname, "127.0.0.1")
        self.assertTrue(url.endswith(".mp4"))
        for method in ("HEAD", "GET"):
            code, headers, body = fetch(url, method=method)
            self.assertEqual(code, 200)
            self.assertEqual(headers["Content-Type"], "video/mp4")
            self.assertEqual(headers["Accept-Ranges"], "bytes")
            self.assertEqual(int(headers["Content-Length"]), len(self.data))
            self.assertEqual(body, self.data if method == "GET" else b"")
        n = len(self.data)
        for span, start, stop in (("0-0", 0, 1), ("65530-430000", 65530, 430001),
                                  ("600000-", 600000, n), ("-37", n - 37, n),
                                  ("-999999", 0, n), ("600000-999999", 600000, n)):
            with self.subTest(span=span):
                code, headers, body = fetch(url, headers={"Range": "bytes=" + span})
                self.assertEqual(code, 206)
                self.assertEqual(headers["Content-Range"], f"bytes {start}-{stop - 1}/{n}")
                self.assertEqual(int(headers["Content-Length"]), stop - start)
                self.assertEqual(body, self.data[start:stop])

    def test_fram_ranges(self):
        self.check_reads(self.fixture())

    @unittest.skipUnless(importlib.util.find_spec("foldfast"), "Optional .frx support")
    def test_frx_ranges(self):
        self.check_reads(self.fixture("test.mp4.frx"))

    def test_unsatisfied_ranges(self):
        url = self.fixture().start()
        for span in ("-0", "-", "15-3", "0-1,5-8", "invalid", "613853-", "9" * 100 + "-"):
            with self.subTest(span=span):
                code, headers, body = fetch(url, headers={"Range": "bytes=" + span})
                self.assertEqual((code, body), (416, b""))
                self.assertEqual(headers["Content-Range"], f"bytes */{len(self.data)}")

    def test_empty_file(self):
        url = self.fixture("empty.txt.fram", b"").start()
        code, headers, body = fetch(url)
        self.assertEqual((code, headers["Content-Type"], body), (200, "text/plain", b""))
        self.assertEqual(fetch(url, headers={"Range": "bytes=0-"})[0], 416)

    def test_scope_and_mime(self):
        html = b"<html><title>test</title></html>"
        url = self.fixture("sample.html.fram", html).start()
        self.assertTrue(url.endswith("/download.bin"))
        code, headers, body = fetch(url)
        self.assertEqual((code, body), (200, html))
        self.assertEqual(headers["Content-Type"], "application/octet-stream")
        self.assertIn("attachment", headers["Content-Disposition"])
        self.assertEqual(headers["X-Content-Type-Options"], "nosniff")
        self.assertEqual(headers["Cache-Control"], "no-store")
        # A browser may fetch the media from its own page, but must not run anything.
        policy = [part.strip() for part in headers["Content-Security-Policy"].split(";")]
        self.assertEqual(policy[0], "sandbox allow-same-origin")
        self.assertIn("default-src 'none'", policy)
        self.assertNotIn("allow-scripts", headers["Content-Security-Policy"])
        self.assertEqual(headers["Cross-Origin-Resource-Policy"], "same-origin")
        self.assertNotIn("Access-Control-Allow-Origin", headers)
        self.assertEqual(fetch(url, path="/")[0], 404)
        self.assertEqual(fetch(url, path="/other/download.bin")[0], 404)
        self.assertEqual(fetch(url, headers={"Host": "example.com"})[0], 403)
        self.assertEqual(fetch(url, headers={"Origin": "https://example.org"})[0], 403)
        self.assertGreaterEqual(fetch(url, method="POST")[0], 400)

    def test_stop_and_restart(self):
        service = self.fixture()
        url = service.start()
        parts = urlsplit(url)
        address = (parts.hostname, parts.port)
        with socket.create_connection(address, timeout=2) as conn:
            conn.sendall(b"GET / HTTP/1.1\r\n")
            time.sleep(0.05)
            start = time.monotonic()
            service.close()
            self.assertLess(time.monotonic() - start, 2)
        service.close()
        with self.assertRaises(OSError):
            socket.create_connection(address, timeout=0.1).close()
        other = service.start()
        self.assertNotEqual(parts.path, urlsplit(other).path)
        self.assertEqual(fetch(other, path=parts.path)[0], 404)
        self.assertEqual(fetch(other, method="HEAD")[0], 200)

    def test_stalled_receiver(self):
        service = self.fixture("large.mp4.fram", b"X" * (8 * 1024**2))
        parts = urlsplit(service.start())
        with socket.socket() as conn:
            conn.settimeout(3)
            conn.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
            conn.connect((parts.hostname, parts.port))
            request = f"GET {parts.path} HTTP/1.0\r\nHost: {parts.netloc}\r\n\r\n"
            conn.sendall(request.encode("ascii"))
            self.assertEqual(conn.recv(1), b"H")
            time.sleep(0.2)  # Make sure the server actually fills the TCP send buffer.
            start = time.monotonic()
            service.close()
            self.assertLess(time.monotonic() - start, 2)

    def test_slow_receiver_resumes_without_losing_bytes(self):
        payload = self.data[:65536] * 64
        parts = urlsplit(self.fixture("paused.wav.fram", payload).start())
        conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=5)
        self.addCleanup(conn.close)
        conn.connect()
        conn.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 65536)
        conn.request("GET", parts.path)
        with conn.getresponse() as response:
            self.assertEqual(response.getheader("Content-Type"), "audio/wav")
            time.sleep(0.7)
            self.assertEqual(response.read(), payload)

    def stalled(self, parts):
        """Start a download and stop reading after the first byte."""
        conn = socket.socket()
        self.addCleanup(conn.close)
        conn.settimeout(5)
        conn.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        conn.connect((parts.hostname, parts.port))
        conn.sendall(f"GET {parts.path} HTTP/1.0\r\nHost: {parts.netloc}\r\n\r\n".encode("ascii"))
        self.assertEqual(conn.recv(1), b"H")
        return conn

    @staticmethod
    def remainder(conn):
        """Read what is left of a response. A dropped connection ends early."""
        parts = [b"H"]
        try:
            while data := conn.recv(1 << 20):
                parts.append(data)
        except OSError:
            pass
        return b"".join(parts).partition(b"\r\n\r\n")[2]

    def test_stalled_player_does_not_delay_another_connection(self):
        payload = self.data[:65536] * 128
        url = self.fixture("large.mp4.fram", payload).start()
        first = self.stalled(urlsplit(url))
        time.sleep(0.2)  # The server has filled the TCP send buffer and waits.
        for span, start, stop in (("4194300-4194309", 4194300, 4194310), ("-70000", len(payload) - 70000, len(payload))):
            began = time.monotonic()
            code, _, body = fetch(url, headers={"Range": "bytes=" + span})
            self.assertLess(time.monotonic() - began, 1)
            self.assertEqual((code, body), (206, payload[start:stop]))
        # The paused download kept its place and still delivers every byte.
        self.assertEqual(self.remainder(first), payload)

    def test_idle_connection_makes_room_when_all_slots_are_stalled(self):
        import foldserve
        payload = self.data[:65536] * 128
        service = self.fixture("large.mp4.fram", payload)
        url = service.start()
        parts = urlsplit(url)
        server = service._server
        with patch.object(foldserve, "_IDLE", 0.05):
            waiting = []
            for _ in range(foldserve._CONNECTIONS):
                waiting.append(self.stalled(parts))
                time.sleep(0.07)
            code, _, body = fetch(url, headers={"Range": "bytes=5-104"})
            self.assertEqual((code, body), (206, payload[5:105]))
            # The replaced download gives its thread back although nobody reads it.
            # On Windows its socket only times out after being shut down.
            deadline = time.monotonic() + 5
            while len(server._workers) >= foldserve._CONNECTIONS and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertEqual(len(server._workers), foldserve._CONNECTIONS - 1)
            self.assertEqual(fetch(url, method="HEAD")[0], 200)
            # Exactly one download was given up. The others still deliver every byte.
            bodies = [self.remainder(conn) for conn in waiting]
            self.assertEqual(sum(body == payload for body in bodies), foldserve._CONNECTIONS - 1)
            dropped, = (body for body in bodies if body != payload)
            self.assertLess(len(dropped), len(payload))
            self.assertTrue(payload.startswith(dropped))

    def test_moving_connections_are_not_cut_by_a_burst(self):
        import foldserve
        for name in ("burst.mp4.fram", "burst.mp4.frx"):
            url = self.fixture(name).start()

            def client(seed, url=url):
                rng = random.Random(seed)
                for _ in range(10):
                    start = rng.randrange(len(self.data))
                    stop = min(len(self.data), start + rng.randrange(1, 300000))
                    code, _, body = fetch(url, headers={"Range": f"bytes={start}-{stop - 1}"})
                    if (code, body) != (206, self.data[start:stop]):
                        return f"{code} for {start}-{stop} with {len(body)} bytes"

            # More clients than slots. A transfer may only be cut after a long
            # standstill, which a busy test machine must not be mistaken for.
            with self.subTest(name=name), patch.object(foldserve, "_IDLE", 5.0), \
                    ThreadPoolExecutor(12) as pool:
                self.assertEqual(list(pool.map(client, range(12))), [None] * 12)

    def test_reject_plain_file(self):
        self.source.write_bytes(self.data)
        with self.assertRaises(ValueError):
            with LocalFile(self.source):
                self.fail("Only FoldRAM files may be served")


if __name__ == "__main__":
    unittest.main()
