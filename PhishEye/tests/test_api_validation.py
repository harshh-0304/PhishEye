"""Pure-stdlib unit and HTTP validation tests for PhishEye API request guards."""

from dataclasses import dataclass
from http.server import HTTPServer
import http.client
import json
import threading
import unittest

from phisheye.api import MAX_BATCH_URLS, MAX_BODY_BYTES, PhishEyeAPIHandler, parse_content_length


@dataclass
class _StubScanResult:
    url: str
    is_phishing: bool = False

    def to_dict(self):
        return {
            "url": self.url,
            "is_phishing": self.is_phishing,
            "verdict": "Phishing Detected" if self.is_phishing else "Safe Domain",
        }


class _StubDetector:
    model = object()
    feature_names = ["url_length", "has_ip"]

    def predict(self, url: str) -> _StubScanResult:
        return _StubScanResult(url=url, is_phishing=("phish" in url.lower()))


class TestParseContentLength(unittest.TestCase):
    def test_rejects_missing_empty_invalid_and_negative_headers(self):
        for raw in (None, "", "   ", "0"):
            length, err = parse_content_length(raw)
            self.assertIsNone(length)
            self.assertEqual(err[0], 400)

        for raw in ("abc", "-5", "12.3"):
            length, err = parse_content_length(raw)
            self.assertIsNone(length)
            self.assertEqual(err[0], 400)

    def test_rejects_oversized_payload_with_413(self):
        length, err = parse_content_length(str(MAX_BODY_BYTES + 1))
        self.assertIsNone(length)
        self.assertEqual(err[0], 413)

    def test_accepts_valid_length(self):
        length, err = parse_content_length("256")
        self.assertEqual(length, 256)
        self.assertIsNone(err)


class TestPhishEyeAPIValidation(unittest.TestCase):
    server: HTTPServer
    server_thread: threading.Thread
    port: int
    _orig_detector = None

    @classmethod
    def setUpClass(cls):
        cls._orig_detector = PhishEyeAPIHandler.detector
        PhishEyeAPIHandler.detector = _StubDetector()
        cls.server = HTTPServer(("127.0.0.1", 0), PhishEyeAPIHandler)
        cls.port = cls.server.server_address[1]
        cls.server_thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.server_thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        PhishEyeAPIHandler.detector = cls._orig_detector

    def _post(self, path: str, body: bytes, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            conn.request("POST", path, body=body, headers=headers or {})
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw)
        finally:
            conn.close()

    def test_invalid_content_length_returns_400(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            conn.putrequest("POST", "/api/v1/scan")
            conn.putheader("Content-Length", "not-an-int")
            conn.endheaders()
            resp = conn.getresponse()
            body = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(resp.status, 400)
            self.assertIn("Invalid Content-Length", body["error"])
        finally:
            conn.close()

    def test_oversized_content_length_returns_413(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            conn.putrequest("POST", "/api/v1/scan")
            conn.putheader("Content-Length", str(MAX_BODY_BYTES + 10))
            conn.endheaders()
            resp = conn.getresponse()
            body = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(resp.status, 413)
            self.assertIn("exceeds", body["error"])
        finally:
            conn.close()

    def test_non_object_json_rejected_with_400(self):
        payload = json.dumps(["https://example.com"]).encode("utf-8")
        status, body = self._post(
            "/api/v1/scan",
            payload,
            {"Content-Type": "application/json", "Content-Length": str(len(payload))},
        )
        self.assertEqual(status, 400)
        self.assertIn("object", body["error"])

    def test_batch_scan_reports_truncation_and_skipped_invalid(self):
        urls = ["https://example.com", "", 123] + [
            f"https://site{i}.example.com" for i in range(MAX_BATCH_URLS + 5)
        ]
        payload = json.dumps({"urls": urls}).encode("utf-8")
        status, body = self._post(
            "/api/v1/batch-scan",
            payload,
            {"Content-Type": "application/json", "Content-Length": str(len(payload))},
        )
        self.assertEqual(status, 200)
        self.assertTrue(body["truncated"])
        self.assertEqual(body["requested_count"], len(urls))
        self.assertEqual(body["skipped_invalid"], 2)
        self.assertEqual(body["total"], MAX_BATCH_URLS - 2)


if __name__ == "__main__":
    unittest.main()
