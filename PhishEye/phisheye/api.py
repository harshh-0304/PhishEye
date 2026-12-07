from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import threading
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple
from urllib.parse import urlparse

from . import __version__
from .entropy import analyze_domain_entropy
from .homograph import analyze_homograph
from .security import is_defanged, refang_url
from .tld_intel import evaluate_tld_reputation
from .typosquat import check_typosquatting

if TYPE_CHECKING:
    from .detector import PhishEyeDetector

logger = logging.getLogger("phisheye.api")

MAX_BODY_BYTES = 1024 * 1024
MAX_BATCH_URLS = 100


def parse_content_length(
    raw_header: Optional[str],
    max_bytes: int = MAX_BODY_BYTES,
) -> Tuple[Optional[int], Optional[Tuple[int, str]]]:
    if raw_header is None or not raw_header.strip():
        return None, (400, "Empty request body")

    try:
        length = int(raw_header.strip())
    except ValueError:
        return None, (400, "Invalid Content-Length header")

    if length < 0:
        return None, (400, "Invalid Content-Length header")
    if length == 0:
        return None, (400, "Empty request body")
    if length > max_bytes:
        return None, (413, f"Request payload exceeds {max_bytes} byte limit")

    return length, None


class PhishEyeHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class PhishEyeAPIHandler(BaseHTTPRequestHandler):

    detector: Optional["PhishEyeDetector"] = None
    _detector_lock = threading.Lock()

    @classmethod
    def get_detector(cls) -> "PhishEyeDetector":
        if cls.detector is None:
            with cls._detector_lock:
                if cls.detector is None:
                    from .detector import PhishEyeDetector
                    cls.detector = PhishEyeDetector()
        return cls.detector

    def _send_json(self, status_code: int, data: Dict[str, Any]):
        body = json.dumps(data, indent=2).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed_path = urlparse(self.path).path

        try:
            if parsed_path in ("/health", "/api/v1/health"):
                detector = self.get_detector()
                self._send_json(200, {
                    "status": "healthy",
                    "service": "PhishEye Threat Intelligence API",
                    "version": __version__,
                    "model_loaded": detector.model is not None,
                    "feature_count": len(detector.feature_names)
                })
            elif parsed_path in ("/features", "/api/v1/features"):
                detector = self.get_detector()
                self._send_json(200, {
                    "feature_count": len(detector.feature_names),
                    "features": detector.feature_names
                })
            else:
                self._send_json(404, {"error": "Endpoint not found", "path": parsed_path})
        except Exception:
            logger.exception("Unhandled error during GET %s", parsed_path)
            self._send_json(500, {"error": "Internal analysis error"})

    def do_POST(self):
        parsed_path = urlparse(self.path).path

        content_length, length_err = parse_content_length(self.headers.get("Content-Length"))
        if length_err is not None:
            status_code, message = length_err
            self._send_json(status_code, {"error": message})
            return

        try:
            raw_body = self.rfile.read(content_length)
            payload = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(400, {"error": "Invalid JSON payload"})
            return

        if not isinstance(payload, dict):
            self._send_json(400, {"error": "JSON payload must be an object"})
            return

        try:
            detector = self.get_detector()

            if parsed_path in ("/scan", "/api/v1/scan"):
                target_url = payload.get("url")
                if not target_url or not isinstance(target_url, str) or not target_url.strip():
                    self._send_json(400, {"error": "Missing required 'url' string parameter"})
                    return

                active_url = refang_url(target_url) if is_defanged(target_url) else target_url
                if not active_url:
                    self._send_json(400, {"error": "Invalid 'url' parameter"})
                    return

                scan = detector.predict(active_url)

                response_data = scan.to_dict()
                response_data["homograph"] = analyze_homograph(active_url).to_dict()
                response_data["typosquat"] = check_typosquatting(active_url).to_dict()
                response_data["entropy"] = analyze_domain_entropy(active_url).to_dict()
                response_data["tld"] = evaluate_tld_reputation(active_url).to_dict()

                self._send_json(200, response_data)

            elif parsed_path in ("/batch-scan", "/api/v1/batch-scan"):
                urls = payload.get("urls")
                if not urls or not isinstance(urls, list):
                    self._send_json(400, {"error": "Missing required 'urls' list parameter"})
                    return

                results = []
                skipped_invalid = 0
                truncated = len(urls) > MAX_BATCH_URLS
                for u in urls[:MAX_BATCH_URLS]:
                    if not isinstance(u, str) or not u.strip():
                        skipped_invalid += 1
                        continue
                    active_url = refang_url(u) if is_defanged(u) else u
                    if not active_url:
                        skipped_invalid += 1
                        continue
                    try:
                        scan = detector.predict(active_url)
                    except ValueError:
                        skipped_invalid += 1
                        continue
                    results.append(scan.to_dict())

                self._send_json(200, {
                    "total": len(results),
                    "requested_count": len(urls),
                    "truncated": truncated,
                    "skipped_invalid": skipped_invalid,
                    "phishing_count": sum(1 for r in results if r["is_phishing"]),
                    "safe_count": sum(1 for r in results if not r["is_phishing"]),
                    "results": results,
                })
            else:
                self._send_json(404, {"error": "Endpoint not found", "path": parsed_path})
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})
        except Exception:
            logger.exception("Unhandled error during POST %s", parsed_path)
            self._send_json(500, {"error": "Internal analysis error"})

    def log_message(self, format, *args):
        logger.info("%s - - [%s] %s", self.client_address[0], self.log_date_time_string(), format % args)


def run_api_server(host: str = "127.0.0.1", port: int = 8000):
    server_address = (host, port)
    httpd = PhishEyeHTTPServer(server_address, PhishEyeAPIHandler)
    print(f"PhishEye Threat Intelligence API serving at http://{host}:{port}/api/v1/health")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down API server...")
        httpd.server_close()
