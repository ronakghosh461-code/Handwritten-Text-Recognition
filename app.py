"""Lightweight local API server & static file host for the InkRead web app."""

from __future__ import annotations

import base64
import io
import json
import random
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Timer
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from src.config import DATASET_CONFIGS, OUTPUTS_DIR, ROOT_DIR, SEED
from src.dataset import SyntheticHandwritingSeqDataset, load_raw_arrays
from src.predict import HandwritingPredictor

WEB_DIR = ROOT_DIR / "web"

CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
}


def _arr_to_png_b64(arr: np.ndarray) -> str:
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _rgb_to_png_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class AppState:
    """Lazy cache of predictor and unseen test-split samples for one-click demos."""

    def __init__(self) -> None:
        self.predictor = HandwritingPredictor()
        self._test_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._seq_gen: SyntheticHandwritingSeqDataset | None = None
        self._rng = random.Random(SEED)

    def _get_test_split(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        if name not in self._test_cache:
            _, _, x_te, y_te = load_raw_arrays(name)
            self._test_cache[name] = (x_te, y_te)
        return self._test_cache[name]

    def get_sample(self, kind: str) -> dict[str, Any]:
        if kind == "mnist_digit":
            x_te, y_te = self._get_test_split("mnist")
            idx = self._rng.randrange(len(x_te))
            paper = 255 - x_te[idx]
            return {"image_b64": _arr_to_png_b64(paper), "gt": str(int(y_te[idx])), "recommended_mode": "mnist"}

        if kind == "emnist_char":
            x_te, y_te = self._get_test_split("emnist_balanced")
            labels = DATASET_CONFIGS["emnist_balanced"]["labels"]
            idx = self._rng.randrange(len(x_te))
            paper = 255 - x_te[idx]
            return {"image_b64": _arr_to_png_b64(paper), "gt": labels[int(y_te[idx])], "recommended_mode": "emnist_balanced"}

        if self._seq_gen is None:
            x_te, y_te = self._get_test_split("emnist_byclass")
            labels = DATASET_CONFIGS["emnist_byclass"]["labels"]
            self._seq_gen = SyntheticHandwritingSeqDataset(
                x_te, y_te, labels=labels, num_samples=100, seed=SEED + 999, augment=False
            )

        phrase_map = {
            "word_hello": "Hello World",
            "word_task": "Task 3 AI",
            "word_digits": "2026",
        }
        phrase = phrase_map.get(kind, "Hello World")
        strip = self._seq_gen.render_text_strip(phrase, seed_override=self._rng.randrange(1_000_000))
        paper = (255.0 - strip * 240.0).clip(0, 255).astype(np.uint8)
        mode = "segmented_mnist" if kind == "word_digits" else "crnn"
        return {"image_b64": _arr_to_png_b64(paper), "gt": phrase, "recommended_mode": mode}


STATE = AppState()


class RequestHandler(BaseHTTPRequestHandler):
    """Serves static web/ assets and JSON inference endpoints."""

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def _send_static(self, rel_path: str) -> None:
        target = (WEB_DIR / rel_path.lstrip("/")).resolve()
        if not target.is_file() or WEB_DIR.resolve() not in target.parents:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        body = target.read_bytes()
        ctype = CONTENT_TYPES.get(target.suffix.lower(), "application/octet-stream")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/":
            self._send_static("index.html")
            return
        if path in ("/styles.css", "/app.js"):
            self._send_static(path)
            return

        if path == "/api/sample":
            kind = "word_hello"
            if "kind=" in self.path:
                kind = self.path.split("kind=", 1)[1].split("&", 1)[0]
            try:
                self._send_json(STATE.get_sample(kind))
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)
            return

        if path == "/api/metrics":
            summary_path = OUTPUTS_DIR / "metrics_summary.json"
            if summary_path.exists():
                self._send_json(json.loads(summary_path.read_text(encoding="utf-8")))
            else:
                self._send_json({"models": []})
            return

        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        if self.path != "/api/predict":
            self.send_error(HTTPStatus.NOT_FOUND)
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            body = json.loads(raw.decode("utf-8"))
            b64_str = body["image_b64"]
            if "," in b64_str:
                b64_str = b64_str.split(",", 1)[1]
            img = Image.open(io.BytesIO(base64.b64decode(b64_str)))
            mode = body.get("mode", "crnn")
            deskew = bool(body.get("deskew", True))

            if mode in ("mnist", "emnist_balanced", "emnist_byclass"):
                res = STATE.predictor.predict_single_char(img, model_key=mode, deskew=deskew)
                payload = {
                    "mode": res["mode"],
                    "prediction": res["prediction"],
                    "confidence": res["confidence"],
                    "top_k": res["top_k"],
                    "empty": res["empty"],
                    "preview_b64": _arr_to_png_b64(res["patch_28x28"]),
                }
            elif mode in ("segmented_mnist", "segmented_emnist"):
                base_key = "mnist" if mode == "segmented_mnist" else "emnist_balanced"
                res = STATE.predictor.predict_segmented_text(img, model_key=base_key, deskew=deskew)
                mask_rgb = Image.fromarray(res["binary_mask"]).convert("RGB")
                draw = ImageDraw.Draw(mask_rgb)
                box_w = max(2, int(round(max(mask_rgb.size) / 260)))
                chars_out = []
                for c in res["chars"]:
                    x, y, w, h = c["bbox"]
                    draw.rectangle([x, y, x + w, y + h], outline=(56, 189, 248), width=box_w)
                    chars_out.append({
                        "char": c["char"],
                        "confidence": c["confidence"],
                        "bbox": c["bbox"],
                        "patch_b64": _arr_to_png_b64(c["patch_28x28"]),
                    })
                # Crop preview tightly around detected characters so bounding boxes are clearly visible
                if res["chars"]:
                    pad = 16
                    x0 = max(0, min(c["bbox"][0] for c in res["chars"]) - pad)
                    y0 = max(0, min(c["bbox"][1] for c in res["chars"]) - pad)
                    x1 = min(mask_rgb.width, max(c["bbox"][0] + c["bbox"][2] for c in res["chars"]) + pad)
                    y1 = min(mask_rgb.height, max(c["bbox"][1] + c["bbox"][3] for c in res["chars"]) + pad)
                    preview_img = mask_rgb.crop((x0, y0, x1, y1))
                else:
                    preview_img = mask_rgb
                payload = {
                    "mode": res["mode"],
                    "text": res["text"],
                    "confidence": res["confidence"],
                    "empty": res["empty"],
                    "chars": chars_out,
                    "preview_b64": _rgb_to_png_b64(preview_img),
                }
            else:
                res = STATE.predictor.predict_crnn_sequence(img)
                payload = {
                    "mode": res["mode"],
                    "text": res["text"],
                    "confidence": res["confidence"],
                    "empty": res["empty"],
                    "lines": res["lines"],
                    "preview_b64": _arr_to_png_b64(res["strip_preview"]),
                }
            self._send_json(payload)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=500)


def main(host: str = "127.0.0.1", port: int = 7861, open_browser: bool = True) -> None:
    server = ThreadingHTTPServer((host, port), RequestHandler)
    url = f"http://{host}:{port}"
    print(f"InkRead Handwriting Studio running at {url}")
    if open_browser:
        Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
        server.server_close()


if __name__ == "__main__":
    main()
