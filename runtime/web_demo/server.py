"""Local Gboard-style handwriting demo server (C++17 NEON or PyTorch V3) + Real-Human Eval Recorder.

Usage:
    # C++17 NEON runtime (.shw):
    python3 -m runtime.web_demo.server --shw outputs/colab_v2_mhsa_h192.shw --port 8765

    # PyTorch V3 Visual CRNN checkpoint (.pt):
    python3 -m runtime.web_demo.server --v3-ckpt checkpoints/v3_proto_3ch/best_v3.pt --port 8765
"""

from __future__ import annotations

import argparse
import ctypes
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DEMO_DIR = Path(__file__).resolve().parent


def _find_shared_lib() -> Path:
    build_dir = Path("runtime/cpp/build")
    for name in ("libsumire_handwrite_c.dylib", "libsumire_handwrite_c.so"):
        cand = build_dir / name
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        "C++ shared library not found. Build it first:\n"
        "  cd runtime/cpp && cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j4"
    )


class NativeHandwriteBridge:
    backend_label = "C++17 NEON"

    def __init__(self, shw_path: Path, shlm_path: Path | None = None) -> None:
        lib_path = _find_shared_lib()
        self.lib = ctypes.CDLL(str(lib_path))
        self.lib.shw_engine_create.argtypes = [ctypes.c_char_p]
        self.lib.shw_engine_create.restype = ctypes.c_void_p
        self.lib.shw_engine_load_lm.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self.lib.shw_engine_load_lm.restype = ctypes.c_int
        self.lib.shw_engine_destroy.argtypes = [ctypes.c_void_p]
        self.lib.shw_engine_destroy.restype = None
        self.lib.shw_engine_recognize.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
        ]
        self.lib.shw_engine_recognize.restype = ctypes.c_int

        self.handle = self.lib.shw_engine_create(str(shw_path).encode("utf-8"))
        if not self.handle:
            raise RuntimeError(f"Failed to load SHW model: {shw_path}")
        self.shw_path = shw_path
        self.shlm_loaded = False
        if shlm_path is not None and shlm_path.is_file():
            self.shlm_loaded = bool(
                self.lib.shw_engine_load_lm(self.handle, str(shlm_path).encode("utf-8"))
            )

    def recognize(
        self,
        strokes: list[list[list[float]]],
        stroke_times_ms: list[list[float]] | None = None,
        top_k: int = 8,
    ) -> tuple[list[dict], float]:
        packed: list[float] = []
        for sid, st in enumerate(strokes):
            for pt in st:
                packed.extend([float(pt[0]), float(pt[1]), float(sid)])
        if not packed:
            return [], 0.0

        n_pts = len(packed) // 3
        arr = (ctypes.c_float * len(packed))(*packed)
        buf = ctypes.create_string_buffer(16384)

        t0 = time.perf_counter()
        n_bytes = self.lib.shw_engine_recognize(self.handle, arr, n_pts, top_k, buf, len(buf))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if n_bytes <= 0:
            return [], elapsed_ms
        raw = buf.raw[:n_bytes].decode("utf-8", errors="replace")
        cands = []
        for line in raw.splitlines():
            if "\t" in line:
                text, sc = line.rsplit("\t", 1)
                cands.append({"text": text, "score": round(float(sc), 3)})
        return cands, round(elapsed_ms, 2)

    def close(self) -> None:
        if self.handle:
            self.lib.shw_engine_destroy(self.handle)
            self.handle = None


class PyTorchV3Bridge:
    backend_label = "V3 Visual CRNN (PyTorch)"

    def __init__(self, ckpt_path: Path) -> None:
        import numpy as np
        from training.unstack_v3 import V3HandwriteRecognizer

        self._np = np
        self.engine = V3HandwriteRecognizer(ckpt_path)

    def recognize(
        self,
        strokes: list[list[list[float]]],
        stroke_times_ms: list[list[float]] | None = None,
        top_k: int = 8,
    ) -> tuple[list[dict], float]:
        np = self._np
        arrs = [np.asarray(st, dtype=np.float32) for st in strokes if len(st) >= 1]
        if not arrs:
            return [], 0.0
        times = None
        if stroke_times_ms and len(stroke_times_ms) == len(arrs):
            times = [(float(t[0]), float(t[1])) for t in stroke_times_ms]
        t0 = time.perf_counter()
        cands = self.engine.recognize(arrs, stroke_times_ms=times, top_k=top_k, enable_unstack=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        out = [{"text": c.text, "score": round(float(c.score), 3)} for c in cands]
        return out, round(elapsed_ms, 2)

    def close(self) -> None:
        pass


class PyTorchV4Bridge:
    backend_label = "V4 Dual-Head 2D+CTC (PyTorch)"

    def __init__(self, ckpt_path: Path, shlm_path: Path | None = None) -> None:
        import numpy as np
        from training.infer_v4 import V4HandwriteRecognizer

        self._np = np
        self.engine = V4HandwriteRecognizer(ckpt_path, shlm_path=shlm_path)
        if self.engine.lm is not None:
            self.backend_label = "V4 Dual-Head + SHLM v2"

    def recognize(
        self,
        strokes: list[list[list[float]]],
        stroke_times_ms: list[list[float]] | None = None,
        top_k: int = 8,
    ) -> tuple[list[dict], float]:
        np = self._np
        arrs = [np.asarray(st, dtype=np.float32) for st in strokes if len(st) >= 1]
        if not arrs:
            return [], 0.0
        times = None
        if stroke_times_ms and len(stroke_times_ms) == len(arrs):
            times = [(float(t[0]), float(t[1])) for t in stroke_times_ms]
        t0 = time.perf_counter()
        cands = self.engine.recognize(arrs, stroke_times_ms=times, top_k=top_k, enable_unstack=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        out = [{"text": c.text, "score": round(float(c.score), 3)} for c in cands]
        return out, round(elapsed_ms, 2)

    def close(self) -> None:
        pass


def _count_eval_samples(eval_path: Path) -> int:
    if not eval_path.is_file():
        return 0
    return sum(1 for ln in eval_path.read_text(encoding="utf-8").splitlines() if ln.strip())


def serve(
    shw_path: Path | None = None,
    shlm_path: Path | None = None,
    v3_ckpt: Path | None = None,
    v4_ckpt: Path | None = None,
    eval_path: Path = Path("data/real_eval/samples.jsonl"),
    host: str = "127.0.0.1",
    port: int = 8765,
) -> None:
    if v4_ckpt is not None:
        bridge = PyTorchV4Bridge(v4_ckpt, shlm_path=shlm_path)
        model_desc = str(v4_ckpt)
    elif v3_ckpt is not None:
        bridge = PyTorchV3Bridge(v3_ckpt)
        model_desc = str(v3_ckpt)
    else:
        assert shw_path is not None
        bridge = NativeHandwriteBridge(shw_path, shlm_path=shlm_path)
        model_desc = str(shw_path)

    index_html = (DEMO_DIR / "index.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            sys.stderr.write(f"[WebDemo] {fmt % args}\n")

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(index_html)
                return
            if self.path == "/api/info":
                payload = json.dumps(
                    {
                        "backend": bridge.backend_label,
                        "model": model_desc,
                        "eval_count": _count_eval_samples(eval_path),
                    },
                    ensure_ascii=False,
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.end_headers()
                self.wfile.write(payload)
                return
            self.send_error(404)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))

            if self.path == "/api/recognize":
                strokes = body.get("strokes", [])
                stroke_times = body.get("stroke_times_ms")
                top_k = int(body.get("top_k", 8))
                cands, ms = bridge.recognize(strokes, stroke_times_ms=stroke_times, top_k=top_k)
                resp = json.dumps(
                    {"candidates": cands, "latency_ms": ms, "backend": bridge.backend_label},
                    ensure_ascii=False,
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.end_headers()
                self.wfile.write(resp)
                return

            if self.path == "/api/save_sample":
                label = str(body.get("label", "")).strip()
                strokes = body.get("strokes", [])
                stroke_times = body.get("stroke_times_ms", [])
                mode = str(body.get("mode", "single"))
                if not label or not strokes:
                    self.send_response(400)
                    self.end_headers()
                    self.wfile.write(b'{"error":"label and strokes required"}')
                    return
                eval_path.parent.mkdir(parents=True, exist_ok=True)
                rec = {
                    "label": label,
                    "mode": mode,
                    "strokes": strokes,
                    "stroke_times_ms": stroke_times,
                    "saved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
                with eval_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                cnt = _count_eval_samples(eval_path)
                resp = json.dumps({"ok": True, "eval_count": cnt}, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.end_headers()
                self.wfile.write(resp)
                return

            self.send_error(404)

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"Sumire HandWrite Demo running at http://{host}:{port} ({bridge.backend_label}: {model_desc})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        bridge.close()
        server.server_close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Run Sumire HandWrite local Web demo")
    p.add_argument("--shw", type=Path, default=Path("outputs/colab_v2_mhsa_h192.shw"))
    p.add_argument("--shlm", type=Path, default=None)
    p.add_argument("--v3-ckpt", type=Path, default=None)
    p.add_argument("--v4-ckpt", type=Path, default=None)
    p.add_argument("--eval-path", type=Path, default=Path("data/real_eval/samples.jsonl"))
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()
    serve(
        shw_path=args.shw,
        shlm_path=args.shlm,
        v3_ckpt=args.v3_ckpt,
        v4_ckpt=args.v4_ckpt,
        eval_path=args.eval_path,
        host=args.host,
        port=args.port,
    )
