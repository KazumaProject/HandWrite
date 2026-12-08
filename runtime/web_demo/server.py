"""Local Gboard-style handwriting demo server powered by the compiled C++17 NEON runtime.

Usage:
    python3 -m runtime.web_demo.server --shw outputs/sumire_handwrite_v1.shw --port 8765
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
            raise RuntimeError(f"Failed to load SHW1 model: {shw_path}")
        self.shw_path = shw_path
        self.shlm_loaded = False
        if shlm_path is not None and shlm_path.is_file():
            self.shlm_loaded = bool(
                self.lib.shw_engine_load_lm(self.handle, str(shlm_path).encode("utf-8"))
            )

    def recognize(self, strokes: list[list[list[float]]], top_k: int = 8) -> tuple[list[dict], float]:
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


def serve(shw_path: Path, shlm_path: Path | None = None, host: str = "127.0.0.1", port: int = 8765) -> None:
    bridge = NativeHandwriteBridge(shw_path, shlm_path=shlm_path)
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
            self.send_error(404)

        def do_POST(self) -> None:
            if self.path != "/api/recognize":
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            strokes = body.get("strokes", [])
            top_k = int(body.get("top_k", 8))
            cands, ms = bridge.recognize(strokes, top_k=top_k)
            resp = json.dumps({"candidates": cands, "latency_ms": ms}, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(resp)

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"Sumire HandWrite Demo running at http://{host}:{port} (model={shw_path})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        bridge.close()
        server.server_close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Run Sumire HandWrite local Web demo")
    p.add_argument("--shw", type=Path, default=Path("outputs/smoke_mps.shw"))
    p.add_argument("--shlm", type=Path, default=None)
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()
    serve(args.shw, shlm_path=args.shlm, host=args.host, port=args.port)
