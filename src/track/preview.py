"""Live view of a tracking / calibration run in a browser (track_run / aim_calib --preview PORT).

The run's camera cannot be opened by a second program, so this is the only way to watch a run: the vision
thread hands each frame and what it found to offer() (no copy: frames are read-only), and a separate
thread draws and JPEG-encodes the newest one at most `fps` times a second. An HTTP server on 127.0.0.1
only (not the network; VS Code's port forwarding brings it to the laptop) streams them as MJPEG:
http://localhost:PORT. Display only: nothing here feeds back into detection, control or the gate. The
image is brightened by `gain` for the eye (2 ms exposure frames are dark); the logs keep the raw values.

Drawn: ball (green circle, the detector's diameter), Kalman estimate (yellow cross), laser spot (red
circle), spot search window (cyan circle, unless it is the whole frame), where the aim map puts the
current command (magenta x), and a text line: laser ON / OFF with the gate's reasons, the policy's
point, the command angles, the run time.
"""

from __future__ import annotations

import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional

import cv2
import numpy as np

GREEN, YELLOW, RED, CYAN, MAGENTA, WHITE, GREY = ((0, 255, 0), (0, 255, 255), (0, 0, 255), (255, 255, 0),
                                                  (255, 0, 255), (255, 255, 255), (160, 160, 160))


def _p(x, y):
    return int(round(x)), int(round(y))


def annotate(img: np.ndarray, ov: dict, gain: float = 1.0) -> np.ndarray:
    """A brightened copy of img with the overlay drawn in the image's own pixel coordinates."""
    out = cv2.convertScaleAbs(img, alpha=gain) if gain != 1.0 else img.copy()
    h, w = out.shape[:2]
    roi = ov.get("roi")
    if roi is not None and roi[1] < max(h, w):
        cv2.circle(out, _p(*roi[0]), int(roi[1]), CYAN, 1)
    if ov.get("cmd_px") is not None:
        cv2.drawMarker(out, _p(*ov["cmd_px"]), MAGENTA, cv2.MARKER_TILTED_CROSS, 18, 2)
    if ov.get("ball") is not None:
        u, v, d = ov["ball"]
        cv2.circle(out, _p(u, v), max(2, int(round(d / 2))), GREEN, 2)
    if ov.get("kf") is not None:
        cv2.drawMarker(out, _p(*ov["kf"]), YELLOW, cv2.MARKER_CROSS, 16, 2)
    if ov.get("spot") is not None:
        cv2.circle(out, _p(*ov["spot"][:2]), 10, RED, 2)
    on = bool(ov.get("laser_on"))
    reasons = "" if on else ", ".join(ov.get("reasons") or ())
    cmd = ov.get("cmd_deg")
    text = (f"laser {'ON' if on else 'OFF'}{('  (' + reasons + ')') if reasons else ''}   {ov.get('src') or ''}   "
            + (f"pan {cmd[0]:+.1f} tilt {cmd[1]:+.1f} deg   " if cmd is not None else "")
            + (f"t {ov['t']:.1f} s" if ov.get("t") is not None else ""))
    cv2.rectangle(out, (0, h - 34), (w, h), (0, 0, 0), -1)
    cv2.putText(out, text, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, RED if on else WHITE, 2)
    return out


class Preview:
    def __init__(self, port: int, fps: float = 10.0, gain: float = 4.0, width: int = 960) -> None:
        if not (1024 <= int(port) <= 65535):
            raise ValueError(f"preview port {port!r} must be 1024..65535")
        if not (0 < fps <= 30 and 0 < gain <= 16 and 160 <= width <= 1920):
            raise ValueError(f"preview fps {fps!r} (0..30], gain {gain!r} (0..16], width {width!r} 160..1920")
        self.port, self.fps, self.gain, self.width = int(port), float(fps), float(gain), int(width)
        self._lock = threading.Lock()
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._latest: Optional[tuple] = None
        self._seen = 0
        self._offered = 0
        self._jpg: Optional[bytes] = None
        self._n = 0
        self._encode_ms: list = []
        self._clients = 0
        prev = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path == "/":
                    body = (b'<html><body style="margin:0;background:#111">'
                            b'<img src="/stream" style="width:100%"></body></html>')
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path != "/stream":
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                prev._clients += 1
                seen = -1
                try:
                    while not prev._stop.is_set():
                        with prev._cond:
                            prev._cond.wait_for(lambda: prev._n != seen or prev._stop.is_set(), timeout=1.0)
                            jpg, seen = prev._jpg, prev._n
                        if jpg is None or prev._stop.is_set():
                            continue
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self._srv = ThreadingHTTPServer(("127.0.0.1", self.port), Handler)     # OSError if the port is taken
        self._srv.daemon_threads = True
        self._threads = [threading.Thread(target=self._srv.serve_forever, kwargs={"poll_interval": 0.2},
                                          name="preview-http", daemon=True),
                         threading.Thread(target=self._encode_loop, name="preview-encode", daemon=True)]
        for t in self._threads:
            t.start()

    def settings(self) -> dict:
        return {"port": self.port, "url": f"http://localhost:{self.port}", "fps": self.fps, "gain": self.gain,
                "width": self.width, "bind": "127.0.0.1"}

    def offer(self, img: np.ndarray, overlay: dict) -> None:
        """Called by the vision thread: keep a reference to the newest frame and its overlay. Never blocks
        on drawing or encoding."""
        with self._lock:
            self._latest = (img, overlay)
            self._offered += 1

    def _encode_loop(self) -> None:
        period = 1.0 / self.fps
        while not self._stop.wait(period):
            with self._lock:
                item, n = self._latest, self._offered
            if item is None or n == self._seen:
                continue
            self._seen = n
            t0 = time.perf_counter()
            img = annotate(item[0], item[1], self.gain)
            h, w = img.shape[:2]
            if w > self.width:
                img = cv2.resize(img, (self.width, round(h * self.width / w)), interpolation=cv2.INTER_AREA)
            ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])
            self._encode_ms.append((time.perf_counter() - t0) * 1e3)
            if ok:
                with self._cond:
                    self._jpg, self._n = jpg.tobytes(), self._n + 1
                    self._cond.notify_all()

    def close(self) -> dict:
        """Stop serving; return what the preview did (for the run summary)."""
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        self._srv.shutdown()
        self._srv.server_close()
        for t in self._threads:
            t.join(timeout=2.0)
        e = self._encode_ms
        return {**self.settings(), "offered": self._offered, "encoded": len(e), "clients": self._clients,
                "encode_ms_mean": float(np.mean(e)) if e else None, "encode_ms_max": float(np.max(e)) if e else None}
