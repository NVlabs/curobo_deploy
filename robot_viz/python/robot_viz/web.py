# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Single-client browser transport for a server-rendered :mod:`robot_viz` view."""

from __future__ import annotations

import json
import math
import queue
import socket
import struct
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

_INDEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>Viz</title>
  <style>
    html, body { margin: 0; width: 100%; height: 100%; overflow: hidden;
      background: #111318; color: #e7e9ee; font-family: system-ui, sans-serif; }
    main { width: 100%; height: 100%; display: grid; place-items: center; }
    canvas { display: block; max-width: 100vw; max-height: 100vh; width: auto;
      height: auto; user-select: none; touch-action: none; cursor: default; }
    #status { position: fixed; right: 10px; bottom: 8px; padding: 4px 7px;
      border-radius: 4px; background: rgba(0,0,0,.62); font-size: 12px; }
  </style>
</head>
<body>
  <main><canvas id="view" width="1280" height="720"></canvas></main>
  <div id="status">connecting</div>
  <script>
    const view = document.getElementById("view");
    const status = document.getElementById("status");
    let sequence = 0;
    let pendingMove = null;
    let pendingEvents = [];
    let eventRequestInFlight = false;
    let flushScheduled = false;

    function position(event) {
      const rect = view.getBoundingClientRect();
      const width = view.width || rect.width;
      const height = view.height || rect.height;
      return {
        x: Math.max(0, Math.min(width - 1,
          Math.round((event.clientX - rect.left) * width / rect.width))),
        y: Math.max(0, Math.min(height - 1,
          Math.round((event.clientY - rect.top) * height / rect.height)))
      };
    }

    function scheduleFlush() {
      if (flushScheduled) return;
      flushScheduled = true;
      requestAnimationFrame(flushEvents);
    }

    function send(payload) {
      payload.sequence = sequence++;
      payload.client_time_ms = performance.timeOrigin + performance.now();
      if (payload.type === "mousemove") {
        pendingMove = payload;
      } else {
        if (pendingMove !== null) {
          pendingEvents.push(pendingMove);
          pendingMove = null;
        }
        pendingEvents.push(payload);
      }
      scheduleFlush();
    }

    async function flushEvents() {
      flushScheduled = false;
      if (eventRequestInFlight) return;
      if (pendingMove !== null) {
        pendingEvents.push(pendingMove);
        pendingMove = null;
      }
      if (pendingEvents.length === 0) return;
      const batch = pendingEvents.splice(0, 64);
      eventRequestInFlight = true;
      try {
        const response = await fetch("/event", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify(batch),
          cache: "no-store"
        });
        if (!response.ok) throw new Error(`event HTTP ${response.status}`);
      } catch (error) {
        pendingEvents = batch.concat(pendingEvents);
        status.textContent = error.message;
      } finally {
        eventRequestInFlight = false;
        if (pendingMove !== null || pendingEvents.length !== 0) scheduleFlush();
      }
    }

    view.addEventListener("contextmenu", event => event.preventDefault());
    view.addEventListener("pointermove", event => {
      send({type: "mousemove", ...position(event)});
    });
    view.addEventListener("pointerdown", event => {
      event.preventDefault();
      view.setPointerCapture(event.pointerId);
      send({type: "mousedown", button: event.button, ...position(event)});
    });
    view.addEventListener("pointerup", event => {
      event.preventDefault();
      send({type: "mouseup", button: event.button, ...position(event)});
      if (view.hasPointerCapture(event.pointerId)) view.releasePointerCapture(event.pointerId);
    });
    view.addEventListener("pointercancel", event => {
      send({type: "mouseup", button: event.button, ...position(event)});
    });
    view.addEventListener("wheel", event => {
      event.preventDefault();
      send({type: "wheel", direction: event.deltaY < 0 ? 1 : -1, ...position(event)});
    }, {passive: false});
    window.addEventListener("keydown", event => {
      if (event.repeat) return;
      const key = event.key === "Escape" ? 27 :
        (event.key.length === 1 ? event.key.charCodeAt(0) : null);
      if (key !== null && key <= 255) send({type: "keydown", key});
    });
    window.addEventListener("keyup", event => {
      const key = event.key === "Escape" ? 27 :
        (event.key.length === 1 ? event.key.charCodeAt(0) : null);
      if (key !== null && key <= 255) send({type: "keyup", key});
    });

    const decoderConfig = {
      codec: "avc1.640028",
      hardwareAcceleration: "no-preference",
      optimizeForLatency: true
    };

    async function receiveVideo() {
      if (!("VideoDecoder" in window)) {
        throw new Error("this browser does not support WebCodecs");
      }
      const support = await VideoDecoder.isConfigSupported(decoderConfig);
      if (!support.supported) {
        throw new Error("this browser cannot decode H.264 with WebCodecs");
      }
      const context = view.getContext("2d", {alpha: false});
      let drewFrame = false;
      const decoder = new VideoDecoder({
        output: frame => {
          if (view.width !== frame.displayWidth || view.height !== frame.displayHeight) {
            view.width = frame.displayWidth;
            view.height = frame.displayHeight;
          }
          context.drawImage(frame, 0, 0, view.width, view.height);
          frame.close();
          if (!drewFrame) {
            drewFrame = true;
            status.textContent = "connected";
          }
        },
        error: error => { status.textContent = `decoder: ${error.message}`; }
      });
      decoder.configure(support.config);

      try {
        const response = await fetch("/stream.h264", {cache: "no-store"});
        if (!response.ok || response.body === null) {
          throw new Error(`stream HTTP ${response.status}`);
        }
        const reader = response.body.getReader();
        let buffered = new Uint8Array(0);
        while (true) {
          const {value, done} = await reader.read();
          if (done) throw new Error("stream disconnected");
          const joined = new Uint8Array(buffered.length + value.length);
          joined.set(buffered);
          joined.set(value, buffered.length);
          buffered = joined;
          let offset = 0;
          while (buffered.length - offset >= 13) {
            const header = new DataView(
              buffered.buffer, buffered.byteOffset + offset, 13);
            const size = header.getUint32(0, false);
            if (buffered.length - offset < 13 + size) break;
            const timestamp = Number(header.getBigUint64(4, false));
            const keyframe = header.getUint8(12) !== 0;
            const payload = buffered.slice(offset + 13, offset + 13 + size);
            decoder.decode(new EncodedVideoChunk({
              type: keyframe ? "key" : "delta",
              timestamp,
              data: payload
            }));
            offset += 13 + size;
          }
          if (offset !== 0) buffered = buffered.slice(offset);
        }
      } finally {
        if (decoder.state !== "closed") decoder.close();
      }
    }

    async function connectForever() {
      while (true) {
        try {
          await receiveVideo();
        } catch (error) {
          status.textContent = `${error.message}; reconnecting`;
          await new Promise(resolve => setTimeout(resolve, 500));
        }
      }
    }

    connectForever();
  </script>
</body>
</html>
"""


class _BrowserHttpServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], bridge: BrowserViewer):
        self.bridge = bridge
        self._slots = threading.BoundedSemaphore(4)
        super().__init__(address, _RequestHandler)

    def process_request(self, request, client_address):
        if not self._slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._slots.release()


class _RequestHandler(BaseHTTPRequestHandler):
    server: _BrowserHttpServer
    protocol_version = "HTTP/1.1"

    def setup(self) -> None:
        super().setup()
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.connection.settimeout(2.)

    def handle(self) -> None:
        try:
            super().handle()
        except (ConnectionError, TimeoutError):
            pass  # A closing/slow browser does not produce a server traceback.

    def log_message(self, format: str, *args: Any) -> None:
        del format, args

    def _common_headers(self) -> None:
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("X-Content-Type-Options", "nosniff")

    def do_GET(self) -> None:
        if self.path == "/":
            body = _INDEX_HTML.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self._common_headers()
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/health":
            bridge = self.server.bridge
            body = json.dumps(
                {
                    "ok": not bridge.closed,
                    "stream_client": bridge.has_stream_client,
                    "frames_published": bridge.frames_published,
                    "bytes_published": bridge.bytes_published,
                    "last_encode_ms": bridge.last_encode_ms,
                    "mean_encode_ms": bridge.mean_encode_ms,
                    "events_received": bridge.events_received,
                    "events_applied": bridge.events_applied,
                    "event_queue": bridge.event_queue_size,
                    "last_event_queue_ms": bridge.last_event_queue_ms,
                    "max_event_queue_ms": bridge.max_event_queue_ms,
                }
            ).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self._common_headers()
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/stream.h264":
            self._serve_stream()
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        if self.path != "/event":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self.send_error(HTTPStatus.BAD_REQUEST, "invalid content length")
            return
        if not 0 < content_length <= 16384:
            self.send_error(HTTPStatus.BAD_REQUEST, "invalid event body size")
            return
        try:
            payload = json.loads(self.rfile.read(content_length))
            self.server.bridge.enqueue_events(payload)
        except (json.JSONDecodeError, TypeError, ValueError) as error:
            self.send_error(HTTPStatus.BAD_REQUEST, str(error))
            return
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Content-Length", "0")
        self._common_headers()
        self.end_headers()

    def _serve_stream(self) -> None:
        bridge = self.server.bridge
        if not bridge.acquire_stream_client():
            self.send_error(
                HTTPStatus.CONFLICT, "one stream client is already connected"
            )
            return
        try:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/octet-stream")
            self._common_headers()
            self.end_headers()
            sequence = bridge.frame_sequence
            needs_keyframe = True
            while not bridge.closed:
                previous = sequence
                sequence, packet = bridge.wait_for_frame(sequence)
                if packet is None:
                    continue
                data, timestamp_us, keyframe = packet
                if sequence != previous + 1:
                    needs_keyframe = True
                if needs_keyframe and not keyframe:
                    bridge._force_idr.set()
                    continue
                needs_keyframe = False
                self.wfile.write(
                    struct.pack("!IQB", len(data), timestamp_us, int(keyframe))
                )
                self.wfile.write(data)
                self.wfile.flush()
        except OSError:
            pass
        finally:
            bridge.release_stream_client()


class BrowserViewer:
    """Serve the final viewer pixels and inject one browser client's events.

    Network threads only enqueue validated events. :meth:`apply_events` and
    :meth:`publish` must be called from the same thread as the native viewer.
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8090,
        *,
        fps: float = 15.0,
        bitrate_mbps: float = 8.0,
    ) -> None:
        if not math.isfinite(fps) or fps <= 0.0:
            raise ValueError("browser FPS must be finite and positive")
        if not math.isfinite(bitrate_mbps) or bitrate_mbps <= 0.0:
            raise ValueError("browser bitrate must be finite and positive")

        self._fps = max(1, round(fps))
        self._frame_interval = 1.0 / float(fps)
        self._bitrate_bps = max(1, round(bitrate_mbps * 1_000_000.0))
        self._last_publish = 0.0
        self._events: queue.Queue[dict[str, int | float | str]] = queue.Queue(maxsize=256)
        self._event_lock = threading.Lock()
        self._deferred_event: dict[str, int | float | str] | None = None
        self._events_received = 0
        self._events_applied = 0
        self._last_event_queue_ms = 0.0
        self._max_event_queue_ms = 0.0
        self._frame_condition = threading.Condition()
        self._latest_packet: tuple[bytes, int, bool] | None = None
        self._frame_sequence = 0
        self._frames_published = 0
        self._bytes_published = 0
        self._last_encode_ms = 0.0
        self._total_encode_ms = 0.0
        self._closed = threading.Event()
        self._stream_lock = threading.Lock()
        self._stream_active = threading.Event()
        self._force_idr = threading.Event()
        self._server = _BrowserHttpServer((host, int(port)), self)
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="robot_viz-browser",
            daemon=True,
        )
        self._thread.start()

    @property
    def host(self) -> str:
        return str(self._server.server_address[0])

    @property
    def port(self) -> int:
        return int(self._server.server_address[1])

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}/"

    @property
    def closed(self) -> bool:
        return self._closed.is_set()

    @property
    def has_stream_client(self) -> bool:
        return self._stream_active.is_set()

    @property
    def frames_published(self) -> int:
        return self._frames_published

    @property
    def frame_sequence(self) -> int:
        with self._frame_condition:
            return self._frame_sequence

    @property
    def bytes_published(self) -> int:
        return self._bytes_published

    @property
    def last_encode_ms(self) -> float:
        return self._last_encode_ms

    @property
    def mean_encode_ms(self) -> float:
        if self._frames_published == 0:
            return 0.0
        return self._total_encode_ms / self._frames_published

    @property
    def events_received(self) -> int:
        return self._events_received

    @property
    def events_applied(self) -> int:
        return self._events_applied

    @property
    def event_queue_size(self) -> int:
        return self._events.qsize() + int(self._deferred_event is not None)

    @property
    def last_event_queue_ms(self) -> float:
        return self._last_event_queue_ms

    @property
    def max_event_queue_ms(self) -> float:
        return self._max_event_queue_ms

    def acquire_stream_client(self) -> bool:
        acquired = self._stream_lock.acquire(blocking=False)
        if acquired:
            self._stream_active.set()
            self._force_idr.set()
        return acquired

    def release_stream_client(self) -> None:
        self._stream_active.clear()
        self._stream_lock.release()

    def wait_for_frame(
        self, sequence: int
    ) -> tuple[int, tuple[bytes, int, bool] | None]:
        with self._frame_condition:
            self._frame_condition.wait_for(
                lambda: self._frame_sequence != sequence or self.closed,
                timeout=2.0,
            )
            if self._frame_sequence == sequence:
                return sequence, None
            return self._frame_sequence, self._latest_packet

    def enqueue_events(self, payloads: Any) -> None:
        if not isinstance(payloads, list) or not 1 <= len(payloads) <= 64:
            raise TypeError("event body must be a nonempty array of at most 64 events")
        events = [self._validate_event(payload) for payload in payloads]
        with self._event_lock:
            if self._events.qsize() + len(events) > self._events.maxsize:
                raise ValueError("browser input queue full; retry transitions")
            queued_at = time.monotonic()
            for event in events:
                event["queued_at"] = queued_at
                self._events.put_nowait(event)
            self._events_received += len(events)

    def _validate_event(self, payload: Any) -> dict[str, int | float | str]:
        if not isinstance(payload, dict):
            raise TypeError("event must be a JSON object")
        event_type = payload.get("type")
        if event_type in {"mousemove", "mousedown", "mouseup", "wheel"}:
            x = self._integer(payload, "x")
            y = self._integer(payload, "y")
            event: dict[str, int | float | str] = {
                "type": str(event_type),
                "x": x,
                "y": y,
            }
            if event_type in {"mousedown", "mouseup"}:
                button = self._integer(payload, "button")
                if button not in (0, 1, 2):
                    raise ValueError("mouse button must be 0, 1, or 2")
                event["button"] = button
            elif event_type == "wheel":
                direction = self._integer(payload, "direction")
                if direction == 0:
                    raise ValueError("wheel direction must be nonzero")
                event["direction"] = 1 if direction > 0 else -1
        elif event_type in {"keydown", "keyup"}:
            key = self._integer(payload, "key")
            if not 0 <= key <= 255:
                raise ValueError("key must be in [0, 255]")
            event = {"type": str(event_type), "key": key}
        else:
            raise ValueError("unknown browser event type")
        return event

    def apply_events(self, viewer: Any) -> int:
        """Apply queued browser events on the viewer's owning thread.

        Give each button/key transition its own rendered frame, and render any
        preceding pointer motion before the transition. This preserves ImGui
        hover and down/up state across frames.
        """
        applied = 0
        width = max(1, int(viewer.framebuffer_width))
        height = max(1, int(viewer.framebuffer_height))
        while True:
            if self._deferred_event is not None:
                event = self._deferred_event
                self._deferred_event = None
            else:
                try:
                    event = self._events.get_nowait()
                except queue.Empty:
                    break
            event_type = event["type"]
            is_transition = event_type in {
                "mousedown",
                "mouseup",
                "keydown",
                "keyup",
            }
            if is_transition and applied != 0:
                self._deferred_event = event
                break
            queue_ms = (time.monotonic() - float(event["queued_at"])) * 1000.0
            self._last_event_queue_ms = queue_ms
            self._max_event_queue_ms = max(self._max_event_queue_ms, queue_ms)
            if event_type in {"mousemove", "mousedown", "mouseup", "wheel"}:
                x = max(0, min(width - 1, int(event["x"])))
                y = max(0, min(height - 1, int(event["y"])))
                if event_type == "mousemove":
                    viewer.inject_mouse_move(x, y)
                elif event_type in {"mousedown", "mouseup"}:
                    viewer.inject_mouse_button(
                        int(event["button"]), event_type == "mousedown", x, y
                    )
                else:
                    viewer.inject_mouse_wheel(int(event["direction"]), x, y)
            else:
                viewer.inject_key(int(event["key"]), event_type == "keydown")
            applied += 1
            if is_transition:
                break
        self._events_applied += applied
        return applied

    @property
    def needs_keyframe(self) -> bool:
        return self._force_idr.is_set()

    def publish(self, viewer: Any) -> bool:
        """NVENC-encode the rendered texture at the configured client rate."""
        now = time.monotonic()
        if (
            not self.has_stream_client
            or now - self._last_publish < self._frame_interval
        ):
            return False
        force_idr = self._force_idr.is_set()
        if force_idr:
            self._force_idr.clear()
        encode_start = time.perf_counter()
        data, timestamp_us, keyframe = viewer.capture_h264(
            self._fps, self._bitrate_bps, force_idr
        )
        encode_ms = (time.perf_counter() - encode_start) * 1000.0
        if force_idr and not keyframe:
            self._force_idr.set()
            return False
        with self._frame_condition:
            self._latest_packet = (data, int(timestamp_us), bool(keyframe))
            self._frame_sequence += 1
            self._frames_published += 1
            self._bytes_published += len(data)
            self._last_encode_ms = encode_ms
            self._total_encode_ms += encode_ms
            if self._last_publish == 0.0:
                self._last_publish = now
            else:
                periods = max(1, int((now - self._last_publish) / self._frame_interval))
                self._last_publish += periods * self._frame_interval
                if now - self._last_publish > self._frame_interval:
                    self._last_publish = now
            self._frame_condition.notify_all()
        return True

    def close(self) -> None:
        if self._closed.is_set():
            return
        self._closed.set()
        with self._frame_condition:
            self._frame_condition.notify_all()
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)

    @staticmethod
    def _integer(payload: dict[str, Any], key: str) -> int:
        value = payload.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"event {key} must be numeric")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"event {key} must be finite")
        return int(value)


class SharedFrameEncoder:
    """One GL-thread encode per rendered frame, shared by browser and MP4 sinks."""
    def __init__(self, viewer, fps=30, bitrate=8_000_000):
        self.viewer, self.fps, self.bitrate = viewer, fps, bitrate
        self.packet = None
        self.force_idr = False

    def __getattr__(self, name):
        return getattr(self.viewer, name)

    def begin_frame(self, *, force_idr=False):
        self.packet = None
        self.force_idr = force_idr

    def capture_h264(self, fps, bitrate, force_idr=False):
        if (fps, bitrate) != (self.fps, self.bitrate):
            raise ValueError("All video sinks must use the shared encoder profile")
        if self.packet is None:
            self.packet = self.viewer.capture_h264(fps, bitrate, force_idr or self.force_idr)
        return self.packet


__all__ = ["BrowserViewer", "SharedFrameEncoder"]
