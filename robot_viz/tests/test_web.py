# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import http.client
import json

import pytest

from robot_viz.web import BrowserViewer


def test_browser_displays_encoded_frames_without_vertical_flip():
    from pathlib import Path

    from robot_viz import web
    source = Path(web.__file__).read_text()
    assert "context.drawImage(frame, 0, 0, view.width, view.height)" in source
    assert "context.setTransform(1, 0, 0, -1" not in source


class _FakeViewer:
    framebuffer_width = 640
    framebuffer_height = 360

    def __init__(self):
        self.calls = []

    def inject_mouse_move(self, x, y):
        self.calls.append(("move", x, y))

    def inject_mouse_button(self, button, pressed, x, y):
        self.calls.append(("button", button, pressed, x, y))

    def inject_mouse_wheel(self, direction, x, y):
        self.calls.append(("wheel", direction, x, y))

    def inject_key(self, key, pressed):
        self.calls.append(("key", key, pressed))


def test_event_batch_preserves_transitions_and_clamps_coordinates():
    browser = BrowserViewer(port=0)
    viewer = _FakeViewer()
    try:
        browser.enqueue_events(
            [
                {"type": "mousemove", "x": -5, "y": 900},
                {"type": "mousedown", "button": 0, "x": 20, "y": 30},
                {"type": "mouseup", "button": 0, "x": 20, "y": 30},
                {"type": "keydown", "key": 82},
                {"type": "keyup", "key": 82},
            ]
        )

        assert browser.apply_events(viewer) == 1
        assert browser.apply_events(viewer) == 1
        assert browser.apply_events(viewer) == 1
        assert browser.apply_events(viewer) == 1
        assert browser.apply_events(viewer) == 1
        assert viewer.calls == [
            ("move", 0, 359),
            ("button", 0, True, 20, 30),
            ("button", 0, False, 20, 30),
            ("key", 82, True),
            ("key", 82, False),
        ]
        assert browser.events_received == 5
        assert browser.events_applied == 5
        assert browser.event_queue_size == 0
        assert browser.last_event_queue_ms >= 0.0
    finally:
        browser.close()


def test_browser_default_bitrate_is_eight_mbps():
    browser = BrowserViewer(port=0)
    try:
        assert browser._bitrate_bps == 8_000_000
    finally:
        browser.close()


def test_http_event_endpoint_accepts_only_batched_events():
    browser = BrowserViewer(port=0)
    viewer = _FakeViewer()
    connection = http.client.HTTPConnection(browser.host, browser.port, timeout=2)
    try:
        body = json.dumps(
            [
                {"type": "mousemove", "x": 12, "y": 34},
                {"type": "wheel", "direction": -1, "x": 12, "y": 34},
            ]
        )
        connection.request(
            "POST",
            "/event",
            body=body,
            headers={"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        assert response.status == 204
        assert response.read() == b""

        # The second request uses the same HTTP/1.1 connection.
        connection.request(
            "POST",
            "/event",
            body=json.dumps({"type": "mousemove", "x": 1, "y": 2}),
            headers={"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        assert response.status == 400
        response.read()

        assert browser.apply_events(viewer) == 2
        assert viewer.calls == [("move", 12, 34), ("wheel", -1, 12, 34)]
    finally:
        connection.close()
        browser.close()


@pytest.mark.parametrize("payload", [[], [None], [{}], [{}] * 65])
def test_invalid_event_batches_are_rejected(payload):
    browser = BrowserViewer(port=0)
    try:
        with pytest.raises((TypeError, ValueError)):
            browser.enqueue_events(payload)
    finally:
        browser.close()


@pytest.mark.parametrize("value", [float("inf"), float("-inf")])
def test_http_nonfinite_coordinates_return_bad_request(value):
    browser = BrowserViewer(port=0)
    connection = http.client.HTTPConnection(browser.host, browser.port, timeout=2)
    try:
        connection.request("POST", "/event", body=json.dumps([
            {"type": "mousemove", "x": value, "y": 0},
        ]), headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        assert response.status == 400
        response.read()
        assert browser.event_queue_size == 0
    finally:
        connection.close()
        browser.close()


@pytest.mark.parametrize("field", ["fps", "bitrate_mbps"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_browser_configuration_requires_finite_values(field, value):
    with pytest.raises(ValueError, match="finite and positive"):
        BrowserViewer(port=0, **{field: value})


def test_browser_input_is_bounded_and_rejects_batch_atomically():
    browser = BrowserViewer(port=0)
    try:
        batch = [{"type": "keydown", "key": 82}] * 64
        for _ in range(4):
            browser.enqueue_events(batch)
        assert browser.event_queue_size == 256
        with pytest.raises(ValueError, match="queue full"):
            browser.enqueue_events(batch)
        assert browser.event_queue_size == 256
    finally:
        browser.close()


def test_shared_encoder_encodes_once_for_browser_and_recording():
    from robot_viz.web import SharedFrameEncoder
    class Viewer:
        def __init__(self): self.calls = []
        def capture_h264(self, *args):
            self.calls.append(args)
            return b"h264", len(self.calls), args[-1]
    viewer = Viewer()
    encoder = SharedFrameEncoder(viewer)
    encoder.begin_frame(force_idr=True)
    recording = encoder.capture_h264(30, 8_000_000)
    browser = encoder.capture_h264(30, 8_000_000, True)
    assert recording == browser and len(viewer.calls) == 1
    assert recording[-1]
    encoder.begin_frame()
    encoder.capture_h264(30, 8_000_000)
    assert len(viewer.calls) == 2
    with pytest.raises(ValueError, match="shared encoder profile"):
        encoder.capture_h264(15, 8_000_000)
