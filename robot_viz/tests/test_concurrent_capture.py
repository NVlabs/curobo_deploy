# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resource growth must coexist with planner capture in the shared context."""
import os
import threading

import numpy as np
import pytest


@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="requires GPU display")
def test_interop_resize_does_not_invalidate_other_threads_capture():
    import torch

    import robot_viz

    viewer = robot_viz.Viewer(320, 240, "Concurrent capture regression")
    active, finish = threading.Event(), threading.Event()
    errors = []
    graph = torch.cuda.CUDAGraph()
    capture_stream = torch.cuda.Stream()
    captured = torch.zeros(8, device="cuda")
    images = [torch.full((h, w, 4), 127, dtype=torch.uint8, device="cuda")
              for h, w in [(24, 48), (48, 24)]]
    masks = [torch.zeros(image.shape[:2], dtype=torch.uint32, device="cuda")
             for image in images]
    clouds = [torch.zeros((n, 3), device="cuda") for n in (4, 256)]
    torch.cuda.synchronize()

    def capture():
        try:
            with torch.cuda.stream(capture_stream):
                graph.capture_begin(capture_error_mode="thread_local")
                try:
                    captured.fill_(7)
                    active.set()
                    if not finish.wait(15):
                        raise TimeoutError("viewer did not complete its resize")
                finally:
                    graph.capture_end()
        except BaseException as error:
            errors.append(error)
            active.set()

    worker = threading.Thread(target=capture)
    try:
        viewer.set_image(images[0])
        viewer.set_mask(masks[0])
        viewer.set_point_cloud(clouds[0])
        viewer.render()
        worker.start()
        assert active.wait(15), "capture did not start"
        assert not errors, errors
        # Both texture replacement and point-buffer growth previously called
        # cudaDeviceSynchronize and invalidated the other thread's capture.
        viewer.set_image(images[1])
        viewer.set_mask(masks[1])
        viewer.set_point_cloud(clouds[1])
        viewer.render()
    finally:
        finish.set()
        if worker.ident is not None:
            worker.join(20)
        viewer.close()
    assert not worker.is_alive(), "capture thread did not finish"
    assert not errors, errors
    graph.replay()
    torch.cuda.synchronize()
    np.testing.assert_array_equal(captured.cpu().numpy(), np.full(8, 7))
