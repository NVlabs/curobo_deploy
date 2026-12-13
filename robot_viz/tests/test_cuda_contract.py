# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA metadata and producer lifetimes; the native test module mocks events."""

import gc
import sys
import weakref

import pytest

native = pytest.importorskip("_viz_contract_test")


class Array:
    def __init__(self, *, stream=None, shape=(2, 3), typestr="<f4", strides=None, pointer=0x1000):
        self.__cuda_array_interface__ = dict(
            version=3, shape=shape, typestr=typestr, strides=strides,
            data=(pointer, False), stream=stream,
        )


@pytest.mark.parametrize("first,second,expected", [(None, 123, 123), (123, None, 123),
                                                  (123, 123, 123), (None, None, 0)])
def test_uses_the_available_producer_stream(first, second, expected):
    assert native.arrays(Array(stream=first), Array(stream=second)) == expected


def test_conflicting_streams_need_explicit_ordering():
    with pytest.raises(ValueError, match="different producer streams"):
        native.arrays(Array(stream=123), Array(stream=456))
    assert native.arrays(Array(stream=123), Array(stream=456), stream=789) == 789


@pytest.mark.parametrize("typestr", ["junkf4", "f4", ">f4", "<f8", ""])
def test_rejects_invalid_dtype(typestr):
    with pytest.raises(TypeError):
        native.arrays(Array(typestr=typestr), Array())


@pytest.mark.parametrize("options", [dict(pointer=0), dict(shape=(-1, 3)),
    dict(strides=(12,)), dict(strides=(24, 8)), dict(shape=(sys.maxsize, 3)),
    dict(shape=(sys.maxsize // 3, 3))])
def test_rejects_invalid_layout_without_touching_device_memory(options):
    with pytest.raises(ValueError):
        native.arrays(Array(**options), Array())


def test_empty_array_and_pitched_image():
    assert native.arrays(Array(shape=(0, 3), pointer=0), Array()) == 0
    assert native.image_pitch(Array(shape=(2, 3, 4), typestr="|u1", strides=(16, 4, 1))) == 16
    with pytest.raises(ValueError, match="row stride"):
        native.image_pitch(Array(shape=(2, 3, 4), typestr="|u1", strides=(8, 4, 1)))


def test_source_is_held_until_the_event_completes():
    native.configure(False, False, False)
    owners = native.Owners()
    source = Array()
    reference = weakref.ref(source)
    owners.retain(source)
    del source
    gc.collect()
    owners.release_completed()
    assert reference() is not None
    native.configure(False, False, True)
    owners.release_completed()
    assert reference() is None
    assert native.counts() == (0, 1)


@pytest.mark.parametrize("create_error,record_error", [(True, False), (False, True)])
def test_event_failure_synchronizes_before_releasing_the_source(create_error, record_error):
    native.configure(create_error, record_error, False)
    released_after = []

    class Source:
        def __del__(self):
            released_after.append(native.counts()[0])

    owners = native.Owners()
    with pytest.raises(RuntimeError, match="injected CUDA error"):
        owners.retain(Source())
    gc.collect()
    assert released_after == [1]
    assert native.counts()[1] == int(record_error)


def test_new_updates_retire_completed_sources_without_render():
    native.configure(False, False, False)
    owners = native.Owners()
    source = Array()
    reference = weakref.ref(source)
    owners.retain(source)
    del source
    native.configure(False, False, True)
    owners.retain(Array())
    assert reference() is None
    assert native.counts()[1] == 1
    del owners
    assert native.counts() == (1, 2)
