"""`measure(..., memory=MemoryMode.RSS)`: memory as the operating system counts it."""

import multiprocessing
import sys
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pytest

from csiphon import AcquisitionProfile, MemoryMode, Pipeline, StepCost
from csiphon.core.arrays import SignalArray
from csiphon.core.layout import Layout
from csiphon.core.signal import Signal
from csiphon.pipeline.step import PointwiseStep
from csiphon.spec import Category, LayoutEffect, StepSpec, Streaming
from csiphon.steps import Magnitude

SCRATCH_BYTES = 200_000_000

needs_counter = pytest.mark.skipif(
    sys.platform not in ("linux", "darwin"), reason="rss mode needs Linux or macOS"
)


@dataclass(frozen=True, slots=True)
class _UsesScratchMemory(PointwiseStep):
    """Fill a large temporary array, free it, and pass the values through."""

    spec: ClassVar[StepSpec] = StepSpec(
        name="uses-scratch-memory",
        summary="allocate and free a large array",
        category=Category.COMPONENTS,
        admissible_values=None,
        admissible_reprs=None,
        requires_axes=(),
        layout_effect=LayoutEffect(),
        streaming=Streaming.BATCH_EQUIVALENT,
    )

    def output_layout(self, layout: Layout) -> Layout:
        """The layout is unchanged."""

        return layout

    def transform_values(
        self, values: SignalArray, signal: Signal, out_layout: Layout
    ) -> SignalArray:
        """Return the values as they came in."""

        # Ones, not zeros: untouched zero pages take up no memory.
        scratch = np.ones(SCRATCH_BYTES // 8)
        del scratch
        return values


def _costs_of_two_scratch_steps() -> tuple[StepCost, ...]:
    """Measure a siphon whose two steps each use scratch memory."""

    profile = AcquisitionProfile(
        n_rx_antennas=1, subcarrier_indices=(0, 1), sampling_rate_hz=100.0
    )
    siphon = (Pipeline().then(_UsesScratchMemory()).then(_UsesScratchMemory())).compile(
        profile
    )
    signal = profile.raw_signal(np.ones((10, 1, 2), complex), np.arange(10) / 100.0)
    return siphon.measure(signal, memory=MemoryMode.RSS).steps


def _run_in_new_process(
    function: Callable[[], tuple[StepCost, ...]], monkeypatch
) -> tuple[StepCost, ...]:
    """Run in a fresh interpreter, started the way macOS needs it for rss mode."""

    monkeypatch.setenv("MallocLargeCache", "0")
    spawn = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=spawn) as pool:
        return pool.submit(function).result()


@needs_counter
def test_rss_sees_temporary_memory_of_every_step(monkeypatch) -> None:
    """A freed temporary shows in the peak of each step and not in what was added.

    The second step matters: an allocator that keeps freed memory would let it
    reuse the first step's block and report no peak.
    """

    for step in _run_in_new_process(_costs_of_two_scratch_steps, monkeypatch):
        assert step.peak_bytes is not None and step.added_bytes is not None
        # Linux's counters are approximate, so allow them to be a little short.
        assert step.peak_bytes >= 0.9 * SCRATCH_BYTES
        assert abs(step.added_bytes) < 0.1 * SCRATCH_BYTES


@needs_counter
def test_rss_leaves_outputs_identical(profile, raw_signal, monkeypatch) -> None:
    """Measuring memory does not change what comes out."""

    monkeypatch.setenv("MallocLargeCache", "0")
    siphon = Pipeline().then(Magnitude()).compile(profile)
    run = siphon.measure(raw_signal, memory=MemoryMode.RSS)

    assert np.array_equal(
        run.outlets.single().values, siphon.pour(raw_signal).single().values
    )


@pytest.mark.parametrize(
    ("platform", "message"),
    [("win32", "needs Linux or macOS"), ("darwin", "MallocLargeCache=0")],
)
def test_rss_refuses_where_it_cannot_measure(
    profile, raw_signal, monkeypatch, platform, message
) -> None:
    """Other systems, and macOS without the variable, get an error and no numbers."""

    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.delenv("MallocLargeCache", raising=False)
    siphon = Pipeline().then(Magnitude()).compile(profile)

    with pytest.raises(RuntimeError, match=message):
        siphon.measure(raw_signal, memory=MemoryMode.RSS)


@pytest.mark.parametrize("memory", [True, "RSS"])
def test_unknown_memory_mode_is_rejected(profile, raw_signal, memory) -> None:
    """A bool or a misspelled string is not a mode."""

    siphon = Pipeline().then(Magnitude()).compile(profile)

    with pytest.raises(ValueError, match="not a valid MemoryMode"):
        siphon.measure(raw_signal, memory=memory)
