"""`measure` with `MemoryMode.RSS`, where the operating system counts the memory."""

import multiprocessing
import sys
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pytest
from conftest import chain_with_freed_intermediates

from csiphon import AcquisitionProfile, MeasuredRun, MemoryMode, Pipeline, StepCost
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
    """A step that makes a big array, throws it away and passes its input on."""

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

        # The system only hands out memory once it is written to. `np.zeros` would not
        # write anything, so we use ones.
        scratch = np.ones(SCRATCH_BYTES // 8)
        del scratch
        return values


def _costs_of_two_scratch_steps() -> tuple[StepCost, ...]:
    """Measure two of these steps in a row."""

    profile = AcquisitionProfile(
        n_rx_antennas=1, subcarrier_indices=(0, 1), sampling_rate_hz=100.0
    )
    siphon = (Pipeline().then(_UsesScratchMemory()).then(_UsesScratchMemory())).compile(
        profile
    )
    signal = profile.raw_signal(np.ones((10, 1, 2), complex), np.arange(10) / 100.0)
    return siphon.measure(signal, memory=MemoryMode.RSS).steps


def _measure_chain_with_freed_intermediates() -> MeasuredRun:
    """Measure the four steps with the 80 MB outputs."""

    siphon, signal = chain_with_freed_intermediates()
    return siphon.measure(signal, memory=MemoryMode.RSS)


def _set_variables(monkeypatch) -> None:
    """Set the variables that `RSS` asks for, on either system."""

    monkeypatch.setenv("MallocLargeCache", "0")  # macOS
    monkeypatch.setenv("MALLOC_MMAP_THRESHOLD_", "131072")  # Linux


def _run_in_new_process[Result](function: Callable[[], Result], monkeypatch) -> Result:
    """Run `function` in a fresh Python process.

    The variables that `RSS` needs are only read when a process starts, so setting
    them in the test process would do nothing.
    """

    _set_variables(monkeypatch)
    spawn = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=spawn) as pool:
        return pool.submit(function).result()


@needs_counter
def test_rss_sees_temporary_memory_of_every_step(monkeypatch) -> None:
    """A deleted array shows up in the peak of each step, but not as added.

    There are two steps because the failure only shows in the second: if the first
    step's memory were kept and handed to it again, its peak would read zero.
    """

    for step in _run_in_new_process(_costs_of_two_scratch_steps, monkeypatch):
        assert step.peak_bytes is not None and step.added_bytes is not None
        # Linux updates its memory counters in batches, so the peak can be a little
        # short.
        assert step.peak_bytes >= 0.9 * SCRATCH_BYTES
        assert abs(step.added_bytes) < 0.1 * SCRATCH_BYTES


@needs_counter
def test_rss_totals_do_not_count_freed_intermediates(monkeypatch) -> None:
    """Only one output is left at the end, and at most two exist at once."""

    run = _run_in_new_process(_measure_chain_with_freed_intermediates, monkeypatch)
    output_bytes = run.outlets.single().values.nbytes
    total, peak_level = run.total(), run.peak_level()

    assert total.added_bytes == pytest.approx(output_bytes, rel=0.2)
    assert total.peak_bytes == pytest.approx(2 * output_bytes, rel=0.2)
    assert total.start_bytes is not None and total.peak_bytes is not None
    assert peak_level == total.start_bytes + total.peak_bytes


@needs_counter
def test_rss_leaves_outputs_identical(profile, raw_signal, monkeypatch) -> None:
    """Counting memory doesn't change what comes out."""

    _set_variables(monkeypatch)
    siphon = Pipeline().then(Magnitude()).compile(profile)
    run = siphon.measure(raw_signal, memory=MemoryMode.RSS)

    assert np.array_equal(
        run.outlets.single().values, siphon.pour(raw_signal).single().values
    )


@pytest.mark.parametrize(
    ("platform", "message"),
    [
        ("win32", "needs Linux or macOS"),
        ("linux", "MALLOC_MMAP_THRESHOLD_=131072"),
        ("darwin", "MallocLargeCache=0"),
    ],
)
def test_rss_refuses_where_it_cannot_measure(
    profile, raw_signal, monkeypatch, platform, message
) -> None:
    """Without its variable, or on another system, we get an error and no numbers."""

    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.delenv("MallocLargeCache", raising=False)
    monkeypatch.delenv("MALLOC_MMAP_THRESHOLD_", raising=False)
    siphon = Pipeline().then(Magnitude()).compile(profile)

    with pytest.raises(RuntimeError, match=message):
        siphon.measure(raw_signal, memory=MemoryMode.RSS)


@pytest.mark.parametrize("memory", [True, "RSS"])
def test_unknown_memory_mode_is_rejected(profile, raw_signal, memory) -> None:
    """A bool or a misspelled string is not a mode."""

    siphon = Pipeline().then(Magnitude()).compile(profile)

    with pytest.raises(ValueError, match="not a valid MemoryMode"):
        siphon.measure(raw_signal, memory=memory)
