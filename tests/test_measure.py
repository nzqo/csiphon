"""Measured runs: per-step time, output shape, memory, and named groups."""

import numpy as np
import pytest
from conftest import chain_with_freed_intermediates

from csiphon import (
    AcquisitionProfile,
    GroupCost,
    Mean,
    MemoryMode,
    Pipeline,
    Siphon,
    StepCost,
)
from csiphon.pipeline.measure import combine
from csiphon.steps import GainNormalize, Magnitude, WindowedSlope, WindowedVariance


def _branching_siphon(profile: AcquisitionProfile) -> Siphon:
    """magnitude -> gain-normalize -> (slope | variance) -> mean, five nodes."""

    return (
        Pipeline()
        .then(Magnitude())
        .then(GainNormalize())
        .branch(
            slope=Pipeline().then(WindowedSlope()),
            variance=Pipeline().then(WindowedVariance()),
        )
        .merge(using=Mean())
        .compile(profile)
    )


def test_measure_returns_the_same_outlets_as_pour(profile, raw_signal) -> None:
    """measure() is pour() plus bookkeeping: the outlets are identical."""

    siphon = _branching_siphon(profile)
    run = siphon.measure(raw_signal)
    poured = siphon.pour(raw_signal)

    assert list(run.outlets) == list(poured)
    assert np.array_equal(run.outlets.single().values, poured.single().values)


def test_measure_returns_probe_outlets_like_pour(profile, raw_signal) -> None:
    """A probed intermediate comes back from measure() exactly as from pour()."""

    siphon = (
        Pipeline()
        .then(Magnitude())
        .probe("mag")
        .then(GainNormalize())
        .then(WindowedVariance())
    ).compile(profile)
    run = siphon.measure(raw_signal, memory=MemoryMode.TRACEMALLOC)
    poured = siphon.pour(raw_signal)

    assert set(run.outlets) == set(poured) == {"mag", "out"}
    for name in poured:
        assert np.array_equal(run.outlets[name].values, poured[name].values)


def test_measure_reports_every_node_in_run_order(profile, raw_signal) -> None:
    """One StepCost per node (merges included), numbered as describe() numbers them."""

    siphon = _branching_siphon(profile)
    run = siphon.measure(raw_signal)

    assert [step.number for step in run.steps] == [1, 2, 3, 4, 5]
    assert [step.name for step in run.steps] == [
        "magnitude",
        "gain-normalize",
        "windowed-slope",
        "windowed-variance",
        "mean",
    ]
    assert [step.output for step in run.steps] == [n.output for n in siphon.nodes]


def test_measure_records_time_and_output_shape(profile, raw_signal) -> None:
    """Each step's time is positive and its shape is the array it produced."""

    siphon = Pipeline().then(Magnitude()).then(GainNormalize()).compile(profile)
    run = siphon.measure(raw_signal)

    for step in run.steps:
        assert step.seconds > 0.0
        assert step.shape == raw_signal.values.shape
        assert step.peak_bytes is None and step.added_bytes is None


def test_measure_memory_is_opt_in(profile, raw_signal) -> None:
    """If we ask for memory we get numbers, and the output shows up as added."""

    siphon = Pipeline().then(Magnitude()).compile(profile)
    run = siphon.measure(raw_signal, memory=MemoryMode.TRACEMALLOC)
    (step,) = run.steps

    assert step.peak_bytes is not None and step.added_bytes is not None
    assert step.peak_bytes >= step.added_bytes
    # The magnitude array is retained by the run, so at least its bytes were added.
    assert step.added_bytes >= run.outlets.single().values.nbytes


def test_groups_by_number_or_name_combine_consecutive_steps(
    profile, raw_signal
) -> None:
    """A group span accepts step numbers or names; its cost is the members' sum."""

    siphon = _branching_siphon(profile)
    run = siphon.measure(
        raw_signal,
        groups={"clean-up": ("magnitude", "gain-normalize"), "features": (3, "mean")},
    )

    clean_up = run.groups["clean-up"]
    assert (clean_up.first, clean_up.last) == (1, 2)
    assert clean_up.seconds == pytest.approx(sum(s.seconds for s in run.steps[:2]))
    assert clean_up.shape == run.steps[1].shape

    features = run.groups["features"]
    assert (features.first, features.last) == (3, 5)
    assert features.seconds == pytest.approx(sum(s.seconds for s in run.steps[2:]))

    total = run.total()
    assert (total.first, total.last) == (1, 5)
    assert total.seconds == pytest.approx(sum(s.seconds for s in run.steps))


def test_group_memory_is_worked_out_from_the_levels() -> None:
    """A group counts from what was in use before its first step.

    Step 1 starts with 1000 bytes in use, needs 100 more and keeps them. Step 2 starts
    with 1100 and goes up to 1250, so the group needed 250 at most. Step 2 ends 40
    below where it started, so the group only leaves 60 behind.
    """

    steps = (
        StepCost(1, "a", "_0", 1.0, (2,), 1000, 100, 100),
        StepCost(2, "b", "_1", 2.0, (3,), 1100, 150, -40),
    )
    group = combine("g", steps)

    assert group == GroupCost("g", 1, 2, 3.0, (3,), 1000, 250, 60)


def test_group_without_memory_has_no_memory() -> None:
    """Combining unmeasured steps leaves the group's memory fields None."""

    steps = (
        StepCost(1, "a", "_0", 1.0, (2,), None, None, None),
        StepCost(2, "b", "_1", 2.0, (3,), None, None, None),
    )
    group = combine("g", steps)

    assert (group.start_bytes, group.peak_bytes, group.added_bytes) == (None,) * 3


def test_a_step_that_frees_its_input_adds_nothing() -> None:
    """Deleting the input and keeping an output of the same size adds nothing."""

    siphon, signal = chain_with_freed_intermediates()
    run = siphon.measure(signal, memory=MemoryMode.TRACEMALLOC)
    output_bytes = run.outlets.single().values.nbytes

    for step in run.steps[1:]:
        assert step.peak_bytes == pytest.approx(output_bytes, rel=0.1)
        assert step.added_bytes == pytest.approx(0, abs=0.1 * output_bytes)


def test_levels_are_recorded_for_every_step(profile, raw_signal) -> None:
    """Every step notes what was in use before it, and a group takes the first one."""

    siphon = _branching_siphon(profile)
    run = siphon.measure(
        raw_signal, memory=MemoryMode.TRACEMALLOC, groups={"g": (2, 3)}
    )

    # Nothing is allocated between two steps, so a step must start with what the one
    # before it left. This checks that `start_bytes` is the real total in use.
    for step, following in zip(run.steps, run.steps[1:], strict=False):
        assert step.start_bytes is not None and step.added_bytes is not None
        level_after = step.start_bytes + step.added_bytes
        assert following.start_bytes == pytest.approx(level_after, abs=10_000)
    assert run.groups["g"].start_bytes == run.steps[1].start_bytes


def test_peak_level_counts_what_earlier_steps_still_hold() -> None:
    """The peak also counts an earlier output that is still needed."""

    siphon, signal = chain_with_freed_intermediates()
    run = siphon.measure(signal, memory=MemoryMode.TRACEMALLOC)
    output_bytes = run.outlets.single().values.nbytes

    peak_level, start = run.peak_level(), run.steps[0].start_bytes
    assert peak_level is not None and start is not None
    assert peak_level - start >= 2 * output_bytes


def test_levels_are_empty_without_memory(profile, raw_signal) -> None:
    """Without memory counting there are no memory numbers."""

    run = _branching_siphon(profile).measure(raw_signal)

    assert all(s.start_bytes is None for s in run.steps)
    assert run.total().start_bytes is None
    assert run.peak_level() is None


@pytest.mark.parametrize(
    ("span", "message"),
    [
        ((0, 2), "numbered 1 to 5"),
        ((1, 6), "numbered 1 to 5"),
        ((3, 1), "runs backwards"),
        (("nope", 2), "matches 0 steps"),
    ],
)
def test_bad_group_spans_are_rejected_before_running(
    profile, raw_signal, span, message
) -> None:
    """A span outside the pipeline, backwards, or with an unknown name fails."""

    siphon = _branching_siphon(profile)
    with pytest.raises(ValueError, match=message):
        siphon.measure(raw_signal, groups={"g": span})


def test_ambiguous_step_name_in_a_group_is_rejected(profile, raw_signal) -> None:
    """A name shared by several steps cannot bound a group; use the number."""

    siphon = Pipeline().then(Magnitude()).then(Magnitude()).compile(profile)
    with pytest.raises(ValueError, match="matches 2 steps"):
        siphon.measure(raw_signal, groups={"g": ("magnitude", "magnitude")})


def test_render_lists_steps_groups_and_total(profile, raw_signal) -> None:
    """The table names every step, each group with its span, and the total."""

    siphon = _branching_siphon(profile)
    run = siphon.measure(
        raw_signal, memory=MemoryMode.TRACEMALLOC, groups={"clean-up": (1, 2)}
    )
    text = str(run)

    assert "magnitude" in text and "mean" in text
    assert "1-2   clean-up" in text
    assert "1-5   total" in text
    assert "peak" in text and "added" in text


def test_total_memory_does_not_count_freed_intermediates() -> None:
    """Only one output is left at the end, and at most two exist at once.

    Guards against looking at the memory before a used-up input is deleted. Then every
    step seems to add its output for good, and the total counts all four.
    """

    siphon, signal = chain_with_freed_intermediates()
    run = siphon.measure(signal, memory=MemoryMode.TRACEMALLOC)
    output_bytes = run.outlets.single().values.nbytes
    total = run.total()

    assert total.added_bytes == pytest.approx(output_bytes, rel=0.1)
    assert total.peak_bytes == pytest.approx(2 * output_bytes, rel=0.1)
