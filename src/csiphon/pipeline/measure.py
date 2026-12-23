"""Run a recording through a pipeline and see what every step costs.

`measure` works like `pour`, but also gives you one `StepCost` per step with its
time and, if you want, its memory. Neighbouring steps can be summed up into a
`GroupCost`, for when you think of them as one stage.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

from csiphon.core.signal import Signal
from csiphon.pipeline._memory import MemoryCounter, MemoryMode, memory_counter
from csiphon.pipeline.merges import Junction
from csiphon.pipeline.runners import (
    Outlets,
    _new_rate_checks,
    _run_node,
    _seed_inlets,
    last_readers,
    release_spent_lines,
)

if TYPE_CHECKING:
    from csiphon.pipeline.pipeline import Node, Siphon


# A step is named by its 1-based number (as describe() prints it) or its op name.
StepRef = int | str
GroupSpans = Mapping[str, tuple[StepRef, StepRef]]


# These only hold data, so the many fields that pylint complains about are fine.
@dataclass(frozen=True, slots=True)
class StepCost:  # pylint: disable=too-many-instance-attributes
    """What one step cost: its time and, if we counted it, its memory.

    The peak and added memory are counted from what was in use when the step started,
    so that they describe this step and not the ones before it. `start_bytes` plus one
    of them gives the total in use. All are in bytes, and None with `MemoryMode.OFF`.
    """

    # fmt: off
    number      : int              # 1-based, as describe() numbers the steps
    name        : str              # name of the step (merge: how it merges)
    output      : str              # id of the output, which later steps read
    seconds     : float            # how long the step ran
    shape       : tuple[int, ...]  # shape of what came out
    start_bytes : int | None       # what was in use before the step
    peak_bytes  : int | None       # how much more than that it needed at most
    added_bytes : int | None       # how much more than that it left behind
    # fmt: on


# These only hold data, so the many fields that pylint complains about are fine.
@dataclass(frozen=True, slots=True)
class GroupCost:  # pylint: disable=too-many-instance-attributes
    """The same as `StepCost`, for the steps `first` to `last` taken together."""

    # fmt: off
    name        : str
    first       : int              # number of the first step
    last        : int              # number of the last step
    seconds     : float            # all their times added up
    shape       : tuple[int, ...]  # shape of what came out at the end
    start_bytes : int | None       # what was in use before the first step
    peak_bytes  : int | None       # how much more than that they needed at most
    added_bytes : int | None       # how much more than that they left behind
    # fmt: on


def combine(name: str, steps: Sequence[StepCost]) -> GroupCost:
    """Sum up neighbouring steps into one `GroupCost`."""

    seconds = sum(step.seconds for step in steps)
    first, last, shape = steps[0].number, steps[-1].number, steps[-1].shape

    # A group's numbers count from the start of its first step, but each step's numbers
    # count from its own start, so we can't compare their peaks as they are. We add each
    # start back to get totals in use, and subtract the first start at the end. We count
    # memory either for all steps or for none.
    starts: list[int] = []
    peaks: list[int] = []
    ends: list[int] = []

    for step in steps:
        if (
            step.start_bytes is None
            or step.peak_bytes is None
            or step.added_bytes is None
        ):
            return GroupCost(name, first, last, seconds, shape, None, None, None)
        starts.append(step.start_bytes)
        peaks.append(step.start_bytes + step.peak_bytes)
        ends.append(step.start_bytes + step.added_bytes)

    start = starts[0]
    return GroupCost(
        name, first, last, seconds, shape, start, max(peaks) - start, ends[-1] - start
    )


@dataclass(frozen=True, slots=True)
class MeasuredRun:
    """What `measure` returns: the outputs, plus what the steps and groups cost."""

    # fmt: off
    outlets : Outlets
    steps   : tuple[StepCost, ...]   # one per step, in the order run
    groups  : dict[str, GroupCost]   # the groups the caller asked for
    # fmt: on

    def total(self) -> GroupCost:
        """All steps summed up into one."""

        return combine("total", self.steps)

    def peak_level(self) -> int | None:
        """The most memory that was in use at any point, or None if we didn't count.

        With `RSS` this is everything the process holds, including the data you loaded
        before. tracemalloc only knows about memory allocated after it was switched on.
        `measure` switches it on itself, so if you want your input counted, call
        `tracemalloc.start()` before loading it.
        """

        total = self.total()
        if total.start_bytes is None or total.peak_bytes is None:
            return None
        return total.start_bytes + total.peak_bytes

    def __str__(self) -> str:
        """Render the per-step table, then the groups and the total."""

        return self.render()

    def render(self) -> str:
        """A plain-text table of every step's cost, the groups, and the total."""

        has_memory = any(step.peak_bytes is not None for step in self.steps)
        header = ["step", "name", "time", "shape"]
        rows = [
            [str(step.number), step.name, _seconds(step.seconds), str(step.shape)]
            for step in self.steps
        ]
        for group in (*self.groups.values(), self.total()):
            span = f"{group.first}-{group.last}"
            rows.append([span, group.name, _seconds(group.seconds), str(group.shape)])

        if has_memory:
            header += ["peak", "added"]
            costs: list[StepCost | GroupCost] = [
                *self.steps,
                *self.groups.values(),
                self.total(),
            ]
            for row, cost in zip(rows, costs, strict=True):
                row += [_bytes(cost.peak_bytes), _bytes(cost.added_bytes)]

        widths = [
            max(len(row[i]) for row in [header, *rows]) for i in range(len(header))
        ]
        lines = [_row(header, widths), _row(["-" * w for w in widths], widths)]
        lines += [_row(row, widths) for row in rows]
        return "\n".join(lines)


def _row(cells: list[str], widths: list[int]) -> str:
    """One table line; the time column is right-aligned, the rest left."""

    padded = [
        cell.rjust(width) if i == 2 else cell.ljust(width)
        for i, (cell, width) in enumerate(zip(cells, widths, strict=True))
    ]
    return "  " + "  ".join(padded).rstrip()


def _seconds(seconds: float) -> str:
    """Wall time in the unit that keeps it readable (µs, ms, or s)."""

    if seconds < 1e-3:
        return f"{seconds * 1e6:.0f} µs"
    if seconds < 1.0:
        return f"{seconds * 1e3:.2f} ms"
    return f"{seconds:.3f} s"


def _bytes(count: int | None) -> str:
    """A byte count in binary units (B, KiB, MiB, GiB); '-' when not measured."""

    if count is None:
        return "-"
    size = float(count)
    for unit in ("B", "KiB", "MiB"):
        if abs(size) < 1024.0:
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} GiB"


def measure(
    siphon: Siphon,
    signals: Signal | Mapping[str, Signal],
    *,
    memory: MemoryMode,
    groups: GroupSpans | None,
) -> MeasuredRun:
    """Run a whole recording through a siphon and measure every step.

    With `memory` you pick how memory is counted:

    - `OFF`: it isn't, you only get times.
    - `TRACEMALLOC`: we ask tracemalloc. It misses what compiled libraries (numba,
      parts of scipy) allocate, and it slows the steps down, so don't trust the times.
    - `RSS`: we ask the operating system (Linux and macOS). This includes the compiled
      libraries and leaves the times alone. But it counts the whole process, other
      threads too, and only in whole memory pages.

    `RSS` needs an environment variable, set before you start Python, and raises an
    error without it. By default, freed memory is kept around for later requests. A
    step that gets such memory asks the system for nothing new, so its peak would
    read too low, possibly zero. The variable turns this off:

    - Linux: `MALLOC_MMAP_THRESHOLD_=131072`
    - macOS: `MallocLargeCache=0`

    Don't expect exact numbers from `RSS` even then. Some freed memory may still be
    kept, and on machines with many cores Linux can be off by a few MiB.
    """

    # Check the groups first, so a typo doesn't cost you a whole run.
    spans = {
        name: _resolve_span(siphon.nodes, name, span)
        for name, span in (groups or {}).items()
    }

    with memory_counter(memory) as counter:
        env = _seed_inlets(
            siphon, signals, _new_rate_checks(siphon), allow_partial=False
        )
        last_reader = last_readers(siphon)
        steps: list[StepCost] = []
        for number, node in enumerate(siphon.nodes, start=1):
            release = partial(
                release_spent_lines, env, siphon, node, number - 1, last_reader
            )
            steps.append(_measure_node(number, node, env, counter, release))

    outlets = Outlets({display: env[line] for display, line in siphon.outlets.items()})
    named = {
        name: combine(name, steps[first - 1 : last])
        for name, (first, last) in spans.items()
    }
    return MeasuredRun(outlets, tuple(steps), named)


def _measure_node(
    number: int,
    node: Node,
    env: dict[str, Signal],
    counter: MemoryCounter | None,
    release: Callable[[], None],
) -> StepCost:
    """Run one step, store its output in `env` and return what it cost.

    `env` is where the data between steps lives. Calling `release` removes whatever no
    later step will read.
    """

    # The peak is the most in use since the last reset. We reset it right before the
    # step, otherwise an earlier, bigger step would show up as this step's peak.
    start = None
    if counter:
        start, _ = counter.read()
        counter.reset_peak()

    # Don't put the inputs into a variable. It would keep them alive through `release`
    # below, and they would be counted as left behind by this step.
    started = time.perf_counter()
    env[node.output] = _run_node(node, [env[line] for line in node.inputs])
    seconds = time.perf_counter() - started
    shape = env[node.output].values.shape

    peak = None
    if counter:
        _, peak = counter.read()

    # `added_bytes` should be what this step leaves in memory for the rest of the run.
    # Inputs that no later step reads are about to be deleted, so we delete them before
    # we look. Otherwise the totals would add up memory that is long gone.
    release()

    peak_bytes = added_bytes = None
    if counter and start is not None and peak is not None:
        end, _ = counter.read()
        peak_bytes = peak - start
        added_bytes = end - start

    return StepCost(
        number=number,
        name=_step_name(node),
        output=node.output,
        seconds=seconds,
        shape=shape,
        start_bytes=start,
        peak_bytes=peak_bytes,
        added_bytes=added_bytes,
    )


def _step_name(node: Node) -> str:
    """What we call a step in the results. For a merge, that is how it merges."""

    return node.op.display_name if isinstance(node.op, Junction) else node.op.name


def _resolve_span(
    nodes: Sequence[Node], group: str, span: tuple[StepRef, StepRef]
) -> tuple[int, int]:
    """Turn a `(first, last)` pair of step numbers or names into step numbers."""

    first = _resolve_step(nodes, group, span[0])
    last = _resolve_step(nodes, group, span[1])
    if first > last:
        raise ValueError(
            f"Group '{group}' runs backwards: step {first} comes after step {last}."
        )
    return first, last


def _resolve_step(nodes: Sequence[Node], group: str, ref: StepRef) -> int:
    """A step number as given, or the number of the one step with that name."""

    if isinstance(ref, int):
        if not 1 <= ref <= len(nodes):
            raise ValueError(
                f"Group '{group}' names step {ref}; steps are numbered 1 to "
                f"{len(nodes)}."
            )
        return ref

    names = [_step_name(node) for node in nodes]
    matches = [number for number, name in enumerate(names, start=1) if name == ref]
    if len(matches) != 1:
        raise ValueError(
            f"Group '{group}' names step '{ref}', which matches {len(matches)} steps "
            f"(available: {names}); use the step number to pick one."
        )
    return matches[0]
