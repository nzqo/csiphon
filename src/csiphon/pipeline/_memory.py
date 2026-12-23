"""Counting the memory that steps use, for `Siphon.measure`.

To compare steps, we need to know how much memory each of them takes. Python's
tracemalloc can tell us, but it misses what compiled libraries allocate, and it
slows the steps down, which spoils the timings from the same run. The operating
system has neither problem, but it only knows about the process as a whole.
"""

import ctypes
import os
import sys
import tracemalloc
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path


class MemoryMode(StrEnum):
    """Picks where `Siphon.measure` gets its memory numbers from, if at all."""

    # fmt: off
    OFF         = "off"          # only measure time
    TRACEMALLOC = "tracemalloc"  # ask Python, which slows the steps down
    RSS         = "rss"          # ask the operating system (Linux and macOS)
    # fmt: on


@dataclass(frozen=True, slots=True)
class MemoryCounter:
    """This bundles a call to find how much memory is in use and the peak memory,
    together with one to reset the peak (so the peak doesn't refer to something from
    ages ago).

    We set these functions depending on `MemoryMode`.
    """

    # fmt: off
    read       : Callable[[], tuple[int, int]]   # returns (in use, peak), in bytes
    reset_peak : Callable[[], None]              # starts the peak over from now
    # fmt: on


@contextmanager
def memory_counter(mode: MemoryMode) -> Iterator[MemoryCounter | None]:
    """Gives you the `MemoryCounter` for `mode`, or None if we don't count memory.

    It is a context manager because tracemalloc has to be switched on for the
    measurement, and off again afterwards.
    """

    # Without this, `True` or a typo would fall through to tracemalloc below, and you
    # would get other numbers than you asked for without noticing.
    mode = MemoryMode(mode)

    if mode is MemoryMode.OFF:
        yield None
        return
    if mode is MemoryMode.RSS:
        yield _process_counter()
        return

    # Someone else may be tracing already, to look at their own allocations. Stopping
    # tracemalloc would throw their data away, so we only stop it if we started it.
    start_tracing = not tracemalloc.is_tracing()
    if start_tracing:
        tracemalloc.start()
    try:
        yield MemoryCounter(tracemalloc.get_traced_memory, tracemalloc.reset_peak)
    finally:
        if start_tracing:
            tracemalloc.stop()


def _process_counter() -> MemoryCounter:
    """The `MemoryCounter` that asks the operating system, which differs per system."""

    # We measure steps one by one, so each step's memory has to show up in its own
    # peak. By default, Linux (glibc) and macOS keep some freed memory to reuse it.
    # A later step that gets such memory asks the system for nothing new, so it does
    # not count towards that step's peak. An environment variable turns this off on
    # each system. We cannot set it ourselves, because it is only read when a
    # process starts, so we require it.
    if sys.platform == "linux":
        _require_variable("MALLOC_MMAP_THRESHOLD_", "131072")
        return MemoryCounter(_read_linux, _reset_linux_peak)

    if sys.platform == "darwin":
        _require_variable("MallocLargeCache", "0")
        return MemoryCounter(_read_macos, _reset_macos_peak)

    raise RuntimeError(f"MemoryMode.RSS needs Linux or macOS, not '{sys.platform}'.")


def _require_variable(name: str, value: str) -> None:
    """Raise unless the environment variable `name` is set to `value`."""

    if os.environ.get(name) != value:
        raise RuntimeError(
            f"MemoryMode.RSS needs the environment variable {name}={value}, set "
            "before Python starts."
        )


def _read_linux() -> tuple[int, int]:
    """How much RAM the process holds right now, and its peak, in bytes."""

    # Python has no function for the peak we can reset, but Linux describes every
    # process in a text file, one "name: value" per line, such as "VmRSS:  5120 kB".
    lines = Path("/proc/self/status").read_text(encoding="utf-8").splitlines()
    status = dict(line.split(":", 1) for line in lines)

    # VmRSS is the RAM we hold now, VmHWM ("high water mark") the most we held since
    # the last reset.
    current = int(status["VmRSS"].split()[0]) * 1024
    peak = int(status["VmHWM"].split()[0]) * 1024
    return current, peak


def _reset_linux_peak() -> None:
    """Start the peak over, so it only covers what happens from now on."""

    # Left alone, the peak covers the whole life of the process, so a small step after
    # a big one would report the big one's peak. Writing "5" here resets it (`man 5
    # proc`).
    Path("/proc/self/clear_refs").write_text("5", encoding="utf-8")


def _read_macos() -> tuple[int, int]:
    """How much memory the process holds right now, and its peak, in bytes.

    macOS calls this the "physical footprint": the RAM we use, plus what it has
    compressed to save space. We use it because it is the number for which macOS
    keeps a peak that we can reset.
    """

    # There is no Python function for this, but there is a C function. We hand it an
    # empty block of memory and it writes its numbers in there. <sys/resource.h> calls
    # the block `rusage_info_v4`. It is 37 numbers long, and we need two of them.
    usage = (ctypes.c_uint64 * 37)()
    # Tells the function which block layout we expect, the `v4` of the name above.
    version = 4
    _call_macos("proc_pid_rusage", version, usage)

    footprint = usage[9]  # the field `ri_phys_footprint`
    peak = usage[35]  # the field `ri_interval_max_phys_footprint`
    return footprint, peak


def _reset_macos_peak() -> None:
    """Start the peak over, so it only covers what happens from now on."""

    _call_macos("proc_reset_footprint_interval")


def _call_macos(function_name: str, *arguments: object) -> None:
    """Call one of the C functions of macOS for our process, and raise if it fails."""

    # `CDLL(None)` gives us the C functions that are already loaded into Python.
    library = ctypes.CDLL(None, use_errno=True)

    # Both functions we call want the process id first, and return 0 if all went well.
    function = getattr(library, function_name)
    if function(os.getpid(), *arguments):
        raise OSError(ctypes.get_errno(), f"{function_name} failed")
