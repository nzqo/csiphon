"""Where a measured run gets its memory numbers from.

tracemalloc counts what Python allocates. The operating system knows how much
memory the whole process holds, which includes compiled code and does not slow the
run. Both keep a high-water mark that we can reset before each step.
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
    """How a measured run counts the memory of a step.

    OFF does not count. TRACEMALLOC counts what Python allocates, numpy arrays
    included, and slows the run. RSS asks the operating system what the whole
    process holds (Linux and macOS).
    """

    # fmt: off
    OFF         = "off"
    TRACEMALLOC = "tracemalloc"
    RSS         = "rss"
    # fmt: on


@dataclass(frozen=True, slots=True)
class MemoryCounter:
    """The two things a measured run needs from whoever counts the memory.

    Around every step, the run reads the level, resets the peak, runs the step and
    reads again. tracemalloc, Linux and macOS each provide these two functions, so
    the run does not need to know which one it is using.
    """

    # fmt: off
    read       : Callable[[], tuple[int, int]]   # returns (current, peak) in bytes
    reset_peak : Callable[[], None]              # sets the peak back to current
    # fmt: on


@contextmanager
def memory_counter(mode: MemoryMode) -> Iterator[MemoryCounter | None]:
    """The counter for a memory mode, or None if memory is not measured.

    With tracemalloc, tracing runs as long as the context is open.
    """

    # Rejects anything that is not a mode, such as a misspelled string.
    mode = MemoryMode(mode)

    if mode is MemoryMode.OFF:
        yield None
        return
    if mode is MemoryMode.RSS:
        yield _process_counter()
        return

    # Only start (and stop) tracing when nobody else is tracing already.
    start_tracing = not tracemalloc.is_tracing()
    if start_tracing:
        tracemalloc.start()
    try:
        yield MemoryCounter(tracemalloc.get_traced_memory, tracemalloc.reset_peak)
    finally:
        if start_tracing:
            tracemalloc.stop()


def _process_counter() -> MemoryCounter:
    """The counter of the whole process, as this operating system provides it."""

    if sys.platform == "linux":
        return MemoryCounter(_read_linux, _reset_linux_peak)

    if sys.platform == "darwin":
        # macOS keeps freed memory to hand it out again. A later step that gets such
        # memory would seem to use none. This variable turns that off. It has to be
        # set before Python starts, because that is when macOS reads it. Its name is
        # Apple's, hence not in capitals.
        if os.environ.get("MallocLargeCache") != "0":  # noqa: SIM112
            raise RuntimeError(
                "MemoryMode.RSS on macOS needs the environment variable "
                "MallocLargeCache=0, set before Python starts."
            )
        return MemoryCounter(_read_macos, _reset_macos_peak)

    raise RuntimeError(f"MemoryMode.RSS needs Linux or macOS, not '{sys.platform}'.")


def _read_linux() -> tuple[int, int]:
    """Resident memory and its peak, in bytes."""

    # Linux describes the running process in this text file, one "name: value" per
    # line, for example "VmRSS:     5120 kB".
    lines = Path("/proc/self/status").read_text(encoding="utf-8").splitlines()
    status = dict(line.split(":", 1) for line in lines)

    # VmRSS is the memory in use now, VmHWM ("high water mark") its peak.
    current = int(status["VmRSS"].split()[0]) * 1024
    peak = int(status["VmHWM"].split()[0]) * 1024
    return current, peak


def _reset_linux_peak() -> None:
    """Set the peak resident memory back to the current level."""

    # Writing "5" to this file is how Linux is asked to do that, see `man 5 proc`.
    Path("/proc/self/clear_refs").write_text("5", encoding="utf-8")


def _read_macos() -> tuple[int, int]:
    """The physical footprint of the process and its peak, in bytes.

    The footprint is what Activity Monitor shows: resident memory, plus memory the
    system has compressed.
    """

    # macOS reports this through a C function that fills a block of memory we hand
    # to it. The block is `rusage_info_v4` from <sys/resource.h>: 37 numbers of
    # 8 bytes each, of which we need two.
    usage = (ctypes.c_uint64 * 37)()
    version = 4
    _call_macos("proc_pid_rusage", version, usage)

    footprint = usage[9]  # the field `ri_phys_footprint`
    peak = usage[35]  # the field `ri_interval_max_phys_footprint`
    return footprint, peak


def _reset_macos_peak() -> None:
    """Set the peak footprint back to the current level."""

    _call_macos("proc_reset_footprint_interval")


def _call_macos(function_name: str, *arguments: object) -> None:
    """Call a macOS C function about this process, and raise if it fails."""

    # Python has no wrapper for these functions, so we call them through ctypes.
    # `CDLL(None)` finds the functions that are already loaded into the process.
    library = ctypes.CDLL(None, use_errno=True)

    # Both functions take the process id first and return 0 on success.
    function = getattr(library, function_name)
    if function(os.getpid(), *arguments):
        raise OSError(ctypes.get_errno(), f"{function_name} failed")
