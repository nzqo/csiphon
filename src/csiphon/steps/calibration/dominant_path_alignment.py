"""Domino's dominant-path alignment as a step.

Kong and Chen, "Domino: Dominant Path-Based Compensation for Hardware Impairments in
Modern Wi-Fi Sensing", ICASSP 2026, doi:10.1109/ICASSP55912.2026.11460776. It is also
the first stage of CIRSense (Kong and Chen, IEEE Trans. Mobile Comput., 2026,
doi:10.1109/TMC.2026.3678326), whose equation numbers we cite below.

Steps taken from the paper:

- Solve the CIR from the partial set of subcarriers by least squares (Eq. 5).
- Shift the CIR delays to put the strongest path (hopefully the LOS) at zero
  (Eq. 7 and Appendix D).
- Normalize to that path (Eq. 8).
"""
# The CIR-fit and shift-grid settings are shared with DynamicPathAlignment.
# pylint: disable=duplicate-code

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np

from csiphon.core.arrays import (
    ComplexArray,
    RealArray,
    SignalArray,
    as_complex_array,
    as_signal_array,
)
from csiphon.core.axes import AxisName
from csiphon.core.errors import LayoutError
from csiphon.core.layout import Layout
from csiphon.core.semantics import ValueKind
from csiphon.core.signal import Signal
from csiphon.pipeline.step import PointwiseStep
from csiphon.spec import Category, LayoutEffect, StepSpec, Streaming
from csiphon.steps.delay.channel_impulse_response import (
    cir_estimator,
    fractional_shift_ramps,
)
from csiphon.steps.delay.delay_autocorrelation import (
    resolve_nfft,
    subcarrier_indices_of,
)

# Trying every shift for a block of vectors makes an array of (vectors, shifts)
# numbers. Blocks keep that memory the same for a short and for a long recording.
_VECTORS_PER_BLOCK = 4096


@dataclass(frozen=True, slots=True)
class DominantPathAlignment(PointwiseStep):  # pylint: disable=too-many-instance-attributes
    """Shift every packet so its dominant path sits at delay zero, as Domino does.

    Commodity hardware adds a different timing offset to every packet, so the delay
    of every path jumps around. All paths of a packet share that offset, so it
    cancels once the packet is given relative to its dominant (strongest) path.
    For each packet, we:

    1. slide the CSI through fractional delays and find the shift that maximizes
       the magnitude of tap 0 of the least-squares CIR (CIRSense Eq. 5 and 7),
    2. apply that shift as a phase ramp across the subcarriers (Appendix D), which
       puts the dominant path at tap 0,
    3. divide by the complex value of tap 0, which gives the dominant path
       amplitude 1 and phase 0 (Eq. 8). This also cancels the carrier phase offset.

    The output is CSI again, with the same axes. Follow it with
    ChannelImpulseResponse (same `first_tap`, `num_taps`, `ridge`) for the
    cleaned CIR. Every vector of subcarriers is treated on its own, so all other
    axes (time, antennas, ...) only decide which vector it is. A packet of zeros
    stays zero.
    """

    first_tap: int = field(
        default=-30, metadata={"doc": "first tap of the CIR fit (negative: before 0)"}
    )
    num_taps: int = field(default=60, metadata={"doc": "number of taps of the CIR fit"})
    ridge: float = field(
        default=1e-2, metadata={"doc": "diagonal loading of the CIR fit (0 = none)"}
    )
    nfft: int | None = field(
        default=None,
        metadata={"doc": "DFT size (inferred from the subcarrier indices if None)"},
    )
    max_shift_taps: float = field(
        default=12.0, metadata={"doc": "largest shift tried in either direction, taps"}
    )
    shift_step_taps: float = field(
        default=0.05, metadata={"doc": "spacing of the shifts tried, taps"}
    )

    spec: ClassVar[StepSpec] = StepSpec(
        name="dominant-path-alignment",
        summary="shift each packet so its strongest path is at delay 0, amplitude 1",
        category=Category.CALIBRATION,
        admissible_values=(ValueKind.COMPLEX,),
        admissible_reprs=None,
        requires_axes=(AxisName.SUBCARRIER,),
        layout_effect=LayoutEffect(note="dominant path moved to delay 0"),
        streaming=Streaming.BATCH_EQUIVALENT,
    )

    def output_layout(self, layout: Layout) -> Layout:
        """The layout stays the same; only the values are aligned."""

        self.require_inputs(layout)

        # Fails at compile time if the layout does not say which subcarriers it has.
        subcarrier_indices_of(layout)

        if self.num_taps < 1:
            raise LayoutError(f"num_taps must be >= 1, got {self.num_taps}.")

        # Tap 0 must be contained, otherwise we cannot shift the path to it.
        if not self.first_tap <= 0 < self.first_tap + self.num_taps:
            raise LayoutError(
                f"taps {self.first_tap}..{self.first_tap + self.num_taps - 1} must "
                "include tap 0, the tap the dominant path is moved to."
            )
        if self.ridge < 0:
            raise LayoutError(f"ridge must be >= 0, got {self.ridge}.")
        if self.max_shift_taps <= 0 or self.shift_step_taps <= 0:
            raise LayoutError("max_shift_taps and shift_step_taps must be > 0.")
        return layout

    def transform_values(
        self, values: SignalArray, signal: Signal, out_layout: Layout
    ) -> SignalArray:
        """Align every vector of subcarriers."""

        # Put the subcarriers last and list all other positions as one long list of
        # vectors, since each vector is aligned on its own.
        position = signal.layout.axis_position(AxisName.SUBCARRIER)
        moved = np.moveaxis(as_complex_array(values), position, -1)
        vectors = moved.reshape(-1, moved.shape[-1])

        # Candidate shifts epsilon (a grid search for the argmax in Eq. 7), as the
        # Appendix D phase combs: phase_ramps[e, k] = exp(j 2 pi k epsilon_e / N).
        #
        # Shifting is a phase ramp over the subcarriers, and the CIR is linear in the
        # CSI. So for a CSI vector x[k], with ls_row the estimator's row of tap 0:
        #   tap0[e] = sum_k ls_row[k] * (x[k] * phase_ramps[e, k])
        #           = sum_k (ls_row[k] * phase_ramps[e, k]) * x[k]
        # Tap 0 after a shift is a fixed weighting of the unshifted CSI, with
        #   weights[e, k] = ls_row[k] * phase_ramps[e, k],
        # and trying every shift on a block of packets is one matrix product.
        subcarriers = subcarrier_indices_of(signal.layout)
        nfft = resolve_nfft(subcarriers, self.nfft)
        phase_ramps = fractional_shift_ramps(
            subcarriers, nfft, self.max_shift_taps, self.shift_step_taps
        )
        weights = phase_ramps * self._tap_zero_row(subcarriers, nfft)

        aligned = np.empty_like(vectors)
        for start in range(0, len(vectors), _VECTORS_PER_BLOCK):
            block = slice(start, start + _VECTORS_PER_BLOCK)
            aligned[block] = _align_block(vectors[block], phase_ramps, weights)

        return as_signal_array(np.moveaxis(aligned.reshape(moved.shape), -1, position))

    def _tap_zero_row(self, subcarriers: RealArray, nfft: int) -> ComplexArray:
        """The weighting of the CSI that gives tap 0 of the least-squares CIR."""

        # We only need the LS row that produces tap 0 during the search (Eq. 5
        # restricted to that tap).
        taps = np.arange(self.first_tap, self.first_tap + self.num_taps, dtype=float)
        estimator = cir_estimator(subcarriers, taps, nfft, self.ridge)
        return as_complex_array(estimator[0 - self.first_tap])


def _align_block(
    vectors: ComplexArray, phase_ramps: ComplexArray, weights: ComplexArray
) -> ComplexArray:
    """Shift vectors to put their strongest path at tap 0, with amplitude 1."""

    # Eq. 7: the magnitude of the CIR at tap 0 after shift e. For every vector v and
    # shift e:
    #   tap_zero[v, e] = weights[e, :] @ vectors[v, :]
    # computed as vectors @ weights.T, which gives (vectors, shifts). This uses the
    # Appendix D statement again, since the phase ramps are folded into the weights.
    # Then pick the best shift per vector (maximize |tap 0|).
    tap_zero = vectors @ weights.T
    best = np.abs(tap_zero).argmax(axis=1)
    reference = tap_zero[np.arange(len(vectors)), best]

    # Eq. 8: apply each vector's best shift, phase_ramps[best][k] = exp(j 2 pi k
    # epsilon / N), and normalize by the reference tap, tap 0 after shifting (which
    # is `reference`). A vector of zeros has no path and stays zero, rather than
    # turning into NaN.
    scale = np.zeros_like(reference)
    np.divide(1.0, reference, out=scale, where=reference != 0)
    return as_complex_array(vectors * phase_ramps[best] * scale[:, None])
