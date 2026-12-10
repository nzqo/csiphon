"""Channel impulse response: complex subcarrier CSI to the delay-domain CIR."""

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
from csiphon.core.axes import Axis, AxisName
from csiphon.core.errors import LayoutError
from csiphon.core.layout import Layout
from csiphon.core.semantics import Representation, ValueKind
from csiphon.core.signal import Signal
from csiphon.pipeline.step import PointwiseStep
from csiphon.spec import Category, LayoutEffect, StepSpec, Streaming
from csiphon.steps.delay.delay_autocorrelation import (
    resolve_nfft,
    subcarrier_indices_of,
)


def cir_estimator(
    subcarriers: RealArray, taps: RealArray, nfft: int, ridge: float = 0.0
) -> SignalArray:
    """Matrix P (taps, subcarriers) that maps the CSI H to the CIR: `h = P @ H`.

    `taps` are the delay taps to estimate, in units of one DFT bin, and may be
    negative. With the full number of taps, P is the inverse DFT restricted to the
    observed subcarriers. With fewer taps, it is a least-squares fit that assumes
    the CIR has only those taps. A positive `ridge` adds that value to the diagonal
    of the normal equations, which keeps a wide tap range well conditioned.
    """

    # The forward model F[k, n] = exp(-j 2 pi k n / N) / sqrt(N): the CSI that delay
    # tap n produces on subcarrier k (CIRSense Eq. 5, with a unitary DFT).
    forward = np.exp(-2j * np.pi * np.outer(subcarriers, taps) / nfft) / np.sqrt(nfft)

    # Invert it to recover the taps from the observed CSI: G = (F^H F + lambda I)^-1
    # F^H. The paper does not specify lambda, but without it a wide tap range gave
    # ill-behaved CIRs, because the inverse can become ill-conditioned. Solving
    # (F^H F + lambda I) G = F^H avoids forming the inverse.
    if ridge == 0.0:
        return as_signal_array(np.linalg.pinv(forward))
    gram = forward.conj().T @ forward + ridge * np.eye(len(taps))
    return as_signal_array(np.linalg.solve(gram, forward.conj().T))


def fractional_shift_ramps(
    subcarriers: RealArray, nfft: int, max_shift_taps: float, shift_step_taps: float
) -> ComplexArray:
    """Phase ramps (shifts, subcarriers) that delay the paths by a fractional tap
    (Appendix D of CIRSense).

    Multiplying the CSI by `exp(2j * pi * k * s / nfft)` moves every path `s` taps
    earlier. Row j holds the ramp of the j-th shift. The shifts run from
    `-max_shift_taps` to `max_shift_taps` in steps of `shift_step_taps`, and the
    middle row is the shift of zero.
    """

    n_steps = round(max_shift_taps / shift_step_taps)
    shifts = np.arange(-n_steps, n_steps + 1) * shift_step_taps
    return as_complex_array(np.exp(2j * np.pi * np.outer(shifts, subcarriers) / nfft))


@dataclass(frozen=True, slots=True)
class ChannelImpulseResponse(PointwiseStep):
    """Estimate the channel impulse response from the complex subcarrier CSI.

    Inverts the frequency response H[k] to the delay domain, handling missing
    subcarriers (a DC gap) correctly. With the default `num_taps=None` it returns
    the full CIR (one tap per DFT bin); set `num_taps` to fit a shorter,
    better-conditioned CIR when you know it is sparse. `first_tap` may be negative,
    to see paths that arrive before the reference. Pointwise in time, so it streams
    exactly.

    Works on a reduced subcarrier axis (e.g. after SelectAxis). If `nfft` is None,
    we infer it from the span of the subcarrier indices.
    """

    num_taps: int | None = field(
        default=None, metadata={"doc": "CIR length in taps (full DFT length if None)"}
    )
    nfft: int | None = field(
        default=None,
        metadata={"doc": "DFT size (inferred from the subcarrier indices if None)"},
    )
    first_tap: int = field(
        default=0,
        metadata={"doc": "index of the first tap estimated (may be negative)"},
    )
    ridge: float = field(
        default=0.0,
        metadata={"doc": "diagonal loading of the least-squares fit (0 = none)"},
    )

    spec: ClassVar[StepSpec] = StepSpec(
        name="channel-impulse-response",
        summary="estimate the complex CIR by least squares over active subcarriers",
        category=Category.DELAY,
        admissible_values=(ValueKind.COMPLEX,),
        admissible_reprs=None,
        requires_axes=(AxisName.SUBCARRIER,),
        layout_effect=LayoutEffect(
            replaces=((AxisName.SUBCARRIER, AxisName.DELAY),),
            note="delay-domain response",
        ),
        streaming=Streaming.BATCH_EQUIVALENT,
    )

    def _taps_and_nfft(self, indices: RealArray) -> tuple[int, int]:
        """Resolve (num_taps, nfft): the full DFT length when num_taps is None."""

        nfft = resolve_nfft(indices, self.nfft)
        return (nfft if self.num_taps is None else self.num_taps), nfft

    def output_layout(self, layout: Layout) -> Layout:
        """Replace the subcarrier axis with the estimated complex delay taps."""

        self.require_inputs(layout)
        # Fails at compile time if the layout does not say which subcarriers it has.
        indices = subcarrier_indices_of(layout)

        num_taps, nfft = self._taps_and_nfft(indices)
        if not 1 <= num_taps <= nfft:
            raise LayoutError(
                f"num_taps={num_taps} must be in [1, {nfft}] (at most nfft)."
            )
        if self.ridge < 0:
            raise LayoutError(f"ridge must be >= 0, got {self.ridge}.")
        taps = range(self.first_tap, self.first_tap + num_taps)
        delay = Axis.static(AxisName.DELAY, tuple(taps), unit="tap")
        return layout.replace_axis(AxisName.SUBCARRIER, delay).with_representation(
            Representation.DELAY_RESPONSE
        )

    def transform_values(
        self, values: SignalArray, signal: Signal, out_layout: Layout
    ) -> SignalArray:
        """Estimate the CIR by a matmul with the least-squares estimator matrix."""

        # Move the subcarriers to the last axis so the matmul acts on them (..., n_sub).
        position = signal.layout.axis_position(AxisName.SUBCARRIER)
        channel = np.moveaxis(as_signal_array(values), position, -1)

        subcarriers = subcarrier_indices_of(signal.layout)
        num_taps, nfft = self._taps_and_nfft(subcarriers)

        # The estimator maps subcarriers to delay taps, so this matmul
        # turns the CSI into the estimated CIR.
        taps = np.arange(self.first_tap, self.first_tap + num_taps, dtype=float)
        estimator = cir_estimator(subcarriers, taps, nfft, self.ridge)
        cir = channel @ estimator.T
        return as_signal_array(np.moveaxis(cir, -1, position))
