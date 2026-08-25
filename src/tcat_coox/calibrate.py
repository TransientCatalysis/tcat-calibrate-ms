"""Raw ion counts to mole fractions, for the PSU CO-oxidation quadrupole.

The chain has four stages and the workbook applies all four before anything the
earlier pass ingested. In order:

1. Cracking deconvolution. Each channel loses the fraction of another species'
   signal that lands on its mass. CO2 contributes to both the CO and the O2
   channel; CO contributes to the O2 channel.
2. Pressure normalisation. The CO2 channel is scaled toward the pressure its
   sensitivity was determined at, because a quadrupole's count rate tracks
   chamber pressure.
3. Baseline subtraction. The CO2 channel loses a CO-tracking background plus a
   constant -- empirical to this rig, not a cracking split.
4. Sensitivity. A linear map to mole fraction. O2 alone is calibrated against
   counts-per-pressure rather than counts.

Between 3 and 4 the CO2 channel is CLAMPED at zero, and that clamp is why this
module exists in its present form rather than as a one-line matrix multiply:
18.4% of the CO2 points in this corpus sit exactly on it.

What the clamp destroys is worth stating precisely, because the loose version
invites the mistake that produced the clamp in the first place. The number this
chain emits is not a concentration; it is sensitivity x (counts - background), a
noisy ESTIMATOR of a concentration. Under additive zero-mean noise its
expectation is the true value, so realisations below zero are exactly what an
estimator does when the true value is near zero -- they are not impossible
readings to be repaired. Clamping them replaces an unbiased estimator with
`max(x, 0)`, whose expectation exceeds the truth wherever the truth is small, so
the clamped channel is a BIASED estimator of the model's own prediction, biased
upward wherever CO2 is lowest. That is the defect, and `floor_policy=preserve` is
what avoids it.

WHERE the clamped points actually fall is worth knowing, because it decides how
much the defect costs. On this corpus 741 of 748 land OUTSIDE the modulated
window -- 229 in the O2-only lead-in before the first CO pulse, 512 in the tail
after the last one -- and none at all while CO is on. So the clamp damages the
dead time, not the experiment, and its measured cost is correspondingly small.
That is a property of this geometry rather than a general guarantee: a lower
conversion or a higher floor would push clamping into the modulated window.

So `floor_policy` is a hashed parameter with two settings, and both are useful:
"apply" reproduces the workbook bit for bit, which is what makes the M3
reproduction checkable at all; "preserve" keeps the pre-clamp value, which is
the unbiased (if occasionally negative) estimate. Either way the censoring flag
marks the same points, because it records where the floor WOULD bind, not what
was done about it.

Structure lives here; every number comes from the calibration artifacts.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Stage:
    """How one calibrated channel is built from raw count columns."""

    source: str
    #: (matrix key, contributing count column, "raw" | "corrected")
    subtract: tuple = ()
    #: Count column to divide by before the linear map, if any.
    divide_by: str | None = None


#: The chain for this instrument. Which channels interfere with which is a fact
#: about the mass spectrum and belongs in code; the fractions are data.
#:
#: The "corrected" marker on CO->O is not decoration. The workbook subtracts the
#: CO contribution to the O2 channel using CO AFTER its own deconvolution, and
#: using the raw column instead shifts O2 by the CO2 cracking contribution --
#: small, systematic, and invisible without the formula in front of you.
CHAIN: dict[str, Stage] = {
    "co_frac": Stage("co_counts", subtract=(("CO2->CO", "co2_counts", "raw"),)),
    "ar_frac": Stage("ar_counts"),
    "co2_frac": Stage("co2_counts"),
    "o2_frac": Stage("o2_counts",
                     subtract=(("CO2->O", "co2_counts", "raw"),
                               ("CO->O", "co_counts", "corrected")),
                     divide_by="pressure_torr"),
}

#: Evaluation order. CO must be deconvolved before O2 consumes it.
ORDER = ("co_frac", "ar_frac", "co2_frac", "o2_frac")

FLOOR_POLICIES = ("apply", "preserve")


@dataclass
class Calibrated:
    """Mole fractions, plus what had to be said about them."""

    columns: dict[str, np.ndarray] = field(default_factory=dict)
    #: channel -> boolean mask, True where the calibration's floor would bind.
    censored: dict[str, np.ndarray] = field(default_factory=dict)
    #: channel -> what the floor is, for the dataset's censoring block.
    floors: dict[str, float] = field(default_factory=dict)


class CalibrationError(ValueError):
    """The calibration and the data do not describe each other."""


def _entry_for(calibration: dict, when: str | None = None) -> dict:
    """The applicable entry. One entry is the common case and the degenerate
    case of a time-indexed calibration, so there is no branch for it."""
    entries = calibration.get("entries") or []
    if not entries:
        raise CalibrationError(
            f"calibration {calibration.get('calibration_id')} has no entries"
        )
    if when is None or len(entries) == 1:
        return entries[0]
    applicable = [e for e in entries if e.get("valid_from", "") <= when]
    if not applicable:
        raise CalibrationError(
            f"no calibration entry valid at {when}; earliest is "
            f"{entries[0].get('valid_from')}"
        )
    return applicable[-1]


def apply_calibration(
    counts: dict[str, np.ndarray],
    sensitivity: dict,
    fragmentation: dict,
    *,
    floor_policy: str = "apply",
    when: str | None = None,
) -> Calibrated:
    """Run the chain. `counts` are the raw columns; the dicts are the artifacts."""
    if floor_policy not in FLOOR_POLICIES:
        raise CalibrationError(
            f"floor_policy must be one of {FLOOR_POLICIES}, got {floor_policy!r}"
        )

    channels = _entry_for(sensitivity, when).get("channels") or {}
    matrix = _entry_for(fragmentation, when).get("matrix") or {}

    missing = [name for name in ORDER if name not in channels]
    if missing:
        raise CalibrationError(
            f"calibration {sensitivity.get('calibration_id')} has no coefficients "
            f"for {missing}; this spoke's chain needs all of {list(ORDER)}"
        )

    out = Calibrated()
    corrected: dict[str, np.ndarray] = {}

    for name in ORDER:
        stage = CHAIN[name]
        coefficients = channels[name]

        if stage.source not in counts:
            raise CalibrationError(
                f"channel {name} is calibrated from {stage.source!r}, which is not "
                f"a column of this dataset (has: {sorted(counts)})"
            )
        signal = np.array(counts[stage.source], dtype=float)

        for key, column, which in stage.subtract:
            if key not in matrix:
                raise CalibrationError(
                    f"channel {name} needs cracking fraction {key!r}, absent from "
                    f"calibration {fragmentation.get('calibration_id')} "
                    f"(has: {sorted(matrix)})"
                )
            contributor = (corrected[_channel_of(column)] if which == "corrected"
                           else np.array(counts[column], dtype=float))
            signal = signal - float(matrix[key]) * contributor

        normalization = coefficients.get("pressure_normalization")
        if normalization:
            signal = _normalize_pressure(signal, counts, normalization)

        baseline = coefficients.get("baseline")
        if baseline:
            drive = 0.0
            if baseline.get("source_channel"):
                drive = np.array(counts[baseline["source_channel"]], dtype=float)
            signal = signal - (float(baseline.get("slope", 0.0)) * drive
                               + float(baseline["intercept"]))

        floor = coefficients.get("floor")
        if floor is not None:
            mask = signal < float(floor)
            out.censored[name] = mask
            out.floors[name] = float(floor)
            if floor_policy == "apply":
                signal = np.maximum(signal, float(floor))

        corrected[name] = signal

        argument = signal
        if stage.divide_by is not None:
            pressure = np.array(counts[stage.divide_by], dtype=float)
            with np.errstate(divide="ignore", invalid="ignore"):
                argument = signal / pressure
        out.columns[name] = (float(coefficients["sensitivity"]) * argument
                             + float(coefficients.get("offset", 0.0)))

    return out


def _channel_of(count_column: str) -> str:
    """co_counts -> co_frac. The corrected intermediate is keyed by channel."""
    return count_column.replace("_counts", "_frac")


def _normalize_pressure(signal, counts, normalization) -> np.ndarray:
    column = normalization["pressure_channel"]
    if column not in counts:
        raise CalibrationError(
            f"pressure normalisation reads {column!r}, which is not a column of "
            f"this dataset (has: {sorted(counts)})"
        )
    pressure = np.array(counts[column], dtype=float)
    reference = float(normalization["reference_pressure"])
    form = normalization.get("form", "linear_scale")
    if form == "linear_scale":
        return signal + signal * (reference - pressure) / reference
    if form == "ratio":
        return signal * reference / pressure
    raise CalibrationError(f"unknown pressure normalisation form {form!r}")
