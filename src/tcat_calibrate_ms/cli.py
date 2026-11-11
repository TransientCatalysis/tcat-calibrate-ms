"""`tcat-calibrate`: the CLI, split out of tcat_coox/tools.py on 2026-09-08 by call graph --
every name here is reachable from this tool's registration and no other tool's.

The original tools.py docstring, for the record:

---

The three conforming commands this spoke provides.

    tcat-ingest-coox     --manifest <dataset.json>      -> canonical artifact
    tcat-calibrate-coox  --in RAW --in CAL              -> derived artifact
    tcat-fit-coox        --in CONC [--in CONC ...]      -> uncertainty ensemble

Each is checked black-box against the hub's declaration:

    tcat-conform tcat-fit-coox --as tcat-fit

The contract obligations -- exactly one artifact id on stdout, deterministic
ids, `--dry-run` that writes nothing, atomic commit, a provenance record -- are
carried by the SDK's `Tool`. What is left here is the three things only this
spoke knows: its flags, which of them enter the hash, and what to write.
"""

from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
from tcat_calibrate_ms import __version__  # noqa: E402
from tcat_tool.sdk.contract import RunContext, Tool, ToolError, entry_point
from . import calibrate
from tcat_kinetics import data
from tcat_kinetics._cli import _short_name  # noqa: F401

#: This repository, stamped into every record this tool writes (not hashed:
#: the identity is the source digest; this says where that source lives).
SPOKE = "tcat-calibrate-ms"


def _calibrate_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--interpolation", default="hold_constant",
                   help="interpolation rule from the hub's registry")
    p.add_argument("--sensor-model", default="ms-deconvolved-linear",
                   help="sensor model name from the hub's registry")
    p.add_argument("--floor-policy", default="apply",
                   choices=calibrate.FLOOR_POLICIES,
                   help="apply: clamp at the calibration's floor, reproducing the "
                        "source export. preserve: keep the pre-clamp value, which "
                        "is the unbiased estimate. Either way the censoring flag "
                        "marks the same points")


#: The sensor models this spoke implements. `sensor_model` was hashed and never read
#: until 2026-10-04 (one chain, whatever the name said); a value not listed here is
#: now refused rather than silently given the default chain.
DECONVOLVED = "ms-deconvolved-linear"
CLOSURE = "ms-relative-closure"
SENSOR_MODELS = (DECONVOLVED, CLOSURE)


def _calibrate_hashed(args, params: dict) -> dict:
    """Everything that changes the numbers, and nothing that does not.

    floor_policy belongs here and it is not a formality: the two settings differ
    on a substantial share of the CO2 points in the measured corpus. Left unhashed, a clamped trace and
    an unclamped one would collide on the same artifact id and the cache would
    hand back whichever ran first, forever.
    """
    out = dict(params)
    out.setdefault("interpolation", args.interpolation)
    if args.sensor_model is not None:
        out.setdefault("sensor_model", args.sensor_model)
    # The closure chain has no floor, so floor_policy means nothing there and is
    # canonicalised away -- otherwise one computation would carry two ids. Under the
    # deconvolved chain it stays hashed exactly as before, so no existing id moves.
    if out.get("sensor_model") != CLOSURE:
        out.setdefault("floor_policy", args.floor_policy)
    return out


def _read_calibrations(ctx, count: int) -> dict[str, dict]:
    """The calibration inputs, keyed by kind.

    Two are required and the chain needs both: a sensitivity without a cracking
    matrix cannot deconvolve, and a matrix without sensitivities cannot reach
    mole fractions. Refusing a partial pair is better than applying half a
    calibration and labelling the result derived.
    """
    found: dict[str, dict] = {}
    for index in range(1, count):
        document = _read_calibration(ctx.input_path(index))
        kind = document.get("kind", "other")
        if kind in found:
            raise ToolError(
                f"two calibrations of kind {kind!r} were supplied "
                f"({found[kind].get('calibration_id')} and "
                f"{document.get('calibration_id')}); which one applies is not "
                "something this tool should guess"
            )
        found[kind] = document
    missing = {"ms_sensitivity", "ms_fragmentation"} - set(found)
    if missing:
        raise ToolError(
            f"the MS chain needs both an ms_sensitivity and an ms_fragmentation "
            f"calibration; missing {sorted(missing)} (got {sorted(found) or 'none'})"
        )
    return found


def _calibrate(ctx: RunContext) -> None:
    """Raw ion counts to mole fractions, and say which points are bounds.

    The chain itself is in calibrate.py. What happens here is the artifact work:
    read the inputs, refuse to double-correct, run the chain, and write a derived
    dataset whose censoring blocks tell everything downstream which of its CO2
    points are measurements and which are the clamp.

    The double-correction guard is the part worth keeping in view. A calibrate
    step that silently re-applied a correction already present would produce a
    plausible trace, a valid artifact id, and wrong numbers, with no error
    anywhere -- so a dataset that already records this calibration under
    `corrections_applied` is refused rather than quietly processed.
    """
    signal_dir = ctx.input_path(0)
    document = data.read_dataset_document(signal_dir)
    table = data.read_table(signal_dir)

    calibrations = _read_calibrations(ctx, len(ctx.inputs))
    sensitivity = calibrations["ms_sensitivity"]
    fragmentation = calibrations["ms_fragmentation"]

    names = data.applied_correction_names(document)
    already = data.applied_correction_refs(document)

    ctx.log(f"sensitivity {sensitivity.get('calibration_id')}")
    ctx.log(f"fragmentation {fragmentation.get('calibration_id')}")
    ctx.log(f"dataset records corrections already applied: {sorted(names) or 'none'}")

    for calibration in (sensitivity, fragmentation):
        cal_id = calibration.get("calibration_id", "unknown")
        if f"art://{cal_id}" in already or cal_id in already:
            raise ToolError(
                f"dataset {document.get('dataset_id')} already records "
                f"{cal_id} under corrections_applied. Applying it again would "
                "look completely normal and be wrong. This tool wants the RAW "
                "counts layer; the pre-calibrated extract is not its input."
            )
    if "linear_calibration" in names or "ms_fragmentation_split" in names:
        raise ToolError(
            f"dataset {document.get('dataset_id')} records "
            f"{sorted(names & {'linear_calibration', 'ms_fragmentation_split'})} "
            "as already applied, so it is not a raw-count layer. Point this tool "
            "at the counts."
        )

    model = ctx.parameters.get("sensor_model", DECONVOLVED)
    if model not in SENSOR_MODELS:
        raise ToolError(
            f"sensor_model={model!r} is not implemented here (this spoke implements "
            f"{list(SENSOR_MODELS)}); running another chain under its name would "
            "mint a wrong trace under a correct-looking id"
        )
    if model == CLOSURE:
        if "floor_policy" in ctx.parameters:
            raise ToolError(
                "floor_policy has no meaning under sensor_model=ms-relative-closure: "
                "that chain has no floor and clamps nothing. Leave it unset."
            )
        _write_closure(ctx, document, table, sensitivity, fragmentation)
        return

    result = calibrate.apply_calibration(
        table, sensitivity, fragmentation,
        floor_policy=ctx.parameters.get("floor_policy", "apply"),
    )

    out: dict = {}
    for prefix in ("co", "o2", "ar", "co2"):
        time_column = f"{prefix}_time_s"
        if time_column in table:
            out[time_column] = table[time_column]
        out[f"{prefix}_frac"] = result.columns[f"{prefix}_frac"]

    channels = _calibrated_channels(document, result)
    for channel, mask in sorted(result.censored.items()):
        flag = f"{channel}_censored"
        out[flag] = mask.astype(float)
        ctx.log(f"{channel}: {int(mask.sum())} of {len(mask)} points "
                f"({mask.mean():.1%}) are at the floor, flagged in {flag}")

    derived = dict(document)
    derived["layer"] = "derived"
    derived["calibration_ref"] = f"art://{sensitivity.get('calibration_id')}"
    derived["dataset_id"] = f"{document['dataset_id']}-conc"
    derived["channels"] = channels
    derived["files"] = []
    derived["corrections_applied"] = (
        list(document.get("corrections_applied") or [])
        + [
            {
                "name": "ms_fragmentation_split",
                "description": (
                    "Cracking contributions deconvolved: "
                    + ", ".join(
                        f"{key} = {value}" for key, value in
                        sorted((fragmentation["entries"][0].get("matrix") or {}).items())
                    )
                    + ". CO was deconvolved before the O2 channel consumed it."
                ),
                "artifact_ref": f"art://{fragmentation.get('calibration_id')}",
            },
            {
                "name": "linear_calibration",
                "description": (
                    "Ion counts mapped to mole fractions, including the CO2 "
                    "channel's pressure normalisation and CO-tracking baseline. "
                    "The O2 channel is calibrated against counts divided by "
                    "analyser pressure."
                ),
                "artifact_ref": f"art://{sensitivity.get('calibration_id')}",
            },
        ]
        + (
            [{
                "name": "floor_clamp",
                "description": (
                    "Channels with a declared floor were clamped at it: "
                    + ", ".join(f"{name} at {value}"
                                for name, value in sorted(result.floors.items()))
                    + ". Which points that bound applies to is in each channel's "
                    "censoring.flag_column -- they are NOT measurements of the "
                    "floor value."
                ),
                "artifact_ref": f"art://{sensitivity.get('calibration_id')}",
            }]
            if ctx.parameters.get("floor_policy", "apply") == "apply"
            and result.floors else []
        )
    )
    derived["provenance"] = {
        **document.get("provenance", {}),
        "artifact_id": ctx.artifact_id,
        "tool": {"name": "tcat-calibrate", "version": "0.2.0", "git_sha": "unknown"},
        "inputs": list(ctx.inputs),
        "parameters": dict(ctx.parameters),
        "durability": ctx.durability,
    }
    policy = ctx.parameters.get("floor_policy", "apply")
    derived["notes"] = (
        (document.get("notes", "") + "\n\n").strip()
        + "\n\nDERIVED FROM RAW COUNTS by tcat-calibrate: cracking "
        "deconvolution, pressure normalisation, baseline subtraction, and a "
        "linear sensitivity, in that order. Reproducing the source workbook's "
        "own mole fractions from this chain is a test in this spoke "
        "(tests/test_calibration.py).\n\n"
        + (
            "floor_policy=apply: clamped points carry the floor value and are "
            "flagged. A least-squares fit that ignores the flag treats each one "
            "as an exact observation and is biased toward the bound."
            if policy == "apply" else
            "floor_policy=preserve: the pre-clamp value is kept, negative "
            "excursions included. Not physical point by point, but unbiased, "
            "and the flag still marks which points the source would have clamped."
        )
    ).strip()

    _write_table(ctx.workdir / "concentrations.csv", out)
    (ctx.workdir / "dataset.json").write_text(
        json.dumps(derived, indent=2) + "\n", encoding="utf-8"
    )
    ctx.log(f"wrote {len(next(iter(out.values())))} rows, "
            f"{len(out)} columns, floor_policy={policy}")


def _write_closure(ctx: RunContext, document: dict, table: dict,
                   sensitivity: dict, fragmentation: dict) -> None:
    """The ms-relative-closure chain's derived dataset. See calibrate.apply_closure."""
    try:
        result = calibrate.apply_closure(table, sensitivity, fragmentation)
    except calibrate.CalibrationError as exc:
        raise ToolError(str(exc)) from exc

    out: dict = {}
    for prefix in ("he", "co", "o2", "ar", "co2"):
        time_column = f"{prefix}_time_s"
        if time_column in table:
            out[time_column] = table[time_column]
        out[f"{prefix}_frac"] = result.columns[f"{prefix}_frac"]

    source = document.get("channels") or {}
    channels: dict[str, dict] = {}
    for prefix, species, mz in (("he", "He", 4), ("co", "CO", 28), ("o2", "O2", 32),
                                ("ar", "Ar", 40), ("co2", "CO2", 44)):
        time_column = f"{prefix}_time_s"
        if time_column in source:
            channels[time_column] = dict(source[time_column])
        rate = source.get(f"{prefix}_cps") or {}
        channels[f"{prefix}_frac"] = {
            "units": "1",
            "quantity": "mole_fraction",
            "mz": rate.get("mz", mz),
            "species": rate.get("species", species),
            "uncertainty": {"kind": "none", "noise_model": {
                "family": "unknown",
                "notes": ("No uncertainty is stated for the relative sensitivities or "
                          "the cracking fraction, so none is propagated. Declared "
                          "unknown rather than invented."),
            }},
            **({"time_column": time_column} if time_column in source else {}),
        }

    matrix = calibrate._entry_for(fragmentation).get("matrix") or {}
    derived = dict(document)
    derived["layer"] = "derived"
    derived["calibration_ref"] = f"art://{sensitivity.get('calibration_id')}"
    derived["dataset_id"] = f"{document['dataset_id']}-conc"
    derived["channels"] = channels
    derived["files"] = []
    derived["corrections_applied"] = list(document.get("corrections_applied") or []) + [
        {
            "name": "ms_fragmentation_split",
            "description": (f"CO2->CO = {matrix['CO2->CO']} subtracted from the CO channel "
                            f"(raw CO2), then CO->CO2 = {matrix['CO->CO2']} of the corrected CO "
                            "subtracted from the CO2 channel. O2 is not deconvolved."),
            "artifact_ref": f"art://{fragmentation.get('calibration_id')}",
        },
        {
            "name": "linear_calibration",
            "description": ("Relative sensitivities with closure normalisation: each channel's "
                            "weighted signal divided by the sum over He, CO, O2, Ar and CO2 "
                            "(He is the internal standard; no analyser pressure is used)."),
            "artifact_ref": f"art://{sensitivity.get('calibration_id')}",
        },
    ]
    derived["provenance"] = {
        **document.get("provenance", {}),
        "artifact_id": ctx.artifact_id,
        "tool": {"name": "tcat-calibrate", "version": "0.2.0", "git_sha": "unknown"},
        "inputs": list(ctx.inputs),
        "parameters": dict(ctx.parameters),
        "durability": ctx.durability,
    }
    derived["notes"] = (
        (document.get("notes", "") + "\n\n").strip()
        + "\n\nDERIVED FROM RAW COUNT RATES by tcat-calibrate, sensor_model="
        "ms-relative-closure: cracking deconvolution, then relative sensitivities "
        "normalised to sum to one. No floor, so no censoring."
    ).strip()

    _write_table(ctx.workdir / "concentrations.csv", out)
    (ctx.workdir / "dataset.json").write_text(json.dumps(derived, indent=2) + "\n", encoding="utf-8")
    ctx.log(f"ms-relative-closure: wrote {len(next(iter(out.values())))} rows, {len(out)} columns")


def _calibrated_channels(document: dict, result) -> dict:
    """Channel declarations for the derived layer.

    Built from the source dataset's own channels so the time columns, species,
    and m/z carry over, and so a censored channel's flag column is declared
    beside it rather than appearing in the CSV undocumented.
    """
    source = document.get("channels") or {}
    channels: dict[str, dict] = {}

    for prefix, species, mz in (("co", "CO", 28), ("o2", "O2", 32),
                                ("ar", "Ar", 40), ("co2", "CO2", 44)):
        time_column = f"{prefix}_time_s"
        if time_column in source:
            channels[time_column] = dict(source[time_column])
        counts = source.get(f"{prefix}_counts") or {}
        channel = f"{prefix}_frac"
        channels[channel] = {
            "units": "1",
            "quantity": "mole_fraction",
            "mz": counts.get("mz", mz),
            "species": counts.get("species", species),
            "uncertainty": {
                "kind": "none",
                "noise_model": {
                    "family": "unknown",
                    "notes": ("The counts carry a counting-statistics floor, but "
                              "propagating it through this chain needs the "
                              "calibration's own uncertainty, and none is stated "
                              "in the source. Declared unknown rather than "
                              "invented."),
                },
            },
        }
        if time_column in channels:
            channels[channel]["time_column"] = time_column

    for channel, mask in sorted(result.censored.items()):
        flag = f"{channel}_censored"
        channels[flag] = {
            "units": "1",
            "quantity": "censoring_flag",
            "uncertainty": {"kind": "none", "noise_model": {"family": "exact"}},
            "notes": f"1 where {channel} is at its floor rather than measured.",
        }
        channels[channel]["censoring"] = {
            "kind": "left_clipped",
            "lower_bound": float(result.floors[channel]),
            "flag_column": flag,
            "fraction_censored": round(float(mask.mean()), 6),
            "recoverable": True,
            "notes": ("The source clamps this channel at the floor after "
                      "background subtraction. Recoverable: the pre-clamp value "
                      "follows from the raw counts in the canonical layer, so "
                      "re-running with floor_policy=preserve recovers it."),
        }
    return channels


def _read_calibration(directory: Path) -> dict:
    directory = Path(directory)
    for candidate in sorted(directory.glob("*.json")):
        if candidate.name == "provenance.json":
            continue
        document = json.loads(candidate.read_text(encoding="utf-8"))
        if "calibration_id" in document:
            return document
    raise ToolError(f"no calibration document in {directory}")


def _write_table(path: Path, table: dict) -> None:
    names = list(table)
    n = len(table[names[0]])
    with path.open("w", newline="\n", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(names)
        for i in range(n):
            writer.writerow([repr(float(table[name][i])) for name in names])


CALIBRATE = Tool(
    spoke=SPOKE,
    version=__version__,
    # The tcat-* libraries whose source is part of this tool's identity. Declared,
    # and a test asserts the declaration covers the measured import closure.
    libraries=("tcat_kinetics",),
    name="tcat-calibrate",
    prefix="conc",
    help="Raw MS ion counts to mole fractions, flagging points that are bounds.",
    run=_calibrate,
    # The contract minimum, not this chain's requirement. Counting inputs is the
    # wrong gate: what this tool needs is a sensitivity AND a cracking matrix,
    # and "you gave me a sensitivity but no fragmentation matrix" is a far more
    # useful failure than "expected 3 inputs, got 2". _read_calibrations says
    # exactly that, by kind.
    min_inputs=2,
    max_inputs=4,
    add_arguments=_calibrate_arguments,
    hashed_parameters=_calibrate_hashed,
    default_durability="durable",
    notes="tcat-campaign-coox. Inputs: raw-count dataset, ms_sensitivity, "
          "ms_fragmentation. Emits mole fractions plus a censoring flag per "
          "clamped channel.",
)


calibrate_main = entry_point(CALIBRATE)

