"""The derived dataset record this tool writes, end to end through a store.

Four defects were found by running the tool on a hand-authored dataset, and none
of them could be seen from the chain's algebra, which is all the other test file
exercises: the tool crashed on a dataset whose `provenance` is the bare artifact
id the data standard allows; the record it wrote did not validate (`files: []`);
its tool block was a literal that named a version and a sha nobody had read; and
it accepted a raw-layer signal although the declaration says canonical.

Every number here is invented.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from tcat_data import ManifestEntry, validate_dataset
from tcat_data.schema import CURRENT_SCHEMA_VERSION
from tcat_tool.sdk import provenance as prov
from tcat_tool.sdk.store import LocalStore

from tcat_calibrate_ms import cli
from tcat_calibrate_ms.cli import CALIBRATE, CLOSURE, DECONVOLVED

EXAMPLE = Path(__file__).resolve().parents[2] / "tcat-data-standard" / "examples" / "dataset-prbs-co-ox.json"
pytestmark = pytest.mark.skipif(not EXAMPLE.exists(), reason="data-standard examples not beside this clone")

SIGNAL = "canon-run-2026-01-01-aaaaaa"
SENSITIVITY = "cal-sensitivity-2026-01-01-bbbbbb"
FRAGMENTATION = "cal-cracking-2026-01-01-cccccc"
INPUT_NOTES = "The narrative of the measurement: pretreated in the usual way."
EXACT = {"kind": "none", "noise_model": {"family": "exact"}}
COUNTING = {"kind": "none", "noise_model": {"family": "unknown"}}

#: Count columns and calibrations per chain. Rows are chosen so the deconvolved
#: chain's CO2 channel goes below its floor on one row and the clamp is exercised.
CHAINS = {
    CLOSURE: {
        "columns": {"he": "he_cps", "co": "co_cps", "o2": "o2_cps", "ar": "ar_cps", "co2": "co2_cps"},
        "rows": [(8e5, 2e4, 4e5, 1e3, 1e4), (8e5, 3e4, 4e5, 1e3, 2e4), (8e5, 1e4, 4e5, 1e3, 5e3)],
        "sensitivity": {f"{p}_frac": {"sensitivity": w, "units": "1/(counts/s)"} for p, w in
                        (("he", 1.25), ("co", 0.5), ("o2", 0.5), ("ar", 0.5), ("co2", 0.75))},
        "matrix": {"CO2->CO": 0.1, "CO->CO2": 0.002},
        "extra": {},
    },
    DECONVOLVED: {
        "columns": {"co": "co_counts", "o2": "o2_counts", "ar": "ar_counts", "co2": "co2_counts"},
        "rows": [(2e4, 4e5, 1e3, 1e4), (3e4, 4e5, 1e3, 2e4), (1e4, 4e5, 1e3, 10.0)],
        "sensitivity": {
            "co_frac": {"sensitivity": 1e-6, "units": "1/counts"},
            "ar_frac": {"sensitivity": 1e-6, "units": "1/counts"},
            "o2_frac": {"sensitivity": 1e-12, "units": "torr/counts"},
            "co2_frac": {"sensitivity": 1e-6, "units": "1/counts", "floor": 0.0,
                         "baseline": {"intercept": 100.0}},
        },
        "matrix": {"CO2->CO": 0.1, "CO2->O": 0.05, "CO->O": 0.01},
        "extra": {"pressure_torr": 1e-6},
    },
}


def _commit(store: LocalStore, artifact_id: str, files: dict) -> None:
    with store.staging() as work:
        for name, text in files.items():
            (work / name).write_text(text, encoding="utf-8")
        prov.write_record(prov.build_record(
            tool_version="0.0.0", artifact_id=artifact_id, tool_name="tcat-ingest", inputs=[],
            parameters={}, durability="durable"), work)
        store.put(work, artifact_id, durability="durable")


def _store(tmp_path, model: str, *, provenance="inline", layer="canonical") -> tuple[LocalStore, dict]:
    """A store holding one counts dataset and the two calibrations of `model`."""
    chain = CHAINS[model]
    store = LocalStore(tmp_path / "store")
    names = [n for prefix, column in chain["columns"].items() for n in (f"{prefix}_time_s", column)]
    names += list(chain["extra"])
    lines = [",".join(names)]
    for i, row in enumerate(chain["rows"]):
        cells = [c for value in row for c in (repr(0.25 * i), repr(value))]
        lines.append(",".join(cells + [repr(v) for v in chain["extra"].values()]))
    table = "\n".join(lines) + "\n"

    document = json.loads(EXAMPLE.read_text())
    document["schema_version"] = CURRENT_SCHEMA_VERSION
    document["dataset_id"] = "run"
    document["layer"] = layer
    document.pop("calibration_ref", None)
    document["notes"] = INPUT_NOTES
    document["maturity"] = {"rung": "reviewed", "entered_at": "2026-01-01",
                            "review_scope": "the counts, against the instrument log"}
    document["channels"] = {}
    for prefix, column in chain["columns"].items():
        document["channels"][f"{prefix}_time_s"] = {"units": "s", "quantity": "time", "uncertainty": EXACT}
        document["channels"][column] = {"units": "counts/s", "quantity": "ion_count_rate",
                                        "uncertainty": COUNTING, "time_column": f"{prefix}_time_s"}
    for column in chain["extra"]:
        document["channels"][column] = {"units": "torr", "quantity": "pressure", "uncertainty": COUNTING}
    document["files"] = [{"path": "run.csv", "format": "csv", "size_bytes": len(table.encode()),
                          "sha256": "0" * 64}]
    if provenance == "bare":
        document["provenance"] = "raw-run-2026-01-01-dddddd"
    else:
        assert isinstance(document["provenance"], dict) and document["provenance"]["created_at"]

    _commit(store, SIGNAL, {"run.csv": table, "dataset.json": json.dumps(document, indent=2)})
    _commit(store, SENSITIVITY, {"calibration.json": json.dumps({
        "calibration_id": SENSITIVITY, "kind": "ms_sensitivity",
        "entries": [{"channels": chain["sensitivity"]}]})})
    _commit(store, FRAGMENTATION, {"calibration.json": json.dumps({
        "calibration_id": FRAGMENTATION, "kind": "ms_fragmentation",
        "entries": [{"matrix": chain["matrix"]}]})})
    return store, document


def _run(store: LocalStore, model: str, capsys):
    rc = CALIBRATE.main(["--in", SIGNAL, "--in", SENSITIVITY, "--in", FRAGMENTATION,
                         "--store", str(store.root), "--sensor-model", model])
    captured = capsys.readouterr()
    return rc, captured.out.strip(), captured.err


def _derived(store: LocalStore, artifact_id: str) -> tuple[Path, dict]:
    directory = Path(store.get(artifact_id))
    return directory, json.loads((directory / "dataset.json").read_text())


BOTH = pytest.mark.parametrize("model", [CLOSURE, DECONVOLVED])


@BOTH
@pytest.mark.parametrize("form", ["inline", "bare"])
def test_a_dataset_calibrates_whichever_form_its_provenance_takes(tmp_path, capsys, model, form):
    """The data standard lets a hand-authored record give `provenance` as a bare
    artifact id. The tool used to spread it as a mapping and die with a TypeError."""
    store, _ = _store(tmp_path, model, provenance=form)
    rc, aid, err = _run(store, model, capsys)
    assert rc == 0, err
    assert aid.startswith("conc-") and store.exists(aid)


@BOTH
def test_the_derived_record_validates_and_describes_the_table_beside_it(tmp_path, capsys, model):
    store, _ = _store(tmp_path, model)
    rc, aid, err = _run(store, model, capsys)
    assert rc == 0, err
    directory, derived = _derived(store, aid)

    report = validate_dataset(derived)
    assert report.ok, report.render()
    assert derived["layer"] == "derived" and derived["calibration_ref"] == f"art://{SENSITIVITY}"

    assert len(derived["files"]) == 1
    entry = ManifestEntry.from_dict(derived["files"][0])
    assert entry.path == "concentrations.csv" and entry.rows == len(CHAINS[model]["rows"])
    assert entry.verify(directory), "the manifest entry's checksum is not the table's"

    header = (directory / "concentrations.csv").read_text().splitlines()[0].split(",")
    assert set(header) == set(derived["channels"]), "a column is undeclared, or a channel has no column"


def test_a_record_that_would_not_validate_is_refused_and_nothing_is_committed(tmp_path, capsys):
    """The declaration says the output validates against `dataset`; a tool that
    declares it must refuse to emit otherwise. Gated: the store stays as it was."""
    store, _ = _store(tmp_path, CLOSURE)
    document_path = Path(store.get(SENSITIVITY)) / "calibration.json"
    document = json.loads(document_path.read_text())
    document["calibration_id"] = "not an artifact id"     # so calibration_ref cannot be valid
    document_path.write_text(json.dumps(document))
    rc, out, err = _run(store, CLOSURE, capsys)
    assert rc == 2 and out == ""
    assert "calibration_ref" in err and "does not validate" in err
    assert list(store.iter_ids(prefix="conc")) == []


@BOTH
def test_the_record_cites_its_own_artifact_and_the_identity_there_is_the_running_tools(
        tmp_path, capsys, model):
    """A report field is READ from the object it describes. The record's
    provenance is the artifact's own id, and the record the SDK commits beside it
    carries the identity of the code that ran -- not a version typed into a dict."""
    store, _ = _store(tmp_path, model)
    rc, aid, err = _run(store, model, capsys)
    assert rc == 0, err
    directory, derived = _derived(store, aid)
    assert derived["provenance"] == aid

    tool = json.loads((directory / "provenance.json").read_text())["tool"]
    assert tool["name"] == CALIBRATE.name
    assert tool["version"] == CALIBRATE.version
    assert tool["spoke"] == "tcat-calibrate-ms"
    assert tool["source_digest"] == CALIBRATE.identity.digest
    assert tool["git_sha"] == CALIBRATE.identity.git_sha()


def test_no_tool_identity_is_written_as_a_literal_in_the_source():
    """The old record carried `"version": "0.2.0", "git_sha": "unknown"` whatever
    ran. Scan every dict literal in the package for an identity field whose value
    is a constant."""
    stamped = []
    for path in Path(cli.__file__).parent.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Dict):
                continue
            for key, value in zip(node.keys, node.values):
                if (isinstance(key, ast.Constant)
                        and key.value in ("version", "git_sha", "source_digest", "spoke")
                        and isinstance(value, ast.Constant)):
                    stamped.append(f"{path.name}:{node.lineno}: {key.value!r} = {value.value!r}")
    assert not stamped, "tool identity stamped as a literal:\n" + "\n".join(stamped)


@BOTH
def test_the_derived_record_inherits_only_what_is_true_of_the_output(tmp_path, capsys, model):
    store, source = _store(tmp_path, model)
    rc, aid, err = _run(store, model, capsys)
    assert rc == 0, err
    _, derived = _derived(store, aid)

    # What describes the sample, the experiment and the terms of use carries over.
    for field in ("sample_id", "batch_id", "lineage_id", "protocol", "instrument",
                  "measurement_type", "access_status", "license", "status", "time_base"):
        assert derived[field] == source[field], field

    # What describes the INPUT RECORD does not: its review, its narrative, and the
    # run that produced it (the old record copied that run's notes, autonomy level
    # and timestamp under this tool's name).
    assert "maturity" not in derived and "stewards" not in derived
    text = json.dumps(derived)
    assert INPUT_NOTES not in text
    assert SIGNAL in derived["notes"], "the notes should say which record the narrative is in"
    for stale in (source["provenance"]["created_at"], source["provenance"]["notes"],
                  source["provenance"]["host"], source["provenance"]["artifact_id"]):
        assert stale not in text, stale


@BOTH
def test_one_computation_run_twice_writes_the_same_bytes(tmp_path, capsys, model):
    """The tool is declared deterministic: one id, one set of bytes. A wall-clock
    stamp in the record would break that, which is why the record cites the
    provenance beside it instead of repeating it."""
    payloads = []
    for name in ("first", "second"):
        store, _ = _store(tmp_path / name, model)
        rc, aid, err = _run(store, model, capsys)
        assert rc == 0, err
        directory, _ = _derived(store, aid)
        payloads.append((aid, (directory / "dataset.json").read_bytes(),
                         (directory / "concentrations.csv").read_bytes(),
                         json.loads((directory / "provenance.json").read_text())["content_sha256"]))
    assert payloads[0] == payloads[1]


@BOTH
@pytest.mark.parametrize("layer", ["raw", "derived"])
def test_a_signal_that_is_not_the_canonical_layer_is_refused_by_name(tmp_path, capsys, model, layer):
    """The declaration's signal role is `layer: canonical`: raw counts in a tidy
    container. The tool used to take any layer. Gated: nothing is committed."""
    store, _ = _store(tmp_path, model, layer=layer)
    rc, out, err = _run(store, model, capsys)
    assert rc == 2 and out == ""
    assert f"layer is {layer!r}" in err and "canonical" in err and "dataset run" in err
    assert list(store.iter_ids(prefix="conc")) == []


@pytest.mark.parametrize("rule", ["linear", "previous"])
def test_an_interpolation_rule_other_than_hold_constant_is_refused(tmp_path, capsys, rule):
    """`interpolation` was hashed and never read: every value ran the hold-constant
    code. Refused by name now, and nothing is committed."""
    store, _ = _store(tmp_path, CLOSURE)
    rc = CALIBRATE.main(["--in", SIGNAL, "--in", SENSITIVITY, "--in", FRAGMENTATION,
                         "--store", str(store.root), "--sensor-model", CLOSURE, "--interpolation", rule])
    captured = capsys.readouterr()
    assert rc == 2 and captured.out == ""
    assert f"interpolation={rule!r}" in captured.err and "hold_constant" in captured.err
    assert list(store.iter_ids(prefix="conc")) == []


@BOTH
def test_a_calibration_with_more_than_one_entry_is_refused_by_name(tmp_path, capsys, model):
    """With no time-indexed interpolation wired, the chain used to take the FIRST of
    several entries silently: a calibration the record says was superseded."""
    store, _ = _store(tmp_path, model)
    path = Path(store.get(SENSITIVITY)) / "calibration.json"
    document = json.loads(path.read_text())
    later = json.loads(json.dumps(document["entries"][0]))
    document["entries"] = [{**document["entries"][0], "valid_from": "2026-01-01T00:00:00Z"},
                           {**later, "valid_from": "2026-02-01T00:00:00Z"}]
    path.write_text(json.dumps(document))
    rc, out, err = _run(store, model, capsys)
    assert rc == 2 and out == ""
    assert SENSITIVITY in err and "2 entries" in err
    assert list(store.iter_ids(prefix="conc")) == []


def test_a_library_failure_is_a_refusal_naming_the_cause_not_a_traceback(tmp_path, capsys):
    """A calibration missing a coefficient the chain needs: the library raises
    CalibrationError, and the tool reports it as a refusal (exit 2), not a crash."""
    store, _ = _store(tmp_path, DECONVOLVED)
    path = Path(store.get(SENSITIVITY)) / "calibration.json"
    document = json.loads(path.read_text())
    del document["entries"][0]["channels"]["ar_frac"]
    path.write_text(json.dumps(document))
    rc, out, err = _run(store, DECONVOLVED, capsys)
    assert rc == 2 and out == ""
    assert "CalibrationError" in err and "ar_frac" in err and "Traceback" not in err
    assert list(store.iter_ids(prefix="conc")) == []
