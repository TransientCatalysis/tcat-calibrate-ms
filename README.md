# tcat-calibrate-ms

tcat-calibrate-ms: the mass-spectrometer calibration chain (ordered cracking deconvolution, pressure normalisation, CO-tracking baseline, linear sensitivity) from raw ion counts to mole fractions.

A **tool spoke**: one CLI, `tcat-calibrate-ms`, implementing the declared tool `tcat-calibrate` in [`tcat-tool-standard`](https://github.com/TransientCatalysis/tcat-tool-standard). Its identity is `tcat-calibrate@<version>+<digest8>` -- the contract version plus a digest of this package's source and its declared libraries -- and `tcat-calibrate-ms --version` prints it, which is what a campaign record pins.

## Install

```bash
pip install "git+https://github.com/TransientCatalysis/tcat-data-standard.git@main"
pip install "git+https://github.com/TransientCatalysis/tcat-tool-standard.git@main"   # private: token
pip install "git+https://github.com/TransientCatalysis/tcat-kinetics.git@main"
pip install -e ".[fit,dev]"
```

```bash
tcat-calibrate-ms --version
tcat-conform tcat-calibrate-ms --as tcat-calibrate   # the gate
```

## What it reads and what it writes

**Reads** a canonical-layer dataset of raw counts (what `tcat-ingest` emits) and two
calibrations, an `ms_sensitivity` and an `ms_fragmentation`. The standard's layers name the
state of the container, not of the quantity: raw counts in a tidy file with units and
uncertainty per channel are the *canonical* layer. A `raw`-layer or `derived` signal is
refused by name, as is a dataset that already records a calibration under
`corrections_applied`. Each calibration must have exactly one entry, and `--interpolation` must be
`hold_constant`: interpolating between time-indexed entries is not wired yet, so anything
else is refused rather than run as the first entry. A failure inside the chain (a missing
coefficient, a missing column) is a refusal naming the cause, not a traceback. The dataset's `provenance` may be an inline record or the bare
artifact id the data standard allows for hand-authored records; the tool does not read it.

**Writes** `concentrations.csv` and a derived `dataset.json` that validates against the data
standard (a record that would not is refused, and nothing is committed):

- `files` lists the table, checksummed;
- `provenance` is the artifact's own id. The record the SDK commits beside the document is
  the provenance, stamped from the code that ran, so the document repeats neither a tool
  version nor a timestamp, and two runs of one computation write the same bytes;
- it inherits what is true of the output (sample, protocol, instrument, access terms,
  status) and not what describes the input record: its `maturity`, its `stewards` and its
  free-text `notes` stay with the input, which the derived notes name.

## Where it came from

Extracted on 2026-09-09, with its history (`git filter-repo`, so `git log --follow` reaches
the commits that wrote each module under `tcat_coox/`), from the CO-oxidation campaign
repository it was developed in. That campaign is private; the measurements that shaped this
code stay with it. Both sensor models follow the calibration workbooks of Penn State's Hiden
HPR-20 mass spectrometer.

## Contract

`tcat-tool-standard/CONTRACT.md` is normative. Versioning: the `version` in `pyproject.toml` and
`src/tcat_calibrate_ms/__init__.py` is the **contract** version -- bump it only when the invocable
surface changes; a code change re-hashes on its own through the digest. Re-run
`tcat-spoke fingerprint` in any commit touching `src/`.

MIT. Copyright (c) 2026 A. J. Medford and the TransientCatalysis collaboration.
