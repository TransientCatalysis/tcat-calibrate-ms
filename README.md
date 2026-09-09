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

## Where it came from

Extracted from [`tcat-analysis-coox`](https://github.com/TransientCatalysis/tcat-analysis-coox) on
2026-09-09 with its history (`git filter-repo`, so `git log --follow` reaches the commits that
wrote each module under `tcat_coox/`). The CO-oxidation campaign that exercises it stays there,
as the first **campaign** repository; the measurements that shaped this code are in that
repository's history and in the project's `LESSONS.md`.

## Contract

`tcat-tool-standard/CONTRACT.md` is normative. Versioning: the `version` in `pyproject.toml` and
`src/tcat_calibrate_ms/__init__.py` is the **contract** version -- bump it only when the invocable
surface changes; a code change re-hashes on its own through the digest. Re-run
`tcat-spoke fingerprint` in any commit touching `src/`.

MIT. Copyright (c) 2026 A. J. Medford and the TransientCatalysis collaboration.
