"""ms-relative-closure: Penn State's 2026 HPR-20 chain, held to its own algebra.

The reproduction of the workbook's own values (to within a few ULP) runs where
the data is, in the data spoke. These tests pin the structure: the order of
the corrections, what the total is summed over, and what is refused.
"""

from __future__ import annotations

import numpy as np
import pytest

from tcat_calibrate_ms import calibrate as C
from tcat_calibrate_ms.cli import _calibrate_hashed, CLOSURE, DECONVOLVED

#: Invented, round relative sensitivities and cracking fractions: no instrument's values.
#: The tests below hold the chain to its algebra, which no particular number enters.
A = {"he_frac": 0.75, "co_frac": 2.5, "o2_frac": 1.75, "ar_frac": 2.0, "co2_frac": 1.5}
F = {"CO2->CO": 0.09, "CO->CO2": 0.002}


def _sens(a=A, **extra):
    return {"calibration_id": "s", "entries": [{"channels": {
        k: {"sensitivity": 1.0 / v, "units": "1/(counts/s)", **extra.get(k, {})} for k, v in a.items()}}]}


def _frag(m=F):
    return {"calibration_id": "f", "entries": [{"matrix": dict(m)}]}


def _counts(n=7, seed=0):
    rng = np.random.default_rng(seed)
    return {"he_cps": rng.uniform(7e5, 9e5, n), "co_cps": rng.uniform(0, 5e4, n),
            "o2_cps": rng.uniform(3e5, 5e5, n), "ar_cps": rng.uniform(0, 2e3, n),
            "co2_cps": rng.uniform(0, 3e4, n)}


def test_the_closure_is_the_workbook_formula_written_out():
    c = _counts()
    r = C.apply_closure(c, _sens(), _frag())
    co = c["co_cps"] - F["CO2->CO"] * c["co2_cps"]
    total = (c["co2_cps"] / A["co2_frac"] + c["ar_cps"] / A["ar_frac"] + c["o2_cps"] / A["o2_frac"]
             + co / A["co_frac"] + c["he_cps"] / A["he_frac"])
    expected = {
        "he_frac": c["he_cps"] / total / A["he_frac"],
        "co_frac": co / total / A["co_frac"],
        "o2_frac": c["o2_cps"] / total / A["o2_frac"],
        "ar_frac": c["ar_cps"] / total / A["ar_frac"],
        "co2_frac": (c["co2_cps"] - co * F["CO->CO2"]) / total / A["co2_frac"],
    }
    for k, v in expected.items():
        np.testing.assert_allclose(r.columns[k], v, rtol=4e-15, atol=0)


def test_the_total_uses_raw_co2_so_the_fractions_miss_one_by_the_co_background():
    """Reproduced, not repaired: the workbook sums RAW CO2 into the total."""
    c = _counts()
    r = C.apply_closure(c, _sens(), _frag())
    total = sum(r.columns.values())
    co = c["co_cps"] - F["CO2->CO"] * c["co2_cps"]
    t = (c["co2_cps"] / A["co2_frac"] + c["ar_cps"] / A["ar_frac"] + c["o2_cps"] / A["o2_frac"]
         + co / A["co_frac"] + c["he_cps"] / A["he_frac"])
    np.testing.assert_allclose(1.0 - total, F["CO->CO2"] * co / A["co2_frac"] / t, rtol=1e-9)


def test_a_uniform_rescaling_of_every_rate_leaves_the_fractions_unchanged():
    """The point of an internal standard: analyser pressure drift cancels."""
    c = _counts()
    r1 = C.apply_closure(c, _sens(), _frag())
    r2 = C.apply_closure({k: 1.7 * v for k, v in c.items()}, _sens(), _frag())
    for k in r1.columns:
        np.testing.assert_allclose(r1.columns[k], r2.columns[k], rtol=1e-13)


def test_the_closure_creates_no_censoring():
    r = C.apply_closure(_counts(), _sens(), _frag())
    assert r.censored == {} and r.floors == {}


@pytest.mark.parametrize("drop", list(A))
def test_a_missing_sensitivity_is_refused_because_it_changes_every_fraction(drop):
    a = {k: v for k, v in A.items() if k != drop}
    with pytest.raises(C.CalibrationError, match=drop):
        C.apply_closure(_counts(), _sens(a), _frag())


@pytest.mark.parametrize("key", list(F))
def test_a_missing_matrix_entry_is_refused(key):
    with pytest.raises(C.CalibrationError, match=key):
        C.apply_closure(_counts(), _sens(), _frag({k: v for k, v in F.items() if k != key}))


def test_an_offset_is_refused_because_a_closure_has_nowhere_to_put_it():
    with pytest.raises(C.CalibrationError, match="offset"):
        C.apply_closure(_counts(), _sens(o2_frac={"offset": 0.06}), _frag())


def test_a_missing_rate_column_names_the_column():
    c = _counts()
    del c["he_cps"]
    with pytest.raises(C.CalibrationError, match="he_cps"):
        C.apply_closure(c, _sens(), _frag())


class _Args:
    interpolation = "hold_constant"
    floor_policy = "apply"

    def __init__(self, model):
        self.sensor_model = model


def test_the_deconvolved_chain_hashes_exactly_what_it_always_did():
    """No existing artifact id may move: floor_policy stays hashed there."""
    assert _calibrate_hashed(_Args(DECONVOLVED), {}) == {
        "interpolation": "hold_constant", "floor_policy": "apply", "sensor_model": DECONVOLVED}


def test_floor_policy_is_canonicalised_away_under_the_closure():
    """One computation, one id: a parameter the chain never reads must not split it."""
    assert "floor_policy" not in _calibrate_hashed(_Args(CLOSURE), {})
