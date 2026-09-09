"""The tool declares every library it imports; the declaration is the identity."""

from tcat_tool.sdk.identity import import_closure

from tcat_calibrate_ms.cli import CALIBRATE


def test_the_tool_declares_every_tcat_library_it_imports():
    measured = import_closure("tcat_calibrate_ms") - {"tcat_calibrate_ms"}
    assert measured <= set(CALIBRATE.libraries), (
        f"imported but not declared: {sorted(measured - set(CALIBRATE.libraries))} -- an undeclared "
        "library is a behaviour change that never reaches the artifact id")


def test_nothing_is_declared_that_is_not_imported():
    measured = import_closure("tcat_calibrate_ms") - {"tcat_calibrate_ms"}
    assert set(CALIBRATE.libraries) <= measured, sorted(set(CALIBRATE.libraries) - measured)


def test_the_spoke_is_this_repository():
    assert CALIBRATE.spoke == "tcat-calibrate-ms"
