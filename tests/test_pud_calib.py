from sdq.pud.calib import (ENERGY_PATH, JEDEC_PATH, RAMULATOR_PATH,
                           run_energy, run_jedec)


def test_jedec_microbenchmarks_match_exactly():
    out = run_jedec()
    assert out["count"] >= 12
    assert out["passed"] is True
    for bench in out["benchmarks"]:
        assert bench["actual_cycles"] == bench["expected_cycles"], bench


def test_energy_vectors_match_to_tolerance():
    out = run_energy()
    assert out["count"] >= 8
    assert out["passed"] is True
    for vec in out["vectors"]:
        for check in vec["checks"]:
            assert check["rel_error"] <= out["tolerance_rel"], (vec, check)


def test_optional_external_calibration_is_absent_or_checked():
    out = run_jedec()
    if RAMULATOR_PATH.is_file():
        assert out["external"] is not None
        for check in out["external"]["checks"]:
            assert check["relative_error"] <= out["external"]["tolerance"]
    else:
        assert out["external"] is None
        assert out["passed"] is True


def test_calibration_files_exist():
    assert JEDEC_PATH.is_file()
    assert ENERGY_PATH.is_file()
