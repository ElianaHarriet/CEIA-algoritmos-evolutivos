import math
import numpy as np
from src.strategy_utils import dry_compounds, make_strategy, fix_pit_laps, is_valid, evaluate


def _valid(synthetic_profile):
    return make_strategy(synthetic_profile, ["SOFT", "MEDIUM", "HARD"], [20, 45])


def test_dry_compounds_returns_profile_keys(synthetic_profile):
    assert dry_compounds(synthetic_profile) == ["SOFT", "MEDIUM", "HARD"]


def test_dry_compounds_excludes_unusable_compounds(synthetic_profile):
    import copy
    from src.circuit_profile import CompoundParams
    profile = copy.deepcopy(synthetic_profile)
    x = next(c for c in profile.compounds.values() if c.max_laps > 0)
    profile.compounds["HARD"] = CompoundParams(
        base_time=x.base_time, alpha=x.alpha, max_laps=0
    )
    assert dry_compounds(profile) == ["SOFT", "MEDIUM"]


def test_make_strategy_uses_profile_fuel(synthetic_profile):
    s = make_strategy(synthetic_profile, ["SOFT", "HARD"], [33])
    assert s.initial_fuel_kg == synthetic_profile.total_fuel_kg


def test_fix_pit_laps_sorts_and_clamps(synthetic_profile):
    laps = fix_pit_laps(synthetic_profile, [40, 10, 40, 66, 0])
    assert laps == sorted(laps)
    assert all(1 <= l <= synthetic_profile.total_laps - 1 for l in laps)
    assert all(a < b for a, b in zip(laps, laps[1:]))


def test_is_valid_detects_bad_strategy(synthetic_profile):
    assert is_valid(synthetic_profile, _valid(synthetic_profile))
    assert not is_valid(synthetic_profile, make_strategy(synthetic_profile, ["SOFT"], []))


def test_evaluate_valid_and_invalid(synthetic_profile):
    rng = np.random.default_rng(1)
    good = _valid(synthetic_profile)
    bad = make_strategy(synthetic_profile, ["SOFT"], [])
    assert math.isfinite(evaluate(synthetic_profile, good, 10, rng))
    assert not math.isfinite(evaluate(synthetic_profile, bad, 10, rng))

