import numpy as np
import pytest
from pydantic import ValidationError

from code_mode_lab.lab.oracle import Formulation, Oracle
from code_mode_lab.lab.surrogate import Surrogate, initial_design

A = Formulation(polymer_pct=20, surfactant_pct=2, compression_kn=12)
B = Formulation(polymer_pct=10, surfactant_pct=1, compression_kn=8)


def test_readings_do_not_depend_on_call_order():
    one, two = Oracle(seed=1), Oracle(seed=1)
    a1, b1 = one.run(A), one.run(B)
    b2, a2 = two.run(B), two.run(A)
    assert (a1, b1) == (a2, b2)


def test_replicates_and_seeds_differ():
    o = Oracle(seed=1)
    first, second = o.run(A), o.run(A)
    assert first.dissolution_pct != second.dissolution_pct
    assert (first.replicate, second.replicate) == (0, 1)
    assert Oracle(seed=2).run(A).dissolution_pct != first.dissolution_pct


@pytest.mark.parametrize("bad", [{"polymer_pct": 41}, {"polymer_pct": float("nan")}, {"x": 1}])
def test_invalid_formulations_rejected(bad):
    with pytest.raises(ValidationError):
        Formulation(**{**A.model_dump(), **bad})


def test_optimum_beats_every_random_point():
    o = Oracle(seed=0)
    assert all(o.regret(f) >= 0 for f in initial_design(500, seed=0))


def test_surrogate_needs_data():
    with pytest.raises(ValueError):
        Surrogate().fit([])
    with pytest.raises(RuntimeError):
        Surrogate().predict(A)


def test_uncertainty_is_lower_near_data():
    o = Oracle(seed=0)
    data = [o.run(f) for f in initial_design(12, seed=0)]
    s = Surrogate().fit(data)
    seen = np.mean([s.predict(m.formulation).sd for m in data])
    unseen = np.mean([s.predict(f).sd for f in initial_design(100, seed=9)])
    assert seen < unseen


def test_bo_beats_random_search_on_average():
    """Sanity check that the lab is solvable: same budget, several seeds."""
    bo, rand = [], []
    for seed in range(5):
        o = Oracle(seed=seed)
        data = [o.run(f) for f in initial_design(6, seed=seed)]
        for step in range(14):
            data.append(o.run(Surrogate(seed=step).fit(data).propose()))
        bo.append(min(o.regret(m.formulation) for m in data))
        rand.append(min(o.regret(f) for f in initial_design(20, seed=seed + 100)))
    assert np.mean(bo) < np.mean(rand)
