"""Sampling determinism, marginal fidelity, and joint constraints."""

import pytest

from synthetic_panel.sampling import (
    SamplingError, _largest_remainder, cell_counts, measure_fidelity,
    sample_agents, subgroup_agents, thin_cells,
)
from synthetic_panel.spec import parse_population


def pop(**attributes):
    return parse_population({"attributes": attributes})


SIMPLE = pop(gender={"woman": 0.51, "man": 0.49},
             age={"young": 0.25, "mid": 0.45, "old": 0.30})


# ── largest remainder ──────────────────────────────────────────────────

def test_largest_remainder_sums_to_n():
    counts = _largest_remainder({"a": 0.333, "b": 0.333, "c": 0.334}, 100)
    assert sum(counts.values()) == 100


def test_largest_remainder_exact_when_divisible():
    counts = _largest_remainder({"a": 0.5, "b": 0.5}, 200)
    assert counts == {"a": 100, "b": 100}


def test_largest_remainder_allocates_leftovers_to_biggest_fractions():
    # 0.51*10 = 5.1, 0.49*10 = 4.9 -> floors 5 and 4, one seat left, goes to
    # the larger fractional part (0.9).
    counts = _largest_remainder({"woman": 0.51, "man": 0.49}, 10)
    assert counts == {"woman": 5, "man": 5}

    counts = _largest_remainder({"a": 0.7, "b": 0.3}, 10)
    assert counts == {"a": 7, "b": 3}


def test_largest_remainder_handles_zero():
    assert sum(_largest_remainder({"a": 0.5, "b": 0.5}, 0).values()) == 0


# ── determinism ────────────────────────────────────────────────────────

def test_same_seed_gives_identical_panel():
    a = sample_agents(SIMPLE, n=100, seed=7)
    b = sample_agents(SIMPLE, n=100, seed=7)
    assert [x.attributes for x in a] == [x.attributes for x in b]


def test_different_seed_gives_different_panel():
    a = sample_agents(SIMPLE, n=100, seed=1)
    b = sample_agents(SIMPLE, n=100, seed=2)
    assert [x.attributes for x in a] != [x.attributes for x in b]


def test_random_method_is_also_deterministic():
    a = sample_agents(SIMPLE, n=50, seed=3, method="random")
    b = sample_agents(SIMPLE, n=50, seed=3, method="random")
    assert [x.attributes for x in a] == [x.attributes for x in b]


def test_agent_ids_are_unique():
    agents = sample_agents(SIMPLE, n=250, seed=1)
    assert len({a.id for a in agents}) == 250


# ── marginal fidelity ──────────────────────────────────────────────────

def test_stratified_hits_marginals_exactly_when_divisible():
    agents = sample_agents(SIMPLE, n=100, seed=1)
    counts = {}
    for a in agents:
        counts[a.attributes["gender"]] = counts.get(a.attributes["gender"], 0) + 1
    assert counts == {"woman": 51, "man": 49}


def test_stratified_beats_random_on_drift():
    strat = measure_fidelity(sample_agents(SIMPLE, n=200, seed=5), SIMPLE)
    rand = measure_fidelity(
        sample_agents(SIMPLE, n=200, seed=5, method="random"), SIMPLE
    )
    assert max(f.max_drift for f in strat) < max(f.max_drift for f in rand)


def test_stratified_drift_is_at_most_one_agent():
    n = 137
    agents = sample_agents(SIMPLE, n=n, seed=11)
    for f in measure_fidelity(agents, SIMPLE):
        # Rounding to whole agents cannot move a share by more than 1/n.
        assert f.max_drift <= 1.0 / n + 1e-9


def test_every_agent_has_every_attribute():
    agents = sample_agents(SIMPLE, n=60, seed=1)
    for a in agents:
        assert set(a.attributes) == {"gender", "age"}


# ── joint constraints ──────────────────────────────────────────────────

JOINT = parse_population({
    "attributes": {
        "age": {"young": 0.5, "old": 0.5},
        "edu": {"low": 0.5, "high": 0.5},
    },
    "joint": [
        {"when": {"age": "young"}, "attribute": "edu",
         "shares": {"low": 0.2, "high": 0.8}},
    ],
})


def test_joint_constraint_applies_within_conditioned_group():
    agents = sample_agents(JOINT, n=200, seed=1)
    young = [a for a in agents if a.attributes["age"] == "young"]
    high = sum(1 for a in young if a.attributes["edu"] == "high")
    assert high / len(young) == pytest.approx(0.8, abs=0.01)


def test_unconditioned_group_keeps_the_marginal():
    agents = sample_agents(JOINT, n=200, seed=1)
    old = [a for a in agents if a.attributes["age"] == "old"]
    high = sum(1 for a in old if a.attributes["edu"] == "high")
    assert high / len(old) == pytest.approx(0.5, abs=0.01)


def test_joint_conditioning_on_later_attribute_is_rejected():
    bad = parse_population({
        "attributes": {
            "edu": {"low": 0.5, "high": 0.5},
            "age": {"young": 0.5, "old": 0.5},
        },
        "joint": [
            {"when": {"age": "young"}, "attribute": "edu",
             "shares": {"low": 0.2, "high": 0.8}},
        ],
    })
    with pytest.raises(SamplingError, match="declared after it"):
        sample_agents(bad, n=10, seed=1)


# ── errors ─────────────────────────────────────────────────────────────

def test_rejects_zero_panel_size():
    with pytest.raises(SamplingError, match="must be positive"):
        sample_agents(SIMPLE, n=0)


def test_rejects_unknown_method():
    with pytest.raises(SamplingError, match="Unknown sampling method"):
        sample_agents(SIMPLE, n=10, method="vibes")


# ── helpers ────────────────────────────────────────────────────────────

def test_subgroup_agents_filters_on_all_dimensions():
    agents = sample_agents(SIMPLE, n=100, seed=1)
    women = subgroup_agents(agents, {"gender": "woman"})
    assert len(women) == 51
    young_women = subgroup_agents(agents, {"gender": "woman", "age": "young"})
    assert all(
        a.attributes["gender"] == "woman" and a.attributes["age"] == "young"
        for a in young_women
    )
    assert len(young_women) < len(women)


def test_cell_counts_partition_the_panel():
    agents = sample_agents(SIMPLE, n=100, seed=1)
    counts = cell_counts(agents, ["gender", "age"])
    assert sum(counts.values()) == 100
    assert len(counts) == 6


def test_thin_cells_reports_small_cells_only():
    agents = sample_agents(SIMPLE, n=40, seed=1)
    thin = thin_cells(agents, ["gender", "age"], minimum=10)
    assert all(count < 10 for _, count in thin)
    assert thin == sorted(thin, key=lambda kv: kv[1])
