"""Post-stratification weighting."""

import pytest

from synthetic_panel.models import Agent
from synthetic_panel.spec import parse_population
from synthetic_panel.weighting import rake, uniform_weights


POP = parse_population({
    "attributes": {
        "gender": {"woman": 0.5, "man": 0.5},
        "age": {"young": 0.5, "old": 0.5},
    },
})


def agents_from(pattern):
    """pattern: list of (gender, age) tuples."""
    return [
        Agent(id=f"a{i}", attributes={"gender": g, "age": a})
        for i, (g, a) in enumerate(pattern)
    ]


def weighted_share(weights, agents, attribute, level):
    total = sum(weights[a.id] for a in agents)
    hit = sum(weights[a.id] for a in agents if a.attributes[attribute] == level)
    return hit / total


def test_uniform_weights_are_all_one():
    agents = agents_from([("woman", "young"), ("man", "old")])
    assert uniform_weights(agents) == {"a0": 1.0, "a1": 1.0}


def test_balanced_panel_needs_no_reweighting():
    agents = agents_from([
        ("woman", "young"), ("woman", "old"), ("man", "young"), ("man", "old"),
    ])
    result = rake(agents, POP)
    assert result.converged
    assert all(w == pytest.approx(1.0) for w in result.weights.values())
    assert result.design_effect == pytest.approx(1.0)


def test_raking_corrects_a_skewed_margin():
    # 3 women, 1 man, but the target is 50/50.
    agents = agents_from([
        ("woman", "young"), ("woman", "old"), ("woman", "young"), ("man", "old"),
    ])
    result = rake(agents, POP, attributes=["gender"])
    assert result.converged
    assert weighted_share(result.weights, agents, "gender", "woman") == pytest.approx(0.5)
    assert weighted_share(result.weights, agents, "gender", "man") == pytest.approx(0.5)


def test_raking_corrects_two_margins_at_once():
    agents = agents_from([
        ("woman", "young"), ("woman", "young"), ("woman", "old"),
        ("man", "young"), ("man", "old"), ("man", "old"), ("man", "old"),
    ])
    result = rake(agents, POP, weight_cap=None)
    assert result.converged
    for attribute in ("gender", "age"):
        for level in POP.attribute(attribute).values:
            assert weighted_share(result.weights, agents, attribute, level) \
                == pytest.approx(0.5, abs=1e-4)


def test_weights_have_mean_one():
    agents = agents_from([("woman", "young")] * 7 + [("man", "old")] * 3)
    result = rake(agents, POP)
    mean = sum(result.weights.values()) / len(result.weights)
    assert mean == pytest.approx(1.0)


def test_design_effect_rises_with_skew():
    balanced = agents_from([("woman", "young"), ("man", "old")] * 10)
    skewed = agents_from([("woman", "young")] * 18 + [("man", "old")] * 2)
    assert rake(skewed, POP).design_effect > rake(balanced, POP).design_effect


def test_badly_skewed_panel_is_flagged_untrustworthy():
    # One man cannot stand in for half the population. Trimming keeps the
    # design effect low by refusing to give him weight 39, which leaves the
    # margins badly off. That has to fail the trust check, or trimming would
    # launder an unusable panel into a stable-looking one.
    agents = agents_from([("woman", "young")] * 39 + [("man", "old")] * 1)
    result = rake(agents, POP)
    assert not result.is_trustworthy
    assert result.max_marginal_error > 0.01
    assert any("still off by" in w for w in result.warnings)


def test_untrimmed_skewed_panel_is_flagged_on_design_effect():
    # Without a cap, raking does match the margins, and the damage shows up
    # as a design effect instead.
    agents = agents_from([("woman", "young")] * 39 + [("man", "old")] * 1)
    result = rake(agents, POP, weight_cap=None)
    assert not result.is_trustworthy
    assert result.design_effect > 2.0
    assert any("Design effect" in w for w in result.warnings)


def test_weight_cap_trims_and_warns():
    agents = agents_from([("woman", "young")] * 30 + [("man", "old")] * 2)
    result = rake(agents, POP, weight_cap=3.0)
    assert result.trimmed > 0
    assert max(result.weights.values()) <= 3.0 + 1e-9
    assert any("Trimmed" in w for w in result.warnings)


def test_missing_level_is_warned_not_crashed():
    # No men at all; raking cannot conjure them.
    agents = agents_from([("woman", "young"), ("woman", "old")])
    result = rake(agents, POP)
    assert any("No agents with gender=man" in w for w in result.warnings)
    assert all(w > 0 for w in result.weights.values())


def test_unknown_rake_attribute_is_warned():
    agents = agents_from([("woman", "young"), ("man", "old")])
    result = rake(agents, POP, attributes=["height"])
    assert any("not in the population spec" in w for w in result.warnings)
    assert all(w == pytest.approx(1.0) for w in result.weights.values())


def test_empty_panel_does_not_crash():
    result = rake([], POP)
    assert result.weights == {}
    assert result.converged


def test_effective_n_never_exceeds_panel_size():
    agents = agents_from([("woman", "young")] * 12 + [("man", "old")] * 8)
    result = rake(agents, POP)
    assert result.effective_n <= len(agents) + 1e-9
