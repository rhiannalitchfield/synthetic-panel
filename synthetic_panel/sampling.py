"""
Sampling agents from a PopulationSpec.

Two methods:

    stratified (default) — allocate agents to levels by largest remainder, so
        the panel's marginals match the spec as closely as an integer panel
        size allows. With 200 agents and a 51/49 gender split you get exactly
        102/98, not "roughly half" plus luck.

    random — independent draws per attribute. Reproduces real sampling noise,
        which is what you want if you are studying how much of a panel's error
        is composition rather than model behavior.

Both are deterministic given a seed.
"""

from __future__ import annotations

import random
from typing import Optional

from .models import (
    Agent, Attribute, JointConstraint, PopulationSpec, SamplingFidelity,
)

METHODS = ("stratified", "random")


class SamplingError(ValueError):
    """Raised when a panel cannot be sampled from the given spec."""


def _applicable_shares(
    attribute: Attribute,
    assigned: dict[str, str],
    joint: list[JointConstraint],
) -> dict[str, float]:
    """
    The distribution to use for `attribute` given already-assigned attributes.

    The first matching joint constraint wins. Later constraints on the same
    attribute are ignored rather than blended, because blending two
    conditional distributions without a full joint table would invent
    structure the user never specified.
    """
    for c in joint:
        if c.attribute != attribute.name:
            continue
        if assigned.get(c.when_attribute) == c.when_value:
            # Fill in any levels the constraint omitted as zero.
            return {v: c.shares.get(v, 0.0) for v in attribute.values}
    return {lv.value: lv.share for lv in attribute.levels}


def _largest_remainder(shares: dict[str, float], n: int) -> dict[str, int]:
    """
    Allocate n whole agents across levels in proportion to `shares`.

    Floor everything, then hand out the leftover seats to the levels with the
    largest fractional parts. Ties break on the level's declared order, which
    keeps the result deterministic.
    """
    if n <= 0:
        return {k: 0 for k in shares}

    total = sum(shares.values())
    if total <= 0:
        raise SamplingError(f"Cannot allocate {n} agents across zero total share.")

    exact = {k: (v / total) * n for k, v in shares.items()}
    counts = {k: int(v) for k, v in exact.items()}
    remaining = n - sum(counts.values())

    if remaining > 0:
        order = sorted(
            shares.keys(),
            key=lambda k: (-(exact[k] - counts[k]), list(shares).index(k)),
        )
        for k in order[:remaining]:
            counts[k] += 1

    return counts


def sample_agents(
    population: PopulationSpec,
    n: int,
    seed: int = 42,
    method: str = "stratified",
    id_prefix: str = "a",
) -> list[Agent]:
    """
    Draw `n` synthetic respondents from the population spec.

    Attributes are assigned in declaration order, so a joint constraint can
    only condition on an attribute declared before it. That ordering
    requirement is checked here rather than at load time, since it only
    matters once you actually sample.
    """
    if n <= 0:
        raise SamplingError(f"Panel size must be positive, got {n}.")
    if method not in METHODS:
        raise SamplingError(
            f"Unknown sampling method '{method}'. Valid: {', '.join(METHODS)}"
        )
    if not population.attributes:
        raise SamplingError("Population spec has no attributes.")

    order = population.attribute_names
    for c in population.joint:
        if order.index(c.when_attribute) >= order.index(c.attribute):
            raise SamplingError(
                f"Joint constraint on '{c.attribute}' conditions on "
                f"'{c.when_attribute}', which is declared after it. "
                f"Move '{c.when_attribute}' earlier in the attributes block."
            )

    rng = random.Random(seed)
    width = max(4, len(str(n)))
    assignments: list[dict[str, str]] = [{} for _ in range(n)]

    for attribute in population.attributes:
        # Group agents by the distribution that applies to them, so stratified
        # allocation is exact within each conditional group.
        buckets: dict[str, list[int]] = {}
        bucket_shares: dict[str, dict[str, float]] = {}

        for i, assigned in enumerate(assignments):
            shares = _applicable_shares(attribute, assigned, population.joint)
            key = repr(sorted(shares.items()))
            buckets.setdefault(key, []).append(i)
            bucket_shares[key] = shares

        for key in sorted(buckets):
            idxs = buckets[key]
            shares = bucket_shares[key]

            if method == "stratified":
                counts = _largest_remainder(shares, len(idxs))
                pool: list[str] = []
                for level, count in counts.items():
                    pool.extend([level] * count)
                rng.shuffle(pool)
                for i, level in zip(idxs, pool):
                    assignments[i][attribute.name] = level
            else:
                levels = list(shares)
                weights = [shares[lv] for lv in levels]
                for i in idxs:
                    assignments[i][attribute.name] = rng.choices(levels, weights)[0]

    return [
        Agent(id=f"{id_prefix}{i:0{width}d}", attributes=attrs)
        for i, attrs in enumerate(assignments)
    ]


def measure_fidelity(
    agents: list[Agent],
    population: PopulationSpec,
) -> list[SamplingFidelity]:
    """
    Compare the panel's actual marginals against the spec's targets.

    Run this before looking at any answers. If the panel is already skewed,
    topline error tells you nothing about the model.
    """
    out: list[SamplingFidelity] = []
    n = len(agents)
    if n == 0:
        return out

    for attribute in population.attributes:
        actual: dict[str, float] = {v: 0.0 for v in attribute.values}
        for agent in agents:
            value = agent.attributes.get(attribute.name)
            if value is not None:
                actual[value] = actual.get(value, 0.0) + 1
        out.append(SamplingFidelity(
            attribute=attribute.name,
            target={lv.value: lv.share for lv in attribute.levels},
            actual={k: v / n for k, v in actual.items()},
        ))
    return out


def subgroup_agents(
    agents: list[Agent],
    subgroup: dict[str, str],
) -> list[Agent]:
    """Agents matching every attribute=value pair in `subgroup`."""
    return [
        a for a in agents
        if all(a.attributes.get(k) == v for k, v in subgroup.items())
    ]


def cell_counts(
    agents: list[Agent],
    dimensions: list[str],
) -> dict[tuple[str, ...], int]:
    """How many agents fall in each combination of `dimensions`."""
    counts: dict[tuple[str, ...], int] = {}
    for a in agents:
        key = tuple(a.attributes.get(d, "") for d in dimensions)
        counts[key] = counts.get(key, 0) + 1
    return counts


def thin_cells(
    agents: list[Agent],
    dimensions: list[str],
    minimum: int = 20,
) -> list[tuple[tuple[str, ...], int]]:
    """
    Cells with too few agents to say anything about.

    Reported rather than silently dropped. A subgroup estimate built on 3
    agents is noise, and a panel product that presents it as a finding is
    worse than one that refuses to.
    """
    counts = cell_counts(agents, dimensions)
    return sorted(
        ((k, v) for k, v in counts.items() if v < minimum),
        key=lambda kv: kv[1],
    )
