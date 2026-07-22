"""
Post-stratification weighting by raking (iterative proportional fitting).

Why this exists: a synthetic panel can be wrong for two very different
reasons, and they have different fixes.

    Composition error — the panel is 58% college-educated when the target
        population is 38%. Nothing to do with the model. Fixed by weighting.

    Behavioral error — the panel's 38% college-educated respondents answer
        differently than real ones do. Weighting cannot touch this, and it is
        the only error that tells you anything about whether the simulation
        works.

Reporting a single accuracy number conflates the two. So calibration runs
both ways and reports the gap, which attributes the error.

Raking adjusts weights so the panel's weighted marginals match the target
marginals on every attribute at once. It does not fix the joint distribution,
only the margins, which is the standard caveat and is noted in the report.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .models import Agent, PopulationSpec


@dataclass
class WeightingResult:
    """Weights plus the diagnostics needed to decide whether to trust them."""
    weights: dict[str, float]           # agent id -> weight, mean 1.0
    converged: bool
    iterations: int
    max_marginal_error: float           # worst remaining gap after raking
    design_effect: float                # Kish deff, 1.0 = no weighting loss
    effective_n: float
    max_weight: float
    trimmed: int = 0
    warnings: list[str] = field(default_factory=list)

    # A design effect above this means weighting threw away more than half the
    # panel's effective sample size. The estimate stays unbiased in
    # expectation, but its variance is large enough that comparing it to
    # ground truth mostly measures luck.
    MAX_DESIGN_EFFECT = 2.0

    # Margins further off target than this after weighting mean the weights
    # did not actually do their job.
    MAX_RESIDUAL_ERROR = 0.01

    @property
    def is_trustworthy(self) -> bool:
        """
        Whether the weights are stable enough to report.

        Both halves matter, and they trade against each other. Trimming
        extreme weights buys a low design effect by leaving the margins
        unmatched, so a panel with one man standing in for half the
        population looks stable precisely because the weighting gave up on
        correcting it. Checking only the design effect would call that
        trustworthy.
        """
        return (
            self.converged
            and self.design_effect < self.MAX_DESIGN_EFFECT
            and self.max_marginal_error < self.MAX_RESIDUAL_ERROR
        )

    def to_dict(self) -> dict:
        return {
            "converged": self.converged,
            "iterations": self.iterations,
            "max_marginal_error": round(self.max_marginal_error, 5),
            "design_effect": round(self.design_effect, 3),
            "effective_n": round(self.effective_n, 1),
            "max_weight": round(self.max_weight, 3),
            "trimmed": self.trimmed,
            "is_trustworthy": self.is_trustworthy,
            "warnings": list(self.warnings),
        }


def uniform_weights(agents: list[Agent]) -> dict[str, float]:
    """Every agent counts once. The unweighted baseline."""
    return {a.id: 1.0 for a in agents}


def rake(
    agents: list[Agent],
    population: PopulationSpec,
    attributes: Optional[list[str]] = None,
    max_iterations: int = 50,
    tolerance: float = 1e-6,
    weight_cap: Optional[float] = 5.0,
) -> WeightingResult:
    """
    Compute post-stratification weights matching the population's marginals.

    Args:
        agents: the panel.
        population: supplies the target marginals.
        attributes: which attributes to rake on. Defaults to all of them.
            Raking on fewer, more predictive attributes usually gives a lower
            design effect than raking on everything.
        max_iterations: IPF passes before giving up.
        tolerance: convergence threshold on the worst marginal gap.
        weight_cap: trim weights above this multiple of the mean. Prevents one
            agent in a rare cell from carrying a whole subgroup estimate. None
            disables trimming, which matches margins more exactly at the cost
            of stability.
    """
    warnings: list[str] = []

    if not agents:
        return WeightingResult({}, True, 0, 0.0, 1.0, 0.0, 0.0, 0, ["Empty panel."])

    names = attributes if attributes is not None else population.attribute_names
    targets: dict[str, dict[str, float]] = {}

    for name in names:
        attr = population.attribute(name)
        if attr is None:
            warnings.append(f"Cannot rake on '{name}': not in the population spec.")
            continue

        present = {a.attributes.get(name) for a in agents}
        usable = {}
        for lv in attr.levels:
            if lv.value not in present and lv.share > 0:
                # Raking cannot create respondents that were never sampled.
                warnings.append(
                    f"No agents with {name}={lv.value} (target "
                    f"{lv.share:.1%}). That share cannot be recovered by "
                    f"weighting; the panel is too small or the seed unlucky."
                )
                continue
            usable[lv.value] = lv.share

        total = sum(usable.values())
        if total <= 0:
            warnings.append(f"Cannot rake on '{name}': no overlapping levels.")
            continue
        # Renormalize over the levels actually present, so the achievable
        # margins are internally consistent.
        targets[name] = {k: v / total for k, v in usable.items()}

    weights = {a.id: 1.0 for a in agents}
    if not targets:
        warnings.append("No attributes available to rake on; weights left uniform.")
        return WeightingResult(weights, True, 0, 0.0, 1.0, float(len(agents)),
                               1.0, 0, warnings)

    by_level: dict[str, dict[str, list[str]]] = {}
    for name in targets:
        groups: dict[str, list[str]] = {}
        for a in agents:
            value = a.attributes.get(name)
            if value is not None:
                groups.setdefault(value, []).append(a.id)
        by_level[name] = groups

    converged = False
    iterations = 0
    max_error = 1.0

    for iterations in range(1, max_iterations + 1):
        for name, target in targets.items():
            total = sum(weights.values())
            if total <= 0:
                break
            for level, share in target.items():
                ids = by_level[name].get(level, [])
                if not ids:
                    continue
                current = sum(weights[i] for i in ids) / total
                if current <= 0:
                    continue
                factor = share / current
                for i in ids:
                    weights[i] *= factor

        max_error = _max_marginal_error(weights, by_level, targets)
        if max_error < tolerance:
            converged = True
            break

    # Normalize to mean 1 so weights read as "counts as N respondents".
    weights = _normalize(weights)

    trimmed = 0
    if weight_cap is not None:
        weights, trimmed = _trim(weights, weight_cap)
        if trimmed:
            max_error = _max_marginal_error(weights, by_level, targets)
            warnings.append(
                f"Trimmed {trimmed} weight(s) at {weight_cap}x the mean. "
                f"Margins will not match the target exactly as a result."
            )
            if max_error >= WeightingResult.MAX_RESIDUAL_ERROR:
                warnings.append(
                    f"After trimming, the worst margin is still off by "
                    f"{max_error:.1%}. Weighting could not correct this panel "
                    f"without giving a handful of agents implausible "
                    f"influence, so it stopped partway. The weighted numbers "
                    f"are closer to the unweighted ones than to the target."
                )

    values = list(weights.values())
    total = sum(values)
    sum_sq = sum(w * w for w in values)
    effective_n = (total * total / sum_sq) if sum_sq > 0 else 0.0
    design_effect = (len(values) / effective_n) if effective_n > 0 else float("inf")

    if not converged:
        warnings.append(
            f"Raking did not converge in {max_iterations} iterations "
            f"(worst margin off by {max_error:.4f}). Weighted numbers are "
            f"approximate."
        )
    if design_effect >= 2.0:
        warnings.append(
            f"Design effect {design_effect:.2f}: weighting cut the effective "
            f"sample from {len(values)} to {effective_n:.0f}. The panel is "
            f"badly unrepresentative; resample rather than reweight."
        )

    return WeightingResult(
        weights=weights,
        converged=converged,
        iterations=iterations,
        max_marginal_error=max_error,
        design_effect=design_effect,
        effective_n=effective_n,
        max_weight=max(values) if values else 0.0,
        trimmed=trimmed,
        warnings=warnings,
    )


def _normalize(weights: dict[str, float]) -> dict[str, float]:
    n = len(weights)
    total = sum(weights.values())
    if total <= 0 or n == 0:
        return {k: 1.0 for k in weights}
    scale = n / total
    return {k: v * scale for k, v in weights.items()}


def _trim(weights: dict[str, float], cap: float) -> tuple[dict[str, float], int]:
    """
    Cap weights at `cap` while keeping the mean at 1.

    Capping and then renormalizing does not work: renormalizing scales every
    weight back up, including the ones just capped, so they end up over the
    cap again. Instead the excess from capped weights is redistributed across
    the uncapped ones, which can push those over the cap in turn, so this
    repeats until it settles.
    """
    trimmed = sum(1 for v in weights.values() if v > cap)
    if not trimmed:
        return weights, 0

    n = len(weights)
    current = dict(weights)

    for _ in range(20):
        over = [k for k, v in current.items() if v > cap + 1e-12]
        if not over:
            break

        excess = sum(current[k] - cap for k in over)
        for k in over:
            current[k] = cap

        under = [k for k in current if k not in set(over)]
        under_total = sum(current[k] for k in under)
        if not under or under_total <= 0:
            # Everything is at the cap; nothing can absorb the excess.
            break
        for k in under:
            current[k] += excess * (current[k] / under_total)

    # Guard against the loop bailing out with a residual violation.
    return {k: min(v, cap) for k, v in current.items()}, trimmed


def _max_marginal_error(
    weights: dict[str, float],
    by_level: dict[str, dict[str, list[str]]],
    targets: dict[str, dict[str, float]],
) -> float:
    total = sum(weights.values())
    if total <= 0:
        return 1.0
    worst = 0.0
    for name, target in targets.items():
        for level, share in target.items():
            ids = by_level[name].get(level, [])
            current = sum(weights[i] for i in ids) / total
            worst = max(worst, abs(current - share))
    return worst
