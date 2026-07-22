"""
Comparing a synthetic panel against real survey results.

This is the point of the tool. Generating a panel is easy and every answer it
gives looks plausible. The only way to know whether a synthetic panel is
worth anything is to point it at a question somebody already answered for
real and measure the gap.

Two headline numbers per comparison:

    MAE — mean absolute error across the options. Comparable within a
        question, less so across questions with different option counts.

    TVD — total variation distance, half the L1 gap. Reads as "the share of
        respondents who would have to change their answer for the synthetic
        panel to match reality." Comparable across questions.

Both are reported unweighted and post-stratified, because the gap between
those two is what separates a composition problem from a model problem.
"""

from __future__ import annotations

from typing import Optional

from .models import (
    Agent, AgentResponse, CalibrationReport, CellComparison, GroundTruth,
    PanelRun, Question, TruthCell,
)
from .sampling import measure_fidelity, subgroup_agents
from .weighting import WeightingResult, rake, uniform_weights


# Subgroup cells thinner than this are still computed but flagged, since an
# estimate from a handful of agents is mostly sampling noise.
MIN_CELL_AGENTS = 20


def aggregate(
    run: PanelRun,
    question: Question,
    agents: Optional[list[Agent]] = None,
    weights: Optional[dict[str, float]] = None,
) -> tuple[dict[str, float], int]:
    """
    Weighted share of each option among usable responses.

    Returns (shares, n_usable). Unparseable and errored responses are excluded
    from both the numerator and the denominator rather than being folded into
    a "no answer" bucket, since the ground truth has no such bucket to compare
    against. The exclusion rate is surfaced separately on the run.
    """
    if agents is None:
        agents = run.agents

    allowed = {a.id for a in agents}
    shares: dict[str, float] = {o: 0.0 for o in question.options}
    total = 0.0
    n_usable = 0

    for response in run.responses_for(question.id):
        if response.agent_id not in allowed or not response.usable:
            continue
        # An option the survey does not define means the parser recovered
        # something odd; skip rather than invent a category.
        if response.choice not in shares:
            continue

        weight = weights.get(response.agent_id, 1.0) if weights else 1.0
        shares[response.choice] += weight
        total += weight
        n_usable += 1

    if total <= 0:
        return {o: 0.0 for o in question.options}, 0

    return {o: v / total for o, v in shares.items()}, n_usable


def compare_cell(
    run: PanelRun,
    cell: TruthCell,
    weights: Optional[dict[str, float]] = None,
) -> Optional[CellComparison]:
    """
    Build one synthetic-vs-real comparison.

    Returns None when the cell cannot be scored: the survey does not ask that
    question, or no agent in the panel matches the subgroup.
    """
    question = run.survey.question(cell.question_id)
    if question is None:
        return None

    agents = run.agents
    if not cell.is_topline:
        agents = subgroup_agents(run.agents, cell.subgroup)
        if not agents:
            return None

    synthetic, n_usable = aggregate(run, question, agents=agents, weights=weights)
    if n_usable == 0:
        return None

    # Compare over the union of options so a missing option counts as 0%
    # rather than silently dropping out of the error calculation.
    options = set(question.options) | set(cell.shares)
    return CellComparison(
        question_id=cell.question_id,
        subgroup=dict(cell.subgroup),
        synthetic={o: synthetic.get(o, 0.0) for o in options},
        truth={o: cell.shares.get(o, 0.0) for o in options},
        n_agents=n_usable,
        truth_n=cell.n,
        weighted=weights is not None,
    )


def calibrate(
    run: PanelRun,
    truth: GroundTruth,
    weighted: bool = True,
    rake_attributes: Optional[list[str]] = None,
    min_cell_agents: int = MIN_CELL_AGENTS,
) -> CalibrationReport:
    """
    Score a panel run against published results.

    Args:
        run: the panel.
        truth: real results to compare against.
        weighted: post-stratify before comparing, and report the unweighted
            topline MAE alongside so the two error sources stay separable.
        rake_attributes: attributes to rake on. Defaults to all of them.
        min_cell_agents: subgroup cells thinner than this get a note.
    """
    notes: list[str] = []
    fidelity = measure_fidelity(run.agents, run.population)

    # Flag composition drift before scoring anything.
    for f in fidelity:
        if f.max_drift > 0.02:
            notes.append(
                f"Panel composition on '{f.attribute}' is off target by up to "
                f"{f.max_drift:.1%}. Some topline error is sampling, not model "
                f"behavior."
            )

    weights: Optional[dict[str, float]] = None
    weighting: Optional[WeightingResult] = None

    if weighted:
        weighting = rake(run.agents, run.population, attributes=rake_attributes)
        weights = weighting.weights
        notes.extend(weighting.warnings)
        if not weighting.is_trustworthy:
            notes.append(
                "Weighted figures should be treated as indicative only; see "
                "the weighting diagnostics above."
            )

    comparisons: list[CellComparison] = []
    skipped: list[str] = []

    for cell in truth.cells:
        comparison = compare_cell(run, cell, weights=weights)
        if comparison is None:
            label = "topline" if cell.is_topline else ", ".join(
                f"{k}={v}" for k, v in sorted(cell.subgroup.items())
            )
            skipped.append(f"{cell.question_id} ({label})")
            continue

        if not comparison.is_topline and comparison.n_agents < min_cell_agents:
            notes.append(
                f"Subgroup {comparison.subgroup_label} for "
                f"'{comparison.question_id}' rests on {comparison.n_agents} "
                f"agents. Below {min_cell_agents} this is noise, not a finding."
            )

        comparisons.append(comparison)

    if skipped:
        notes.append(
            f"{len(skipped)} ground-truth cell(s) could not be scored: "
            f"{', '.join(skipped[:5])}"
            + (f", and {len(skipped) - 5} more." if len(skipped) > 5 else ".")
        )

    if run.parse_failure_rate > 0.02:
        notes.append(
            f"{run.parse_failure_rate:.1%} of responses were unusable "
            f"(unparseable or errored) and are excluded from every share "
            f"below. Above a few percent this biases the result, because "
            f"whatever made those answers unparseable is unlikely to be "
            f"randomly distributed."
        )

    report = CalibrationReport(
        run_id=run.run_id,
        population_name=run.population.name,
        survey_name=run.survey.name,
        truth_name=truth.name,
        comparisons=comparisons,
        sampling_fidelity=fidelity,
        weighted=weighted,
        model=run.model,
        notes=notes,
    )

    # The unweighted counterpart, for attribution.
    if weighted:
        unweighted = [
            c for c in (
                compare_cell(run, cell, weights=None)
                for cell in truth.cells if cell.is_topline
            )
            if c is not None
        ]
        if unweighted:
            report.unweighted_topline_mae = (
                sum(c.mae for c in unweighted) / len(unweighted)
            )

        improvement = report.weighting_improvement
        if improvement is not None:
            if improvement > 0.005:
                notes.append(
                    f"Post-stratification removed {improvement:.1%} of topline "
                    f"MAE. That portion of the error was panel composition, "
                    f"not model behavior."
                )
            elif improvement < -0.005:
                notes.append(
                    f"Post-stratification made the topline worse by "
                    f"{abs(improvement):.1%}. The panel's composition error "
                    f"was cancelling out its behavioral error. Do not read "
                    f"the unweighted number as the better one; it was right "
                    f"for the wrong reason."
                )

    return report


def compare_runs(
    reports: list[CalibrationReport],
) -> list[tuple[str, float, float]]:
    """
    Rank several calibration reports, e.g. one per model.

    Returns (label, topline_mae, subgroup_mae) sorted best first.
    """
    rows = [
        (r.model or r.run_id, r.topline_mae, r.subgroup_mae)
        for r in reports
    ]
    return sorted(rows, key=lambda row: row[1])
