"""Aggregation and calibration math, checked against hand-computed values."""

import pytest

from synthetic_panel.calibrate import aggregate, calibrate, compare_cell
from synthetic_panel.models import (
    Agent, AgentResponse, CellComparison, ParseStatus, Question, Survey,
)
from synthetic_panel.models import PanelRun
from synthetic_panel.spec import parse_ground_truth, parse_population


POP = parse_population({
    "name": "test pop",
    "attributes": {
        "gender": {"woman": 0.5, "man": 0.5},
        "age": {"young": 0.5, "old": 0.5},
    },
})

Q = Question(id="q1", text="Yes?", options=["Yes", "No"])
SURVEY = Survey(name="s", questions=[Q])


def build_run(choices, agents=None, statuses=None):
    """
    Build a PanelRun from a list of choices.

    `choices[i]` is agent i's answer. Agents alternate woman/man and
    young/old in a fixed pattern so subgroup tests are predictable.
    """
    if agents is None:
        agents = [
            Agent(
                id=f"a{i:03d}",
                attributes={
                    "gender": "woman" if i % 2 == 0 else "man",
                    "age": "young" if i % 4 < 2 else "old",
                },
            )
            for i in range(len(choices))
        ]

    responses = []
    for i, (agent, choice) in enumerate(zip(agents, choices)):
        status = statuses[i] if statuses else (
            ParseStatus.UNPARSEABLE if choice is None else ParseStatus.OK
        )
        responses.append(AgentResponse(
            agent_id=agent.id,
            question_id="q1",
            raw_response=f"ANSWER: {choice}",
            choice=choice,
            parse_status=status,
        ))

    return PanelRun(
        run_id="test", population=POP, survey=SURVEY,
        agents=agents, responses=responses, model="test", provider="mock",
    )


# ── aggregation ────────────────────────────────────────────────────────

def test_aggregate_computes_shares():
    run = build_run(["Yes"] * 6 + ["No"] * 4)
    shares, n = aggregate(run, Q)
    assert n == 10
    assert shares["Yes"] == pytest.approx(0.6)
    assert shares["No"] == pytest.approx(0.4)


def test_aggregate_excludes_unusable_from_the_denominator():
    # 6 Yes, 2 No, 2 unparseable -> 75% Yes, not 60%.
    run = build_run(["Yes"] * 6 + ["No"] * 2 + [None, None])
    shares, n = aggregate(run, Q)
    assert n == 8
    assert shares["Yes"] == pytest.approx(0.75)


def test_aggregate_applies_weights():
    run = build_run(["Yes", "No"])
    # Weight the Yes respondent triple: 3/(3+1) = 0.75
    weights = {"a000": 3.0, "a001": 1.0}
    shares, n = aggregate(run, Q, weights=weights)
    assert n == 2
    assert shares["Yes"] == pytest.approx(0.75)


def test_aggregate_restricted_to_a_subgroup():
    run = build_run(["Yes", "No", "Yes", "No"])   # even=woman, odd=man
    women = [a for a in run.agents if a.attributes["gender"] == "woman"]
    shares, n = aggregate(run, Q, agents=women)
    assert n == 2
    assert shares["Yes"] == pytest.approx(1.0)


def test_aggregate_with_no_usable_responses():
    run = build_run([None, None])
    shares, n = aggregate(run, Q)
    assert n == 0
    assert shares == {"Yes": 0.0, "No": 0.0}


# ── comparison metrics ─────────────────────────────────────────────────

def test_mae_and_tvd_two_options():
    c = CellComparison(
        question_id="q1", subgroup={},
        synthetic={"Yes": 0.6, "No": 0.4},
        truth={"Yes": 0.5, "No": 0.5},
        n_agents=100,
    )
    assert c.errors == {"Yes": pytest.approx(0.1), "No": pytest.approx(-0.1)}
    assert c.mae == pytest.approx(0.1)
    assert c.total_variation_distance == pytest.approx(0.1)
    assert c.max_error == pytest.approx(0.1)


def test_mae_and_tvd_three_options():
    c = CellComparison(
        question_id="q1", subgroup={},
        synthetic={"A": 0.5, "B": 0.3, "C": 0.2},
        truth={"A": 0.2, "B": 0.3, "C": 0.5},
        n_agents=100,
    )
    # |0.3| + |0| + |-0.3| = 0.6 -> MAE 0.2, TVD 0.3
    assert c.mae == pytest.approx(0.2)
    assert c.total_variation_distance == pytest.approx(0.3)
    assert c.worst_option in ("A", "C")


def test_perfect_match_scores_zero():
    c = CellComparison(
        question_id="q1", subgroup={},
        synthetic={"Yes": 0.5, "No": 0.5},
        truth={"Yes": 0.5, "No": 0.5},
        n_agents=10,
    )
    assert c.mae == 0.0
    assert c.total_variation_distance == 0.0


def test_missing_option_counts_as_zero_not_dropped():
    c = CellComparison(
        question_id="q1", subgroup={},
        synthetic={"Yes": 1.0},
        truth={"Yes": 0.7, "No": 0.3},
        n_agents=10,
    )
    assert c.errors["No"] == pytest.approx(-0.3)
    assert c.total_variation_distance == pytest.approx(0.3)


def test_subgroup_label():
    c = CellComparison("q1", {"age": "young", "gender": "woman"}, {}, {}, 0)
    assert c.subgroup_label == "age=young, gender=woman"
    assert CellComparison("q1", {}, {}, {}, 0).subgroup_label == "Overall"


# ── compare_cell ───────────────────────────────────────────────────────

TRUTH = parse_ground_truth({
    "name": "t",
    "results": [{
        "question_id": "q1",
        "shares": {"Yes": 0.5, "No": 0.5},
        "by": [{"subgroup": {"gender": "woman"}, "shares": {"Yes": 0.8, "No": 0.2}}],
    }],
})


def test_compare_cell_topline():
    run = build_run(["Yes"] * 6 + ["No"] * 4)
    c = compare_cell(run, TRUTH.topline("q1"))
    assert c.is_topline
    assert c.synthetic["Yes"] == pytest.approx(0.6)
    assert c.mae == pytest.approx(0.1)


def test_compare_cell_returns_none_for_unknown_question():
    run = build_run(["Yes", "No"])
    truth = parse_ground_truth({"results": [
        {"question_id": "nope", "shares": {"Yes": 1.0}},
    ]})
    assert compare_cell(run, truth.cells[0]) is None


def test_compare_cell_returns_none_for_empty_subgroup():
    run = build_run(["Yes", "No"])
    truth = parse_ground_truth({"results": [{
        "question_id": "q1",
        "by": [{"subgroup": {"gender": "nonexistent"}, "shares": {"Yes": 1.0}}],
    }]})
    assert compare_cell(run, truth.cells[0]) is None


# ── full report ────────────────────────────────────────────────────────

def test_calibrate_produces_topline_and_subgroup():
    run = build_run(["Yes"] * 6 + ["No"] * 4)
    report = calibrate(run, TRUTH, weighted=False)
    assert len(report.toplines) == 1
    assert len(report.subgroup_comparisons) == 1
    assert report.topline_mae == pytest.approx(0.1)


def test_calibrate_reports_unweighted_alongside_weighted():
    run = build_run(["Yes"] * 6 + ["No"] * 4)
    report = calibrate(run, TRUTH, weighted=True)
    assert report.weighted
    assert report.unweighted_topline_mae is not None
    assert report.weighting_improvement is not None


def test_calibrate_notes_thin_cells():
    run = build_run(["Yes", "No", "Yes", "No"])
    report = calibrate(run, TRUTH, weighted=False, min_cell_agents=20)
    assert any("noise, not a finding" in n for n in report.notes)


def test_calibrate_notes_high_parse_failure():
    run = build_run(["Yes"] * 5 + [None] * 5)
    report = calibrate(run, TRUTH, weighted=False)
    assert any("unusable" in n for n in report.notes)


def test_worst_questions_and_subgroups_are_sorted():
    run = build_run(["Yes"] * 8 + ["No"] * 2)
    report = calibrate(run, TRUTH, weighted=False)
    worst = report.worst_subgroups(5)
    assert worst == sorted(worst, key=lambda c: c.mae, reverse=True)
