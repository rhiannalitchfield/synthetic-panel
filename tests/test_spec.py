"""Spec loading and validation."""

import pytest

from synthetic_panel.spec import (
    SpecError, check_alignment, parse_ground_truth, parse_population, parse_survey,
)


def test_parses_simple_population():
    pop = parse_population({
        "name": "test",
        "attributes": {
            "gender": {"woman": 0.51, "man": 0.49},
            "age": {"young": 0.4, "old": 0.6},
        },
    })
    assert pop.name == "test"
    assert pop.attribute_names == ["gender", "age"]
    assert pop.attribute("gender").share_of("woman") == pytest.approx(0.51)
    assert pop.cell_count == 4


def test_accepts_percentages_and_normalizes():
    pop = parse_population({
        "attributes": {"gender": {"woman": 51, "man": 49}},
    })
    assert pop.attribute("gender").share_of("woman") == pytest.approx(0.51)
    assert sum(lv.share for lv in pop.attribute("gender").levels) == pytest.approx(1.0)


def test_normalizes_slightly_off_shares():
    # Hand-written percentages rarely sum to exactly 1.
    pop = parse_population({
        "attributes": {"x": {"a": 0.33, "b": 0.33, "c": 0.335}},
    })
    assert sum(lv.share for lv in pop.attribute("x").levels) == pytest.approx(1.0)


def test_rejects_shares_that_are_badly_wrong():
    with pytest.raises(SpecError, match="sum to"):
        parse_population({"attributes": {"x": {"a": 0.2, "b": 0.2}}})


def test_rejects_negative_share():
    with pytest.raises(SpecError, match="negative"):
        parse_population({"attributes": {"x": {"a": 1.2, "b": -0.2}}})


def test_rejects_missing_attributes():
    with pytest.raises(SpecError, match="missing required key 'attributes'"):
        parse_population({"name": "x"})


def test_level_with_description():
    pop = parse_population({
        "attributes": {
            "income": {
                "label": "Household income",
                "levels": {
                    "low": {"share": 0.5, "description": "tight budget"},
                    "high": {"share": 0.5},
                },
            }
        },
    })
    attr = pop.attribute("income")
    assert attr.display_name == "Household income"
    assert attr.describe("low") == "tight budget"
    assert attr.describe("high") == ""


def test_joint_constraint_parsed_and_validated():
    pop = parse_population({
        "attributes": {
            "age": {"young": 0.5, "old": 0.5},
            "edu": {"low": 0.5, "high": 0.5},
        },
        "joint": [
            {"when": {"age": "young"}, "attribute": "edu",
             "shares": {"low": 0.3, "high": 0.7}},
        ],
    })
    assert len(pop.joint) == 1
    assert pop.joint[0].shares["high"] == pytest.approx(0.7)


def test_joint_rejects_unknown_attribute():
    with pytest.raises(SpecError, match="unknown attribute 'nope'"):
        parse_population({
            "attributes": {"age": {"young": 0.5, "old": 0.5},
                           "edu": {"low": 0.5, "high": 0.5}},
            "joint": [{"when": {"nope": "x"}, "attribute": "edu",
                       "shares": {"low": 1.0}}],
        })


def test_joint_rejects_unknown_level():
    with pytest.raises(SpecError, match="no level 'middle'"):
        parse_population({
            "attributes": {"age": {"young": 0.5, "old": 0.5},
                           "edu": {"low": 0.5, "high": 0.5}},
            "joint": [{"when": {"age": "middle"}, "attribute": "edu",
                       "shares": {"low": 1.0}}],
        })


def test_joint_rejects_self_conditioning():
    with pytest.raises(SpecError, match="condition 'edu' on itself"):
        parse_population({
            "attributes": {"edu": {"low": 0.5, "high": 0.5}},
            "joint": [{"when": {"edu": "low"}, "attribute": "edu",
                       "shares": {"low": 1.0}}],
        })


# ── survey ─────────────────────────────────────────────────────────────

def test_parses_survey():
    survey = parse_survey({
        "name": "s",
        "questions": [
            {"id": "q1", "text": "Yes or no?", "options": ["Yes", "No"]},
        ],
    })
    assert survey.question("q1").options == ["Yes", "No"]


def test_survey_rejects_single_option():
    with pytest.raises(SpecError, match="at least 2 options"):
        parse_survey({"questions": [{"text": "t", "options": ["Yes"]}]})


def test_survey_rejects_duplicate_options():
    with pytest.raises(SpecError, match="duplicates"):
        parse_survey({"questions": [{"text": "t", "options": ["Yes", "Yes"]}]})


def test_survey_rejects_duplicate_ids():
    with pytest.raises(SpecError, match="duplicate question id"):
        parse_survey({"questions": [
            {"id": "q1", "text": "a", "options": ["1", "2"]},
            {"id": "q1", "text": "b", "options": ["1", "2"]},
        ]})


def test_survey_rejects_unknown_type():
    with pytest.raises(SpecError, match="unknown type"):
        parse_survey({"questions": [
            {"text": "t", "options": ["a", "b"], "type": "freeform"},
        ]})


# ── ground truth ───────────────────────────────────────────────────────

def test_parses_ground_truth_with_subgroups():
    truth = parse_ground_truth({
        "name": "t",
        "results": [{
            "question_id": "q1",
            "shares": {"Yes": 0.6, "No": 0.4},
            "by": [{"subgroup": {"age": "young"},
                    "shares": {"Yes": 0.7, "No": 0.3}}],
        }],
    })
    assert truth.topline("q1").shares["Yes"] == pytest.approx(0.6)
    subs = truth.subgroups("q1")
    assert len(subs) == 1
    assert subs[0].subgroup == {"age": "young"}


def test_ground_truth_requires_shares_or_by():
    with pytest.raises(SpecError, match="needs 'shares', 'by', or both"):
        parse_ground_truth({"results": [{"question_id": "q1"}]})


def test_ground_truth_rejects_duplicate_topline():
    with pytest.raises(SpecError, match="duplicate topline"):
        parse_ground_truth({"results": [
            {"question_id": "q1", "shares": {"Yes": 1.0}},
            {"question_id": "q1", "shares": {"Yes": 1.0}},
        ]})


# ── alignment ──────────────────────────────────────────────────────────

def test_alignment_flags_option_and_subgroup_mismatches():
    pop = parse_population({"attributes": {"age": {"young": 0.5, "old": 0.5}}})
    survey = parse_survey({"questions": [
        {"id": "q1", "text": "t", "options": ["Yes", "No"]},
    ]})
    truth = parse_ground_truth({"results": [{
        "question_id": "q1",
        "shares": {"Yes": 0.5, "Maybe": 0.5},
        "by": [{"subgroup": {"region": "north"}, "shares": {"Yes": 1.0}}],
    }]})

    warnings = " ".join(check_alignment(pop, survey, truth))
    assert "options not in the survey" in warnings
    assert "Maybe" in warnings
    assert "omits options" in warnings          # "No" missing from truth
    assert "region" in warnings                 # subgroup dim not in population


def test_alignment_flags_unmatched_questions():
    pop = parse_population({"attributes": {"age": {"young": 1.0}}})
    survey = parse_survey({"questions": [
        {"id": "asked", "text": "t", "options": ["a", "b"]},
    ]})
    truth = parse_ground_truth({"results": [
        {"question_id": "not_asked", "shares": {"a": 1.0}},
    ]})

    warnings = " ".join(check_alignment(pop, survey, truth))
    assert "'not_asked' that the survey does not ask" in warnings
    assert "'asked' has no ground truth" in warnings
