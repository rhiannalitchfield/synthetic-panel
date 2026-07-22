"""
Loading and validating YAML specs.

Everything a non-engineer touches goes through this module, so the priority
here is error messages that say what is wrong and where, rather than a
KeyError from three frames deep.
"""

from __future__ import annotations

import json
import os
from typing import Any, Optional

import yaml

from .models import (
    Attribute, AttributeLevel, GroundTruth, JointConstraint, PopulationSpec,
    Question, QuestionType, Survey, TruthCell,
)

# Shares are normalized if they land within this much of 1.0, and rejected
# otherwise. Loose enough for hand-written rounded percentages, tight enough
# to catch a genuinely malformed distribution.
SHARE_TOLERANCE = 0.02


class SpecError(ValueError):
    """Raised when a spec file is malformed. The message is user-facing."""


# ──────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────

def _load_mapping(path: str) -> dict:
    if not os.path.exists(path):
        raise SpecError(f"File not found: {path}")
    try:
        with open(path, "r", encoding="utf-8") as f:
            if path.lower().endswith(".json"):
                data = json.load(f)
            else:
                data = yaml.safe_load(f)
    except yaml.YAMLError as e:
        raise SpecError(f"{path}: not valid YAML.\n  {e}") from e
    except json.JSONDecodeError as e:
        raise SpecError(f"{path}: not valid JSON.\n  {e}") from e

    if data is None:
        raise SpecError(f"{path}: file is empty.")
    if not isinstance(data, dict):
        raise SpecError(
            f"{path}: expected a mapping at the top level, got {type(data).__name__}."
        )
    return data


def _require(data: dict, key: str, where: str, expected: type) -> Any:
    if key not in data:
        raise SpecError(f"{where}: missing required key '{key}'.")
    value = data[key]
    if not isinstance(value, expected):
        raise SpecError(
            f"{where}: '{key}' should be {expected.__name__}, "
            f"got {type(value).__name__}."
        )
    return value


def _normalize_shares(
    shares: dict[str, float],
    where: str,
    tolerance: float = SHARE_TOLERANCE,
) -> dict[str, float]:
    """
    Validate a distribution and rescale it to sum to exactly 1.0.

    Percentages (summing near 100) are accepted and converted, since that is
    how published crosstabs are usually written.
    """
    if not shares:
        raise SpecError(f"{where}: no values given.")

    for k, v in shares.items():
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            raise SpecError(f"{where}: share for '{k}' is not a number ({v!r}).")
        if v < 0:
            raise SpecError(f"{where}: share for '{k}' is negative ({v}).")

    total = sum(shares.values())
    if total <= 0:
        raise SpecError(f"{where}: shares sum to {total}, must be positive.")

    # Accept percentages as well as proportions.
    if abs(total - 100.0) <= tolerance * 100:
        shares = {k: v / 100.0 for k, v in shares.items()}
        total = sum(shares.values())

    if abs(total - 1.0) > tolerance:
        raise SpecError(
            f"{where}: shares sum to {total:.4f}, expected 1.0 "
            f"(or 100 for percentages), tolerance {tolerance}."
        )

    return {k: v / total for k, v in shares.items()}


def _as_share_map(raw: Any, where: str) -> dict[str, float]:
    if not isinstance(raw, dict):
        raise SpecError(
            f"{where}: expected a mapping of value -> share, "
            f"got {type(raw).__name__}."
        )
    return _normalize_shares({str(k): v for k, v in raw.items()}, where)


# ──────────────────────────────────────────────────────────────────────
# Population
# ──────────────────────────────────────────────────────────────────────

def parse_population(data: dict, where: str = "population") -> PopulationSpec:
    name = str(data.get("name", "unnamed population"))
    raw_attrs = _require(data, "attributes", where, dict)
    if not raw_attrs:
        raise SpecError(f"{where}: 'attributes' is empty, need at least one.")

    attributes: list[Attribute] = []
    for attr_name, body in raw_attrs.items():
        aw = f"{where}.attributes.{attr_name}"

        if isinstance(body, dict) and "levels" in body:
            label = str(body.get("label", ""))
            raw_levels = body["levels"]
        else:
            label = ""
            raw_levels = body

        if not isinstance(raw_levels, dict):
            raise SpecError(
                f"{aw}: expected a mapping of level -> share, "
                f"got {type(raw_levels).__name__}."
            )

        # A level may be a bare share, or a mapping with share + description.
        shares: dict[str, float] = {}
        descriptions: dict[str, str] = {}
        for lvl, spec in raw_levels.items():
            key = str(lvl)
            if isinstance(spec, dict):
                if "share" not in spec:
                    raise SpecError(f"{aw}.{key}: missing 'share'.")
                shares[key] = spec["share"]
                descriptions[key] = str(spec.get("description", ""))
            else:
                shares[key] = spec
                descriptions[key] = ""

        normalized = _normalize_shares(shares, aw)
        attributes.append(Attribute(
            name=str(attr_name),
            label=label,
            levels=[
                AttributeLevel(v, normalized[v], descriptions.get(v, ""))
                for v in normalized
            ],
        ))

    spec = PopulationSpec(
        name=name,
        attributes=attributes,
        description=str(data.get("description", "")),
        persona_template=str(data.get("persona_template", "")),
        source=str(data.get("source", "")),
    )

    spec.joint = _parse_joint(data.get("joint", []), spec, where)
    return spec


def _parse_joint(raw: Any, spec: PopulationSpec, where: str) -> list[JointConstraint]:
    if not raw:
        return []
    if not isinstance(raw, list):
        raise SpecError(f"{where}.joint: expected a list of constraints.")

    out: list[JointConstraint] = []
    for i, item in enumerate(raw):
        jw = f"{where}.joint[{i}]"
        if not isinstance(item, dict):
            raise SpecError(f"{jw}: expected a mapping.")

        when = _require(item, "when", jw, dict)
        if len(when) != 1:
            raise SpecError(
                f"{jw}.when: expected exactly one attribute=value pair, "
                f"got {len(when)}."
            )
        when_attr, when_val = next(iter(when.items()))
        when_attr, when_val = str(when_attr), str(when_val)

        target_name = str(_require(item, "attribute", jw, str))
        shares = _as_share_map(item.get("shares"), f"{jw}.shares")

        # Validate against the declared attributes so typos fail at load time.
        src = spec.attribute(when_attr)
        if src is None:
            raise SpecError(
                f"{jw}.when: unknown attribute '{when_attr}'. "
                f"Known: {', '.join(spec.attribute_names)}"
            )
        if when_val not in src.values:
            raise SpecError(
                f"{jw}.when: '{when_attr}' has no level '{when_val}'. "
                f"Known: {', '.join(src.values)}"
            )

        target = spec.attribute(target_name)
        if target is None:
            raise SpecError(
                f"{jw}.attribute: unknown attribute '{target_name}'. "
                f"Known: {', '.join(spec.attribute_names)}"
            )
        if target_name == when_attr:
            raise SpecError(
                f"{jw}: cannot condition '{target_name}' on itself."
            )
        for lvl in shares:
            if lvl not in target.values:
                raise SpecError(
                    f"{jw}.shares: '{target_name}' has no level '{lvl}'. "
                    f"Known: {', '.join(target.values)}"
                )

        out.append(JointConstraint(
            when_attribute=when_attr,
            when_value=when_val,
            attribute=target_name,
            shares=shares,
        ))
    return out


def load_population(path: str) -> PopulationSpec:
    data = _load_mapping(path)
    if "population" in data and isinstance(data["population"], dict):
        data = data["population"]
    return parse_population(data, where=os.path.basename(path))


# ──────────────────────────────────────────────────────────────────────
# Survey
# ──────────────────────────────────────────────────────────────────────

def parse_survey(data: dict, where: str = "survey") -> Survey:
    name = str(data.get("name", "unnamed survey"))
    raw_qs = _require(data, "questions", where, list)
    if not raw_qs:
        raise SpecError(f"{where}: 'questions' is empty.")

    questions: list[Question] = []
    seen: set[str] = set()
    for i, item in enumerate(raw_qs):
        qw = f"{where}.questions[{i}]"
        if not isinstance(item, dict):
            raise SpecError(f"{qw}: expected a mapping.")

        qid = str(item.get("id", f"q{i + 1}"))
        if qid in seen:
            raise SpecError(f"{qw}: duplicate question id '{qid}'.")
        seen.add(qid)

        text = str(_require(item, "text", qw, str)).strip()
        if not text:
            raise SpecError(f"{qw}: 'text' is empty.")

        options = _require(item, "options", qw, list)
        options = [str(o) for o in options]
        if len(options) < 2:
            raise SpecError(f"{qw}: needs at least 2 options, got {len(options)}.")
        if len(set(options)) != len(options):
            raise SpecError(f"{qw}: options contain duplicates.")

        raw_type = str(item.get("type", QuestionType.SINGLE_CHOICE.value))
        try:
            qtype = QuestionType(raw_type)
        except ValueError:
            valid = ", ".join(t.value for t in QuestionType)
            raise SpecError(f"{qw}: unknown type '{raw_type}'. Valid: {valid}")

        questions.append(Question(
            id=qid,
            text=text,
            options=options,
            type=qtype,
            instructions=str(item.get("instructions", "")),
        ))

    return Survey(
        name=name,
        questions=questions,
        description=str(data.get("description", "")),
        source=str(data.get("source", "")),
    )


def load_survey(path: str) -> Survey:
    data = _load_mapping(path)
    if "survey" in data and isinstance(data["survey"], dict):
        data = data["survey"]
    return parse_survey(data, where=os.path.basename(path))


# ──────────────────────────────────────────────────────────────────────
# Ground truth
# ──────────────────────────────────────────────────────────────────────

def parse_ground_truth(data: dict, where: str = "ground_truth") -> GroundTruth:
    name = str(data.get("name", "unnamed ground truth"))
    raw_results = _require(data, "results", where, list)
    if not raw_results:
        raise SpecError(f"{where}: 'results' is empty.")

    cells: list[TruthCell] = []
    seen_keys: set[str] = set()

    for i, item in enumerate(raw_results):
        rw = f"{where}.results[{i}]"
        if not isinstance(item, dict):
            raise SpecError(f"{rw}: expected a mapping.")

        qid = str(_require(item, "question_id", rw, str))

        # Topline shares live under 'shares'; subgroup breakdowns under 'by'.
        if "shares" in item:
            cell = TruthCell(
                question_id=qid,
                shares=_as_share_map(item["shares"], f"{rw}.shares"),
                n=item.get("n"),
            )
            if cell.key() in seen_keys:
                raise SpecError(f"{rw}: duplicate topline for question '{qid}'.")
            seen_keys.add(cell.key())
            cells.append(cell)

        for j, sub in enumerate(item.get("by", []) or []):
            sw = f"{rw}.by[{j}]"
            if not isinstance(sub, dict):
                raise SpecError(f"{sw}: expected a mapping.")
            subgroup = _require(sub, "subgroup", sw, dict)
            if not subgroup:
                raise SpecError(f"{sw}.subgroup: empty, use a topline entry instead.")
            cell = TruthCell(
                question_id=qid,
                shares=_as_share_map(sub.get("shares"), f"{sw}.shares"),
                subgroup={str(k): str(v) for k, v in subgroup.items()},
                n=sub.get("n"),
            )
            if cell.key() in seen_keys:
                raise SpecError(f"{sw}: duplicate subgroup {cell.subgroup} for '{qid}'.")
            seen_keys.add(cell.key())
            cells.append(cell)

        if "shares" not in item and not item.get("by"):
            raise SpecError(f"{rw}: needs 'shares', 'by', or both.")

    return GroundTruth(
        name=name,
        cells=cells,
        source=str(data.get("source", "")),
        fielded=str(data.get("fielded", "")),
        description=str(data.get("description", "")),
    )


def load_ground_truth(path: str) -> GroundTruth:
    data = _load_mapping(path)
    if "ground_truth" in data and isinstance(data["ground_truth"], dict):
        data = data["ground_truth"]
    return parse_ground_truth(data, where=os.path.basename(path))


# ──────────────────────────────────────────────────────────────────────
# Cross-file validation
# ──────────────────────────────────────────────────────────────────────

def check_alignment(
    population: PopulationSpec,
    survey: Survey,
    truth: Optional[GroundTruth] = None,
) -> list[str]:
    """
    Look for mismatches across the three specs and return warnings.

    These are warnings rather than errors because a partial ground truth
    (toplines for some questions, subgroups for others) is normal and still
    useful. Silent mismatches are not, hence surfacing them.
    """
    warnings: list[str] = []
    if truth is None:
        return warnings

    survey_qids = {q.id for q in survey.questions}
    truth_qids = set(truth.question_ids)

    for qid in sorted(truth_qids - survey_qids):
        warnings.append(
            f"Ground truth has question '{qid}' that the survey does not ask. "
            f"It will be skipped."
        )
    for qid in sorted(survey_qids - truth_qids):
        warnings.append(
            f"Survey question '{qid}' has no ground truth. "
            f"It will be reported but not scored."
        )

    for cell in truth.cells:
        q = survey.question(cell.question_id)
        if q is None:
            continue
        unknown = [o for o in cell.shares if o not in q.options]
        if unknown:
            warnings.append(
                f"Ground truth for '{cell.question_id}' "
                f"({cell.subgroup or 'topline'}) has options not in the survey: "
                f"{', '.join(unknown)}."
            )
        missing = [o for o in q.options if o not in cell.shares]
        if missing and cell.is_topline:
            warnings.append(
                f"Ground truth topline for '{cell.question_id}' omits options: "
                f"{', '.join(missing)}. They will be treated as 0%."
            )

        for dim, val in cell.subgroup.items():
            attr = population.attribute(dim)
            if attr is None:
                warnings.append(
                    f"Ground truth subgroup uses '{dim}', which the population "
                    f"spec does not define. That cell cannot be scored."
                )
            elif val not in attr.values:
                warnings.append(
                    f"Ground truth subgroup '{dim}={val}' does not match any "
                    f"level of '{dim}' ({', '.join(attr.values)}). "
                    f"That cell cannot be scored."
                )

    return warnings
