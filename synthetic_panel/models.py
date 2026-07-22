"""
Data models for synthetic-panel.

The core objects, in the order they appear in a run:

    PopulationSpec  — what population we are trying to simulate
    Agent           — one sampled synthetic respondent with concrete attributes
    Survey/Question — what we ask them
    AgentResponse   — one agent's answer to one question
    PanelRun        — the full set of responses plus run metadata
    Calibration*    — how far the panel landed from real-world ground truth
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Optional


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


# ──────────────────────────────────────────────────────────────────────
# Population
# ──────────────────────────────────────────────────────────────────────

@dataclass
class AttributeLevel:
    """One possible value of an attribute, with its share of the population."""
    value: str
    share: float                    # 0..1, shares within an attribute sum to 1
    description: str = ""           # optional prose fed to the persona prompt


@dataclass
class Attribute:
    """
    A demographic or behavioral dimension of the population.

    Example: name="age_band", levels=[18-29 @ 0.21, 30-44 @ 0.26, ...]
    """
    name: str
    levels: list[AttributeLevel]
    label: str = ""                 # human-readable name for reports

    @property
    def display_name(self) -> str:
        return self.label or self.name.replace("_", " ")

    @property
    def values(self) -> list[str]:
        return [lv.value for lv in self.levels]

    def share_of(self, value: str) -> float:
        for lv in self.levels:
            if lv.value == value:
                return lv.share
        return 0.0

    def describe(self, value: str) -> str:
        for lv in self.levels:
            if lv.value == value:
                return lv.description
        return ""


@dataclass
class PopulationSpec:
    """
    A declarative description of the population to simulate.

    Attributes are sampled independently unless a joint block constrains them
    (see `joint`). Independent sampling is a real modeling assumption and the
    report says so, because in the real world age and income are not
    independent.
    """
    name: str
    attributes: list[Attribute]
    description: str = ""
    joint: list["JointConstraint"] = field(default_factory=list)
    persona_template: str = ""      # overrides the default persona prompt
    source: str = ""                # where the marginals came from, for the report

    def attribute(self, name: str) -> Optional[Attribute]:
        for a in self.attributes:
            if a.name == name:
                return a
        return None

    @property
    def attribute_names(self) -> list[str]:
        return [a.name for a in self.attributes]

    @property
    def cell_count(self) -> int:
        """Number of distinct demographic cells the spec can produce."""
        n = 1
        for a in self.attributes:
            n *= len(a.levels)
        return n


@dataclass
class JointConstraint:
    """
    Conditional distribution: given `when` attribute==value, override the
    distribution of `attribute`.

    This is how you express "older respondents skew higher income" without
    demanding a full joint table the user does not have.
    """
    when_attribute: str
    when_value: str
    attribute: str
    shares: dict[str, float]        # level value -> share, should sum to 1


# ──────────────────────────────────────────────────────────────────────
# Agents
# ──────────────────────────────────────────────────────────────────────

@dataclass
class Agent:
    """One synthetic respondent."""
    id: str
    attributes: dict[str, str]      # attribute name -> level value

    def cell_key(self, dimensions: Optional[list[str]] = None) -> str:
        """Stable key for the demographic cell this agent belongs to."""
        dims = dimensions if dimensions is not None else sorted(self.attributes)
        return "|".join(f"{d}={self.attributes.get(d, '')}" for d in dims)

    def to_dict(self) -> dict:
        return {"id": self.id, "attributes": dict(self.attributes)}


# ──────────────────────────────────────────────────────────────────────
# Survey
# ──────────────────────────────────────────────────────────────────────

class QuestionType(str, Enum):
    SINGLE_CHOICE = "single_choice"
    LIKERT = "likert"


@dataclass
class Question:
    """A single survey question with a closed set of options."""
    id: str
    text: str
    options: list[str]
    type: QuestionType = QuestionType.SINGLE_CHOICE
    instructions: str = ""          # extra framing shown to the agent

    def option_index(self, value: str) -> Optional[int]:
        for i, o in enumerate(self.options):
            if o == value:
                return i
        return None


@dataclass
class Survey:
    """A set of questions asked of every agent in the panel."""
    name: str
    questions: list[Question]
    description: str = ""
    source: str = ""

    def question(self, qid: str) -> Optional[Question]:
        for q in self.questions:
            if q.id == qid:
                return q
        return None


# ──────────────────────────────────────────────────────────────────────
# Responses
# ──────────────────────────────────────────────────────────────────────

class ParseStatus(str, Enum):
    OK = "ok"                       # matched an option cleanly
    RECOVERED = "recovered"         # matched after fuzzy/loose matching
    UNPARSEABLE = "unparseable"     # no option could be identified
    ERROR = "error"                 # the provider call itself failed


@dataclass
class AgentResponse:
    """One agent's answer to one question."""
    agent_id: str
    question_id: str
    raw_response: str
    choice: Optional[str]           # None when parse_status is not ok/recovered
    parse_status: ParseStatus = ParseStatus.OK
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    cached: bool = False
    error: str = ""

    @property
    def usable(self) -> bool:
        return self.choice is not None and self.parse_status in (
            ParseStatus.OK, ParseStatus.RECOVERED
        )

    def to_dict(self) -> dict:
        return {
            "agent_id": self.agent_id,
            "question_id": self.question_id,
            "choice": self.choice,
            "parse_status": self.parse_status.value,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "latency_ms": round(self.latency_ms, 1),
            "cached": self.cached,
            "error": self.error,
            "raw_response": self.raw_response,
        }


@dataclass
class PanelRun:
    """A complete panel: the agents, what they were asked, and what they said."""
    run_id: str
    population: PopulationSpec
    survey: Survey
    agents: list[Agent]
    responses: list[AgentResponse]
    model: str = ""
    provider: str = ""
    seed: int = 0
    timestamp: datetime = field(default_factory=_utcnow)

    # ── lookups ────────────────────────────────────────────────────────
    def agent(self, agent_id: str) -> Optional[Agent]:
        for a in self.agents:
            if a.id == agent_id:
                return a
        return None

    def responses_for(self, question_id: str) -> list[AgentResponse]:
        return [r for r in self.responses if r.question_id == question_id]

    # ── aggregates ─────────────────────────────────────────────────────
    @property
    def total_tokens(self) -> int:
        return sum(r.input_tokens + r.output_tokens for r in self.responses)

    @property
    def parse_failure_rate(self) -> float:
        if not self.responses:
            return 0.0
        bad = sum(1 for r in self.responses if not r.usable)
        return bad / len(self.responses)

    @property
    def cache_hit_rate(self) -> float:
        if not self.responses:
            return 0.0
        return sum(1 for r in self.responses if r.cached) / len(self.responses)

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "timestamp": self.timestamp.isoformat(),
            "model": self.model,
            "provider": self.provider,
            "seed": self.seed,
            "population": {
                "name": self.population.name,
                "description": self.population.description,
                "source": self.population.source,
                "attributes": [
                    {
                        "name": a.name,
                        "label": a.label,
                        "levels": [
                            {"value": lv.value, "share": lv.share}
                            for lv in a.levels
                        ],
                    }
                    for a in self.population.attributes
                ],
            },
            "survey": {
                "name": self.survey.name,
                "source": self.survey.source,
                "questions": [
                    {"id": q.id, "text": q.text, "options": q.options,
                     "type": q.type.value}
                    for q in self.survey.questions
                ],
            },
            "agents": [a.to_dict() for a in self.agents],
            "responses": [r.to_dict() for r in self.responses],
            "stats": {
                "n_agents": len(self.agents),
                "n_responses": len(self.responses),
                "total_tokens": self.total_tokens,
                "parse_failure_rate": round(self.parse_failure_rate, 4),
                "cache_hit_rate": round(self.cache_hit_rate, 4),
            },
        }


# ──────────────────────────────────────────────────────────────────────
# Ground truth and calibration
# ──────────────────────────────────────────────────────────────────────

@dataclass
class TruthCell:
    """
    A known real-world result: the distribution of answers to one question,
    optionally within one demographic subgroup.

    `subgroup` empty means this is the overall (topline) result.
    """
    question_id: str
    shares: dict[str, float]        # option -> real share, sums to ~1
    subgroup: dict[str, str] = field(default_factory=dict)
    n: Optional[int] = None         # real sample size, for reference

    @property
    def is_topline(self) -> bool:
        return not self.subgroup

    def key(self) -> str:
        if self.is_topline:
            return f"{self.question_id}::__topline__"
        dims = sorted(self.subgroup)
        sub = "|".join(f"{d}={self.subgroup[d]}" for d in dims)
        return f"{self.question_id}::{sub}"


@dataclass
class GroundTruth:
    """A real survey's published results, used as the calibration target."""
    name: str
    cells: list[TruthCell]
    source: str = ""
    fielded: str = ""               # when the real survey was run
    description: str = ""

    def topline(self, question_id: str) -> Optional[TruthCell]:
        for c in self.cells:
            if c.question_id == question_id and c.is_topline:
                return c
        return None

    def subgroups(self, question_id: str) -> list[TruthCell]:
        return [
            c for c in self.cells
            if c.question_id == question_id and not c.is_topline
        ]

    @property
    def question_ids(self) -> list[str]:
        seen: list[str] = []
        for c in self.cells:
            if c.question_id not in seen:
                seen.append(c.question_id)
        return seen


@dataclass
class CellComparison:
    """Synthetic vs real for one question, in one cell (topline or subgroup)."""
    question_id: str
    subgroup: dict[str, str]
    synthetic: dict[str, float]     # option -> synthetic share
    truth: dict[str, float]         # option -> real share
    n_agents: int                   # panel agents backing this cell
    truth_n: Optional[int] = None
    weighted: bool = False

    @property
    def is_topline(self) -> bool:
        return not self.subgroup

    @property
    def subgroup_label(self) -> str:
        if self.is_topline:
            return "Overall"
        return ", ".join(f"{k}={v}" for k, v in sorted(self.subgroup.items()))

    @property
    def errors(self) -> dict[str, float]:
        """Signed error per option: synthetic minus truth."""
        opts = set(self.synthetic) | set(self.truth)
        return {
            o: self.synthetic.get(o, 0.0) - self.truth.get(o, 0.0)
            for o in opts
        }

    @property
    def mae(self) -> float:
        """Mean absolute error across options, in share points (0..1)."""
        errs = self.errors
        if not errs:
            return 0.0
        return sum(abs(e) for e in errs.values()) / len(errs)

    @property
    def total_variation_distance(self) -> float:
        """
        Half the L1 distance between the two distributions.

        Reads as "the share of the population that would have to change its
        answer to make the synthetic panel match reality." More interpretable
        than MAE when questions have different numbers of options.
        """
        return sum(abs(e) for e in self.errors.values()) / 2.0

    @property
    def max_error(self) -> float:
        errs = self.errors
        return max((abs(e) for e in errs.values()), default=0.0)

    @property
    def worst_option(self) -> Optional[str]:
        errs = self.errors
        if not errs:
            return None
        return max(errs, key=lambda o: abs(errs[o]))

    def to_dict(self) -> dict:
        return {
            "question_id": self.question_id,
            "subgroup": dict(self.subgroup),
            "subgroup_label": self.subgroup_label,
            "synthetic": {k: round(v, 4) for k, v in self.synthetic.items()},
            "truth": {k: round(v, 4) for k, v in self.truth.items()},
            "errors": {k: round(v, 4) for k, v in self.errors.items()},
            "n_agents": self.n_agents,
            "truth_n": self.truth_n,
            "weighted": self.weighted,
            "mae": round(self.mae, 4),
            "tvd": round(self.total_variation_distance, 4),
            "max_error": round(self.max_error, 4),
            "worst_option": self.worst_option,
        }


@dataclass
class SamplingFidelity:
    """
    How well the sampled panel matches the population spec it came from.

    This isolates sampling error from model error. If the panel is 61% male
    when the spec said 49%, the topline will be wrong for reasons that have
    nothing to do with whether the model can roleplay a person.
    """
    attribute: str
    target: dict[str, float]
    actual: dict[str, float]

    @property
    def max_drift(self) -> float:
        keys = set(self.target) | set(self.actual)
        return max(
            (abs(self.actual.get(k, 0.0) - self.target.get(k, 0.0)) for k in keys),
            default=0.0,
        )

    def to_dict(self) -> dict:
        return {
            "attribute": self.attribute,
            "target": {k: round(v, 4) for k, v in self.target.items()},
            "actual": {k: round(v, 4) for k, v in self.actual.items()},
            "max_drift": round(self.max_drift, 4),
        }


@dataclass
class CalibrationReport:
    """The output of comparing a PanelRun against a GroundTruth."""
    run_id: str
    population_name: str
    survey_name: str
    truth_name: str
    comparisons: list[CellComparison]
    sampling_fidelity: list[SamplingFidelity] = field(default_factory=list)
    weighted: bool = False
    unweighted_topline_mae: Optional[float] = None   # set when weighted=True
    model: str = ""
    timestamp: datetime = field(default_factory=_utcnow)
    notes: list[str] = field(default_factory=list)

    # ── slices ─────────────────────────────────────────────────────────
    @property
    def toplines(self) -> list[CellComparison]:
        return [c for c in self.comparisons if c.is_topline]

    @property
    def subgroup_comparisons(self) -> list[CellComparison]:
        return [c for c in self.comparisons if not c.is_topline]

    # ── headline numbers ───────────────────────────────────────────────
    @property
    def topline_mae(self) -> float:
        tl = self.toplines
        return sum(c.mae for c in tl) / len(tl) if tl else 0.0

    @property
    def subgroup_mae(self) -> float:
        sg = self.subgroup_comparisons
        return sum(c.mae for c in sg) / len(sg) if sg else 0.0

    @property
    def topline_tvd(self) -> float:
        tl = self.toplines
        return sum(c.total_variation_distance for c in tl) / len(tl) if tl else 0.0

    @property
    def weighting_improvement(self) -> Optional[float]:
        """
        Share points of topline MAE removed by post-stratification.

        Positive means weighting helped, which implies the panel's error was
        partly sampling composition rather than model behavior.
        """
        if self.unweighted_topline_mae is None:
            return None
        return self.unweighted_topline_mae - self.topline_mae

    def worst_subgroups(self, n: int = 5) -> list[CellComparison]:
        return sorted(self.subgroup_comparisons, key=lambda c: c.mae, reverse=True)[:n]

    def worst_questions(self, n: int = 5) -> list[CellComparison]:
        return sorted(self.toplines, key=lambda c: c.mae, reverse=True)[:n]

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "timestamp": self.timestamp.isoformat(),
            "model": self.model,
            "population_name": self.population_name,
            "survey_name": self.survey_name,
            "truth_name": self.truth_name,
            "weighted": self.weighted,
            "summary": {
                "topline_mae": round(self.topline_mae, 4),
                "topline_tvd": round(self.topline_tvd, 4),
                "subgroup_mae": round(self.subgroup_mae, 4),
                "unweighted_topline_mae": (
                    round(self.unweighted_topline_mae, 4)
                    if self.unweighted_topline_mae is not None else None
                ),
                "weighting_improvement": (
                    round(self.weighting_improvement, 4)
                    if self.weighting_improvement is not None else None
                ),
                "n_comparisons": len(self.comparisons),
            },
            "sampling_fidelity": [s.to_dict() for s in self.sampling_fidelity],
            "comparisons": [c.to_dict() for c in self.comparisons],
            "notes": list(self.notes),
        }


# ──────────────────────────────────────────────────────────────────────
# Cache keys
# ──────────────────────────────────────────────────────────────────────

def response_cache_key(
    agent: Agent,
    question: Question,
    model: str,
    persona_prompt: str,
) -> str:
    """
    Content hash identifying one agent-question-model call.

    The persona prompt is part of the key so that editing a population's
    persona template correctly invalidates prior answers instead of silently
    reusing them.

    The agent id is part of the key too, which looks wasteful: two agents with
    identical attributes get identical prompts, so one call could serve both.
    That saving is not worth taking. Real respondents who share a demographic
    profile do not give identical answers, and a panel that reuses one answer
    across every matching agent reports zero within-cell variance as a fact
    about the population. Since flattening a subgroup into a single voice is
    one of the failure modes this tool exists to detect, the cache must not
    manufacture it.
    """
    payload = json.dumps(
        {
            "agent_id": agent.id,
            "attributes": dict(sorted(agent.attributes.items())),
            "question": question.text,
            "options": list(question.options),
            "instructions": question.instructions,
            "model": model,
            "persona": persona_prompt,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]
