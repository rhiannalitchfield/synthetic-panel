"""
Turning agent attributes into prompts.

Two pieces of prompt per call:

    system — who the agent is. Stable across the whole survey for one agent,
        so it caches well and so the agent stays the same person from question
        to question.

    user   — the question and its options, in a fixed format the parser and
        the mock provider both rely on.

The persona template is part of the response cache key, so editing it
invalidates prior answers rather than mixing two prompt versions into one
topline.
"""

from __future__ import annotations

from typing import Optional

from .models import Agent, PopulationSpec, Question, QuestionType


DEFAULT_PERSONA_TEMPLATE = """You are answering a survey as one specific person.

Your characteristics:
{attributes}

Answer the way this person would actually answer, including when that differs
from what a well-informed or agreeable respondent would say. Real people pick
"don't know", hold inconsistent views, and decline to have an opinion. Do not
soften or balance your answer.

Reply with the single option that best matches your view, formatted exactly as:
ANSWER: <option text>

Do not explain. Do not add anything after the answer."""


def render_attributes(
    agent: Agent,
    population: Optional[PopulationSpec] = None,
) -> str:
    """
    Format an agent's attributes as a bulleted list.

    Uses the population's labels and level descriptions when available, so a
    spec can say `description: "lives paycheck to paycheck"` and have that
    reach the prompt instead of a bare income bracket.
    """
    lines: list[str] = []

    names = (
        population.attribute_names
        if population is not None
        else sorted(agent.attributes)
    )

    for name in names:
        value = agent.attributes.get(name)
        if value is None:
            continue

        label = name.replace("_", " ")
        description = ""
        if population is not None:
            attr = population.attribute(name)
            if attr is not None:
                label = attr.display_name
                description = attr.describe(value)

        if description:
            lines.append(f"- {label}: {value} ({description})")
        else:
            lines.append(f"- {label}: {value}")

    return "\n".join(lines)


def render_persona(
    agent: Agent,
    population: Optional[PopulationSpec] = None,
) -> str:
    """Build the system prompt for one agent."""
    template = DEFAULT_PERSONA_TEMPLATE
    if population is not None and population.persona_template:
        template = population.persona_template

    attributes = render_attributes(agent, population)

    # Templates use {attributes}, plus {attr_name} for any declared attribute,
    # so a spec can write a bespoke persona in natural prose if it wants to.
    fields = {"attributes": attributes}
    fields.update(agent.attributes)

    try:
        return template.format(**fields)
    except KeyError as e:
        known = ", ".join(sorted(fields))
        raise ValueError(
            f"persona_template references unknown field {e}. "
            f"Available: {known}"
        ) from e


def render_question_prompt(question: Question) -> str:
    """
    Build the user prompt for one question.

    The OPTIONS block format is load-bearing: parse.py reads answers against
    it and MockProvider reads the option list out of it. Changing the format
    means changing all three.
    """
    parts = [question.text.strip()]

    if question.instructions:
        parts.append(question.instructions.strip())

    if question.type == QuestionType.LIKERT:
        parts.append("Choose the point on the scale that matches your view.")

    # The header and the list stay in one block with single newlines between
    # them, because the parser and the mock both read the run of "- " lines
    # immediately following "OPTIONS:".
    options = "\n".join(f"- {o}" for o in question.options)
    parts.append(f"OPTIONS:\n{options}")
    parts.append("Reply with exactly: ANSWER: <option text>")

    return "\n\n".join(parts)
