"""
JSON and CSV export.

The HTML report is for reading. These are for joining the results to whatever
else you already have, which in survey work is usually a spreadsheet.
"""

from __future__ import annotations

import csv
import json
import os
from typing import Optional

from .models import CalibrationReport, PanelRun


def _ensure_parent(path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)


def write_run_json(run: PanelRun, path: str) -> str:
    _ensure_parent(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(run.to_dict(), f, indent=2)
    return path


def write_calibration_json(report: CalibrationReport, path: str) -> str:
    _ensure_parent(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report.to_dict(), f, indent=2)
    return path


def write_responses_csv(run: PanelRun, path: str) -> str:
    """
    One row per agent-question, with the agent's attributes flattened out.

    This is the file you pivot in Excel to check a crosstab by hand.
    """
    _ensure_parent(path)
    attribute_names = run.population.attribute_names
    agents = {a.id: a for a in run.agents}

    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["agent_id"] + attribute_names
            + ["question_id", "question_text", "choice", "parse_status",
               "cached", "input_tokens", "output_tokens"]
        )
        for response in run.responses:
            agent = agents.get(response.agent_id)
            attrs = [
                (agent.attributes.get(n, "") if agent else "")
                for n in attribute_names
            ]
            question = run.survey.question(response.question_id)
            writer.writerow(
                [response.agent_id] + attrs
                + [
                    response.question_id,
                    question.text if question else "",
                    response.choice or "",
                    response.parse_status.value,
                    int(response.cached),
                    response.input_tokens,
                    response.output_tokens,
                ]
            )
    return path


def write_calibration_csv(report: CalibrationReport, path: str) -> str:
    """One row per option per compared cell: synthetic, truth, error."""
    _ensure_parent(path)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "question_id", "subgroup", "option", "synthetic_share",
            "truth_share", "error", "n_agents", "cell_mae", "cell_tvd",
            "weighted",
        ])
        for c in report.comparisons:
            errors = c.errors
            for option in sorted(set(c.synthetic) | set(c.truth)):
                writer.writerow([
                    c.question_id,
                    c.subgroup_label,
                    option,
                    round(c.synthetic.get(option, 0.0), 4),
                    round(c.truth.get(option, 0.0), 4),
                    round(errors.get(option, 0.0), 4),
                    c.n_agents,
                    round(c.mae, 4),
                    round(c.total_variation_distance, 4),
                    int(c.weighted),
                ])
    return path


def write_all(
    run: PanelRun,
    report: Optional[CalibrationReport],
    out_dir: str,
    stem: Optional[str] = None,
) -> dict[str, str]:
    """Write every artifact for a run and return the paths by kind."""
    stem = stem or f"panel_{run.run_id}"
    paths = {
        "run_json": write_run_json(run, os.path.join(out_dir, f"{stem}.json")),
        "responses_csv": write_responses_csv(
            run, os.path.join(out_dir, f"{stem}_responses.csv")
        ),
    }
    if report is not None:
        paths["calibration_json"] = write_calibration_json(
            report, os.path.join(out_dir, f"{stem}_calibration.json")
        )
        paths["calibration_csv"] = write_calibration_csv(
            report, os.path.join(out_dir, f"{stem}_calibration.csv")
        )
    return paths
