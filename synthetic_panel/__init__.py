"""
synthetic-panel — build synthetic survey panels, then find out how wrong they are.
"""

from .models import (
    Agent, AgentResponse, Attribute, AttributeLevel, CalibrationReport,
    CellComparison, GroundTruth, JointConstraint, PanelRun, ParseStatus,
    PopulationSpec, Question, QuestionType, SamplingFidelity, Survey, TruthCell,
)
from .spec import (
    SpecError, check_alignment, load_ground_truth, load_population, load_survey,
)
from .sampling import measure_fidelity, sample_agents, subgroup_agents, thin_cells
from .provider import (
    AnthropicProvider, BudgetExceeded, BudgetGuard, MockProvider, ProviderError,
    build_provider,
)
from .runner import PanelRunner
from .calibrate import aggregate, calibrate, compare_runs
from .weighting import rake, uniform_weights
from .report import render_html, render_text_summary, write_html_report
from .export import write_all

__version__ = "0.1.0"

__all__ = [
    # models
    "Agent", "AgentResponse", "Attribute", "AttributeLevel",
    "CalibrationReport", "CellComparison", "GroundTruth", "JointConstraint",
    "PanelRun", "ParseStatus", "PopulationSpec", "Question", "QuestionType",
    "SamplingFidelity", "Survey", "TruthCell",
    # specs
    "SpecError", "check_alignment", "load_ground_truth", "load_population",
    "load_survey",
    # sampling
    "measure_fidelity", "sample_agents", "subgroup_agents", "thin_cells",
    # providers
    "AnthropicProvider", "BudgetExceeded", "BudgetGuard", "MockProvider",
    "ProviderError", "build_provider",
    # run and score
    "PanelRunner", "aggregate", "calibrate", "compare_runs", "rake",
    "uniform_weights",
    # output
    "render_html", "render_text_summary", "write_html_report", "write_all",
]
