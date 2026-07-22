"""
Self-contained HTML report.

One file, no assets, no network. Open it in a browser or mail it to someone
who will never run the tool.

The report is opinionated about what goes at the top. Panel composition and
parse failures come before any accuracy number, because both of them can
invalidate the accuracy numbers, and a report that leads with a single
headline score invites people to skip the part that says the score is
meaningless.
"""

from __future__ import annotations

import html
import os
from typing import Optional

from .models import CalibrationReport, CellComparison, PanelRun


CSS = """
:root {
  color-scheme: light dark;
  --bg: #ffffff; --fg: #1a1a1a; --muted: #6b6b6b; --line: #e4e4e7;
  --card: #fafafa; --accent: #2563eb; --truth: #64748b;
  --good: #15803d; --warn: #b45309; --bad: #b91c1c; --warnbg: #fffbeb;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #0f0f11; --fg: #e8e8ea; --muted: #9a9aa2; --line: #2a2a30;
    --card: #17171a; --accent: #60a5fa; --truth: #94a3b8;
    --good: #4ade80; --warn: #fbbf24; --bad: #f87171; --warnbg: #1f1a0e;
  }
}
* { box-sizing: border-box; }
body {
  margin: 0; padding: 2rem 1.25rem 4rem; background: var(--bg); color: var(--fg);
  font: 15px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
}
.wrap { max-width: 940px; margin: 0 auto; }
h1 { font-size: 1.6rem; margin: 0 0 .35rem; letter-spacing: -.02em; }
h2 { font-size: 1.05rem; margin: 2.5rem 0 .9rem; letter-spacing: -.01em;
     padding-bottom: .4rem; border-bottom: 1px solid var(--line); }
h3 { font-size: .92rem; margin: 1.6rem 0 .5rem; font-weight: 600; }
p  { margin: .5rem 0; }
.sub { color: var(--muted); font-size: .85rem; margin: 0 0 1.5rem; }
.meta { color: var(--muted); font-size: .8rem; }
code { font-family: ui-monospace, "Cascadia Mono", Consolas, monospace; font-size: .85em; }

.cards { display: flex; flex-wrap: wrap; gap: .75rem; margin: 1.25rem 0; }
.card {
  flex: 1 1 160px; background: var(--card); border: 1px solid var(--line);
  border-radius: 10px; padding: .85rem .95rem;
}
.card .label { font-size: .7rem; text-transform: uppercase; letter-spacing: .06em;
               color: var(--muted); margin-bottom: .3rem; }
.card .value { font-size: 1.5rem; font-weight: 650; letter-spacing: -.02em; }
.card .note { font-size: .74rem; color: var(--muted); margin-top: .2rem; }
.good { color: var(--good); } .warn { color: var(--warn); } .bad { color: var(--bad); }

.notes {
  background: var(--warnbg); border: 1px solid var(--line);
  border-left: 3px solid var(--warn); border-radius: 8px;
  padding: .85rem 1rem; margin: 1.25rem 0;
}
.notes ul { margin: .35rem 0 0; padding-left: 1.1rem; }
.notes li { margin: .3rem 0; font-size: .86rem; }
.notes .title { font-weight: 600; font-size: .8rem; text-transform: uppercase;
                letter-spacing: .06em; color: var(--warn); }

table { width: 100%; border-collapse: collapse; font-size: .85rem; margin: .5rem 0 1rem; }
th, td { text-align: left; padding: .45rem .6rem; border-bottom: 1px solid var(--line); }
th { font-size: .7rem; text-transform: uppercase; letter-spacing: .05em;
     color: var(--muted); font-weight: 600; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
.scroll { overflow-x: auto; }

.q { background: var(--card); border: 1px solid var(--line); border-radius: 10px;
     padding: 1rem 1.1rem; margin: 1rem 0; }
.q .qtext { font-weight: 600; margin-bottom: .15rem; }
.q .qmeta { font-size: .76rem; color: var(--muted); margin-bottom: .8rem; }

.row { display: grid; grid-template-columns: minmax(90px, 26%) 1fr 108px;
       gap: .6rem; align-items: center; margin: .3rem 0; }
.row .name { font-size: .82rem; overflow-wrap: anywhere; }
.bars { display: flex; flex-direction: column; gap: 3px; }
.bar { height: 9px; border-radius: 3px; background: var(--line); position: relative; }
.bar span { position: absolute; inset: 0 auto 0 0; border-radius: 3px; }
.bar.syn span { background: var(--accent); }
.bar.tru span { background: var(--truth); }
.row .fig { font-size: .76rem; color: var(--muted); text-align: right;
            font-variant-numeric: tabular-nums; white-space: nowrap; }

.legend { display: flex; gap: 1rem; font-size: .74rem; color: var(--muted);
          margin: .2rem 0 .8rem; }
.legend i { display: inline-block; width: 20px; height: 8px; border-radius: 2px;
            margin-right: .3rem; vertical-align: middle; }
.legend .s { background: var(--accent); } .legend .t { background: var(--truth); }

.dev { display: inline-block; min-width: 54px; text-align: right;
       font-variant-numeric: tabular-nums; }
.thin { color: var(--warn); font-size: .74rem; }
footer { margin-top: 3rem; padding-top: 1rem; border-top: 1px solid var(--line);
         color: var(--muted); font-size: .78rem; }
"""


def _e(text) -> str:
    return html.escape(str(text))


def _pct(value: float, places: int = 1) -> str:
    return f"{value * 100:.{places}f}%"


def _signed(value: float, places: int = 1) -> str:
    return f"{value * 100:+.{places}f}"


def _error_class(mae: float) -> str:
    """Thresholds are conventions, not law, and the README says so."""
    if mae < 0.03:
        return "good"
    if mae < 0.07:
        return "warn"
    return "bad"


# ──────────────────────────────────────────────────────────────────────
# Sections
# ──────────────────────────────────────────────────────────────────────

def _header(run: PanelRun, report: Optional[CalibrationReport]) -> str:
    bits = [
        f"<h1>{_e(run.survey.name)}</h1>",
        f'<p class="sub">Synthetic panel of {len(run.agents):,} agents drawn from '
        f'<strong>{_e(run.population.name)}</strong>'
        + (f", compared against <strong>{_e(report.truth_name)}</strong>"
           if report else "")
        + ".</p>",
    ]

    meta = [
        f"Model <code>{_e(run.model)}</code>",
        f"provider <code>{_e(run.provider)}</code>",
        f"seed <code>{run.seed}</code>",
        f"run <code>{_e(run.run_id)}</code>",
        run.timestamp.strftime("%Y-%m-%d %H:%M UTC"),
    ]
    bits.append(f'<p class="meta">{" &middot; ".join(meta)}</p>')

    if run.provider == "mock":
        bits.append(
            '<div class="notes"><div class="title">Mock run</div>'
            "<p>These answers came from the offline mock provider, not a "
            "language model. The numbers below measure that this pipeline "
            "works. They say nothing about any model's accuracy.</p></div>"
        )
    return "\n".join(bits)


def _summary_cards(run: PanelRun, report: Optional[CalibrationReport]) -> str:
    cards: list[str] = []

    if report is not None:
        cls = _error_class(report.topline_mae)
        cards.append(
            f'<div class="card"><div class="label">Topline MAE</div>'
            f'<div class="value {cls}">{_pct(report.topline_mae)}</div>'
            f'<div class="note">mean abs. error per option</div></div>'
        )
        cards.append(
            f'<div class="card"><div class="label">Topline TVD</div>'
            f'<div class="value">{_pct(report.topline_tvd)}</div>'
            f'<div class="note">share who\'d need to switch answers</div></div>'
        )
        if report.subgroup_comparisons:
            scls = _error_class(report.subgroup_mae)
            cards.append(
                f'<div class="card"><div class="label">Subgroup MAE</div>'
                f'<div class="value {scls}">{_pct(report.subgroup_mae)}</div>'
                f'<div class="note">across '
                f'{len(report.subgroup_comparisons)} cells</div></div>'
            )
        improvement = report.weighting_improvement
        if improvement is not None:
            icls = "good" if improvement > 0 else "warn"
            cards.append(
                f'<div class="card"><div class="label">Weighting effect</div>'
                f'<div class="value {icls}">{_signed(improvement)}pt</div>'
                f'<div class="note">MAE removed by post-strat.</div></div>'
            )

    pcls = "good" if run.parse_failure_rate < 0.02 else "bad"
    cards.append(
        f'<div class="card"><div class="label">Unusable responses</div>'
        f'<div class="value {pcls}">{_pct(run.parse_failure_rate)}</div>'
        f'<div class="note">excluded from every share</div></div>'
    )
    cards.append(
        f'<div class="card"><div class="label">Tokens</div>'
        f'<div class="value">{run.total_tokens:,}</div>'
        f'<div class="note">{_pct(run.cache_hit_rate, 0)} served from '
        f'cache</div></div>'
    )

    return f'<div class="cards">{"".join(cards)}</div>'


def _notes(report: Optional[CalibrationReport]) -> str:
    if report is None or not report.notes:
        return ""
    items = "".join(f"<li>{_e(n)}</li>" for n in report.notes)
    return (
        '<div class="notes"><div class="title">Read this before the numbers'
        f"</div><ul>{items}</ul></div>"
    )


def _composition(report: Optional[CalibrationReport]) -> str:
    if report is None or not report.sampling_fidelity:
        return ""

    rows: list[str] = []
    for f in report.sampling_fidelity:
        for level in f.target:
            target = f.target.get(level, 0.0)
            actual = f.actual.get(level, 0.0)
            drift = actual - target
            cls = "" if abs(drift) < 0.02 else "warn"
            rows.append(
                f"<tr><td>{_e(f.attribute)}</td><td>{_e(level)}</td>"
                f'<td class="num">{_pct(target)}</td>'
                f'<td class="num">{_pct(actual)}</td>'
                f'<td class="num {cls}">{_signed(drift)}</td></tr>'
            )

    return f"""
<h2>Panel composition</h2>
<p class="meta">Does the panel look like the population it claims to represent?
Composition drift produces topline error that has nothing to do with the model.</p>
<div class="scroll"><table>
<tr><th>Attribute</th><th>Level</th><th class="num">Target</th>
<th class="num">Panel</th><th class="num">Drift (pt)</th></tr>
{"".join(rows)}
</table></div>"""


def _comparison_block(c: CellComparison, question_text: str) -> str:
    options = sorted(
        set(c.synthetic) | set(c.truth),
        key=lambda o: c.truth.get(o, 0.0),
        reverse=True,
    )
    errors = c.errors

    rows: list[str] = []
    for option in options:
        syn = c.synthetic.get(option, 0.0)
        tru = c.truth.get(option, 0.0)
        err = errors.get(option, 0.0)
        ecls = "" if abs(err) < 0.03 else ("warn" if abs(err) < 0.07 else "bad")
        rows.append(f"""
<div class="row">
  <div class="name">{_e(option)}</div>
  <div class="bars">
    <div class="bar syn"><span style="width:{min(syn, 1.0) * 100:.1f}%"></span></div>
    <div class="bar tru"><span style="width:{min(tru, 1.0) * 100:.1f}%"></span></div>
  </div>
  <div class="fig">{_pct(syn)} / {_pct(tru)}
    <span class="dev {ecls}">{_signed(err)}</span></div>
</div>""")

    thin = ""
    if not c.is_topline and c.n_agents < 20:
        thin = f' <span class="thin">thin cell</span>'

    truth_n = f", real n={c.truth_n:,}" if c.truth_n else ""
    return f"""
<div class="q">
  <div class="qtext">{_e(question_text)}</div>
  <div class="qmeta">{_e(c.subgroup_label)} &middot; {c.n_agents:,} agents{truth_n}
    &middot; MAE <strong class="{_error_class(c.mae)}">{_pct(c.mae)}</strong>
    &middot; TVD {_pct(c.total_variation_distance)}
    &middot; {"weighted" if c.weighted else "unweighted"}{thin}</div>
  <div class="legend"><span><i class="s"></i>synthetic</span>
    <span><i class="t"></i>real</span></div>
  {"".join(rows)}
</div>"""


def _toplines(run: PanelRun, report: Optional[CalibrationReport]) -> str:
    if report is None:
        return ""
    toplines = report.toplines
    if not toplines:
        return ""

    blocks: list[str] = []
    for c in sorted(toplines, key=lambda x: x.mae, reverse=True):
        question = run.survey.question(c.question_id)
        blocks.append(_comparison_block(c, question.text if question else c.question_id))

    return f"""
<h2>Question by question</h2>
<p class="meta">Ordered worst first. Deviation is synthetic minus real, in
percentage points.</p>
{"".join(blocks)}"""


def _subgroups(report: Optional[CalibrationReport]) -> str:
    if report is None or not report.subgroup_comparisons:
        return ""

    rows: list[str] = []
    for c in sorted(report.subgroup_comparisons, key=lambda x: x.mae, reverse=True):
        thin = ' <span class="thin">thin</span>' if c.n_agents < 20 else ""
        worst = c.worst_option or ""
        worst_err = c.errors.get(worst, 0.0) if worst else 0.0
        rows.append(
            f"<tr><td>{_e(c.question_id)}</td>"
            f"<td>{_e(c.subgroup_label)}</td>"
            f'<td class="num">{c.n_agents}{thin}</td>'
            f'<td class="num {_error_class(c.mae)}">{_pct(c.mae)}</td>'
            f'<td class="num">{_pct(c.total_variation_distance)}</td>'
            f"<td>{_e(worst)} <span class=\"dev\">{_signed(worst_err)}</span></td>"
            f"</tr>"
        )

    return f"""
<h2>Where the panel is most wrong</h2>
<p class="meta">Subgroup cells ranked by error. A synthetic panel that is
accurate overall can still be badly wrong about specific groups, and averaging
hides exactly that.</p>
<div class="scroll"><table>
<tr><th>Question</th><th>Subgroup</th><th class="num">Agents</th>
<th class="num">MAE</th><th class="num">TVD</th><th>Worst option</th></tr>
{"".join(rows)}
</table></div>"""


def _unscored(run: PanelRun, report: Optional[CalibrationReport]) -> str:
    """Questions with no ground truth still get their distribution shown."""
    scored = {c.question_id for c in report.toplines} if report else set()
    remaining = [q for q in run.survey.questions if q.id not in scored]
    if not remaining:
        return ""

    from .calibrate import aggregate

    blocks: list[str] = []
    for question in remaining:
        shares, n_usable = aggregate(run, question)
        if n_usable == 0:
            continue
        rows = "".join(
            f'<div class="row"><div class="name">{_e(o)}</div>'
            f'<div class="bars"><div class="bar syn">'
            f'<span style="width:{shares.get(o, 0.0) * 100:.1f}%"></span></div></div>'
            f'<div class="fig">{_pct(shares.get(o, 0.0))}</div></div>'
            for o in sorted(question.options, key=lambda o: shares.get(o, 0.0),
                            reverse=True)
        )
        blocks.append(
            f'<div class="q"><div class="qtext">{_e(question.text)}</div>'
            f'<div class="qmeta">{n_usable:,} agents &middot; no ground truth'
            f"</div>{rows}</div>"
        )

    if not blocks:
        return ""

    return f"""
<h2>Unscored questions</h2>
<p class="meta">No published result to compare against, so these are the
panel's answers with no accuracy claim attached.</p>
{"".join(blocks)}"""


# ──────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────

def render_html(
    run: PanelRun,
    report: Optional[CalibrationReport] = None,
) -> str:
    """Build the complete HTML document as a string."""
    sources: list[str] = []
    if run.population.source:
        sources.append(f"Population marginals: {_e(run.population.source)}")
    if run.survey.source:
        sources.append(f"Survey: {_e(run.survey.source)}")

    footer_sources = (
        "<p>" + "<br>".join(sources) + "</p>" if sources else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_e(run.survey.name)} — synthetic panel</title>
<style>{CSS}</style>
</head><body><div class="wrap">
{_header(run, report)}
{_summary_cards(run, report)}
{_notes(report)}
{_composition(report)}
{_toplines(run, report)}
{_subgroups(report)}
{_unscored(run, report)}
<footer>
{footer_sources}
<p>Generated by synthetic-panel. Synthetic respondents are not people. Every
figure here is a claim about what a language model produces when prompted to
roleplay a demographic profile, and the only reason to trust any of it is the
comparison against real results shown above.</p>
</footer>
</div></body></html>"""


def write_html_report(
    run: PanelRun,
    path: str,
    report: Optional[CalibrationReport] = None,
) -> str:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(render_html(run, report))
    return path


def render_text_summary(
    run: PanelRun,
    report: Optional[CalibrationReport] = None,
) -> str:
    """Compact terminal summary printed at the end of a run."""
    lines = [
        "",
        "=" * 62,
        f"  {run.survey.name}",
        "=" * 62,
        f"  Population : {run.population.name} ({len(run.agents):,} agents)",
        f"  Model      : {run.model} via {run.provider}",
        f"  Responses  : {len(run.responses):,} "
        f"({run.parse_failure_rate:.1%} unusable, "
        f"{run.cache_hit_rate:.0%} cached)",
        f"  Tokens     : {run.total_tokens:,}",
    ]

    if report is not None:
        lines += [
            "",
            f"  Topline MAE     : {report.topline_mae:.1%}",
            f"  Topline TVD     : {report.topline_tvd:.1%}",
        ]
        if report.subgroup_comparisons:
            lines.append(f"  Subgroup MAE    : {report.subgroup_mae:.1%}")
        if report.unweighted_topline_mae is not None:
            lines.append(
                f"  Unweighted MAE  : {report.unweighted_topline_mae:.1%} "
                f"(weighting moved it {report.weighting_improvement:+.1%})"
            )

        worst = report.worst_questions(3)
        if worst:
            lines += ["", "  Worst questions:"]
            for c in worst:
                lines.append(f"    {c.mae:6.1%}  {c.question_id}")

        worst_sub = report.worst_subgroups(3)
        if worst_sub:
            lines += ["", "  Worst subgroups:"]
            for c in worst_sub:
                lines.append(
                    f"    {c.mae:6.1%}  {c.question_id} / {c.subgroup_label} "
                    f"(n={c.n_agents})"
                )

        if report.notes:
            lines += ["", "  Notes:"]
            for note in report.notes:
                lines.append(f"    - {note}")

    lines.append("=" * 62)
    return "\n".join(lines)
