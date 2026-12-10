"""Render a read-only snapshot without exposing model text as markup."""
import json
from html import escape
from pathlib import Path
from string import Template


LABELS = {
    "intake": "Ticket saved", "triage": "Ticket classified",
    "clarify": "Clarification received", "investigate": "Historical cases searched",
    "respond": "Response drafted", "evaluate": "Evidence checked",
    "escalate": "Human review requested", "persist": "Outcome saved",
}
LAYOUT = Template(Path(__file__).with_name("case_view.html").read_text(encoding="utf8"))


def page(thread, ticket, events, status, data=None, finished=False):
    data = data or {}
    result = data.get("result") or {}
    outcome = data.get("status")
    label = {"needs_review": "Needs human review", "escalated": "Needs human review",
             "proposed_resolution": "Resolution proposed", "resolved": "Resolved"}.get(outcome, status)
    evidence = result.get("evidence") or []
    sources = "".join(f"<li><strong>{escape(item['case_id'])}</strong><br>{escape(item['summary'])}</li>"
                      for item in evidence)
    if not sources:
        sources = "<li>No cases cited in the final response.</li>" if outcome else "<li>Pending investigation.</li>"
    timeline = "".join(f"<li>{escape(LABELS.get(event, event))}</li>" for event in events)
    answer = result.get("resolution") or data.get("error") or "Waiting for the investigation result."
    return LAYOUT.substitute(
        refresh='' if finished else '<meta http-equiv="refresh" content="3">',
        thread=escape(thread), ticket=escape(ticket), label=escape(label),
        tone="review" if outcome in ("needs_review", "escalated") or data.get("error") else "normal",
        answer=escape(answer), sources=sources, timeline=timeline or "<li>Starting local model</li>",
        details=escape(json.dumps(data, indent=2, ensure_ascii=False)) if data else "Investigation in progress.")
