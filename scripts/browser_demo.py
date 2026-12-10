"""Open a local, read-only HTML view of a fresh investigation."""
import os
import tempfile
import webbrowser
from scripts.case_view import page
from pathlib import Path
from uuid import uuid4

from app.cli import session
from langgraph.types import Command


def main():
    os.environ.update(OPENAI_API_BASE="http://127.0.0.1:11434/v1",
                      OPENAI_BASE_URL="http://127.0.0.1:11434/v1",
                      OPENAI_MODEL="qwen2.5:3b", OPENAI_API_KEY="ollama-local",
                      LANGSMITH_TRACING="false", HF_HUB_OFFLINE="1")
    ticket = "My network laser printer disconnects on macOS 15. What details should I collect for support?"
    thread = uuid4().hex
    report = Path(tempfile.mkdtemp(prefix="support-demo-")) / "workflow.html"
    events = []

    def render(status, data=None, finished=False):
        body = page(thread, ticket, events, status, data, finished)
        tmp = report.with_suffix(".tmp")
        tmp.write_text(body, encoding="utf8")
        tmp.replace(report)

    render("Starting investigation")
    print(report, flush=True)
    webbrowser.open(report.as_uri())
    cfg = {"configurable": {"thread_id": thread}, "recursion_limit": 100}
    try:
        with session() as (_, graph):
            value = {"case_id": thread, "customer_id": "browser-demo", "ticket": ticket}
            while True:
                for update in graph.stream(value, cfg, stream_mode="updates"):
                    for node, delta in update.items():
                        events.append(node if node != "__interrupt__" else "Paused for clarification")
                        if isinstance(delta, dict) and delta.get("tool_calls"):
                            events.append("Tools: " + ", ".join(delta["tool_calls"]))
                        render("Investigation in progress")
                state = graph.get_state(cfg)
                pending = [i for t in state.tasks for i in t.interrupts]
                if not pending:
                    break
                reply = "MacBook Pro, macOS 15. Exact printer model and driver version are unknown."
                events.extend([str(pending[0].value), "Demo reply: " + reply])
                render("Resuming the same thread")
                value = Command(resume=reply)
            result = {k: state.values.get(k) for k in ("status", "result", "evaluation", "skills")}
            render("Completed", result, True)
            print(result["status"], flush=True)
    except Exception as exc:
        render("Run stopped", {"error": type(exc).__name__}, True)
        raise


if __name__ == "__main__":
    main()
