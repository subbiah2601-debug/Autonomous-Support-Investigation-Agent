"""Interactive single-user desk: python -m scripts.support_desk."""
import logging
import os
import secrets
from dataclasses import dataclass, field
from html import escape
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Lock, Thread
from urllib.parse import parse_qs
from uuid import uuid4

from langgraph.types import Command

from app.cli import session
from scripts.case_view import page


@dataclass
class Case:
    ticket: str
    thread: str = field(default_factory=lambda: uuid4().hex)
    events: list = field(default_factory=list)
    status: str = "Investigating"
    question: str = ""
    data: dict = field(default_factory=dict)


cases = {}
lock = Lock()
token = secrets.token_urlsafe(32)


def run(case, value):
    cfg = {"configurable": {"thread_id": case.thread}, "recursion_limit": 100}
    try:
        with session() as (_, graph):
            for update in graph.stream(value, cfg, stream_mode="updates"):
                with lock:
                    for node, delta in update.items():
                        if node != "__interrupt__":
                            case.events.append(node)
                        if isinstance(delta, dict) and delta.get("tool_calls"):
                            case.events.append("Tools: " + ", ".join(delta["tool_calls"]))
            snapshot = graph.get_state(cfg)
            pending = [i for task in snapshot.tasks for i in task.interrupts]
            with lock:
                if pending:
                    case.question = str(pending[0].value)
                    case.status = "Awaiting your reply"
                else:
                    case.data = {k: snapshot.values.get(k) for k in ("status", "result", "evaluation", "skills")}
                    case.status = "Completed"
    except Exception as exc:
        logging.exception("Investigation stopped")
        with lock:
            case.status = "Run stopped"
            case.data = {"error": f"{type(exc).__name__}: check the local model and server console."}


def form(action, label, button):
    return f"""<form method="post" action="{action}"><input type="hidden" name="token" value="{token}">
    <label for="text">{escape(label)}</label><textarea id="text" name="text" rows="4" maxlength="4000"
    required placeholder="Enter details here"></textarea><button>{button}</button></form>"""


class Desk(BaseHTTPRequestHandler):
    def do_GET(self):
        with lock:
            if self.path == "/":
                history = "".join(f'<li><a href="/case/{c.thread}">{escape(c.ticket[:80])}</a> — {escape(c.status)}</li>'
                                  for c in reversed(list(cases.values())))
                html = page("", "", [], "", finished=True)
                start = html.index("<main>")
                html = html[:start] + "<main><h1>Support desk</h1><section><h2>New investigation</h2>" + form(
                    "/new", "What problem are you experiencing?", "Investigate ticket") + "</section>"
                if history:
                    html += "<section><h2>This session</h2><ul>" + history + "</ul></section>"
                html += "</main></body></html>"
            elif self.path.startswith("/case/") and (case := cases.get(self.path[6:])):
                html = page(case.thread, case.ticket, case.events, case.status, case.data,
                            finished=case.status != "Investigating")
                panel = '<p><a href="/">← All investigations</a></p>'
                if case.status == "Awaiting your reply":
                    panel += "<section><h2>Clarification needed</h2>" + form(
                        "/reply/" + case.thread, case.question, "Continue investigation") + "</section>"
                html = html.replace("<main>", "<main>" + panel, 1)
            else:
                return self.send_error(404)
        body = html.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 50000:
                return self.send_error(413)
            fields = parse_qs(self.rfile.read(size).decode())
        except ValueError:
            return self.send_error(400)
        if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}" or fields.get("token") != [token]:
            return self.send_error(403)
        text = fields.get("text", [""])[0].strip()
        if not 1 <= len(text) <= 4000:
            return self.send_error(400)
        with lock:
            if self.path == "/new":
                case = Case(text)
                cases[case.thread] = case
                value = {"ticket": text, "customer_id": "local-desk-user", "case_id": case.thread}
            elif self.path.startswith("/reply/") and (case := cases.get(self.path[7:])):
                if case.status != "Awaiting your reply":
                    return self.send_error(409)
                case.events.extend([case.question, "Your reply: " + text])
                case.status = "Investigating"
                value = Command(resume=text)
            else:
                return self.send_error(404)
        Thread(target=run, args=(case, value), daemon=True).start()
        self.send_response(303)
        self.send_header("Location", "/case/" + case.thread)
        self.end_headers()


if __name__ == "__main__":
    os.environ.update(OPENAI_BASE_URL="http://127.0.0.1:11434/v1", OPENAI_API_BASE="http://127.0.0.1:11434/v1",
                      OPENAI_MODEL="qwen2.5:3b", OPENAI_API_KEY="ollama-local", LANGSMITH_TRACING="false",
                      HF_HUB_OFFLINE="1")
    with HTTPServer(("127.0.0.1", 8765), Desk) as server:
        print("Support desk: http://127.0.0.1:8765", flush=True)
        server.serve_forever()
