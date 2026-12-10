"""Run dataset-backed demonstrations: python -m scripts.demo --scenario all."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4


def show(label, state):
    print(label, json.dumps({k: state.get(k) for k in
          ("case_id", "status", "result", "skills", "tool_calls", "evaluation")},
          ensure_ascii=False, indent=2, default=str))


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def start(graph, customer, ticket):
    case = "demo-" + uuid4().hex
    config = {"configurable": {"thread_id": case}, "recursion_limit": 100}
    return graph.invoke(dict(case_id=case, customer_id=customer, ticket=ticket), config), config


def proposed(state):
    result = state.get("result") or {}
    require(state.get("status") == "proposed_resolution" and result.get("resolution")
            and result.get("evidence") and (state.get("evaluation") or {}).get("passed"),
            "No validated, grounded proposed resolution; not accepting the case.")


def empty_index_run(ticket, customer):
    # A fresh process releases SQLite/Chroma handles before Windows removes the directory.
    with TemporaryDirectory() as directory:
        env = dict(os.environ, STORE_DIR=directory, DATABASE_PATH=str(Path(directory) / "support.sqlite"),
                   CHROMA_PATH=str(Path(directory) / "chroma"))
        subprocess.run([sys.executable, "-m", "scripts.demo", "--empty-index", "--customer", customer],
                       input=ticket, text=True, encoding="utf8", env=dict(env, PYTHONIOENCODING="utf8"), check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ticket", nargs="?")
    parser.add_argument("--customer", default=None)
    parser.add_argument("--scenario", choices=("all", "grounded", "clarification", "memory", "growth", "escalation"),
                        default="all")
    parser.add_argument("--empty-index", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    from app.cli import session
    from langgraph.types import Command

    customer = args.customer or "demo-customer-" + uuid4().hex
    with session() as (store, graph):
        if args.empty_index:
            require(store.stats()["indexed"] == 0, "Escalation demo requires an isolated, empty index.")
            state, _ = start(graph, customer, sys.stdin.read())
            show("Escalation without supporting evidence", state)
            require(state.get("status") == "escalated", "Graph did not escalate.")
            return
        rows = store.samples(1)
        if not rows and not args.ticket:
            parser.error("Ingest a dataset sample first.")
        ticket = args.ticket or f"{rows[0]['subject']}\n{rows[0]['body']}"
        if args.ticket and args.scenario == "all":
            state, config = start(graph, customer, ticket)
            while state.get("__interrupt__"):
                print(state["__interrupt__"][0].value)
                reply = input("Clarification (blank to leave paused): ").strip()
                if not reply:
                    print("Paused:", config["configurable"]["thread_id"])
                    return
                state = graph.invoke(Command(resume=reply), config)
            show("Investigation", state)
            if state.get("status") == "proposed_resolution" and input("Accept? [y/N] ").lower() == "y":
                proposed(state)
                print(store.accept(state["case_id"]))
            return

        if args.scenario in ("all", "grounded", "memory", "growth"):
            first, _ = start(graph, customer, ticket)
            show("Grounded investigation", first)
            proposed(first)
        if args.scenario in ("all", "clarification"):
            vague, config = start(graph, customer, "Something is wrong. Can you help?")
            require(vague.get("__interrupt__"), "Expected a clarification interrupt.")
            print("Clarification:", vague["__interrupt__"][0].value)
            with session() as (_, resumed_graph):
                resumed = resumed_graph.invoke(Command(resume=ticket), config)
            show("Resumed from checkpoint", resumed)
            require(not resumed.get("__interrupt__") and resumed.get("result"), "Resume did not finish.")
        if args.scenario in ("all", "growth", "memory"):
            case = first["case_id"]
            store.accept(case)
            if args.scenario in ("all", "growth"):
                hits = store.search(ticket, k=5)
                require(any(row["case_id"] == case for row in hits), "Accepted case was not retrieved.")
                print("Accepted and retrieved:", case)
            if args.scenario in ("all", "memory"):
                require(store.memory(customer), "No confirmed customer memory after acceptance.")
                followup, _ = start(graph, customer, "Please check my previous support case and its resolution.\n" + ticket)
                show("New thread for the same customer", followup)
                observed = json.dumps({k: followup.get(k) for k in ("history", "memory", "tool_calls")})
                require(case in observed or any(key in observed for key in ("customer_memory", "customer_history")),
                        "No observed history or memory reuse in the new thread.")
        if args.scenario in ("all", "escalation"):
            empty_index_run(ticket, customer)


if __name__ == "__main__":
    main()

