import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from .graph import build
from .storage import Store


@contextmanager
def session():
    load_dotenv()
    path = Path(os.getenv("DATABASE_PATH", "data/support.sqlite"))
    path.parent.mkdir(parents=True, exist_ok=True)
    store = Store()
    with SqliteSaver.from_conn_string(str(path) + ".checkpoints.sqlite") as saver:
        yield store, build(store, ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                                             temperature=0), saver)


def main():
    load_dotenv()
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="action", required=True)
    new = commands.add_parser("new")
    new.add_argument("customer")
    new.add_argument("ticket")
    resume = commands.add_parser("resume")
    resume.add_argument("thread")
    resume.add_argument("reply", nargs="?")
    commands.add_parser("history").add_argument("customer")
    commands.add_parser("accept").add_argument("thread")
    args = parser.parse_args()
    if args.action in {"accept", "history"}:
        store = Store()
        output = store.accept(args.thread) if args.action == "accept" else store.history(args.customer)
        print(json.dumps(output, indent=2, default=str))
        return
    thread = args.thread if args.action == "resume" else uuid4().hex
    print("Thread ID:", thread, flush=True)
    config = {"configurable": {"thread_id": thread}, "recursion_limit": 100}
    with session() as (_, graph):
        if args.action == "new":
            value = {"case_id": thread, "customer_id": args.customer, "ticket": args.ticket}
        else:
            snapshot = graph.get_state(config)
            if not snapshot.values:
                parser.error("Unknown thread")
            pending = [item for task in snapshot.tasks for item in task.interrupts]
            value = None
            if pending:
                value = Command(resume=args.reply or input(str(pending[0].value) + " "))
        state = graph.invoke(value, config)
        while state.get("__interrupt__"):
            print(state["__interrupt__"][0].value)
            reply = input("Reply (blank to resume later): ").strip()
            if not reply:
                return
            state = graph.invoke(Command(resume=reply), config)
        print(json.dumps(state.get("result"), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
