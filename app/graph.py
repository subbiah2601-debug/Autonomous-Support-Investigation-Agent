import json
from typing import TYPE_CHECKING

from langchain_core.messages import ToolMessage
from langchain_core.exceptions import OutputParserException
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from .evaluator import contains_status_claim, evaluate
from .schemas import Input, Result, State, Triage
from .skills import load
from .tools import investigation_tools

if TYPE_CHECKING:
    from .storage import Store


MAX_ATTEMPTS = 3


def build(store: "Store", model, checkpointer):
    if model is None:
        raise ValueError("A model is required for investigation and grounding")

    def intake(state):
        row = store.open(state["case_id"], state["customer_id"], state["ticket"])
        if row["customer"] != state["customer_id"] or row["ticket"] != state["ticket"]:
            raise ValueError("Case ID already belongs to another ticket")
        return {"skills": [], "tool_calls": [], "clarification": "", "attempts": 0,
                "evaluation": {}, "escalation_reason": "", "evidence": [], "result": {}}

    def triage(state):
        prompt, skills = load("ticket_triage", state)
        decision = Triage.model_validate(model.with_structured_output(Triage).invoke([
            ("system", prompt), ("human", state["ticket"])]))
        return {"classification": decision.classification.model_dump(), "skills": skills,
                "question": decision.clarification_question.strip()}

    def clarify(state):
        reply = interrupt(state["question"])
        if not isinstance(reply, str) or not reply.strip():
            return {"escalation_reason": "Clarification not provided"}
        return {"clarification": reply.strip()}

    def investigate(state):
        prompt, skills = load("incident_investigation", state)
        evidence = {r["case_id"]: r for r in state["evidence"]}
        updates = {}
        tools = investigation_tools(store, state, evidence, updates)
        agent = model.bind_tools(list(tools.values()))
        calls = list(state["tool_calls"])
        context = {k: state.get(k) for k in ("ticket", "clarification", "classification", "evaluation", "evidence")}
        messages = [("system", prompt), ("human", json.dumps(context))]
        notes = ""
        for _ in range(4):
            reply = agent.invoke(messages)
            messages.append(reply)
            if not reply.tool_calls:
                notes = str(reply.content)
                break
            for call in reply.tool_calls:
                name = call["name"]
                calls.append(name)
                try:
                    output = tools[name].invoke(call["args"])
                except (KeyError, ValueError) as exc:
                    output = {"error": str(exc)}
                messages.append(ToolMessage(content=json.dumps(output), tool_call_id=call["id"]))
            if updates.get("escalation_reason"):
                break
        return {**updates, "skills": skills, "tool_calls": calls, "notes": notes,
                "evidence": list(evidence.values()), "attempts": state["attempts"] + 1}

    def respond(state):
        prompt, skills = load("customer_response", state)
        context = {k: state.get(k) for k in ("case_id", "ticket", "clarification", "classification",
                                              "evidence", "notes", "evaluation")}
        try:
            proposal = Result.model_validate(model.with_structured_output(Result).invoke([
                ("system", prompt), ("human", json.dumps(context))])).model_dump()
        except (ValueError, OutputParserException):
            proposal = {}
        return {"skills": skills, "result": proposal,
                "escalation_reason": (proposal["escalation"]["reason"] or "Human review requested")
                if proposal and proposal["escalation"]["required"] else ""}

    def after_evaluation(state):
        if state["evaluation"]["passed"]:
            return "persist"
        return "investigate" if state["attempts"] < MAX_ATTEMPTS else "escalate"

    def escalate(state):
        prompt, skills = load("escalation", state)
        reason = state["escalation_reason"] or "; ".join(state["evaluation"]["errors"])
        if contains_status_claim({"analysis": reason}):
            reason = "Current incident status could not be verified."
        result = Result(case_id=state["case_id"], analysis=reason,
                        resolution="Please contact support for a verified update on this ticket.", evidence=[], confidence=0,
                        classification=state["classification"], escalation={"required": True, "reason": reason})
        return {"skills": skills, "result": result.model_dump(),
                "evaluation": {"passed": False, "errors": [reason]}}

    def persist(state):
        status = "proposed_resolution" if state["evaluation"]["passed"] else "needs_review"
        store.save(state["case_id"], status, {**state, "status": status})
        return {"status": status}

    graph = StateGraph(State, input_schema=Input)
    for node in (intake, triage, clarify, investigate, respond, escalate, persist):
        graph.add_node(node.__name__, node)
    graph.add_node("evaluate", lambda state: evaluate(model, state))
    graph.add_edge(START, "intake")
    graph.add_edge("intake", "triage")
    graph.add_conditional_edges("triage", lambda s: "clarify" if s["question"] else "investigate",
                                ["clarify", "investigate"])
    for source, normal in (("clarify", "investigate"), ("investigate", "respond"), ("respond", "evaluate")):
        def route(state, target=normal):
            return "escalate" if state["escalation_reason"] else target
        graph.add_conditional_edges(source, route, ["escalate", normal])
    graph.add_conditional_edges("evaluate", after_evaluation, ["persist", "investigate", "escalate"])
    graph.add_edge("escalate", "persist")
    graph.add_edge("persist", END)
    return graph.compile(checkpointer=checkpointer)
