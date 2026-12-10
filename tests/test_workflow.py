import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from langchain_core.messages import AIMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from app.graph import MAX_ATTEMPTS, build
from app.schemas import Grounding, Result, Triage


class Workflow(unittest.TestCase):
    def setUp(self):
        self.initial = dict(case_id="new", customer_id="customer", ticket="Cannot log in")
        self.store = Mock()
        self.store.open.return_value = dict(customer="customer", ticket="Cannot log in")
        self.store.search.return_value = [dict(case_id="old", answer="Reset password")]
        self.model = Mock()
        self.classification = dict(queue="accounts", type="incident", priority="normal", tags=[])
        self.question = ""
        self.verdicts = [True]
        self.tools = self.model.bind_tools.return_value
        search = AIMessage(content="", tool_calls=[dict(name="search_similar_tickets",
                                                        args={"query": "login"}, id="call")])
        self.tools.invoke.side_effect = [search, AIMessage(content="Investigated")] * MAX_ATTEMPTS
        self.model.with_structured_output.side_effect = self.structured
        self.model.invoke.return_value = AIMessage(content="Please contact account support.")

    def structured(self, schema):
        if schema is Triage:
            result = dict(classification=self.classification, clarification_question=self.question)
        elif schema is Result:
            result = dict(case_id="new", analysis="Login issue", resolution="Reset password",
                          evidence=[dict(case_id="old", summary="Password reset restored access")],
                          confidence=.8, classification=self.classification,
                          escalation=dict(required=False, reason=""))
        else:
            self.assertIs(schema, Grounding)
            result = dict(passed=self.verdicts.pop(0), reason="Grounding check")
        return Mock(invoke=Mock(return_value=result))

    def test_checkpoint_restart(self):
        self.question = "What error appears?"
        config = {"configurable": {"thread_id": "new"}}
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "checkpoint.db")
            with SqliteSaver.from_conn_string(path) as saver:
                paused = build(self.store, self.model, saver).invoke(self.initial, config)
                self.assertEqual(paused["__interrupt__"][0].value, self.question)
                self.store.save.assert_not_called()
            with SqliteSaver.from_conn_string(path) as saver:
                graph = build(self.store, self.model, saver)
                state = graph.invoke(Command(resume="Password expired"), config)
                self.assertEqual(state["clarification"], "Password expired")
                self.assertEqual(state["skills"], ["ticket_triage", "incident_investigation", "customer_response"])
                self.assertEqual(state["tool_calls"], ["search_similar_tickets"])
                self.assertEqual(state["status"], "proposed_resolution")
                self.store.open.assert_called_once()
                self.store.save.assert_called_once_with("new", "proposed_resolution", state)

    def test_grounding_retry_recovers(self):
        self.verdicts = [False, True]
        state = build(self.store, self.model, None).invoke(self.initial)
        self.assertEqual(state["attempts"], 2)
        self.assertTrue(state["evaluation"]["passed"])

    def test_historical_status_is_not_live_evidence(self):
        self.store.search.return_value = [dict(case_id="old", answer="Support provided an estimated time.")]
        def stale_proposal(schema):
            responder = self.structured(schema)
            if schema is Result:
                responder.invoke.return_value["analysis"] = "The technical team is already working on it."
                responder.invoke.return_value["evidence"][0]["summary"] = "Support provided an estimated time."
            return responder
        self.model.with_structured_output.side_effect = stale_proposal
        state = build(self.store, self.model, None).invoke(self.initial)
        self.assertEqual(state["attempts"], MAX_ATTEMPTS)
        self.assertFalse(state["evaluation"]["passed"])
        self.assertTrue(state["result"]["escalation"]["required"])
        self.assertNotIn("working on it", state["result"]["analysis"])

    def test_grounding_retry_exhausted(self):
        self.verdicts = [False] * MAX_ATTEMPTS
        state = build(self.store, self.model, None).invoke(self.initial)
        self.assertEqual(state["attempts"], MAX_ATTEMPTS)
        self.assertTrue(state["result"]["escalation"]["required"])
        self.assertFalse(state["evaluation"]["passed"])
        self.assertIn("escalation", state["skills"])

    def test_tool_escalation_skips_proposal(self):
        self.tools.invoke.side_effect = [AIMessage(content="", tool_calls=[
            dict(name="escalate_ticket", args={"reason": "Requires account owner"}, id="handoff")])]
        state = build(self.store, self.model, None).invoke(self.initial)
        self.assertEqual(state["result"]["escalation"]["reason"], "Requires account owner")
        self.assertNotIn("customer_response", state["skills"])
