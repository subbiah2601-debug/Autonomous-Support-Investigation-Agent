from collections import Counter

from langchain_core.tools import tool

from .schemas import Classification


def investigation_tools(store, state, evidence, updates):
    @tool
    def search_similar_tickets(query: str, queue: str = ""):
        """Retrieve trusted evidence matching symptoms, optionally restricted by queue."""
        filters = {"queue": queue} if queue else {}
        rows = [dict(r) for r in store.search(query, **filters) if r["case_id"] != state["case_id"]]
        evidence.update((r["case_id"], r) for r in rows)
        return rows

    @tool
    def get_ticket_by_id(case_id: str):
        """Inspect a retrieved precedent or one of the current customer's tickets."""
        if case_id in evidence:
            return evidence[case_id]
        row = store.get(case_id)
        if row and row["customer"] == state["customer_id"]:
            return {key: row[key] for key in ("id", "ticket", "status")}
        return {"error": "Ticket unavailable"}

    @tool
    def get_customer_history():
        """Read this customer's earlier tickets and accepted resolutions."""
        history = [{key: row[key] for key in ("id", "ticket", "status")}
                   for row in store.history(state["customer_id"]) if row["id"] != state["case_id"]]
        return {"history": history, "accepted": [r.get("result") for r in store.memory(state["customer_id"])]}

    @tool
    def get_queue_tag_statistics():
        """Count queues and tags across indexed trusted cases."""
        rows = store.samples(store.stats()["indexed"])
        return {"queues": dict(Counter(r["queue"] for r in rows)),
                "tags": dict(Counter(tag for r in rows for tag in r["tags"]))}

    @tool
    def update_classification(queue: str, type: str, priority: str, tags: list[str]):
        """Update this investigation's routing classification."""
        updates["classification"] = Classification(queue=queue, type=type, priority=priority, tags=tags).model_dump()
        return updates["classification"]

    @tool
    def escalate_ticket(reason: str):
        """Flag this investigation for human review and record the reason."""
        if not reason.strip():
            return {"error": "A reason is required"}
        updates["escalation_reason"] = reason
        return {"required": True, "reason": reason}

    registry = (search_similar_tickets, get_ticket_by_id, get_customer_history,
                get_queue_tag_statistics, update_classification, escalate_ticket)
    return {entry.name: entry for entry in registry}
