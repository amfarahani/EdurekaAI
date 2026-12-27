from typing import TypedDict

from langgraph.graph import END, StateGraph


class AgentState(TypedDict, total=False):
    question: str
    document_id: str | None
    plan: dict[str, object]
    results: list[dict[str, object]]
    answer: str
    sources: list[dict[str, object]]
    validation: dict[str, object]
    trace: list[dict[str, object]]


class AgentTools:
    def retrieve(self, question: str, document_id: str | None) -> list[dict[str, object]]:
        raise NotImplementedError

    def generate(self, question: str, results: list[dict[str, object]]) -> dict[str, object]:
        raise NotImplementedError


def build_agent_graph(tools: AgentTools):
    def plan(state: AgentState) -> AgentState:
        trace = list(state.get("trace", []))
        trace.append({"node": "plan", "status": "completed"})
        return {
            **state,
            "plan": {
                "action": "retrieve_and_generate",
                "top_k": 3,
                "document_id": state.get("document_id"),
            },
            "trace": trace,
        }

    def retrieve(state: AgentState) -> AgentState:
        results = tools.retrieve(state["question"], state.get("document_id"))
        trace = list(state.get("trace", []))
        trace.append({"node": "retrieve", "status": "completed", "result_count": len(results)})
        return {**state, "results": results, "trace": trace}

    def generate(state: AgentState) -> AgentState:
        generated = tools.generate(state["question"], state.get("results", []))
        trace = list(state.get("trace", []))
        trace.append({"node": "generate", "status": "completed"})
        return {
            **state,
            "answer": str(generated.get("answer", "")),
            "sources": list(generated.get("sources", [])),
            "trace": trace,
        }

    def validate(state: AgentState) -> AgentState:
        answer = state.get("answer", "")
        sources = state.get("sources", [])
        insufficient = "Insufficient evidence" in answer
        cited = "[Source" in answer
        valid = insufficient or (bool(sources) and cited)
        trace = list(state.get("trace", []))
        trace.append({"node": "validate", "status": "completed", "valid": valid})
        return {
            **state,
            "validation": {
                "valid": valid,
                "insufficient_evidence": insufficient,
                "has_citations": cited,
                "source_count": len(sources),
            },
            "trace": trace,
        }

    graph = StateGraph(AgentState)
    graph.add_node("plan", plan)
    graph.add_node("retrieve", retrieve)
    graph.add_node("generate", generate)
    graph.add_node("validate", validate)
    graph.set_entry_point("plan")
    graph.add_edge("plan", "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", "validate")
    graph.add_edge("validate", END)
    return graph.compile()
