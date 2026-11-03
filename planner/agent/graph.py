"""Định nghĩa LangGraph StateGraph cho pipeline planner -> executor -> validator."""

from __future__ import annotations

from langgraph.graph import StateGraph, START, END

from .state import AgentState
from .nodes.planner import planner_node
from .nodes.executor import executor_node
from .nodes.validator import validator_node


def build_graph(include_planner: bool = True):
    """Build graph pipeline.

    include_planner=True  (mặc định, không đổi so với trước): START -> planner (LLM) -> executor -> validator -> END.
    include_planner=False: bỏ qua planner, START -> executor -> validator -> END.
        Dùng cho trường hợp Task đã được tạo thủ công từ bên ngoài (vd: từ lựa chọn
        tỉnh/khu công nghiệp trên giao diện) và được truyền sẵn vào state["task"]
        khi gọi graph.ainvoke(...), không cần gọi LLM để sinh task nữa.
        State có `partial` (tìm kiếm một phần, agent/partial.py): START -> validator (bỏ executor).
    """
    g = StateGraph(AgentState)
    g.add_node("executor", executor_node)
    g.add_node("validator", validator_node)

    if include_planner:
        g.add_node("planner", planner_node)
        g.add_edge(START, "planner")
        g.add_edge("planner", "executor")
    else:
        g.add_conditional_edges(START, lambda s: "validator" if s.get("partial") else "executor",
                                ["executor", "validator"])

    g.add_edge("executor", "validator")
    g.add_edge("validator", END)

    return g.compile()
