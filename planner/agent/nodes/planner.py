"""Node Planner — nhận raw_question, dùng LLM (structured output) để sinh Task."""

from __future__ import annotations

import logging
import os
import re

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from ..schemas import PlannerOutput
from ..state import AgentState, Task

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
Bạn là bộ phân tích câu hỏi cho hệ thống thu thập dữ liệu công nghiệp Việt Nam.

Nhiệm vụ: đọc câu hỏi người dùng, xác định:
1. Người dùng đang hỏi về cái gì (diễn giải lại thành câu hỏi rõ ràng).
2. Loại thông tin: "province" nếu là tỉnh/thành phố, "industrial" nếu là khu công nghiệp.

Chỉ trả về JSON theo schema đã cho. Không giải thích thêm.\
"""

_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", "{raw_question}"),
    ]
)


def _build_llm() -> ChatOpenAI:
    model_name = os.getenv("OPENAI_MODEL", "gpt-6-luna")
    # Model suy luận (gpt-5*/gpt-6*/o*) không nhận temperature trừ khi effort = none (giống extractor sampling_kwargs).
    if re.match(r"^(o\d|gpt-5|gpt-6)", model_name):
        effort = os.getenv("OPENAI_REASONING_EFFORT") or None
        return ChatOpenAI(model=model_name, reasoning_effort=effort,
                          **({"temperature": 0} if effort == "none" else {}))
    return ChatOpenAI(model=model_name, temperature=0)


async def planner_node(state: AgentState) -> AgentState:
    raw_question = state["raw_question"]
    logger.info("Planner nhận raw_question=%r", raw_question)

    llm = _build_llm()
    structured_llm = llm.with_structured_output(PlannerOutput)
    chain = _prompt | structured_llm

    result: PlannerOutput = await chain.ainvoke({"raw_question": raw_question})

    task: Task = {
        "question": result.question,
        "entity_type": result.entity_type,
        "raw_question": raw_question,
    }
    logger.info("Planner sinh task=%s", task)

    state["task"] = task
    return state
