"""CLI entry — đọc câu hỏi từ terminal, chạy LangGraph pipeline.

Chạy bằng: python -m agent.main
"""

from __future__ import annotations

import asyncio
import logging

from dotenv import load_dotenv

from .graph import build_graph

LOG_FORMAT = "[%(levelname)s] %(asctime)s - %(name)s - %(message)s"


def _setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)


def _print_result(result: dict) -> None:
    task = result.get("task", {})
    urls_used = result.get("urls", [])
    output_path = result.get("final_output_path", "(không có)")
    errors = result.get("errors", [])

    print("\n" + "=" * 60)
    print(f"Task              : {task}")
    print(f"Số URL đã dùng    : {len(urls_used)}")
    usage = result.get("usage_summary") or {}
    if usage.get("calls"):
        cost = usage.get("estimated_cost_usd")
        cost_text = f"~{cost:.4f} USD" if cost is not None else "không ước tính được"
        print(
            f"LLM extractor     : {usage['calls']} lần gọi, {usage['input_tokens']} token vào, "
            f"{usage['output_tokens']} token ra, {cost_text}"
        )
    print(f"File output       : {output_path}")
    if errors:
        print(f"Lỗi ({len(errors)}):")
        for err in errors:
            print(f"  - {err}")
    else:
        print("Lỗi               : không có")
    print("=" * 60 + "\n")


async def _run() -> None:
    load_dotenv()
    _setup_logging()

    graph = build_graph()

    print("Hệ thống thu thập dữ liệu công nghiệp — nhập câu hỏi để bắt đầu.")

    while True:
        question = input("Nhập câu hỏi (hoặc 'exit' để thoát): ").strip()
        if question.lower() in {"exit", "quit"}:
            print("Tạm biệt!")
            break
        if not question:
            continue

        try:
            result = await graph.ainvoke({"raw_question": question})
            _print_result(result)
        except Exception as exc:  # noqa: BLE001 - không để CLI crash
            logging.getLogger(__name__).exception("Lỗi không mong muốn khi chạy graph")
            print(f"Đã xảy ra lỗi không mong muốn: {exc}")


def main() -> None:
    asyncio.run(_run())


if __name__ == "__main__":
    main()
