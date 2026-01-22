#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Quick Qwen latency tester (DashScope compatible-mode), aligned with test_api_latency.py style.

Usage:
  export DASHSCOPE_API_KEY="..."
  python test_qwen_latency.py --prompt "你是谁？" --repeat 3 --model qwen-plus --show_tokens
"""

import argparse
import os
import time
from typing import Optional

from openai import OpenAI


def extract_tokens(resp: object) -> Optional[int]:
    usage = getattr(resp, "usage", None)
    if usage is None:
        return None
    total = getattr(usage, "total_tokens", None)
    return int(total) if isinstance(total, int) else None


def run_once(client: OpenAI, model: str, prompt: str) -> tuple[float, Optional[int]]:
    start = time.perf_counter()
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "你是一个简洁回答的助手。"},
            {"role": "user", "content": prompt},
        ],
    )
    end = time.perf_counter()
    tokens = extract_tokens(resp)
    return end - start, tokens


def main() -> None:
    parser = argparse.ArgumentParser(description="Test DashScope Qwen latency (similar to test_api_latency.py).")
    parser.add_argument("--prompt", type=str, default="你是谁？", help="测试用的用户输入")
    parser.add_argument("--model", type=str, default="qwen-plus", help="模型名，如 qwen-plus / qwen-max / qwen-turbo")
    parser.add_argument("--repeat", type=int, default=1, help="重复调用次数，取平均")
    parser.add_argument("--base_url", type=str, default="https://dashscope.aliyuncs.com/compatible-mode/v1", help="DashScope 兼容模式 URL")
    parser.add_argument("--show_tokens", action="store_true", help="显示 total_tokens（若API提供）")
    args = parser.parse_args()

    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise RuntimeError("环境变量 DASHSCOPE_API_KEY 未设置")

    client = OpenAI(api_key=api_key, base_url=args.base_url)

    print(f"[INFO] model={args.model} base_url={args.base_url} prompt_len={len(args.prompt)} repeat={args.repeat}")
    latencies = []
    for i in range(1, args.repeat + 1):
        try:
            cost, tokens = run_once(client, args.model, args.prompt)
            latencies.append(cost)
            token_str = ""
            if args.show_tokens and tokens is not None:
                token_str = f" tokens={tokens}"
            print(f"[RUN {i}] latency={cost:.3f}s{token_str}")
        except Exception as e:
            print(f"[RUN {i}] error: {type(e).__name__}: {e}")

    if latencies:
        avg = sum(latencies) / len(latencies)
        best = min(latencies)
        worst = max(latencies)
        print(f"[SUMMARY] avg={avg:.3f}s best={best:.3f}s worst={worst:.3f}s")


if __name__ == "__main__":
    main()
