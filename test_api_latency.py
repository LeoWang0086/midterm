#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Quick latency tester for the Paratera chat API.

Usage:
  export PARATERA_API_KEY="..."
  python test_api_latency.py --prompt "你好，简单回一句" --repeat 3 --model GLM-4.7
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


def run_once(client: OpenAI, model: str, prompt: str) -> float:
    start = time.perf_counter()
    client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "你是一个简洁回答的助手。"},
            {"role": "user", "content": prompt},
        ],
    )
    end = time.perf_counter()
    return end - start


def run_once_with_tokens(client: OpenAI, model: str, prompt: str) -> tuple[float, Optional[int]]:
    start = time.perf_counter()
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "你是一个简洁回答的助手。"},
            {"role": "user", "content": prompt},
        ],
    )
    end = time.perf_counter()
    return end - start, extract_tokens(resp)


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure latency from send to first token arrival (API response time).")
    parser.add_argument("--prompt", type=str, default="请快速回复一个短句。", help="测试用的用户输入")
    parser.add_argument("--model", type=str, default="GLM-4.7", help="模型名")
    parser.add_argument("--repeat", type=int, default=3, help="重复调用次数，取平均")
    parser.add_argument("--show_tokens", action="store_true", help="显示每次调用返回的 total_tokens（若API提供）")
    args = parser.parse_args()

    api_key = os.getenv("PARATERA_API_KEY")
    if not api_key:
        raise RuntimeError("环境变量 PARATERA_API_KEY 未设置")

    client = OpenAI(api_key=api_key, base_url="https://llmapi.paratera.com/v1")

    print(f"[INFO] model={args.model} prompt_len={len(args.prompt)} repeat={args.repeat}")
    latencies = []
    for i in range(1, args.repeat + 1):
        try:
            if args.show_tokens:
                cost, tokens = run_once_with_tokens(client, args.model, args.prompt)
            else:
                cost = run_once(client, args.model, args.prompt)
                tokens = None
            latencies.append(cost)
            token_str = f" tokens={tokens}" if tokens is not None else ""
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
