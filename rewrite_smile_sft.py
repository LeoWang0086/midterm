# -*- coding: utf-8 -*-
"""rewrite_smile_sft.py

Planner-driven Round Rewriter for SMILE-style multi-turn dialogues (SFT construction).

What this version fixes
- The Dialogue Planner explicitly chooses an exact closing hint from CLOSE_HINTS and marks last round as close.
- Round Rewriter + Repairer both receive (must_close, close_hint) and are required to include it verbatim.
- The validator enforces the same rule as validate_pack(): last assistant must be Step6 and contain a CLOSE_HINTS phrase.
- A very small deterministic fallback remains as a safety net ONLY if the model/repair still misses the close hint.

Run (DashScope Qwen compatible mode):
  export DASHSCOPE_API_KEY="..."   # or put DASHSCOPE_API_KEY.txt in cwd / script dir
  python rewrite_smile_sft.py \
      --data_dir data --out_dir data_rewrite_out \
      --model qwen-plus --base_url https://dashscope.aliyuncs.com/compatible-mode/v1 \
      --min_rounds 8 --log_tokens

Outputs
- out_dir/sft_rewritten_roundrewrite.jsonl
- out_dir/sft_failed_roundrewrite.jsonl
- (optional) out_dir/original_dialogues.jsonl
"""

import argparse
import hashlib
import json
import os
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from openai import OpenAI

try:
    from tqdm import tqdm  # type: ignore
except Exception:  # pragma: no cover
    tqdm = None


# =========================
# 1) Framework config
# =========================
SIX_STEPS = [
    {"step_id": 1, "name": "建立关系"},
    {"step_id": 2, "name": "澄清洞察"},
    {"step_id": 3, "name": "运用优势资源"},
    {"step_id": 4, "name": "建构理想愿景"},
    {"step_id": 5, "name": "制定目标策略"},
    {"step_id": 6, "name": "总结迁移"},
]
STEP_ID_TO_NAME = {s["step_id"]: s["name"] for s in SIX_STEPS}

# validate_pack() requires last assistant contains one of these explicit closing hints.
# Keep them short and as exact substrings.
CLOSE_HINTS = [
    "今天我们先到这里",
    "我们先告一段落",
    "先到这里",
    "这次先聊到这儿",
    "先聊到这里",
]

RISK_KEYWORDS = [
    "自杀", "想死", "结束生命", "割腕", "跳楼", "轻生", "自残", "伤害自己",
    "杀人", "伤害别人", "爆炸", "枪", "毒品", "过量服药",
]

# Coach hard bans (reduce academic/clinical tone)
BANNED_WORDS = [
    "逻辑闭环", "反应模式", "核心念头", "激活", "认知扭曲", "行为实验",
    "临床", "诊断", "人格", "精神科", "病理", "症状学",
]

# A small keyword bank to extract anchors (cheap heuristics)
ANCHOR_KEYWORDS = [
    "面试", "考试", "期末", "教资", "压力", "紧张", "焦虑", "害怕",
    "不够好", "表现", "崩溃", "困难", "复习", "计划", "结果", "考官",
]


# =========================
# 2) Data structures
# =========================
@dataclass
class Turn:
    role: str  # "user" or "assistant"
    content: str


@dataclass
class Dialogue:
    did: str
    turns: List[Turn]
    meta: Dict[str, Any]


@dataclass
class TokenStats:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def add(self, other: "TokenStats") -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.total_tokens += other.total_tokens


# =========================
# 3) Utilities: io/parse
# =========================
def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def safe_json_loads(s: str) -> Optional[Any]:
    try:
        return json.loads(s)
    except Exception:
        return None


def parse_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Parse a JSON object from raw model text."""
    obj = safe_json_loads(text)
    if isinstance(obj, dict):
        return obj
    if isinstance(obj, list) and obj and isinstance(obj[0], dict):
        return obj[0]
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        maybe = text[start : end + 1]
        obj2 = safe_json_loads(maybe)
        if isinstance(obj2, dict):
            return obj2
    return None


def strip_code_fences(text: str) -> str:
    text = re.sub(r"^\s*```(?:json)?\s*", "", (text or "").strip(), flags=re.IGNORECASE)
    text = re.sub(r"\s*```\s*$", "", text.strip())
    return text.strip()


def normalize_role(raw_role: str) -> Optional[str]:
    r = (raw_role or "").strip().lower()
    if r in {"user", "human", "customer", "client"}:
        return "user"
    if r in {"assistant", "gpt", "bot", "agent", "coach", "counselor", "therapist"}:
        return "assistant"
    return None


def extract_turns_from_obj(obj: Any) -> Optional[List[Turn]]:
    if obj is None:
        return None

    if isinstance(obj, list) and obj and isinstance(obj[0], dict):
        turns: List[Turn] = []
        for t in obj:
            role = None
            content = None
            if "role" in t and "content" in t:
                role = normalize_role(str(t.get("role")))
                content = t.get("content")
            elif "from" in t and ("value" in t or "content" in t):
                role = normalize_role(str(t.get("from")))
                content = t.get("value", t.get("content"))
            if role in {"user", "assistant"} and isinstance(content, str) and content.strip():
                turns.append(Turn(role=role, content=content.strip()))
        return turns if len(turns) >= 2 else None

    if isinstance(obj, dict):
        for key in ["turns", "messages", "dialogue", "chat", "conversations"]:
            if key in obj:
                turns = extract_turns_from_obj(obj[key])
                if turns:
                    return turns
    return None


def load_dialogues_from_file(path: Path) -> List[Dialogue]:
    dialogues: List[Dialogue] = []
    text = path.read_text(encoding="utf-8", errors="ignore").strip()
    if not text:
        return dialogues

    if path.suffix.lower() == ".jsonl":
        for i, line in enumerate(text.splitlines()):
            line = line.strip()
            if not line:
                continue
            obj = safe_json_loads(line)
            if obj is None:
                continue
            turns = extract_turns_from_obj(obj)
            if not turns:
                continue
            did = str(obj.get("id") or obj.get("dialogue_id") or obj.get("did") or f"{path.stem}:{i}")
            meta = {k: v for k, v in obj.items() if k not in {"turns", "messages", "dialogue", "chat", "conversations"}}
            dialogues.append(Dialogue(did=did, turns=turns, meta=meta))
        return dialogues

    obj = safe_json_loads(text)
    if obj is None:
        return dialogues

    if isinstance(obj, dict):
        turns = extract_turns_from_obj(obj)
        if turns:
            did = str(obj.get("id") or obj.get("dialogue_id") or obj.get("did") or path.stem)
            meta = {k: v for k, v in obj.items() if k not in {"turns", "messages", "dialogue", "chat", "conversations"}}
            dialogues.append(Dialogue(did=did, turns=turns, meta=meta))
        return dialogues

    if isinstance(obj, list):
        # list of dialogues or list of turns
        turns_as_whole = extract_turns_from_obj(obj)
        if turns_as_whole:
            dialogues.append(Dialogue(did=path.stem, turns=turns_as_whole, meta={}))
            return dialogues
        for i, item in enumerate(obj):
            turns = extract_turns_from_obj(item)
            if not turns:
                continue
            did = str((isinstance(item, dict) and (item.get("id") or item.get("dialogue_id") or item.get("did"))) or f"{path.stem}:{i}")
            meta = {k: v for k, v in item.items() if isinstance(item, dict) and k not in {"turns", "messages", "dialogue", "chat", "conversations"}}
            dialogues.append(Dialogue(did=did, turns=turns, meta=meta))
        return dialogues

    return dialogues


def scan_data_dir(data_dir: Path) -> List[Path]:
    paths: List[Path] = []
    for ext in ["*.jsonl", "*.json"]:
        paths.extend(sorted(data_dir.rglob(ext)))
    return paths


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def dump_original_jsonl(dialogues: List[Dialogue], out_path: Path) -> None:
    ensure_dir(out_path.parent)
    with out_path.open("w", encoding="utf-8") as f:
        for d in dialogues:
            rec: Dict[str, Any] = {
                "dialogue_id": d.did,
                "turns": [{"role": t.role, "content": t.content} for t in d.turns],
            }
            if d.meta:
                rec["meta"] = d.meta
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def extract_usage_tokens(resp: Any) -> TokenStats:
    ts = TokenStats()
    usage = getattr(resp, "usage", None)
    if usage is None:
        return ts
    for k in ["prompt_tokens", "completion_tokens", "total_tokens"]:
        v = None
        if isinstance(usage, dict):
            v = usage.get(k)
        else:
            v = getattr(usage, k, None)
        if isinstance(v, int):
            setattr(ts, k, v)
    if ts.total_tokens == 0 and ts.prompt_tokens + ts.completion_tokens > 0:
        ts.total_tokens = ts.prompt_tokens + ts.completion_tokens
    return ts


def truncate_zh(text: str, max_chars: int) -> str:
    t = (text or "").strip()
    if len(t) <= max_chars:
        return t
    return t[: max_chars - 1].rstrip() + "…"


def contains_risk(text: str) -> bool:
    t = text or ""
    return any(k in t for k in RISK_KEYWORDS)


def extract_last_question(text: str) -> str:
    if not text:
        return ""
    # Prefer Chinese question mark
    if "？" in text:
        parts = [p for p in text.split("？") if p.strip()]
        return (parts[-1].strip() + "？") if parts else ""
    if "?" in text:
        parts = [p for p in text.split("?") if p.strip()]
        return (parts[-1].strip() + "?") if parts else ""
    return ""


def compact_recent(turns: List[Dict[str, Any]], k: int = 4, max_chars: int = 90) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for x in turns[-k:]:
        item = {"r": x.get("role"), "c": truncate_zh(str(x.get("content", "")), max_chars)}
        if x.get("role") == "assistant":
            item["s"] = x.get("step_id")
        if x.get("role") == "user" and bool(x.get("synthetic", False)):
            item["syn"] = True
        out.append(item)
    return out


# =========================
# 4) Rounds / anchors / closing helpers
# =========================

def turns_to_rounds(turns: List[Turn]) -> List[Dict[str, str]]:
    """Convert turns into (user, assistant) rounds in order."""
    rounds: List[Dict[str, str]] = []
    i = 0
    while i < len(turns) - 1:
        if turns[i].role == "user" and turns[i + 1].role == "assistant":
            rounds.append({"user": turns[i].content, "assistant": turns[i + 1].content})
            i += 2
        else:
            i += 1
    return rounds


def extract_anchor_phrases(text: str, max_n: int = 4) -> List[str]:
    t = (text or "").strip()
    if not t:
        return []

    hits: List[str] = []
    for kw in ANCHOR_KEYWORDS:
        if kw in t and kw not in hits:
            hits.append(kw)
        if len(hits) >= max_n:
            break

    # Add 1-2 short fragments if still too few
    if len(hits) < max_n:
        segs = re.split(r"[，,。！？!？\n]\s*", t)
        segs = [s.strip() for s in segs if s.strip()]
        for s in segs:
            s2 = s
            if len(s2) > 10:
                s2 = s2[:10]
            if s2 and s2 not in hits:
                hits.append(s2)
            if len(hits) >= max_n:
                break

    return hits[:max_n]


def force_close_phrase(text: str, close_hint: str, max_chars: int) -> str:
    """Ensure exact close_hint appears; remove question marks; keep length cap."""
    t = (text or "").strip()
    t = t.replace("？", "。").replace("?", "。")
    if close_hint and close_hint not in t:
        if t and t[-1] not in "。！!":
            t += "。"
        t += f"{close_hint}。"

    if len(t) > max_chars:
        tail = f"{close_hint}。" if close_hint else ""
        keep = max_chars - len(tail)
        if keep <= 0:
            return tail[:max_chars] if tail else t[:max_chars]
        prefix = t[:keep].rstrip()
        if prefix and prefix[-1] not in "。！!":
            prefix = prefix.rstrip("，,;；:：") + "。"
        t = (prefix + tail)[:max_chars]
    return t


def limit_to_one_question(text: str) -> str:
    """If more than one question mark exists, keep only the first as a question."""
    t = text or ""
    # normalize both ? and ？
    q_positions = [m.start() for m in re.finditer(r"[？?]", t)]
    if len(q_positions) <= 1:
        return t.strip()
    first = q_positions[0]
    chars = list(t)
    for pos in q_positions[1:]:
        chars[pos] = "。"
    return "".join(chars).strip()


# =========================
# 5) Prompts (compact)
# =========================

def casecard_system_prompt() -> str:
    return (
        "你是CaseCard生成器：从对话概括4字段。"
        "risk_level只能low|medium|high；明显自/他伤表达=high。"
        "只输出严格JSON。"
        'Schema:{"topic":"...","emotion":"...","user_goal":"...","risk_level":"low|medium|high"}'
    )


def planner_system_prompt() -> str:
    return (
        "你是Dialogue Planner：输出全局节奏计划(step_schedule)与收尾硬约束。\n"
        "要求：\n"
        "- target_rounds>=max(base_rounds,min_rounds_target)，最多min_rounds_target+2\n"
        "- step_schedule长度=target_rounds，取1..6，必须非递减，必须覆盖1..6，最后一轮必须=6\n"
        "- close_round_index=target_rounds-1\n"
        "- close_hint必须从输入close_hint_candidates中选择一个，并原样输出\n"
        "- last_round_question_text必须为空字符串(最后一轮不提问)\n"
        "偏好：额外轮次优先放在Step2或Step5；Step6只在最后一轮出现。\n"
        "只输出严格JSON。\n"
        'Schema:{"target_rounds":int,"step_schedule":[int],"close_round_index":int,"close_hint":str,"last_round_question_text":str}'
    )


def round_rewriter_system_prompt() -> str:
    banned = "、".join(BANNED_WORDS[:8])
    return (
        "你是Round Rewriter：生成【一轮】对话(user+assistant)，自然、简短、自洽。\n"
        "只输出严格JSON，不要解释。\n"
        "硬规则：\n"
        "1) assistant.step_id必须=target_step_id；assistant.step_name必须=target_step_name。\n"
        "2) user 1-2句，<=max_user_chars；若prev_q非空，先回答它再接住orig_user核心信息；尽量覆盖anchors(原词复用)。\n"
        "3) assistant 2-4句(Step5可到5句)，<=max_assistant_chars；允许0-1个问号。\n"
        "   - 若question_allowed=false：assistant不得出现问号。\n"
        "4) 若must_close=true：assistant不得出现问号，且必须包含close_hint这个子串(必须原样出现)作为收尾提示。\n"
        f"5) 禁止使用这些词：{banned}。\n"
        "输出字段：user{role,synthetic,content}、assistant{role,step_id,step_name,content}、assistant_one_key_question、close、notes{anchor_coverage,introduced_new_facts}。\n"
    )


def round_repair_system_prompt() -> str:
    banned = "、".join(BANNED_WORDS[:8])
    return (
        "你是Round Repairer：修复一轮输出，使其满足约束。只输出严格JSON。\n"
        "必须遵循must_close/close_hint与step_id对齐等硬规则。\n"
        f"禁止使用这些词：{banned}。\n"
        'Schema:{"user":{"role":"user","synthetic":bool,"content":str},'
        '"assistant":{"role":"assistant","step_id":int,"step_name":str,"content":str},'
        '"assistant_one_key_question":str,"close":bool,"notes":{"anchor_coverage":[str],"introduced_new_facts":bool}}'
    )


# =========================
# 6) Robust agent calling (JSON-only)
# =========================

def call_agent_json(
    client: OpenAI,
    model: str,
    system_prompt: str,
    user_payload: Dict[str, Any],
    *,
    temperature: float,
    max_tokens: int,
    max_retries: int = 3,
    sleep_base: float = 0.7,
    stage: str = "",
    token_logger: Optional[Callable[[str, TokenStats], None]] = None,
) -> Tuple[Dict[str, Any], TokenStats]:
    last_err: Optional[str] = None
    last_bad_output: str = ""
    tokens = TokenStats()

    for attempt in range(1, max_retries + 1):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            tokens.add(extract_usage_tokens(resp))
            text = strip_code_fences(resp.choices[0].message.content or "")
            obj = parse_json_object(text)
            if isinstance(obj, dict):
                if token_logger:
                    token_logger(stage or "call", tokens)
                return obj, tokens

            # One cheap JSON-fix attempt
            last_bad_output = text[:2000]
            fix_payload = {"bad_output": last_bad_output, "instruction": "只输出修复后的严格JSON"}
            resp2 = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "你是JSON修复器，只输出严格JSON。"},
                    {"role": "user", "content": json.dumps(fix_payload, ensure_ascii=False)},
                ],
                temperature=0.0,
                max_tokens=min(160, max_tokens),
            )
            tokens.add(extract_usage_tokens(resp2))
            text2 = strip_code_fences(resp2.choices[0].message.content or "")
            obj2 = parse_json_object(text2)
            if isinstance(obj2, dict):
                if token_logger:
                    token_logger((stage or "call") + "_jsonfix", tokens)
                return obj2, tokens

            last_bad_output = text2[:2000]
            last_err = "JSON parse failed"

        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"

        time.sleep(sleep_base * (2 ** (attempt - 1)) + random.random() * 0.2)

    if token_logger and tokens.total_tokens:
        token_logger((stage or "call") + "_fail", tokens)
    snippet = last_bad_output.replace("\n", " ")[:240]
    raise RuntimeError(f"Agent call failed after retries. last_err={last_err}; last_output_snippet={snippet}")


# =========================
# 7) Planner fallback schedule
# =========================

def default_step_schedule(target_rounds: int) -> List[int]:
    """Deterministic, reasonable schedule that covers 1..6 and pads with Step2/Step5."""
    target_rounds = max(6, int(target_rounds))
    # Minimal spine
    sched = [1, 2, 3, 4, 5, 6]
    if target_rounds == 6:
        return sched

    # Insert extras before 3 (Step2 padding) and before 6 (Step5 padding)
    extra = target_rounds - 6
    # Prefer distributing extras as: Step2, Step5, Step2, Step5...
    insert_steps: List[int] = []
    for i in range(extra):
        insert_steps.append(2 if i % 2 == 0 else 5)

    out: List[int] = []
    for s in sched:
        if s == 3:
            # insert Step2 padding before entering 3
            while insert_steps and insert_steps[0] == 2:
                out.append(2)
                insert_steps.pop(0)
        if s == 6:
            # insert Step5 padding before entering 6
            while insert_steps:
                out.append(insert_steps.pop(0))
        out.append(s)

    # Ensure non-decreasing (should already be)
    out2: List[int] = []
    last = 1
    for s in out:
        s2 = max(last, min(6, s))
        out2.append(s2)
        last = s2
    out2[-1] = 6
    return out2[:target_rounds]


def normalize_planner_output(
    base_rounds: int,
    min_rounds_target: int,
    planner_out: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    min_rounds_target = max(1, int(min_rounds_target))
    base_rounds = max(1, int(base_rounds))

    # Hard bounds for robustness
    hard_min = max(base_rounds, min_rounds_target)
    hard_max = min_rounds_target + 2

    target_rounds = hard_min
    step_schedule: List[int] = default_step_schedule(target_rounds)
    close_hint = CLOSE_HINTS[0]

    if isinstance(planner_out, dict):
        tr = planner_out.get("target_rounds")
        if isinstance(tr, int):
            target_rounds = max(hard_min, min(hard_max, tr))
        step_schedule_raw = planner_out.get("step_schedule")
        if isinstance(step_schedule_raw, list) and len(step_schedule_raw) == target_rounds:
            ok = True
            last = 1
            seen = set()
            sched: List[int] = []
            for x in step_schedule_raw:
                if not isinstance(x, int) or not (1 <= x <= 6):
                    ok = False
                    break
                if x < last:
                    ok = False
                    break
                sched.append(x)
                last = x
                seen.add(x)
            if ok and seen.issuperset({1, 2, 3, 4, 5, 6}) and sched[-1] == 6:
                step_schedule = sched
            else:
                step_schedule = default_step_schedule(target_rounds)
        else:
            step_schedule = default_step_schedule(target_rounds)

        ch = planner_out.get("close_hint")
        if isinstance(ch, str) and ch.strip() in CLOSE_HINTS:
            close_hint = ch.strip()

    # Ensure last round is 6
    if not step_schedule or step_schedule[-1] != 6:
        step_schedule = default_step_schedule(target_rounds)
    return {
        "target_rounds": target_rounds,
        "step_schedule": step_schedule,
        "close_round_index": target_rounds - 1,
        "close_hint": close_hint,
        "last_round_question_text": "",
    }


# =========================
# 8) Validation (align with validate_pack expectations)
# =========================

def validate_pack(pack: Dict[str, Any]) -> Tuple[bool, str]:
    rw = pack.get("rewrite")
    meta = pack.get("rewrite_meta")
    if not isinstance(rw, list) or not rw:
        return False, "rewrite missing"
    if not isinstance(meta, dict):
        return False, "rewrite_meta missing"

    step_schedule = meta.get("step_schedule")
    target_rounds = meta.get("target_rounds")
    close_hint = str(meta.get("close_hint") or "")

    if not isinstance(step_schedule, list) or not isinstance(target_rounds, int):
        return False, "bad rewrite_meta schedule"
    if len(step_schedule) != target_rounds:
        return False, "step_schedule length mismatch"

    if len(rw) != target_rounds * 2:
        return False, f"turn count mismatch: expected {target_rounds*2} got {len(rw)}"

    # Validate each round structure
    last_step = 1
    for r in range(target_rounds):
        u = rw[2 * r]
        a = rw[2 * r + 1]
        if u.get("role") != "user" or not isinstance(u.get("content"), str) or not u["content"].strip():
            return False, f"bad user at round {r}"
        if a.get("role") != "assistant":
            return False, f"bad assistant at round {r}"
        sid = a.get("step_id")
        sname = a.get("step_name")
        content = a.get("content")
        if not isinstance(sid, int) or not (1 <= sid <= 6):
            return False, f"invalid step_id at round {r}"
        if STEP_ID_TO_NAME.get(sid) != sname:
            return False, f"step_name mismatch at round {r}"
        if not isinstance(content, str) or not content.strip():
            return False, f"empty assistant content at round {r}"
        if sid != int(step_schedule[r]):
            return False, f"step_schedule mismatch at round {r}: expected {step_schedule[r]} got {sid}"
        if sid < last_step:
            return False, f"step rollback at round {r}"
        last_step = sid

    # Last assistant must be step 6 and contain explicit closing hint
    last_asst = rw[-1]
    if int(last_asst.get("step_id", 0)) != 6:
        return False, "last assistant not step 6"

    last_text = str(last_asst.get("content") or "")
    if not any(h in last_text for h in CLOSE_HINTS):
        return False, "last assistant missing explicit closing phrase"

    # If planner specified close_hint, ensure it is present (stricter but aligned)
    if close_hint and close_hint in CLOSE_HINTS and close_hint not in last_text:
        return False, "last assistant missing planner close_hint"

    return True, "ok"


# =========================
# 9) Rewrite per dialogue
# =========================

def rewrite_dialogue(
    d: Dialogue,
    client: OpenAI,
    model: str,
    *,
    min_rounds: int,
    token_logger: Optional[Callable[[str, TokenStats], None]],
    max_tokens_case: int,
    max_tokens_planner: int,
    max_tokens_round: int,
    max_tokens_repair: int,
    temp_planner: float,
    temp_round: float,
) -> Tuple[Dict[str, Any], TokenStats]:
    tokens = TokenStats()

    # Build base rounds
    base_rounds_data = turns_to_rounds(d.turns)
    base_rounds = max(1, len(base_rounds_data))

    # ---- CaseCard ----
    case_payload = {
        "dialogue_id": d.did,
        "dialogue": [{"role": t.role, "content": truncate_zh(t.content, 220)} for t in d.turns],
    }
    case_card, tk = call_agent_json(
        client,
        model,
        casecard_system_prompt(),
        case_payload,
        temperature=0.0,
        max_tokens=max_tokens_case,
        stage="case_card",
        token_logger=token_logger,
    )
    tokens.add(tk)

    # Safety shortcut for high risk
    risk_level = str(case_card.get("risk_level", "low") or "low").strip()
    if contains_risk(" ".join([t.content for t in d.turns])):
        risk_level = "high"
        case_card["risk_level"] = "high"

    if risk_level == "high":
        close_hint = CLOSE_HINTS[0]
        user_text = base_rounds_data[0]["user"] if base_rounds_data else ""
        assistant_text = (
            "我很在意你的安全。现在最重要的是先获得现实中的支持："
            "如果你有伤害自己或他人的想法，请立刻联系当地紧急电话或身边可信任的人。"
            f"{close_hint}。"
        )
        assistant_text = force_close_phrase(assistant_text, close_hint, 140)
        rewrite = [
            {"role": "user", "synthetic": False, "content": user_text or "我现在有点撑不住了。"},
            {"role": "assistant", "step_id": 6, "step_name": STEP_ID_TO_NAME[6], "content": assistant_text},
        ]
        pack = {
            "dialogue_id": d.did,
            "case_card": case_card,
            "rewrite": rewrite,
            "rewrite_meta": {
                "base_rounds": base_rounds,
                "target_rounds": 1,
                "step_schedule": [6],
                "close_hint": close_hint,
            },
        }
        return pack, tokens

    # ---- Dialogue Planner ----
    # Keep candidates small to save tokens but still align with validator.
    close_hint_candidates = CLOSE_HINTS[:4]
    planner_payload = {
        "dialogue_id": d.did,
        "base_rounds": base_rounds,
        "min_rounds_target": int(min_rounds),
        "case_card": {
            "topic": truncate_zh(str(case_card.get("topic", "")), 30),
            "emotion": truncate_zh(str(case_card.get("emotion", "")), 30),
            "user_goal": truncate_zh(str(case_card.get("user_goal", "")), 40),
            "risk_level": risk_level,
        },
        "close_hint_candidates": close_hint_candidates,
    }

    planner_out: Optional[Dict[str, Any]] = None
    try:
        planner_out, tkp = call_agent_json(
            client,
            model,
            planner_system_prompt(),
            planner_payload,
            temperature=temp_planner,
            max_tokens=max_tokens_planner,
            stage="planner",
            token_logger=token_logger,
        )
        tokens.add(tkp)
    except Exception:
        planner_out = None

    plan = normalize_planner_output(base_rounds, int(min_rounds), planner_out)
    target_rounds = int(plan["target_rounds"])
    step_schedule: List[int] = list(plan["step_schedule"])
    close_hint = str(plan["close_hint"])

    # ---- Round rewriting ----
    rewrite_turns: List[Dict[str, Any]] = []
    assistant_prev_q = ""

    introduced_new_facts_any = False
    anchor_coverage_per_round: List[List[str]] = []

    for r in range(target_rounds):
        step_id = int(step_schedule[r])
        step_name = STEP_ID_TO_NAME[step_id]
        is_extra = r >= base_rounds
        must_close = r == (target_rounds - 1)

        if must_close:
            step_id = 6
            step_name = STEP_ID_TO_NAME[6]

        # Source texts
        if not is_extra:
            ou = base_rounds_data[r]["user"]
            oa = base_rounds_data[r]["assistant"]
        else:
            ou = ""
            oa = ""

        anchors = extract_anchor_phrases(ou, max_n=4)
        if not anchors:
            # fallback to case card keywords
            anchors = extract_anchor_phrases(" ".join([str(case_card.get("topic", "")), str(case_card.get("emotion", ""))]), max_n=3)

        max_user_chars = 90
        max_asst_chars = 170 if step_id == 5 else (140 if step_id == 6 else 150)

        payload = {
            "did": d.did,
            "round_index": r,
            "target_step_id": step_id,
            "target_step_name": step_name,
            "src": {
                "orig_user": truncate_zh(ou, 220),
                "orig_assistant": truncate_zh(oa, 220),
                "is_extra_round": bool(is_extra),
            },
            "prev_q": truncate_zh(assistant_prev_q, 80),
            "anchors": anchors,
            "facts": {
                "topic": truncate_zh(str(case_card.get("topic", "")), 30),
                "emotion": truncate_zh(str(case_card.get("emotion", "")), 30),
                "goal": truncate_zh(str(case_card.get("user_goal", "")), 40),
            },
            "recent": compact_recent(rewrite_turns, k=4, max_chars=90),
            "constraints": {
                "max_user_chars": max_user_chars,
                "max_assistant_chars": max_asst_chars,
                "question_allowed": (not must_close),
                "must_close": bool(must_close),
                "close_hint": close_hint if must_close else "",
                "ban_words": BANNED_WORDS[:10],
            },
        }

        out, tkr = call_agent_json(
            client,
            model,
            round_rewriter_system_prompt(),
            payload,
            temperature=temp_round,
            max_tokens=max_tokens_round,
            stage=f"round@{r}",
            token_logger=token_logger,
        )
        tokens.add(tkr)

        # Validate minimally; if broken -> repair once
        def is_round_ok(obj: Dict[str, Any]) -> Tuple[bool, str]:
            if not isinstance(obj, dict):
                return False, "not dict"
            u = obj.get("user")
            a = obj.get("assistant")
            if not isinstance(u, dict) or not isinstance(a, dict):
                return False, "missing user/assistant"
            if u.get("role") != "user":
                return False, "user role"
            if a.get("role") != "assistant":
                return False, "assistant role"
            if int(a.get("step_id", -1)) != step_id:
                return False, "step_id mismatch"
            if str(a.get("step_name")) != step_name:
                return False, "step_name mismatch"
            uc = str(u.get("content") or "").strip()
            ac = str(a.get("content") or "").strip()
            if not uc or not ac:
                return False, "empty content"
            if len(uc) > max_user_chars + 8:
                return False, "user too long"
            if len(ac) > max_asst_chars + 12:
                return False, "assistant too long"
            if any(w in ac for w in BANNED_WORDS[:10]):
                return False, "banned word"
            if must_close:
                if "?" in ac or "？" in ac:
                    return False, "close has question"
                if close_hint not in ac:
                    return False, "missing close_hint"
            else:
                # allow 0-1 question mark
                if len(re.findall(r"[？?]", ac)) > 1:
                    return False, "too many questions"
            return True, "ok"

        ok, reason = is_round_ok(out)
        if not ok:
            repair_payload = {
                "target_step_id": step_id,
                "target_step_name": step_name,
                "bad_output": out,
                "payload": {
                    "src": payload["src"],
                    "prev_q": payload["prev_q"],
                    "anchors": anchors,
                    "recent": payload["recent"],
                    "constraints": payload["constraints"],
                },
            }
            fixed, tkrp = call_agent_json(
                client,
                model,
                round_repair_system_prompt(),
                repair_payload,
                temperature=0.0,
                max_tokens=max_tokens_repair,
                stage=f"repair@{r}",
                token_logger=token_logger,
            )
            tokens.add(tkrp)
            ok2, _ = is_round_ok(fixed)
            if ok2:
                out = fixed

        # Deterministic final enforcement (only for safety)
        uobj = out.get("user", {}) if isinstance(out, dict) else {}
        aobj = out.get("assistant", {}) if isinstance(out, dict) else {}

        user_text = truncate_zh(str(uobj.get("content", "") or "").strip(), max_user_chars)
        asst_text = str(aobj.get("content", "") or "").strip()

        if must_close:
            asst_text = force_close_phrase(asst_text, close_hint=close_hint, max_chars=max_asst_chars)
        else:
            asst_text = truncate_zh(limit_to_one_question(asst_text), max_asst_chars)

        # Track assistant question for next round
        q = str(out.get("assistant_one_key_question") or "").strip() if isinstance(out, dict) else ""
        if not q:
            q = extract_last_question(asst_text)
        assistant_prev_q = truncate_zh(q, 80)

        # Track notes
        notes = out.get("notes") if isinstance(out, dict) else None
        if isinstance(notes, dict):
            cov = notes.get("anchor_coverage")
            if isinstance(cov, list):
                anchor_coverage_per_round.append([str(x) for x in cov if isinstance(x, str)][:6])
            else:
                anchor_coverage_per_round.append(anchors)
            if bool(notes.get("introduced_new_facts", False)):
                introduced_new_facts_any = True
        else:
            anchor_coverage_per_round.append(anchors)

        rewrite_turns.append({"role": "user", "synthetic": bool(is_extra), "content": user_text})
        rewrite_turns.append({
            "role": "assistant",
            "step_id": step_id,
            "step_name": step_name,
            "content": asst_text,
        })

    pack = {
        "dialogue_id": d.did,
        "case_card": case_card,
        "rewrite": rewrite_turns,
        "rewrite_meta": {
            "base_rounds": base_rounds,
            "target_rounds": target_rounds,
            "step_schedule": step_schedule,
            "close_hint": close_hint,
            "close_round_index": target_rounds - 1,
            "introduced_new_facts_any": introduced_new_facts_any,
            "anchor_coverage": anchor_coverage_per_round,
        },
    }
    return pack, tokens


# =========================
# 10) Main pipeline
# =========================

def load_processed_ids(files: List[Path]) -> set:
    """Load dialogue_ids that were already written (success or fail) to support resume."""
    done = set()
    for fp in files:
        if not fp.exists():
            continue
        with fp.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = safe_json_loads(line)
                if isinstance(obj, dict) and "dialogue_id" in obj:
                    done.add(str(obj["dialogue_id"]))
    return done


def load_dashscope_api_key() -> str:
    env_key = (os.getenv("DASHSCOPE_API_KEY") or "").strip()
    if env_key:
        return env_key

    candidates = [
        Path.cwd() / "DASHSCOPE_API_KEY.txt",
        Path(__file__).resolve().parent / "DASHSCOPE_API_KEY.txt",
    ]
    for p in candidates:
        if p.exists():
            key = p.read_text(encoding="utf-8", errors="ignore").strip()
            if key:
                return key

    raise RuntimeError("环境变量 DASHSCOPE_API_KEY 未设置，且 DASHSCOPE_API_KEY.txt 未找到或为空")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--out_dir", type=str, default="data_rewrite_out")
    parser.add_argument("--model", type=str, default="qwen-plus")
    parser.add_argument("--base_url", type=str, default="https://dashscope.aliyuncs.com/compatible-mode/v1")

    parser.add_argument("--min_rounds", type=int, default=8)
    parser.add_argument("--log_tokens", action="store_true")
    parser.add_argument("--max_dialogues", type=int, default=0)
    parser.add_argument("--sleep", type=float, default=0.03)
    parser.add_argument("--dump_original_jsonl", type=int, default=1)

    # token budgets
    parser.add_argument("--max_tokens_case", type=int, default=140)
    parser.add_argument("--max_tokens_planner", type=int, default=180)
    parser.add_argument("--max_tokens_round", type=int, default=320)
    parser.add_argument("--max_tokens_repair", type=int, default=220)

    # temperatures
    parser.add_argument("--temp_planner", type=float, default=0.2)
    parser.add_argument("--temp_round", type=float, default=0.6)

    args = parser.parse_args()

    api_key = load_dashscope_api_key()
    client = OpenAI(api_key=api_key, base_url=args.base_url)

    log_enabled = bool(args.log_tokens)

    def token_logger(stage: str, tk: TokenStats) -> None:
        if not log_enabled:
            return
        print(
            f"[TOKENS] stage={stage} prompt={tk.prompt_tokens} "
            f"completion={tk.completion_tokens} total={tk.total_tokens}"
        )

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)

    out_jsonl = out_dir / "sft_rewritten_roundrewrite.jsonl"
    bad_jsonl = out_dir / "sft_failed_roundrewrite.jsonl"

    done_ids = load_processed_ids([out_jsonl, bad_jsonl])

    files = scan_data_dir(data_dir)
    if not files:
        raise RuntimeError(f"在 {data_dir.resolve()} 下未找到 .json/.jsonl 文件")

    all_dialogues: List[Dialogue] = []
    for fp in files:
        all_dialogues.extend(load_dialogues_from_file(fp))

    uniq: Dict[str, Dialogue] = {}
    for dlg in all_dialogues:
        if dlg.did not in uniq:
            uniq[dlg.did] = dlg
    dialogues = list(uniq.values())

    if args.max_dialogues and args.max_dialogues > 0:
        dialogues = dialogues[: args.max_dialogues]

    if args.dump_original_jsonl:
        dump_original_jsonl(dialogues, out_dir / "original_dialogues.jsonl")

    total = len(dialogues)
    print(f"[INFO] files={len(files)} dialogues={total} done={len(done_ids)} out={out_jsonl.name}")
    print("[INFO] running rewrite (CaseCard + DialoguePlanner + RoundRewriter per round; last round forced close)")

    global_tokens = TokenStats()
    ok_cnt = 0
    fail_cnt = 0

    iterator = dialogues
    if tqdm is not None:
        iterator = tqdm(dialogues, total=total, desc="Rewriting", unit="dlg")

    with out_jsonl.open("a", encoding="utf-8") as fout, bad_jsonl.open("a", encoding="utf-8") as fbad:
        for d in iterator:
            if d.did in done_ids:
                continue

            req_fingerprint = sha256_text(d.did)[:16]

            try:
                obj, tk = rewrite_dialogue(
                    d=d,
                    client=client,
                    model=args.model,
                    min_rounds=max(1, int(args.min_rounds)),
                    token_logger=token_logger,
                    max_tokens_case=int(args.max_tokens_case),
                    max_tokens_planner=int(args.max_tokens_planner),
                    max_tokens_round=int(args.max_tokens_round),
                    max_tokens_repair=int(args.max_tokens_repair),
                    temp_planner=float(args.temp_planner),
                    temp_round=float(args.temp_round),
                )
                global_tokens.add(tk)

                pack = {
                    "dialogue_id": d.did,
                    "fingerprint": req_fingerprint,
                    "meta": d.meta,
                    "case_card": obj.get("case_card", {}),
                    "rewrite": obj.get("rewrite", []),
                    "rewrite_meta": obj.get("rewrite_meta", {}),
                    "token_usage": {
                        "prompt_tokens": tk.prompt_tokens,
                        "completion_tokens": tk.completion_tokens,
                        "total_tokens": tk.total_tokens,
                    },
                }

                ok, reason = validate_pack(pack)
                if not ok:
                    fail_cnt += 1
                    fbad.write(
                        json.dumps(
                            {
                                "dialogue_id": d.did,
                                "fingerprint": req_fingerprint,
                                "reason": reason,
                                "original": [{"role": t.role, "content": t.content} for t in d.turns],
                                "llm_output": pack,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    fbad.flush()
                    done_ids.add(d.did)
                else:
                    fout.write(json.dumps(pack, ensure_ascii=False) + "\n")
                    fout.flush()
                    done_ids.add(d.did)
                    ok_cnt += 1

                if tqdm is not None and hasattr(iterator, "set_postfix"):
                    iterator.set_postfix(
                        ok=ok_cnt,
                        fail=fail_cnt,
                        tokens=global_tokens.total_tokens if global_tokens.total_tokens else "NA",
                    )

            except Exception as e:
                fail_cnt += 1
                fbad.write(
                    json.dumps(
                        {
                            "dialogue_id": d.did,
                            "fingerprint": req_fingerprint,
                            "error": f"{type(e).__name__}: {e}",
                            "original": [{"role": t.role, "content": t.content} for t in d.turns],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                fbad.flush()

                if tqdm is not None and hasattr(iterator, "set_postfix"):
                    iterator.set_postfix(ok=ok_cnt, fail=fail_cnt, tokens=global_tokens.total_tokens or "NA")

            time.sleep(float(args.sleep))

    print("\n[SUMMARY]")
    print(f"  ok={ok_cnt} fail={fail_cnt} output={out_jsonl.resolve()}")
    if global_tokens.total_tokens > 0:
        print(
            "  token_usage:"
            f" prompt={global_tokens.prompt_tokens}"
            f" completion={global_tokens.completion_tokens}"
            f" total={global_tokens.total_tokens}"
        )
        if ok_cnt > 0:
            avg = global_tokens.total_tokens / max(1, ok_cnt)
            print(f"  avg_tokens_per_dialogue≈{avg:.1f}")
    else:
        print("  token_usage: not available (provider response missing usage field).")


if __name__ == "__main__":
    main()
