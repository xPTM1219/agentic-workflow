#!/usr/bin/env python3
"""Normalize raw dataset rows into canonical chat rows.

Reads JSONL / JSON dataset rows (HF dataset exports, distillation dumps,
Alpaca files, ShareGPT files) and writes canonical chat rows:

    {"messages": [{"role": "system|user|assistant|tool", "content": "..."}],
     "source": "...", "chat_template_kwargs": {...}}

Assistant reasoning is stored inline in the assistant ``content`` as
``<think>...</think>``, the representation used by SmolLM3/Qwen chat
templates and by the SFT mirrors of reasoning-distill datasets.

Usage:
  normalize_dataset.py raw.jsonl -o canonical.jsonl
  normalize_dataset.py raw.jsonl -o canonical.jsonl --from reasoning
  normalize_dataset.py raw.jsonl -o canonical.jsonl --stats
  normalize_dataset.py raw.jsonl -o canonical.jsonl --keep-extra

Layouts (``--from``, default ``auto``):
  chat       HF/OpenAI row: ``messages`` list of {role, content}
  reasoning  raw distillation row: ``system``, ``messages`` (user turns),
             ``thinking``, ``response``
  alpaca     ``instruction`` / ``input`` / ``output`` row
  sharegpt   ``conversations`` list of {from, value}
"""
import argparse
import json
import pathlib
import sys
from collections import Counter

ROLES = {"system", "user", "assistant", "tool"}
THINK_OPEN = "\u003cthink\u003e"
THINK_CLOSE = "\u003c/think\u003e"
# Fields consumed while normalizing; they are not copied as row metadata.
CONSUMED = {
    "messages", "system", "thinking", "response", "instruction", "input",
    "output", "conversations", "prompt",
}
# Top-level columns kept by default when normalizing.
KEEP_DEFAULT = {"source", "chat_template_kwargs", "id", "metadata", "split"}


class RowError(ValueError):
    """A row cannot be normalized."""


def fail(msg):
    """Print an error message and exit with status 1."""
    sys.exit(f"error: {msg}")


def detect_layout(row):
    """Return the source layout name for one row, or None."""
    if not isinstance(row, dict):
        return None
    if isinstance(row.get("messages"), list):
        has_assistant = any(
            isinstance(m, dict) and m.get("role") == "assistant"
            for m in row["messages"]
        )
        if ("thinking" in row or "response" in row) and not has_assistant:
            return "reasoning"
        if row["messages"]:
            return "chat"
    if isinstance(row.get("conversations"), list):
        return "sharegpt"
    if "instruction" in row and "output" in row:
        return "alpaca"
    if "thinking" in row or "response" in row:
        return "reasoning"
    return None


def normalize_content(content):
    """Collapse a text-only parts list to a string; keep multimodal parts."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise RowError("message content must be a string or a parts list")
    parts = []
    for part in content:
        if isinstance(part, str):
            parts.append({"type": "text", "text": part})
        elif isinstance(part, dict):
            parts.append(part)
        else:
            raise RowError("content part must be an object")
    if all(p.get("type") == "text" for p in parts):
        return "".join(str(p.get("text", "")) for p in parts)
    return parts


def assistant_with_thinking(thinking, response):
    """Return assistant content with the reasoning trace inline.

    Uses the ``<think>...</think>`` markup that SmolLM3/Qwen chat templates
    split back into reasoning_content and content.
    """
    thinking = (thinking or "").strip()
    response = (response or "").strip()
    if not response and not thinking:
        raise RowError("empty thinking and response")
    if thinking:
        return f"{THINK_OPEN}\n{thinking}\n{THINK_CLOSE}\n\n{response}"
    return response


def check_messages(msgs):
    """Validate a message list and return a normalized copy."""
    if not isinstance(msgs, list) or not msgs:
        raise RowError("messages must be a non-empty list")
    clean = []
    for m in msgs:
        if not isinstance(m, dict):
            raise RowError("message must be an object")
        role = m.get("role")
        if role not in ROLES:
            raise RowError(f"invalid role {role!r}")
        msg = dict(m)
        msg["content"] = normalize_content(m.get("content"))
        clean.append(msg)
    if not any(m["role"] == "assistant" for m in clean):
        raise RowError("no assistant turn")
    return clean


def normalize_chat(row):
    """Normalize an existing chat row."""
    return {"messages": check_messages(row.get("messages"))}


def normalize_reasoning(row):
    """Normalize a raw distillation row with separate thinking/response."""
    messages = []
    system = row.get("system")
    if isinstance(system, str) and system.strip():
        messages.append({"role": "system", "content": system})
    raw = row.get("messages")
    if isinstance(raw, str):
        raw = [{"role": "user", "content": raw}]
    elif raw is None and isinstance(row.get("prompt"), str):
        raw = [{"role": "user", "content": row["prompt"]}]
    if not isinstance(raw, list) or not raw:
        raise RowError("reasoning row needs messages or prompt")
    for m in raw:
        if not isinstance(m, dict) or m.get("role") not in ROLES:
            raise RowError("reasoning row has an invalid message")
        messages.append(
            {"role": m["role"], "content": normalize_content(m.get("content"))}
        )
    if not any(m["role"] == "assistant" for m in messages):
        content = assistant_with_thinking(row.get("thinking"), row.get("response"))
        messages.append({"role": "assistant", "content": content})
    return {"messages": messages}


def normalize_alpaca(row):
    """Normalize an instruction/input/output row."""
    instruction = row.get("instruction")
    output = row.get("output")
    if not isinstance(instruction, str) or not isinstance(output, str):
        raise RowError("alpaca row needs string instruction and output")
    if not output.strip():
        raise RowError("alpaca row has an empty output")
    user = instruction
    extra = row.get("input")
    if isinstance(extra, str) and extra.strip():
        user = f"{instruction}\n\n{extra}"
    messages = []
    system = row.get("system")
    if isinstance(system, str) and system.strip():
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user})
    messages.append({"role": "assistant", "content": output})
    return {"messages": messages}


def normalize_sharegpt(row):
    """Normalize a ShareGPT conversations row."""
    role_map = {
        "human": "user", "user": "user", "gpt": "assistant",
        "assistant": "assistant", "system": "system", "tool": "tool",
    }
    convs = row.get("conversations")
    if not isinstance(convs, list) or not convs:
        raise RowError("sharegpt row needs a non-empty conversations list")
    messages = []
    for turn in convs:
        if not isinstance(turn, dict):
            raise RowError("sharegpt turn must be an object")
        role = role_map.get(turn.get("from"))
        if role is None:
            raise RowError(f"invalid sharegpt speaker {turn.get('from')!r}")
        messages.append(
            {"role": role, "content": normalize_content(turn.get("value"))}
        )
    return {"messages": check_messages(messages)}


NORMALIZERS = {
    "chat": normalize_chat,
    "reasoning": normalize_reasoning,
    "alpaca": normalize_alpaca,
    "sharegpt": normalize_sharegpt,
}


def copy_extra(row, out, keep_extra):
    """Copy provenance columns onto the normalized row."""
    for key, value in row.items():
        if key in CONSUMED:
            continue
        if key in KEEP_DEFAULT or keep_extra:
            out[key] = value


def default_source(row):
    """Pick a provenance label from the source row."""
    for key in ("source", "source_dataset", "dataset", "repo"):
        value = row.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def load_rows(path):
    """Load rows from a JSONL or JSON array file."""
    path = pathlib.Path(path)
    if path.suffix.lower() == ".parquet":
        fail(
            f"{path}: parquet input; export it to JSONL first "
            f"(e.g. datasets.load_dataset(...).to_json('out.jsonl'))"
        )
    text = path.read_text(encoding="utf-8")
    if text.lstrip().startswith("["):
        data = json.loads(text)
        if not isinstance(data, list):
            fail(f"{path}: top-level JSON value must be an array")
        return data
    rows = []
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as e:
            fail(f"{path}:{lineno}: invalid JSON: {e}")
    return rows


def main():
    """Parse arguments and normalize the whole input file."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input", help="raw rows file (.jsonl or .json array)")
    ap.add_argument("-o", "--output", required=True, help="normalized JSONL")
    ap.add_argument(
        "--from", dest="layout", default="auto",
        choices=["auto", "chat", "reasoning", "alpaca", "sharegpt"],
        help="source layout (default: auto-detect per row)",
    )
    ap.add_argument(
        "--keep-extra", action="store_true",
        help="copy all leftover top-level columns (usage, model, ...)",
    )
    ap.add_argument(
        "--drop-invalid", action="store_true",
        help="skip rows that fail normalization instead of stopping",
    )
    ap.add_argument("--stats", action="store_true",
                    help="print layout and role-pattern counts")
    args = ap.parse_args()

    rows = load_rows(args.input)
    layout_counts = Counter()
    patterns = Counter()
    dropped = 0
    out_rows = []
    for idx, row in enumerate(rows):
        layout = args.layout
        if layout == "auto":
            layout = detect_layout(row)
            if layout is None:
                if args.drop_invalid:
                    dropped += 1
                    print(f"WARN: row {idx}: cannot detect layout; dropped")
                    continue
                fail(f"row {idx}: cannot detect layout (use --from)")
        try:
            out = NORMALIZERS[layout](row)
        except RowError as e:
            if args.drop_invalid:
                dropped += 1
                print(f"WARN: row {idx}: {e}; dropped")
                continue
            fail(f"row {idx}: {e}")
        source = default_source(row)
        if source and "source" not in out:
            out["source"] = source
        copy_extra(row, out, args.keep_extra)
        layout_counts[layout] += 1
        patterns[tuple(m["role"] for m in out["messages"])] += 1
        out_rows.append(out)

    out_path = pathlib.Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(out_rows)} rows -> {out_path}"
          + (f" ({dropped} dropped)" if dropped else ""))
    if args.stats:
        print("layouts:", dict(layout_counts))
        for pattern, count in patterns.most_common(10):
            print(f"  {count:6d}  {'/'.join(pattern)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
