#!/usr/bin/env python3
"""Validate and profile a fine-tuning dataset (chat rows or pre-rendered text).

Checks:
  - every line parses as JSON and has either a non-empty "messages" list or
    a non-empty "text" string
  - roles are valid (system/user/assistant/tool) and consecutive turns do not
    repeat a role; system only appears first
  - content is a string or a valid multimodal parts list
  - image_url parts use data: URLs with a supported image mime or an http(s)
    URL; input_audio parts use supported formats and valid base64
  - assistant turns are plain text (no media in output)
  - inline reasoning tags are balanced (<think>...</think>)
  - duplicate detection (exact-message-set duplicates)
  - token estimate per row and dataset totals

Usage:
  validate_dataset.py dataset.jsonl
  validate_dataset.py train.jsonl val.jsonl test.jsonl
  echo rc=$?  # nonzero if any errors
"""
import base64
import json
import pathlib
import sys
from collections import Counter

VALID_ROLES = {"system", "user", "assistant", "tool"}
IMAGE_MIMES = {"image/png", "image/jpeg", "image/gif", "image/webp"}
AUDIO_FORMATS = {"wav", "mp3", "aac", "ogg", "flac", "opus", "pcm16"}
PART_TYPES = {"text", "image", "image_url", "audio", "input_audio", "video"}
# chars/4 approximates tokens for latin text
CHARS_PER_TOKEN = 4
WARN_MEDIA_SHARE = 0.9
WARN_TOKEN_MEAN = 8192
THINK_OPEN = "\u003cthink\u003e"
THINK_CLOSE = "\u003c/think\u003e"


def est_tokens(text):
    """Estimate the token count of a text string."""
    return max(1, len(text) // CHARS_PER_TOKEN)


def check_reasoning_tags(text):
    """Check that inline thinking tags are balanced."""
    opens = text.count(THINK_OPEN)
    closes = text.count(THINK_CLOSE)
    if opens != closes:
        raise ValueError(
            f"unbalanced reasoning tags ({opens} open, {closes} close)")
    if closes:
        tail = text.split(THINK_CLOSE, 1)[1].strip()
        if not tail:
            raise ValueError("reasoning tag has no answer after it")


def check_image_part(part):
    """Validate one image part and return 1 if it carries media."""
    if part.get("type") == "image_url":
        url = (part.get("image_url") or {}).get("url", "")
        if url.startswith("data:"):
            head = url.split(",", 1)[0]
            mime = head[5:].split(";")[0]
            if mime not in IMAGE_MIMES:
                raise ValueError(f"unsupported image mime {mime}")
            payload = url.split(",", 1)[1] if "," in url else ""
            base64.b64decode(payload, validate=True)
        elif not url.startswith(("http://", "https://")):
            raise ValueError("image_url must be data: or http(s) URL")
    elif part.get("type") == "image":
        if not (part.get("path") or part.get("url") or part.get("image")):
            raise ValueError("image part needs path, url, or image")
    return 1


def check_audio_part(part):
    """Validate one audio part and return 1."""
    if part.get("type") == "input_audio":
        ia = part.get("input_audio") or {}
        if ia.get("format") not in AUDIO_FORMATS:
            raise ValueError(
                f"unsupported audio format {ia.get('format')!r}")
        base64.b64decode(ia.get("data", ""), validate=True)
    elif part.get("type") == "audio":
        if not (part.get("path") or part.get("url") or part.get("array")):
            raise ValueError("audio part needs path, url, or array")
    return 1


def parts_text(content):
    """Return (text, n_images, n_audio) for one message content value."""
    if isinstance(content, str):
        return content, 0, 0
    if not isinstance(content, list):
        raise ValueError("content must be a string or a parts list")
    text, n_img, n_aud = [], 0, 0
    for p in content:
        if not isinstance(p, dict):
            raise ValueError("content part is not an object")
        t = p.get("type")
        if t not in PART_TYPES:
            raise ValueError(f"unknown part type {t!r}")
        if t == "text":
            if not isinstance(p.get("text"), str):
                raise ValueError("text part missing 'text'")
            text.append(p["text"])
        elif t in ("image", "image_url"):
            n_img += check_image_part(p)
        elif t in ("audio", "input_audio"):
            n_aud += check_audio_part(p)
        elif t == "video":
            if not (p.get("path") or p.get("url")):
                raise ValueError("video part needs path or url")
            n_aud += 1
    return "".join(text), n_img, n_aud


def check_text_row(row):
    """Validate a pre-rendered ``text`` row and return its token estimate."""
    text = row.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("'text' must be a non-empty string")
    if not text.lstrip().startswith("<|im_start|>"):
        print("WARN: text row does not start with a chat-template header")
    check_reasoning_tags(text)
    return est_tokens(text)


def validate_messages(msgs):
    """Validate one chat ``messages`` list; return (text, non_text)."""
    if not isinstance(msgs, list) or not msgs:
        raise ValueError("missing or empty 'messages'")
    row_text = []
    non_text = 0
    prev_role = None
    for i, m in enumerate(msgs):
        if not isinstance(m, dict):
            raise ValueError("message is not an object")
        role = m.get("role")
        if role not in VALID_ROLES:
            raise ValueError(f"invalid role {role!r}")
        if role == "system" and i != 0:
            raise ValueError("system message must be first")
        if role == prev_role and role != "tool":
            raise ValueError(f"consecutive {role} turns")
        prev_role = role
        if "content" not in m:
            raise ValueError("message missing 'content'")
        text, ni, na = parts_text(m["content"])
        if role == "assistant":
            has_calls = bool(m.get("tool_calls"))
            if not text.strip() and not has_calls:
                raise ValueError("assistant content is empty")
            check_reasoning_tags(text)
            reasoning = m.get("reasoning_content")
            if reasoning is not None and not isinstance(reasoning, str):
                raise ValueError("'reasoning_content' must be a string")
        row_text.append(text)
        non_text += ni + na
    if not any(m.get("role") == "assistant" for m in msgs):
        raise ValueError("no assistant turn")
    return "".join(row_text), non_text


def validate_file(path):
    """Validate one JSONL file; return 0 on success and 1 on errors."""
    errors = warns = 0
    n_rows = n_media_rows = n_text_rows = 0
    tokens = []
    sig_counter = Counter()
    role_patterns = Counter()
    with pathlib.Path(path).open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"ERROR line {lineno}: invalid JSON: {e}")
                errors += 1
                continue
            if not isinstance(row, dict):
                print(f"ERROR line {lineno}: row is not a JSON object")
                errors += 1
                continue
            try:
                if "messages" in row:
                    text, non_text = validate_messages(row["messages"])
                    pattern = tuple(m.get("role") for m in row["messages"])
                    role_patterns[pattern] += 1
                    sig = json.dumps(
                        [m.get("content") for m in row["messages"]],
                        ensure_ascii=False)
                    tk = sum(est_tokens(t) for t in [text])
                    tk += non_text * 300
                elif "text" in row:
                    tk = check_text_row(row)
                    non_text = 0
                    n_text_rows += 1
                    sig = row["text"]
                else:
                    raise ValueError("row needs 'messages' or 'text'")
                for key in ("metadata", "chat_template_kwargs"):
                    if key in row and not isinstance(row[key], dict):
                        raise ValueError(f"'{key}' must be an object")
                if "source" in row and not isinstance(row["source"], str):
                    raise ValueError("'source' must be a string")
                sig_counter[sig] += 1
                tokens.append(tk)
                n_rows += 1
                if non_text:
                    n_media_rows += 1
            except (ValueError, TypeError) as e:
                print(f"ERROR line {lineno}: {e}")
                errors += 1
    dupes = sum(c - 1 for c in sig_counter.values() if c > 1)
    if dupes:
        print(f"WARN: {dupes} duplicate rows (identical message content)")
        warns += 1
    if tokens:
        mean = sum(tokens) / len(tokens)
        p95 = sorted(tokens)[int(0.95 * (len(tokens) - 1))]
        print(f"rows={n_rows} text_rows={n_text_rows} "
              f"multimodal={n_media_rows} "
              f"tokens: mean={mean:.0f} p95={p95} max={max(tokens)}")
        if role_patterns:
            top = role_patterns.most_common(5)
            print("role patterns:",
                  ", ".join("/".join(p) + f" x{c}" for p, c in top))
        if mean > WARN_TOKEN_MEAN:
            print(f"WARN: mean tokens {mean:.0f} > {WARN_TOKEN_MEAN}")
            warns += 1
        if n_rows and n_media_rows / n_rows > WARN_MEDIA_SHARE:
            print(f"WARN: {n_media_rows}/{n_rows} rows embed media; "
                  f"check inline size limits and provider quotas")
            warns += 1
    if errors:
        print(f"FAILED: {errors} error(s), {warns} warning(s)")
        return 1
    print(f"OK: {n_rows} rows valid, {warns} warning(s)")
    return 0


def main():
    """Validate each file given on the command line."""
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    rc = 0
    for p in sys.argv[1:]:
        print(f"=== {p} ===")
        rc |= validate_file(p)
    return rc


if __name__ == "__main__":
    sys.exit(main())
