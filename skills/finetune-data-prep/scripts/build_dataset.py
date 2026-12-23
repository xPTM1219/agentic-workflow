#!/usr/bin/env python3
"""Build training-ready dataset rows from a manifest (canonical chat rows).

The manifest is a JSONL file where each line describes one training example.
Rows use the canonical chat schema: a ``messages`` list of role/content
objects. Text is inlined as-is; media parts (``image``/``audio`` local paths or
``image_ref``/``audio_ref`` references) are resolved and inlined in the target
format.

Manifest row format:
  {
    "messages": [
      {"role": "system", "content": "..."},
      {"role": "user", "content": [
          {"type": "text", "text": "Transcribe this"},
          {"type": "image", "path": "img/0001.png"},
          {"type": "audio", "path": "audio/0001.wav", "format": "wav"}
      ]},
      {"role": "assistant", "content": "expected reply"}
    ],
    "source": "my-corpus",                 # optional, copied through
    "chat_template_kwargs": {...},          # optional, copied through
    "metadata": {"id": "0001"},            # optional, copied through
    "split": "train"                        # train|val|test, routes rows
  }

Assistant reasoning is inline in the assistant ``content`` as
``<think>...</think>`` (see ``references/format_spec.md``).

Usage:
  build_dataset.py manifest.jsonl -o dataset.jsonl
  build_dataset.py manifest.jsonl -o out/ --split --validate
  build_dataset.py manifest.jsonl -o dataset.jsonl --format alpaca
  build_dataset.py manifest.jsonl -o text.jsonl --format text --template qwen
  build_dataset.py manifest.jsonl -o text.jsonl --format text --tokenizer HuggingFaceTB/SmolLM3-3B
"""
import argparse
import base64
import json
import mimetypes
import pathlib
import sys

AUDIO_FORMATS = {"wav", "mp3", "aac", "ogg", "flac", "opus", "pcm16"}
IMAGE_MIME = {
    ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
    ".gif": "image/gif", ".webp": "image/webp",
}
AUDIO_MIME = {".wav": "wav", ".mp3": "mp3", ".m4a": "aac", ".mp4": "aac",
              ".aac": "aac", ".ogg": "ogg", ".oga": "ogg", ".flac": "flac",
              ".opus": "opus", ".pcm": "pcm16"}
MAX_INLINE_BYTES = 20 * 1024 * 1024
PASSTHROUGH_KEYS = ("source", "chat_template_kwargs", "id", "metadata")
VALID_ROLES = ("system", "user", "assistant", "tool")


def fail(msg):
    """Print an error message and exit with status 1."""
    sys.exit(f"error: {msg}")


def guess_audio_format(path, declared):
    """Resolve the audio format, preferring a declared value."""
    if declared:
        f = declared.lower()
        if f == "wav16":
            return "wav"
        if f in AUDIO_FORMATS:
            return f
        fail(f"row media: unsupported declared audio format '{declared}'")
    fmt = AUDIO_MIME.get(path.suffix.lower())
    if fmt:
        return fmt
    fail(f"row media: cannot infer audio format for {path} (declare 'format')")
    return None


def read_b64(path):
    """Read a media file and return its base64 payload."""
    data = path.read_bytes()
    if len(data) > MAX_INLINE_BYTES:
        fail(f"row media: {path} is {len(data)} bytes; inline limit is "
             f"{MAX_INLINE_BYTES}. Downsample/transcode first or switch the "
             f"row to a file reference.")
    return base64.b64encode(data).decode("ascii")


def convert_content(content, base_dir, row_id, warnings=None):
    """Return (content, warnings) with local media inlined for one message."""
    warnings = [] if warnings is None else warnings
    if isinstance(content, str):
        return content, warnings
    if not isinstance(content, list):
        fail(f"row {row_id}: content must be a string or a list")
    out = []
    for part in content:
        if not isinstance(part, dict):
            fail(f"row {row_id}: content part is not an object")
        ptype = part.get("type")
        if ptype == "text":
            text = part.get("text")
            if not isinstance(text, str):
                fail(f"row {row_id}: text part missing 'text'")
            out.append({"type": "text", "text": text})
        elif ptype == "image":
            rel = part.get("path")
            if not rel:
                fail(f"row {row_id}: image part missing 'path'")
            path = (base_dir / rel)
            if not path.is_file():
                fail(f"row {row_id}: image file not found: {path}")
            mime = IMAGE_MIME.get(path.suffix.lower())
            if not mime:
                mime = mimetypes.types_map.get(path.suffix.lower(), "image/png")
            out.append({"type": "image_url", "image_url": {
                "url": f"data:{mime};base64,{read_b64(path)}"}})
        elif ptype == "audio":
            rel = part.get("path")
            if not rel:
                fail(f"row {row_id}: audio part missing 'path'")
            path = (base_dir / rel)
            if not path.is_file():
                fail(f"row {row_id}: audio file not found: {path}")
            fmt = guess_audio_format(path, part.get("format"))
            ext_fmt = AUDIO_MIME.get(path.suffix.lower())
            if ext_fmt and ext_fmt != fmt:
                warnings.append(
                    f"row {row_id}: declared audio format '{fmt}' does not "
                    f"match extension '{path.suffix}' ({ext_fmt}); verify "
                    f"real bytes with ffprobe")
            out.append({"type": "input_audio", "input_audio": {
                "data": read_b64(path), "format": fmt}})
        elif ptype == "image_ref":
            rel = part.get("path")
            if not rel:
                fail(f"row {row_id}: image_ref part missing 'path'")
            out.append({"type": "image_url", "image_url": {"url": rel}})
        elif ptype == "audio_ref":
            rel = part.get("path")
            if not rel:
                fail(f"row {row_id}: audio_ref part missing 'path'")
            fmt = guess_audio_format(
                pathlib.PurePosixPath(rel), part.get("format"))
            out.append({"type": "input_audio", "input_audio": {
                "data": rel, "format": fmt}})
        else:
            fail(f"row {row_id}: unknown content part type '{ptype}'")
    if all(p.get("type") == "text" for p in out):
        return "".join(p["text"] for p in out), warnings
    return out, warnings


def convert_row(row, base_dir, idx):
    """Convert one manifest row into (output_row, split, warnings)."""
    if not isinstance(row, dict) or "messages" not in row:
        fail(f"row {idx}: missing 'messages'")
    msgs = row["messages"]
    if not isinstance(msgs, list) or not msgs:
        fail(f"row {idx}: 'messages' must be a non-empty list")
    out_msgs = []
    row_warnings = []
    for m in msgs:
        if not isinstance(m, dict):
            fail(f"row {idx}: message must be an object")
        role = m.get("role")
        if role not in VALID_ROLES:
            fail(f"row {idx}: invalid role {role!r}")
        content, warn = convert_content(m.get("content"), base_dir, idx)
        row_warnings.extend(warn)
        if role in ("system", "assistant") and isinstance(content, list):
            only_text = all(p.get("type") == "text" for p in content)
            if not only_text:
                fail(f"row {idx}: {role} messages must be text-only")
            content = "".join(p["text"] for p in content)
        out_msgs.append({"role": role, "content": content})
    if not any(m.get("role") == "assistant" for m in msgs):
        fail(f"row {idx}: no assistant turn (required as training label)")
    out = {"messages": out_msgs}
    for key in PASSTHROUGH_KEYS:
        if row.get(key) is not None:
            out[key] = row[key]
    split = row.get("split") or "train"
    if split not in ("train", "val", "test"):
        fail(f"row {idx}: invalid split {split!r}")
    return out, split, row_warnings


def to_alpaca(rows):
    """Export text-only single-turn rows in Alpaca format."""
    out = []
    for i, r in enumerate(rows):
        msgs = r["messages"]
        system = ""
        if msgs and msgs[0]["role"] == "system":
            if not isinstance(msgs[0]["content"], str):
                fail("alpaca: system content must be text")
            system = msgs[0]["content"]
            msgs = msgs[1:]
        if len(msgs) != 2 or msgs[0]["role"] != "user" \
                or msgs[1]["role"] != "assistant":
            fail(f"alpaca: row {i} requires one user and one assistant message")
        instruction = msgs[0]["content"]
        if isinstance(instruction, list):
            texts = [p["text"] for p in instruction if p.get("type") == "text"]
            medias = [p for p in instruction if p.get("type") != "text"]
            if medias:
                print(f"WARN: alpaca export: skipping row {i} (has media)")
                continue
            instruction = "".join(texts)
        rec = {"instruction": instruction, "output": msgs[1]["content"]}
        if system:
            rec["system"] = system
        if "metadata" in r:
            rec["metadata"] = r["metadata"]
        out.append(rec)
    return out


def render_qwen(messages):
    """Render messages with the Qwen/SmolLM3 ChatML template."""
    if any(not isinstance(m["content"], str) for m in messages):
        return None
    parts = []
    for m in messages:
        role = "user" if m["role"] == "tool" else m["role"]
        content = m["content"]
        if m["role"] == "tool":
            content = f"<tool_response>\n{content}\n</tool_response>"
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    return "".join(parts).rstrip("\n")


def load_tokenizer(name):
    """Load a HF tokenizer for exact chat-template rendering."""
    try:
        from transformers import AutoTokenizer
    except ImportError:
        fail("--tokenizer needs the 'transformers' package "
             "(pip install transformers); or use --template qwen")
    return AutoTokenizer.from_pretrained(name)


def render_with_tokenizer(tokenizer, row):
    """Render messages with the tokenizer chat template."""
    msgs = row["messages"]
    if any(not isinstance(m["content"], str) for m in msgs):
        return None
    kwargs = row.get("chat_template_kwargs") or {}
    return tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=False, **kwargs)


def to_text(rows, template, tokenizer):
    """Export rows pre-rendered as a single ``text`` field per row."""
    tokenizer_obj = load_tokenizer(tokenizer) if tokenizer else None
    out = []
    for i, r in enumerate(rows):
        if tokenizer_obj is not None:
            text = render_with_tokenizer(tokenizer_obj, r)
        else:
            text = render_qwen(r["messages"])
            if template not in (None, "qwen", "chatml"):
                fail(f"unknown --template {template!r}")
        if text is None:
            print(f"WARN: text export: skipping row {i} (multimodal)")
            continue
        rec = {"text": text}
        for key in ("source", "chat_template_kwargs"):
            if key in r:
                rec[key] = r[key]
        out.append(rec)
    return out


def main():
    """Parse arguments, build the dataset, and optionally validate."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("manifest")
    ap.add_argument("-o", "--output", required=True,
                    help="output JSONL file, or directory when --split used")
    ap.add_argument("--format", choices=["chat", "alpaca", "text"],
                    default="chat")
    ap.add_argument("--template", default="qwen",
                    help="built-in chat template for --format text "
                         "(qwen/chatml)")
    ap.add_argument("--tokenizer",
                    help="HF tokenizer id/path for exact chat-template "
                         "rendering with --format text")
    ap.add_argument("--split", action="store_true",
                    help="write dataset-train/-val/-test.jsonl files")
    ap.add_argument("--validate", action="store_true",
                    help="run validation pass after writing")
    args = ap.parse_args()

    manifest_path = pathlib.Path(args.manifest).resolve()
    base_dir = manifest_path.parent
    with manifest_path.open(encoding="utf-8") as f:
        try:
            raw = [json.loads(line) for line in f if line.strip()]
        except json.JSONDecodeError as e:
            fail(f"manifest {manifest_path}: invalid JSON: {e}")

    splits = {"train": [], "val": [], "test": []}
    for i, row in enumerate(raw):
        converted, split, warns = convert_row(row, base_dir, i)
        for w in warns:
            print(f"WARN: {w}")
        splits[split].append(converted)

    def export(rows):
        if args.format == "alpaca":
            return to_alpaca(rows)
        if args.format == "text":
            return to_text(rows, args.template, args.tokenizer)
        return rows

    if args.split:
        outdir = pathlib.Path(args.output)
        outdir.mkdir(parents=True, exist_ok=True)
        for name, rows in splits.items():
            if not rows:
                continue
            rows2 = export(rows)
            p = outdir / f"dataset-{name}.jsonl"
            with p.open("w", encoding="utf-8") as f:
                for r in rows2:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n_media = sum(1 for r in rows for m in r["messages"]
                          if isinstance(m["content"], list))
            print(f"wrote {len(rows2)} rows -> {p} ({n_media} multimodal)")
    else:
        rows = splits["train"] + splits["val"] + splits["test"]
        rows = export(rows)
        p = pathlib.Path(args.output)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"wrote {len(rows)} rows -> {p}")

    if args.validate:
        import validate_dataset
        targets = []
        if args.split:
            targets = [pathlib.Path(args.output) / f"dataset-{n}.jsonl"
                       for n in ("train", "val", "test")]
        else:
            targets = [pathlib.Path(args.output)]
        rc = 0
        for t in targets:
            if t.exists():
                print(f"--- validating {t} ---")
                rc |= validate_dataset.validate_file(t)
        sys.exit(rc)


if __name__ == "__main__":
    main()
