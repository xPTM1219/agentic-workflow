---
name: finetune-data-prep
description: This skill should be used when preparing, building, normalizing, validating, or splitting LLM supervised fine-tuning (SFT) datasets from raw text, reasoning traces, audio, and/or image sources. Covers the canonical chat rows used by TRL/SmolLM3, OpenAI chat JSONL, pre-rendered chat-template text rows, reasoning/thinking traces, media inlining or references, dataset validation and profiling, and train/val/test splitting. Triggers include requests like "prepare fine-tuning data", "convert this dataset to SFT format", "build a JSONL dataset with images", "format reasoning traces for training", or "validate my training JSONL".
---

# Finetune Data Prep

## Overview

Prepare SFT datasets in the layouts that real training stacks consume:

- **Canonical chat rows** — `{"messages": [{"role": ..., "content": ...}]}` — read by `trl.SFTTrainer` (conversational format), HF `datasets`, SmolLM3's alignment-handbook recipe, and OpenAI fine-tuning JSONL.
- **Pre-rendered text rows** — `{"text": "<|im_start|>system\n...<|im_end|>\n..."}` — read by `SFTTrainer(dataset_text_field="text")` after the tokenizer's chat template has been applied.

The workflow: inspect the raw source schema, normalize rows to canonical chat rows (including reasoning traces), handle media, build/validate/split, then review quality. Keep raw rows reproducible; generate training files from them with the scripts.

## Workflow

1. **Clarify target**: trainer/platform (HF/TRL with SmolLM or another chat template, OpenAI/Azure API, other) and output layout (`messages` chat rows vs pre-rendered `text` rows). Confirm whether assistant reasoning traces are in scope and how the target chat template represents them (see `references/format_spec.md`).
2. **Inspect raw sources**: load a few real rows before writing converters — from JSONL, Parquet, or a HF dataset (datasets-server rows endpoint or `load_dataset(...).to_json(...)`). Record the actual column names, role layout, multi-turn shape, system-prompt handling, reasoning fields, and provenance columns. Do not guess columns from file names.
3. **Normalize to canonical chat rows**: `python scripts/normalize_dataset.py raw.jsonl -o canonical.jsonl --stats`. It auto-detects chat rows, raw reasoning/distillation rows (`system` + user `messages` + `thinking` + `response`), Alpaca, and ShareGPT. Inspect the printed role-pattern counts; drop invalid rows with `--drop-invalid` only after reviewing warnings.
4. **Handle media** (if any) per the decision tree in `references/media_handling.md`: inline base64 for small media in API-style rows, or keep an HF-style `images`/`audio` column with relative paths for local TRL training. Match declared formats to real bytes (`file`/`ffprobe`); transcode audio (ffmpeg, mono 16 kHz WAV) and downscale images first.
5. **Build output**: `python scripts/build_dataset.py manifest.jsonl -o out/dataset.jsonl --validate` for chat rows; add `--format text --template qwen` (or `--tokenizer MODEL_ID` for the exact chat template) for pre-rendered rows. Paths in the manifest resolve relative to the manifest file.
6. **Validate & profile**: read `validate_dataset.py` output; fix all errors (judge warnings case by case). Spot-check at least 10 random rows by hand, rendered.
7. **Split**: `python scripts/split_dataset.py out/dataset.jsonl --outdir out/splits/ --ratios 0.8 0.1 0.1`. Use `--group-by KEY` when rows share a source (same prompt, speaker, document, image series) to prevent leakage, or `--stratify KEY` for class balance.
8. **Quality review**: apply the checklist at the end of `references/quality_guidelines.md` before delivering.

## Canonical chat row

```json
{"messages": [
   {"role": "system", "content": "You are..."},
   {"role": "user", "content": "Write a function that..."},
   {"role": "assistant", "content": "<think>\nreasoning\n</think>\n\nAnswer text"}],
 "source": "my-corpus",
 "chat_template_kwargs": {"enable_thinking": true}}
```

- One row is one full conversation. Multi-turn conversations are multiple `user`/`assistant` pairs in the same `messages` list (as in `m-a-p/Code-Feedback`).
- `content` is a string for text. Array-form parts are only for multimodal user turns (`references/format_spec.md`).
- Roles: `system` (first only), `user`, `assistant`, `tool`. Never invent roles such as `thinking` or `reasoning`.
- Assistant reasoning goes **inside the assistant `content`** as `<think> ... </think> ...`, the markup that SmolLM3/Qwen chat templates split back into reasoning and answer. Do not add a separate `thinking` role or column to the training row.
- Optional top-level columns travel with the row: `source` (provenance label), `chat_template_kwargs` (per-row template switches), `metadata`, `id`, `split`. Training code reads `messages` (and `chat_template_kwargs` when the template uses it); extra columns are ignored by SFTTrainer but useful for tracing.

## Reasoning traces

Raw distillation datasets commonly split reasoning and answer into columns (for example `system`, `messages` with user turns, `thinking`, `response`, plus `stop_reason`/`usage`/`model`). Normalize them into one assistant turn:

```json
{"role": "assistant", "content": "<think>\nreasoning\n</think>\n\nFinal answer"}
```

- `normalize_dataset.py --from reasoning` performs this conversion and drops API metadata (`usage`, `stop_reason`, `model`) unless `--keep-extra` is given.
- Filter rows with `stop_reason != "end_turn"` or empty thinking/response before training; truncated traces teach unfinished answers.
- Template switches differ: SmolLM3 reads `/think` and `/no_think` from the system prompt and `enable_thinking` from template kwargs; Qwen3 reads `enable_thinking`. Put the switch in `chat_template_kwargs` (SmolTalk2 style) and let the chat template render the reasoning-mode header; do not duplicate a full system prompt by hand.
- Match the target model's reasoning markup; `<think> ... </think> ...` is the Qwen/SmolLM3 convention.

## Scripts

All scripts are standalone (stdlib only, Python 3.9+; `transformers` only needed for `--tokenizer`). Run with `python SCRIPT.py`.

- `scripts/normalize_dataset.py raw.jsonl -o canonical.jsonl [--from auto|chat|reasoning|alpaca|sharegpt] [--drop-invalid] [--keep-extra] [--stats]`
  Inspects raw rows and writes canonical chat rows. Auto-detects layout per row; prints layout and role-pattern counts.
- `scripts/build_dataset.py manifest.jsonl -o dataset.jsonl [--format chat|alpaca|text] [--template qwen] [--tokenizer ID] [--split] [--validate]`
  Resolves media parts (inline base64 or references), writes rows. `--format text` renders pre-templated rows (`{"text": ...}`); `--tokenizer` uses the exact HF chat template; `--split` writes `dataset-train/-val/-test.jsonl`; `--format alpaca` exports single-turn text-only rows; `--validate` re-checks output.
- `scripts/validate_dataset.py file1.jsonl [file2.jsonl ...]`
  Validates schema (roles, alternation, part shapes, base64 payloads, supported media formats, balanced reasoning tags), detects duplicates, prints token stats, role patterns, and multimodal share. Exit code 1 on errors. Accepts chat rows and pre-rendered `text` rows.
- `scripts/split_dataset.py dataset.jsonl --outdir dir/ [--ratios 0.8 0.1 0.1] [--seed 42] [--stratify metadata.category | --group-by metadata.doc_id]`
  Deterministic shuffle and split; `--group-by` keeps rows sharing a key in one split; `--stratify` balances a metadata key across splits.

## Reference files — load as needed

- `references/format_spec.md` — canonical chat row, HF/TRL conversational vs pre-rendered `text`, reasoning formats and chat-template switches, OpenAI multimodal part shapes, tool calls, Alpaca export, trainer/provider differences. Load when writing manifests or unsure about schema details.
- `references/real_dataset_examples.md` — concrete schemas of real datasets (`m-a-p/Code-Feedback`, `lordx64/reasoning-distill-claude-opus-4-7-max` and its SFT mirror, SmolTalk2 SFT, SmolLM3 recipes) to copy patterns from. Load when matching a source layout.
- `references/media_handling.md` — inline-vs-reference decision tree, ffmpeg transcode recipes, image resizing, HF `images` column conventions, large-corpus strategies, manifest layout conventions. Load whenever the dataset includes audio or images.
- `references/quality_guidelines.md` — label consistency, reasoning-trace hygiene, data volume, balance, dedup, leakage, split hygiene, delivery checklist. Load before finalizing any dataset.

## Rules of thumb

- Match the row layout to the trainer: TRL `SFTTrainer` reads `messages` (conversational) or `text` (`dataset_text_field`); HF datasets store `messages` plus optional `chat_template_kwargs`/`source`; OpenAI fine-tuning expects the same chat JSONL with string or media-part content. Do not invent custom columns for the model itself.
- Commit raw rows and conversion scripts/manifests, not generated JSONL; regenerate with the scripts (reproducible, diffable).
- Assistant turns are ground truth: complete, correct, one consistent style.
- Validate every generated file; never hand-edit generated JSONL — fix the raw/manifest and regenerate.
- Inline media only in small quantities (few-hundred-row scale, small files); for larger sets use references, HF image columns, or server-side uploads.
- When a trainer or provider rejects the file, re-check a raw row's actual columns, `format` claims vs. real media bytes, and the exact chat template before re-uploading.
