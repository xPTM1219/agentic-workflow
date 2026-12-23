# Fine-Tuning Data Format Reference

Target formats for SFT: canonical chat rows (`messages`) and pre-rendered chat-template text rows (`text`). Both are one JSON object per line (JSONL) or columns of a HF `datasets` table (Parquet/Arrow). The same `messages` shape is accepted by `trl.SFTTrainer`, HF chat templates, SmolLM3 recipes, and the OpenAI fine-tuning API.

## Canonical chat row

```json
{"messages": [
  {"role": "system", "content": "You are a helpful assistant."},
  {"role": "user", "content": "Summarize: <text>"},
  {"role": "assistant", "content": "Summary text"}
],
 "source": "my-corpus",
 "chat_template_kwargs": {"enable_thinking": false}}
```

- `messages` is required, non-empty, and must contain at least one `assistant` turn.
- Roles: `system` (first message only), `user`, `assistant`, `tool`.
- One row is one complete conversation. Multi-turn conversations are multiple `user`/`assistant` pairs in the same `messages` list.
- `content` is a string for text-only rows. Array-form parts are for multimodal user turns (below).
- `assistant` content is the training label; media is not allowed there.
- Optional top-level columns: `source` (provenance string), `chat_template_kwargs` (object passed to the chat template), `id`, `metadata`, `split`. `metadata` is ignored by training; keep anything vital inside `messages`.
- File format: UTF-8 JSONL, one self-contained object per line, `ensure_ascii=False`; no array wrapper, no trailing commas.

## Assistant reasoning (thinking traces)

The standard representation in chat rows is inline reasoning tags inside the assistant `content`:

```json
{"role": "assistant", "content": "<think>\nstep-by-step reasoning\n</think>\n\nFinal answer"}
```

- Qwen3 and SmolLM3 chat templates split `<think>...</think>` back into `reasoning_content` and the visible answer when rendering, and re-insert tags when generating. Keep both parts in the same assistant turn.
- Do not create `thinking` or `reasoning` roles; templates expect only `system`/`user`/`assistant`/`tool`.
- For multi-turn rows, put the reasoning block in every assistant turn that has one, not only the last.
- Raw distillation datasets often keep `thinking`, `response`, and `system` in separate columns. Normalize them into one assistant turn with `normalize_dataset.py --from reasoning`, drop `stop_reason != "end_turn"` / empty traces first.
- Some templates read an explicit `reasoning_content` string on the assistant message instead of parsing tags; check the target tokenizer's `chat_template.jinja` before choosing a representation. Do not add both.
- Template switches:
  - SmolLM3 (`HuggingFaceTB/SmolLM3-3B`): `enable_thinking` kwarg (default true), or `/think` / `/no_think` tokens in the system prompt. The template builds its own system header and metadata block; do not hand-write that header into a `system` message.
  - Qwen3: `enable_thinking` kwarg. Assistant rows that have no reasoning (or no-think rows) render an empty `<think>\n\n</think>\n\n` block automatically.
  - Put the switch in `chat_template_kwargs` per row (`{"enable_thinking": true}`), as SmolTalk2 SFT splits do, rather than baking it into text.

## Pre-rendered text rows

When the trainer uses `dataset_text_field="text"` (or `datasets` has only a `text` column), each row is a full conversation already rendered with the model's chat template:

```json
{"text": "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n2+2?<|im_end|>\n<|im_start|>assistant\n<think>\nadd\n</think>\n\n4<|im_end|>"}
```

- Render with the exact target tokenizer: `build_dataset.py --format text --tokenizer MODEL_ID` (requires `transformers`). `--template qwen` is a built-in ChatML approximation for quick previews only.
- SmolLM3's template inserts a metadata/system header and date; only the tokenizer with its chat template reproduces it exactly.
- `train_on_responses_only` masks user/system tokens; keep the template's assistant markers intact so masking works (for Qwen/SmolLM3 the assistant section starts at `<|im_start|>assistant`).
- Pre-rendered rows cannot carry media parts; use chat rows or an HF `images` column for multimodal data.

## Tool calling

- Follow the target chat template. In Qwen3/SmolLM3 Hermes-style rows: `assistant` content contains `<tool_call>\n{"name": ..., "arguments": ...}\n</tool_call>` blocks, then a `tool` message whose content is wrapped in `<tool_response>...</tool_response>`, then the next `assistant` turn.
- Some templates accept an `assistant.tool_calls` array and render it themselves; check the template before using one form.
- `tool` messages are allowed between assistant turns; consecutive assistant or user turns are otherwise flagged by the validator.

## Multimodal parts

A `user` `content` may be a string or an array of typed parts. Parts supported by the validator and builder:

| Part | Shape | Notes |
|---|---|---|
| text | `{"type": "text", "text": "..."}` | Always allowed |
| image_url | `{"type": "image_url", "image_url": {"url": "..."}}` | `data:` URL or http(s) URL (OpenAI/API style) |
| input_audio | `{"type": "input_audio", "input_audio": {"data": "<base64>", "format": "wav"}}` | Raw base64, no `data:` prefix |
| image | `{"type": "image", "path": "images/0001.png"}` | HF/TRL style; the manifest builder inlines it, or keep an `images` column |
| audio | `{"type": "audio", "path": "audio/0001.wav"}` | HF/TRL style with an `audio` column |

- Inline images use `data:image/png;base64,...`; supported mimes: `image/png`, `image/jpeg`, `image/gif`, `image/webp`.
- Inline audio uses `input_audio.data` raw base64 and `input_audio.format` in `wav`/`mp3`/`aac`/`ogg`/`flac`/`opus`/`pcm16` (`wav` and `mp3` are safest).
- For HF/TRL vision training, conventional datasets keep a separate `images` column (list of decoded images/paths) and put a bare `{"type": "image"}` part in the user turn; `data:` URLs and multi-megabyte rows are for API-style uploads, not local Parquet. See `media_handling.md`.

### Common mistakes

- Wrapping base64 audio in a `data:` URL — audio uses raw base64; only images use `data:` URLs.
- Putting media parts in `assistant` or `system` messages — media only in `user` turns.
- Declaring `format: "mp3"` for WAV bytes — decoders fail on mismatch; verify with `file` or `ffprobe` before writing.
- Single quotes, unescaped newlines, or commas inside JSON strings — serialize with `json.dumps`.
- Rows longer than a platform's max request size — prefer file references or server-side files (see `media_handling.md`).
- Putting a separate `thinking` field or role in a training row where the template expects inline tags.

## Alpaca (secondary export format)

```json
{"instruction": "...", "input": "...", "output": "..."}
```

- Text-only and single-turn; cannot represent media or multi-turn rows. Convert only single-turn text rows.
- `input` may be an empty string; `output` is the label.

## Trainer / provider differences (verify before delivery)

- **HF `datasets` + TRL `SFTTrainer`** (SmolLM3, alignment-handbook): dataset columns `messages` (list of `{role, content}` strings) plus optional `chat_template_kwargs`; trainer applies `tokenizer.apply_chat_template`. SmolLM3 SFT configs in alignment-handbook mix datasets with `columns: [messages, chat_template_kwargs]` and per-source weights.
- **TRL `dataset_text_field="text"`**: pre-rendered rows with a single `text` column; use with `train_on_responses_only` for loss masking.
- **Simple TRL script** (e.g. SmolLM `text/finetuning/train.py`): `dataset_text_field="content"` for plain-text corpora or `messages` for conversational datasets; `streaming=True` for large sets.
- **OpenAI** (`gpt-4o`, `o*` series): chat JSONL as above with string or media-part content; audio requires `wav`/`mp3` in `input_audio`; images via `image_url`. Upload via Files API and attach to a fine-tune job.
- **Azure OpenAI**: same schema; datasets go to Azure Storage/Files; region support for audio fine-tuning varies.
- **vLLM / llama-factory / axolotl**: most accept `messages` in ShareGPT or OpenAI form; convert with `normalize_dataset.py` or `build_dataset.py --format alpaca` for text-only subsets.
- When unsure which exact schema a trainer expects today, read its config/script (dataset columns, `chat_template`, `dataset_text_field`) rather than trusting memory.
