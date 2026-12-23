# Real Dataset and Training-Script Examples

Concrete schemas to copy when preparing SFT data. Check the live dataset card or files before relying on any field list; schemas evolve.

## `m-a-p/Code-Feedback` (chat rows, text-only)

- Source: https://huggingface.co/datasets/m-a-p/Code-Feedback (66,383 rows, Parquet/JSON).
- Columns: `id` (int64), `messages` (list of `{role, content}` with plain string content).
- Roles: `user` and `assistant`; some rows also start with `system`. Rows are multi-turn: one row can hold several `user`/`assistant` pairs.
- Example row shape:

```json
{"id": 1,
 "messages": [
   {"role": "user", "content": "Write a Ruby code to ..."},
   {"role": "assistant", "content": "Here is a Ruby code ..."},
   {"role": "user", "content": "Write a code snippet ..."},
   {"role": "assistant", "content": "Here's a code snippet ..."}]}
```

Use it as the template for plain chat SFT data: `messages` only, no custom columns needed, multi-turn kept in one row.

## `lordx64/reasoning-distill-claude-opus-4-7-max` (raw reasoning rows)

- Source: https://huggingface.co/datasets/lordx64/reasoning-distill-claude-opus-4-7-max (8,124 rows).
- Columns: `source_dataset` (str), `source_idx` (int), `system` (str), `messages` (list of user turns), `thinking` (str), `response` (str), `stop_reason` (str), `usage` (struct), `model` (str).
- The row splits the assistant turn into `thinking` + `response`; `system` is a separate column, not a message. `usage`/`stop_reason`/`model` are API metadata, not training data.
- Normalization (`normalize_dataset.py --from reasoning`):
  1. Prepend `{"role": "system", "content": system}` when `system` is non-empty.
  2. Keep the user turns from `messages`.
  3. Append `{"role": "assistant", "content": "<think>\n" + thinking + "\n</think>\n\n" + response}`.
  4. Drop `usage`, `stop_reason`, `model`; keep `source` from `source_dataset` if wanted.
- Filter before training: `stop_reason == "end_turn"` and non-empty `thinking`/`response` (the published SFT mirror keeps 7,823 of 8,124 rows).

## `lordx64/reasoning-distill-opus-4-7-max-sft` (pre-rendered text rows)

- Source: https://huggingface.co/datasets/lordx64/reasoning-distill-opus-4-7-max-sft
- Single column `text`; each row is a complete Qwen ChatML conversation:

```
<|im_start|>system
You are a helpful AI assistant.<|im_end|>
<|im_start|>user
QUESTION<|im_end|>
<|im_start|>assistant
<think>
THINKING</think>

RESPONSE<|im_end|>
```

- Intended for `trl.SFTTrainer` with `dataset_text_field="text"` and `train_on_responses_only` (loss masked on system/user tokens; assistant tokens including thinking are trained).
- Produced by rendering the canonical `messages` row with the target tokenizer's chat template.

## `HuggingFaceTB/smoltalk2` SFT splits (chat rows + template kwargs)

- Source: https://huggingface.co/datasets/HuggingFaceTB/smoltalk2, config `SFT`.
- Columns: `messages` (list of `{role, content}` strings), `chat_template_kwargs` (struct: `custom_instructions`, `enable_thinking`, `python_tools`, `xml_tools`), `source` (str).
- Think splits (e.g. `multi_turn_reasoning_if_think`) put the reasoning trace inline at the start of the assistant `content` with `<think> ... </think>`. No-think splits have plain assistant answers and `enable_thinking: false`.
- System instructions live in `chat_template_kwargs.custom_instructions` rather than a `system` message when the template generates the header.
- Tool-calling splits (`hermes_function_calling_v1_no_think`, `smolagents_toolcalling_traces_think`) use `assistant` content with `<tool_call>` blocks and `tool` messages with `<tool_response>` blocks.
- Multimodal SmolVLM datasets from the same ecosystem keep `images` (list of decoded images) and `texts` (list of `{user, assistant, source}`) as separate columns; see `vision/data/datasets_processing_scripts/` in the SmolLM repo.

## SmolLM repository training scripts

Local checkout referenced when this skill was updated: `/media/xptm/Gaming/git/smollm`.

- `text/finetuning/train.py` — TRL `SFTTrainer` + PEFT LoRA script. Loads `load_dataset(dataset_name, data_dir=subset, split=split, streaming=...)`, passes `dataset_text_field` (default `content`) and `max_seq_length`; expects the chat template to be applied by the trainer when given conversational data.
- `text/README.md` — SmolLM3 dual-mode reasoning usage: `tokenizer.apply_chat_template(messages, enable_thinking=False)` or system prompt `/no_think`; default is extended thinking.
- `text/finetuning/README.md` — points to the alignment-handbook recipes for SmolLM2/SmolLM3 SFT and DPO; the local script example fine-tunes on plain text (`dataset_text_field="content"`).
- Alignment-handbook SmolLM3 SFT config (`recipes/smollm3/sft/sft.yaml`): `dataset_mixture` with per-dataset `columns: [messages, chat_template_kwargs]` and `weight`; `chat_template` is the SmolLM3 Jinja template from the model repo.
- SmolLM3 model card chat template (`HuggingFaceTB/SmolLM3-3B/chat_template.jinja`): builds the system header (metadata, reasoning mode, custom instructions), renders `system`/`user`/`assistant`/`tool` turns with ChatML markers, and splits inline think tags into reasoning mode. Do not prepend a duplicate system header when this template is used.
- `vision/data/datasets_processing_scripts/` — dataset builders that store images separately from `{user, assistant, source}` text pairs, with prompt templates and deduplication/filters applied before saving HF `datasets` to disk.

## Layout conversion cheat sheet

| Source layout | Detect by | Convert to canonical chat |
|---|---|---|
| HF/OpenAI chat | `messages` with assistant turn | keep rows as-is; collapse text-only parts lists to strings |
| Raw reasoning distill | `thinking`/`response` (+ `system`, user `messages`) | fold into one assistant turn with inline think tags; keep user turns |
| Alpaca | `instruction`, `input`, `output` | `user = instruction` (+ `\n\n` + input), `assistant = output` |
| ShareGPT | `conversations` list of `{from, value}` | map `human`/`gpt`/`system` to `user`/`assistant`/`system` |
| SmolTalk/SmolVLM | `messages` + `images`/`texts` columns | keep media columns; chat `messages` or `texts` pairs |

`normalize_dataset.py` auto-detects these layouts; run it with `--stats` to see the resulting role patterns.
