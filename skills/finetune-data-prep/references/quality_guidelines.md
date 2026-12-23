# Fine-Tuning Dataset Quality Guidelines

What separates a dataset that trains well from one that wastes a run.

## Label quality

- **The assistant turns are the product.** Every `assistant` message should be exactly what the model should produce: correct, complete, consistently formatted.
- Write labels in one consistent style: same tone, casing, punctuation, structure (e.g. always lowercase transcripts; always the same list/JSON style). Inconsistent style teaches the model inconsistency.
- Never leave placeholder text (`TODO`, `...`, empty strings) in assistant turns. The validator flags empty assistant content.
- For transcripts, verify audio-text alignment on a sample; drift (paraphrased or partial transcripts) caps achievable quality.
- Strip PII/secrets from labels before training unless the target task requires them.
- Keep one answer format across the dataset: if you wrap answers in Markdown headings or JSON, do it everywhere.

## Reasoning-trace hygiene

- Keep reasoning and the final answer in the **same assistant turn** as `<think>...</think>` (see `format_spec.md`). Do not train a separate `thinking` role.
- Reasoning traces are labels too: discard traces that are empty, cut off mid-thought, or contradict the answer. Filter distillation rows with `stop_reason != "end_turn"` and empty `thinking`/`response` before normalizing.
- Match the target chat template: check whether the model wants think tags at all (SmolLM3/Qwen3), whether `enable_thinking` is set per row in `chat_template_kwargs`, and whether the template injects its own system header (do not prepend a duplicate).
- In multi-turn rows, every assistant turn that was generated with thinking should carry its reasoning block; don't put a trace only in the final turn if earlier turns had none.
- Keep the thinking block concise and in the same language/format as the answer unless the task requires otherwise.
- Do not strip reasoning content from assistant turns to "clean up" a trace dataset unless building a no-think variant; mark no-think rows consistently (`enable_thinking: false` and no tags).

## Data volume

- Text SFT: meaningful signal starts around 500-1,000 rows; a few thousand good rows usually beats tens of thousands of noisy ones.
- Reasoning SFT: a few thousand high-quality traces with verified final answers can beat larger noisy sets; watch token cost (reasoning traces inflate p95 tokens several-fold).
- Multimodal: same ballpark, but expect slower convergence per row (media tokens are costly).
- Prefer curation over volume: 2,000 clean rows > 20,000 scraped ones.

## Coverage and balance

- Cover the input distribution the deployed model will actually see: domains, phrasings, accents/noise (audio), image conditions, and think/no-think modes if the model supports both.
- Check class balance when rows have categories (use `--stratify` in `split_dataset.py`); heavy skew biases outputs. Downsample abundant classes or upweight rare ones by duplication (note duplication in `metadata`).
- Include some rows near task boundaries (long inputs, unusual-but-valid cases, refusals when appropriate) so the model learns limits.
- Check the role-pattern distribution printed by `validate_dataset.py`; unexpected multi-turn or tool patterns signal converter bugs.

## Deduplication and leakage

- Remove exact duplicates (`validate_dataset.py` reports them).
- Near-duplicates: identical template answers with trivial input variation teach overfitting; sample a variety instead.
- **Test-set leakage**: before splitting, ensure rows derived from the same source (same prompt, speaker, document, image series) do not span train and val/test. Use `split_dataset.py --group-by <key>` (e.g. `metadata.doc_id`, `metadata.source_idx`, `source`) so groups stay together.
- Distillation datasets derived from prompts of another corpus can duplicate prompts across datasets; dedupe on the user prompt before mixing.
- Never tune on the eval set you will report on.

## Sizing and cost

- Long rows dominate training cost and context use. Check the token stats from `validate_dataset.py`; if p95 is far above the mean, trim outliers or split long conversations into multiple rows.
- Reasoning traces push row lengths up sharply (avg ~4k tokens, tails to 32k in published distill sets). Check `max_seq_length` of the training config covers the p95 you keep, and drop rows whose traces were truncated by the generator (`stop_reason == "max_tokens"`).
- System prompts repeated in every row are fine, but keep them short and identical — variation dilutes the instruction. With SmolLM3/Qwen templates, prefer `chat_template_kwargs` over hand-written system headers.
- Media tokens are expensive (an image can cost 500-1,500+ tokens depending on resolution and provider). Downscale images to the resolution the task actually needs.

## Split hygiene

- Shuffle before splitting (`split_dataset.py` does).
- Typical ratios 0.8/0.1/0.1; with small datasets (under 1,000 rows), prefer 0.9/0.05/0.05 or cross-validation-style re-splits so val/test stay meaningful.
- Keep splits deterministic (fixed `--seed`) and record the seed in project notes.
- Keep validation data in the same format as training (chat rows or pre-rendered `text`), so the eval pipeline matches training.

## Validation checklist before delivery

1. `validate_dataset.py` passes with 0 errors on every split file.
2. Spot-check at least 10 random rows rendered (media decoded, text read, template rendered) — automation misses semantic issues.
3. Sample sizes, ratios, and group separation match the plan.
4. Reasoning rows: tags balanced, answer present after `</think>`, truncated rows dropped, template switch consistent.
5. Media format/sample-rate checks pass (`ffprobe`) for a random sample of audio files.
6. No secrets/PII in text; no unintended files in media dirs; provenance (`source`) present for every row.
7. Generation is reproducible: raw rows + scripts + seed are committed; JSONL regenerated by command, not hand-edited.
