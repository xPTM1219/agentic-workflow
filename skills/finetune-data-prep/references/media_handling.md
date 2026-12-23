# Media Handling in Fine-Tuning Datasets

How to get images/audio into training rows. Choose a strategy per row based on file size and target trainer; a dataset may mix strategies across rows but must be consistent enough for the chosen upload path.

## Strategy decision tree

1. **Small media, API-style upload (under ~2 MB per file, few hundred rows max)** -> inline base64 (`build_dataset.py` default). Self-contained JSONL, simplest to validate and version.
2. **Local TRL/HF training (SmolVLM-style datasets)** -> keep media files on disk and store them in separate dataset columns (`images` list of paths/decoded images, `audio` list) with bare `{"type": "image"}` / `{"type": "audio"}` parts in the user turn. Rows stay small; `datasets`/TRL load media lazily.
3. **Larger media or many rows (> ~20 MB total), hosted API** -> file references: keep files on disk/server, reference by URL/path, and follow the provider's media-ingestion path (upload files separately or host at stable HTTPS URLs).
4. **Audio that is large or wrong format** -> transcode first (below), then inline or reference.
5. **Huge corpora** -> generate rows with references and let the training platform stream data (HF `datasets`, cloud storage); never inline gigabytes into JSONL.

## Inline base64 details

- Images: `data:<mime>;base64,<payload>` inside `image_url.url`. Mime must match actual bytes.
- Audio: raw base64 in `input_audio.data`, format declared separately in `input_audio.format`.
- Base64 inflates size ~33%; a 3 MB image becomes ~4 MB of JSON. Watch total JSONL size; many platforms cap uploads (e.g. 512 MB) and per-row request size.
- JSONL with inline media is not diff-friendly; commit the manifest + source media instead, and generate the JSONL with `build_dataset.py`.

## HF/TRL media columns

For local training, keep media out of `messages` content and in dedicated columns:

```json
{"messages": [
   {"role": "user", "content": [
     {"type": "image"},
     {"type": "text", "text": "What is in this image?"}]},
   {"role": "assistant", "content": "A pixel."}],
 "images": ["media/img1.png"]}
```

- Use relative paths for images/audio and ship the directory tree with the dataset; `datasets` can decode paths into image/audio features.
- Keep parts in the same order as media items in the column; one part per media item.
- Do not mix inline `data:` URLs and column references in the same dataset.
- For the SmolVLM text-only-pairs convention (`texts` list of `{user, assistant, source}` plus `images`), convert the text pairs into `messages` with `normalize_dataset.py` or keep the columns if the training script expects them.

## Audio preprocessing

Transcode to the provider's preferred form before inlining. Safe defaults:

- `wav` PCM 16-bit mono, 16-24 kHz sample rate — universally decodable, good for speech models.
- `mp3` 128-192 kbps — smallest universal option when size matters.
- Keep clips under ~60 s unless the target model documents longer support.

With ffmpeg installed:

```bash
# mono 16-bit 16 kHz WAV
ffmpeg -i input.m4a -ac 1 -ar 16000 -c:a pcm_s16le output.wav
# mp3 at 128k
ffmpeg -i input.wav -ac 1 -ar 24000 -b:a 128k output.mp3
```

Batch convert a directory:

```bash
for f in raw/*.m4a; do ffmpeg -i "$f" -ac 1 -ar 16000 -c:a pcm_s16le "wav/$(basename "${f%.m4a}").wav"; done
```

Verify before writing rows: `ffprobe -v error -show_entries stream=codec_name,sample_rate,channels -of default=nw=1 file.wav`

## Image preprocessing

- Prefer PNG or JPEG. Convert exotic formats: `convert input.tiff output.png` (ImageMagick) or PIL.
- Downscale very large images (many models cap at 2048 px or tile internally): `convert in.png -resize 1024x1024 out.png`.
- For OCR-style tasks keep enough resolution that text stays legible; check a sample visually.
- Filter out corrupt/oversized files before building (e.g. drop base64 payloads over ~1 MB per image, as the SmolLM vision scripts do).

## File-reference rows (large media)

Use manifest part types `image_ref` / `audio_ref` to emit reference rows:

```json
{"type": "image_ref", "path": "https://cdn.example.com/img/0001.png"}
{"type": "audio_ref", "path": "s3://bucket/audio/0001.wav", "format": "wav"}
```

`build_dataset.py` copies the reference verbatim into the row. Then, depending on provider:

- **URL-based**: host media at stable HTTPS URLs the training service can fetch.
- **Server-side files**: upload media via the provider's file API, then use the returned file ID as the reference (`audio_ref`, `path: "file-abc123"`).
- **Local training (HF/axolotl)**: keep relative paths and ship the directory tree together with the dataset.

Document in `metadata` (or `source`) where the media lives so the dataset is reproducible.

## Manifest layout conventions

```
dataset/
├── manifest.jsonl        # the input manifest (paths relative to this file)
├── media/
│   ├── images/...
│   └── audio/...
└── out/                  # generated JSONL (gitignore; regenerate from manifest)
```

- Keep media paths relative to the manifest file; `build_dataset.py` resolves them against the manifest's directory.
- Store long transcripts as plain `.txt`/`.srt` next to media, not inside the manifest, and reference them by path in a text part only if tiny — otherwise paste trimmed text into the manifest.
- SRT/VTT transcripts: strip cue numbers/timestamps (e.g. `grep -v -- '--' | grep -v '^[0-9]*$'`) or a few lines of Python before using as text parts.
