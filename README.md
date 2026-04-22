# dubdub

Experimental repo to Dub videos from any language to any language with voice cloning.

## Usage

Defaults: source=Ukrainian (uk), target=English (en). Override with `-s`/`--source-lang` and `-t`/`--target-lang`:

```bash
# Ukrainian → English
uv run python main.py dub video.mp4 -s uk -t en

# Spanish → English (default target)
uv run python main.py dub video.mp4 -s es
```

Supported: uk, ru, es, fr, de, it, pt, pl, zh, ja, ko, ar, hi, nl, tr, cs, hu (ISO 639-1).

## Project structure

```
dubdub/
├── main.py              # Entry point
└── dubdub/
    ├── __init__.py
    ├── compat.py        # MPS/transformers patch
    ├── config.py        # Defaults (models, workdir, etc.)
    ├── models.py        # Models dataclass, load_models, load_asr_only, load_translation_only
    ├── pipeline.py      # extract_audio, transcribe, translate, generate_tts, mux_video, process_video
    └── cli.py           # Click commands and options
```
