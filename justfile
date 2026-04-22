# Dub videos to any language with voice cloning
# Pipeline: extract (mp4→wav) → transcribe (wav→txt) → translate (txt→txt) → dub (full)
# Use -s/--source-lang and -t/--target-lang (e.g. -s ru -t en for Russian→English)
# Path: file, directory, or glob. Quote globs so the shell doesn't expand them (e.g. "**/*.mp4").

# List available commands (default)
default:
    just --list

# Run the project
run *args:
    uv run python main.py {{args}}

# Format code with ruff
format:
    uv run ruff format .

# Dub video(s). Path: file, dir, or glob (quote globs: just dub "**/*.mp4").
dub path *args:
    uv run python main.py dub "{{path}}" {{args}}

# Extract audio from video(s) to .wav. Path: file, dir, or glob (quote globs: just extract "**/*.mp4").
extract path *args:
    uv run python main.py extract "{{path}}" {{args}}

# Transcribe .wav to text. Path: file, dir, or glob (quote globs). Use -s for source language.
transcribe path *args:
    uv run python main.py transcribe "{{path}}" {{args}}

# Translate .txt to target language. Path: file, dir, or glob (quote globs). Use -t for target (default en).
translate path *args:
    uv run python main.py translate "{{path}}" {{args}}
