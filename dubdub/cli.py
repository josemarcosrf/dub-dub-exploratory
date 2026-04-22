"""Click CLI commands."""

from pathlib import Path

import click
import torch
from rich.console import Console
from tqdm.rich import tqdm

from .config import (
    DEFAULT_ASR_MODEL,
    DEFAULT_DEVICE,
    DEFAULT_SOURCE_LANG,
    DEFAULT_TARGET_LANG,
    DEFAULT_TRANSLATION_MODEL,
    DEFAULT_WORKDIR,
)
from .models import load_asr_only, load_models, load_translation_only
from .pipeline import (
    extract_audio,
    process_video,
    print_config,
    transcribe as transcribe_audio,
    translate as translate_text,
)

console = Console()


def _add_options(*decorators):
    def wrapper(fn):
        for d in reversed(decorators):
            fn = d(fn)
        return fn

    return wrapper


opt_workdir = click.option(
    "--workdir", "-w", default=DEFAULT_WORKDIR, help="Working directory"
)
opt_output_dir = click.option(
    "--output-dir", "-o", default=None, help="Output directory (default: same as input)"
)
opt_skip_existing = click.option(
    "--skip-existing", is_flag=True, help="Skip files that already have output"
)
opt_device = click.option(
    "--device",
    type=click.Choice(["cuda", "mps", "cpu", "auto"]),
    default=DEFAULT_DEVICE,
    help="Device (auto=cuda if available)",
)
opt_asr_model = click.option(
    "--asr-model", default=DEFAULT_ASR_MODEL, help="Whisper ASR model"
)
opt_translation_model = click.option(
    "--translation-model", default=DEFAULT_TRANSLATION_MODEL, help="Translation model"
)
opt_source_lang = click.option(
    "--source-lang",
    "-s",
    default=DEFAULT_SOURCE_LANG,
    help="Source language code (ISO 639-1, e.g. uk, ru, es). Used for ASR.",
)
opt_target_lang = click.option(
    "--target-lang",
    "-t",
    default=DEFAULT_TARGET_LANG,
    help="Target language code (ISO 639-1, e.g. en, es). Used for translation and TTS.",
)


def _resolve_device(device: str) -> str:
    if device == "auto":
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"
    return device


def gather_files(path_or_glob: str, default_pattern: str | None = None) -> list[Path]:
    """Resolve path-or-glob to a list of files.
    - If path is a file -> return that single file.
    - If path is a dir (no glob) -> return all files matching default_pattern in dir.
    - If path is a string-glob pattern -> collect via Path.glob and return sorted list.
    """
    p = Path(path_or_glob)
    if p.is_file():
        return [p]
    if p.is_dir():
        pattern = default_pattern or "*"
        files = sorted(set(f for f in p.glob(pattern) if f.is_file()))
        if not files:
            raise click.ClickException(f"No files matching '{pattern}' in {p}")
        return files
    # Assume glob pattern
    files = sorted(set(f for f in Path(".").glob(path_or_glob) if f.is_file()))
    if not files:
        raise click.ClickException(f"No files matching '{path_or_glob}'")
    return files


def _wav_stem(wav_path: Path) -> str:
    """Stem for transcript output: foo_audio.wav -> foo, bar.wav -> bar."""
    return wav_path.stem.replace("_audio", "")


def _txt_stem(txt_path: Path) -> str:
    """Stem for translation output: foo_transcript.txt -> foo, bar.txt -> bar."""
    return txt_path.stem.replace("_transcript", "")


@click.group()
def cli():
    """Dub videos to any language with voice cloning."""


@cli.command()
@click.argument("path", type=str)
@_add_options(opt_workdir, opt_output_dir, opt_skip_existing)
def extract(path, workdir, output_dir, skip_existing):
    """Extract audio from video(s) to .wav. First step before transcribe."""
    mp4s = gather_files(path, "*.mp4")
    out_dir = Path(output_dir) if output_dir else Path(workdir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for mp4 in tqdm(mp4s, desc="Extracting", unit="file"):
        audio_wav = out_dir / f"{mp4.stem}_audio.wav"
        if skip_existing and audio_wav.exists():
            if len(mp4s) == 1:
                console.print(f"[dim]Skipping (exists):[/] [green]{audio_wav}[/]")
            continue
        extract_audio(mp4, audio_wav, quiet=(len(mp4s) > 1))
        if len(mp4s) == 1:
            console.print(f"[bold green]✓[/] Audio: [cyan]{audio_wav}[/]")


@cli.command()
@click.argument("path", type=str)
@_add_options(
    opt_workdir,
    opt_output_dir,
    opt_asr_model,
    opt_translation_model,
    opt_device,
    opt_source_lang,
    opt_target_lang,
    opt_skip_existing,
)
def dub(
    path,
    workdir,
    output_dir,
    asr_model,
    translation_model,
    device,
    source_lang,
    target_lang,
    skip_existing,
):
    """Dub video file(s) to target language."""
    mp4_files = gather_files(path, "*.mp4")
    workdir_path = Path(workdir)
    output_dir_path = Path(output_dir) if output_dir else None
    if output_dir_path is not None:
        output_dir_path.mkdir(parents=True, exist_ok=True)
    workdir_path.mkdir(parents=True, exist_ok=True)
    device = _resolve_device(device)

    to_process = []
    for fp in mp4_files:
        out = (output_dir_path or fp.parent) / f"{fp.stem}_dubbed.mp4"
        if skip_existing and out.exists():
            if len(mp4_files) == 1:
                console.print(f"[dim]Skipping (exists):[/] [green]{out}[/]")
            continue
        if not skip_existing and out.exists():
            raise click.ClickException(f"Output already exists: {out}")
        to_process.append((fp, out))

    if not to_process:
        if len(mp4_files) > 1:
            console.print("[bold green]All files already dubbed.[/]")
        return

    if len(to_process) == 1:
        input_path, output_path = to_process[0]
        print_config(
            input_path,
            workdir_path,
            output_path,
            asr_model,
            translation_model,
            device,
            source_lang,
            target_lang,
        )
        try:
            process_video(
                input_path,
                workdir_path,
                output_path,
                asr_model,
                translation_model,
                device,
                source_lang=source_lang,
                target_lang=target_lang,
            )
            console.print(f"[bold green]✓ Done![/] Output: [cyan]{output_path}[/]")
            console.print()
        except Exception as e:
            console.print(f"[bold red]✗ Error:[/] [red]{e}[/]")
            raise click.ClickException(str(e)) from e
        return

    console.print(f"[bold]Processing {len(to_process)} video(s)[/]")
    console.print(
        f"  Workdir: [cyan]{workdir_path}[/]  Output: [cyan]{output_dir_path or '(per-file)'}[/]"
    )
    console.print()
    models = load_models(asr_model, translation_model, device)
    errors = []
    for input_path, output_path in tqdm(to_process, desc="Videos", unit="video"):
        try:
            process_video(
                input_path,
                workdir_path,
                output_path,
                asr_model,
                translation_model,
                device,
                source_lang=source_lang,
                target_lang=target_lang,
                models=models,
            )
            console.print(f"  [green]✓[/] {output_path.name}")
        except Exception as e:
            errors.append((input_path.name, str(e)))
            console.print(f"  [red]✗[/] {input_path.name}: {e}")
    if errors:
        console.print()
        console.print(f"[bold red]Failed {len(errors)} file(s):[/]")
        for name, err in errors:
            console.print(f"  [red]{name}[/]: {err}")
        raise click.ClickException("Batch completed with errors")


@cli.command()
@click.argument("path", type=str)
@_add_options(
    opt_output_dir,
    opt_asr_model,
    opt_device,
    opt_source_lang,
    opt_skip_existing,
)
def transcribe(path, output_dir, asr_model, device, source_lang, skip_existing):
    """Transcribe .wav audio to text. Input: wav file(s) or path/glob."""
    wavs = gather_files(path, "*.wav")
    out_dir = Path(output_dir) if output_dir else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
    device = _resolve_device(device)

    to_process = []
    for wav in wavs:
        transcript_path = (out_dir or wav.parent) / f"{_wav_stem(wav)}_transcript.txt"
        if skip_existing and transcript_path.exists():
            if len(wavs) == 1:
                console.print(f"[dim]Skipping (exists):[/] [green]{transcript_path}[/]")
            continue
        to_process.append((wav, transcript_path))

    if not to_process:
        if len(wavs) > 1:
            console.print("[bold green]All files already transcribed.[/]")
        return

    asr = load_asr_only(asr_model, device)
    for audio_wav, transcript_path in tqdm(to_process, desc="Wavs", unit="file"):
        transcribe_audio(
            audio_wav,
            asr_model,
            device,
            source_lang=source_lang,
            asr=asr,
            transcript_path=transcript_path,
            quiet=(len(to_process) > 1),
        )
        if len(to_process) == 1:
            console.print(f"[bold green]✓[/] Transcript: [cyan]{transcript_path}[/]")


@cli.command()
@click.argument("path", type=str)
@_add_options(
    opt_output_dir,
    opt_translation_model,
    opt_device,
    opt_target_lang,
    opt_skip_existing,
)
def translate(path, output_dir, translation_model, device, target_lang, skip_existing):
    """Translate text to target language. Input: .txt file(s) or path/glob."""
    txts = gather_files(path, "*.txt")
    out_dir = Path(output_dir) if output_dir else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
    device = _resolve_device(device)

    to_process = []
    for txt in txts:
        translation_path = (out_dir or txt.parent) / f"{_txt_stem(txt)}_translation.txt"
        if skip_existing and translation_path.exists():
            if len(txts) == 1:
                console.print(
                    f"[dim]Skipping (exists):[/] [green]{translation_path}[/]"
                )
            continue
        to_process.append((txt, translation_path))

    if not to_process:
        if len(txts) > 1:
            console.print("[bold green]All files already translated.[/]")
        return

    tokenizer, translator = load_translation_only(translation_model, device)
    for input_txt, translation_path in tqdm(to_process, desc="Files", unit="file"):
        source_text = input_txt.read_text(encoding="utf-8")
        translate_text(
            source_text,
            translation_model,
            device,
            target_lang=target_lang,
            tokenizer=tokenizer,
            translator=translator,
            translation_path=translation_path,
            quiet=(len(to_process) > 1),
        )
        if len(to_process) == 1:
            console.print(f"[bold green]✓[/] Translation: [cyan]{translation_path}[/]")
