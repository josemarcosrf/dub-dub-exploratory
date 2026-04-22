"""Pipeline steps: extract, transcribe, translate, TTS, mux."""

import subprocess
from pathlib import Path

from rich.console import Console

from .config import DEFAULT_TTS_MODEL
from .models import Models, _whisper_compute_type, _whisper_device

console = Console()


def run(cmd):
    subprocess.run(cmd, check=True)


def extract_audio(input_mp4: Path, audio_wav: Path, *, quiet: bool = False) -> None:
    """Extract audio from video using ffmpeg."""
    if not quiet:
        console.print("[bold cyan]\\[Step 1/5\\][/] Extracting audio from video...")
    if audio_wav.exists():
        if not quiet:
            console.print(f"  [dim]🔊 Audio already exists:[/] [green]{audio_wav}[/]")
        return

    if not quiet:
        console.print("  [dim]👂 Extracting audio...[/]")
    run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(input_mp4),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            str(audio_wav),
        ]
    )
    if not quiet:
        console.print(f"  [green]→[/] Saved to [cyan]{audio_wav}[/]")
        console.print()


def transcribe(
    audio_wav: Path,
    asr_model: str,
    device: str,
    *,
    source_lang: str = "uk",
    asr=None,
    transcript_path: Path | None = None,
    quiet: bool = False,
) -> str:
    """Transcribe audio using Whisper ASR model."""
    from faster_whisper import WhisperModel

    if asr is None:
        if not quiet:
            console.print(
                "[bold cyan]\\[Step 2/5\\][/] Loading Whisper ASR model and transcribing..."
            )
        asr_device = _whisper_device(device)
        compute_type = _whisper_compute_type(device)
        asr = WhisperModel(
            asr_model,
            device=asr_device,
            compute_type=compute_type,
            num_workers=8,
        )
    elif not quiet:
        console.print("[bold cyan]\\[Step 2/5\\][/] Transcribing...")
    segments, _ = asr.transcribe(str(audio_wav), language=source_lang, beam_size=5)
    source_text = " ".join(seg.text for seg in segments)
    if transcript_path is not None:
        transcript_path.write_text(source_text, encoding="utf-8")
        if not quiet:
            console.print(f"  [green]→[/] Saved to [cyan]{transcript_path}[/]")
    if not quiet:
        preview = f"{source_text[:200]}{'...' if len(source_text) > 200 else ''}"
        console.print(f"  [green]→[/] Transcribed: [yellow]{preview}[/]")
        console.print()
    return source_text


def translate(
    source_text: str,
    translation_model: str,
    device: str,
    *,
    target_lang: str = "en",
    tokenizer=None,
    translator=None,
    translation_path: Path | None = None,
    quiet: bool = False,
) -> str:
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    from .config import nllb_target_token

    nllb_token = nllb_target_token(target_lang)
    if tokenizer is None or translator is None:
        if not quiet:
            console.print(
                "[bold cyan]\\[Step 3/5\\][/] "
                f"Loading translation model and translating → {target_lang.upper()}..."
            )
        tokenizer = AutoTokenizer.from_pretrained(translation_model)
        translator = AutoModelForSeq2SeqLM.from_pretrained(translation_model).to(device)
    elif not quiet:
        console.print(
            f"[bold cyan]\\[Step 3/5\\][/] Translating → {target_lang.upper()}..."
        )
    inputs = tokenizer(source_text, return_tensors="pt", padding=True).to(device)
    translated_tokens = translator.generate(
        **inputs,
        forced_bos_token_id=tokenizer.convert_tokens_to_ids(nllb_token),
        max_length=1024,
    )
    target_text = tokenizer.batch_decode(translated_tokens, skip_special_tokens=True)[0]
    if translation_path is not None:
        translation_path.write_text(target_text, encoding="utf-8")
        if not quiet:
            console.print(f"  [green]→[/] Saved to [cyan]{translation_path}[/]")
    if not quiet:
        preview = f"{target_text[:200]}{'...' if len(target_text) > 200 else ''}"
        console.print(f"  [green]→[/] Translated: [yellow]{preview}[/]")
        console.print()

    return target_text


def generate_tts(
    target_text: str,
    speaker_wav: Path,
    tts_audio: Path,
    device: str,
    *,
    target_lang: str = "en",
    tts=None,
) -> None:
    from TTS.api import TTS

    # XTTS uses codes like en, es, zh-cn
    tts_lang = "zh-cn" if target_lang in ("zh", "zh-cn") else target_lang

    if tts is None:
        console.print(
            "[bold cyan]\\[Step 4/5\\][/] Loading XTTS and generating dubbed audio (voice cloning)..."
        )
        tts = TTS(model_name=DEFAULT_TTS_MODEL, progress_bar=False).to(device)
    else:
        console.print(
            "[bold cyan]\\[Step 4/5\\][/] Generating dubbed audio (voice cloning)..."
        )
    tts.tts_to_file(
        text=target_text,
        speaker_wav=str(speaker_wav),
        language=tts_lang,
        file_path=str(tts_audio),
    )
    console.print(f"  [green]→[/] Saved to [cyan]{tts_audio}[/]")
    console.print()


def mux_video(input_mp4: Path, tts_audio: Path, output: Path) -> None:
    """Mux dubbed audio into video using ffmpeg."""
    console.print("[bold cyan]\\[Step 5/5\\][/] Muxing dubbed audio into video...")
    run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(input_mp4),
            "-i",
            str(tts_audio),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-shortest",
            str(output),
        ]
    )
    console.print()


def print_config(
    input_mp4,
    workdir,
    output,
    asr_model,
    translation_model,
    device,
    source_lang,
    target_lang,
):
    from rich.table import Table

    table = Table(
        show_header=True, header_style="bold magenta", title="[bold]Config[/]"
    )
    table.add_column("Config", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("Input", str(input_mp4))
    table.add_row("Workdir", str(workdir))
    table.add_row("Output", str(output))
    table.add_row("Source lang", source_lang)
    table.add_row("Target lang", target_lang)
    table.add_row("ASR model", asr_model)
    table.add_row("Translation model", translation_model)
    table.add_row("Device", device)
    console.print(table)
    console.print()


def process_video(
    input_path: Path,
    workdir_path: Path,
    output_path: Path,
    asr_model: str,
    translation_model: str,
    device: str,
    *,
    source_lang: str = "uk",
    target_lang: str = "en",
    models: Models | None = None,
) -> None:
    """Run the full dub pipeline on a single video."""
    stem = input_path.stem
    audio_wav = workdir_path / f"{stem}_audio.wav"
    transcript_path = workdir_path / f"{stem}_transcript.txt"
    translation_path = workdir_path / f"{stem}_translation.txt"
    tts_audio = workdir_path / f"{stem}_dubbed.wav"
    extract_audio(input_path, audio_wav)
    source_text = transcribe(
        audio_wav,
        asr_model,
        device,
        source_lang=source_lang,
        asr=models.asr if models else None,
        transcript_path=transcript_path,
    )
    target_text = translate(
        source_text,
        translation_model,
        device,
        target_lang=target_lang,
        tokenizer=models.tokenizer if models else None,
        translator=models.translator if models else None,
        translation_path=translation_path,
    )
    generate_tts(
        target_text,
        audio_wav,
        tts_audio,
        device,
        target_lang=target_lang,
        tts=models.tts if models else None,
    )
    mux_video(input_path, tts_audio, output_path)
