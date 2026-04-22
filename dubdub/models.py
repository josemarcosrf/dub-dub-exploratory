"""Model loading for ASR, translation, and TTS."""

from dataclasses import dataclass

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from faster_whisper import WhisperModel
from TTS.api import TTS

from .config import DEFAULT_TTS_MODEL


@dataclass
class Models:
    """Pre-loaded models for batch processing."""

    asr: WhisperModel
    tokenizer: AutoTokenizer
    translator: AutoModelForSeq2SeqLM
    tts: TTS


def _whisper_compute_type(device: str) -> str:
    if device == "mps":
        return "int8"
    return "float16" if device == "cuda" else "int8_float16"


def _whisper_device(device: str) -> str:
    return "cpu" if device == "mps" else device


def load_models(
    asr_model: str,
    translation_model: str,
    device: str,
) -> Models:
    """Load all models once for batch processing."""
    from rich.console import Console

    console = Console()

    asr_device = _whisper_device(device)
    compute_type = _whisper_compute_type(device)

    console.print("[bold]Loading models...[/]")

    asr = WhisperModel(
        asr_model,
        device=asr_device,
        compute_type=compute_type,
        num_workers=8,
    )
    console.print("  [dim]✓[/] Whisper ASR")

    tokenizer = AutoTokenizer.from_pretrained(translation_model)
    translator = AutoModelForSeq2SeqLM.from_pretrained(translation_model).to(device)
    console.print("  [dim]✓[/] Translation model")

    tts = TTS(model_name=DEFAULT_TTS_MODEL, progress_bar=False).to(device)
    console.print("  [dim]✓[/] XTTS")
    console.print()
    return Models(asr=asr, tokenizer=tokenizer, translator=translator, tts=tts)


def load_asr_only(asr_model: str, device: str) -> WhisperModel:
    """Load only the ASR model for transcription-only pipeline."""
    asr_device = _whisper_device(device)
    compute_type = _whisper_compute_type(device)
    return WhisperModel(
        asr_model,
        device=asr_device,
        compute_type=compute_type,
        num_workers=8,
    )


def load_translation_only(
    translation_model: str, device: str
) -> tuple[AutoTokenizer, AutoModelForSeq2SeqLM]:
    """Load only translation model for translate-only pipeline."""
    tokenizer = AutoTokenizer.from_pretrained(translation_model)
    translator = AutoModelForSeq2SeqLM.from_pretrained(translation_model).to(device)
    return tokenizer, translator
