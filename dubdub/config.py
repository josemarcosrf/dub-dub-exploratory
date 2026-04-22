"""Default configuration values."""

DEFAULT_WORKDIR = "./data/work"
DEFAULT_ASR_MODEL = "large"
DEFAULT_TRANSLATION_MODEL = "facebook/nllb-200-distilled-600M"
DEFAULT_TTS_MODEL = "tts_models/multilingual/multi-dataset/xtts_v2"
DEFAULT_DEVICE = "auto"
DEFAULT_SOURCE_LANG = "uk"  # Ukrainian
DEFAULT_TARGET_LANG = "en"  # English

# ISO 639-1 -> NLLB target token (e.g. eng_Latn)
NLLB_LANG_CODES = {
    "en": "eng_Latn",
    "uk": "ukr_Cyrl",
    "ru": "rus_Cyrl",
    "es": "spa_Latn",
    "fr": "fra_Latn",
    "de": "deu_Latn",
    "it": "ita_Latn",
    "pt": "por_Latn",
    "pl": "pol_Latn",
    "zh": "zho_Hans",
    "ja": "jpn_Jpan",
    "ko": "kor_Hang",
    "ar": "arb_Arab",
    "hi": "hin_Deva",
    "nl": "nld_Latn",
    "tr": "tur_Latn",
    "cs": "ces_Latn",
    "hu": "hun_Latn",
}


def nllb_target_token(lang: str) -> str:
    """Convert ISO 639-1 code to NLLB token. Pass through if already NLLB format (e.g. eng_Latn)."""
    if "_" in lang:
        return lang
    return NLLB_LANG_CODES.get(lang.lower(), "eng_Latn")
