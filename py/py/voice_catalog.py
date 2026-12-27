import os
import re
import shutil
import subprocess
import tempfile
from functools import lru_cache
from typing import Optional

import spacy
import torch
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from faster_whisper import WhisperModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

router = APIRouter(prefix="/catalog", tags=["Voice-to-Catalog NLP"])

SUPPORTED_LANGUAGES: dict[str, str] = {
    "hi": "hin_Deva",
    "kn": "kan_Knda",
    "ta": "tam_Taml",
    "te": "tel_Telu",
    "mr": "mar_Deva",
    "bn": "ben_Beng",
    "gu": "guj_Gujr",
    "ml": "mal_Mlym",
}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@lru_cache(maxsize=1)
def _get_whisper_model() -> WhisperModel:
    model_size = os.getenv("WHISPER_MODEL_SIZE", "small")
    compute_type = "float16" if DEVICE == "cuda" else "int8"
    return WhisperModel(model_size, device=DEVICE, compute_type=compute_type)


@lru_cache(maxsize=2)
def _get_indictrans_model(repo_id: str):
    """Load an IndicTrans2 seq2seq checkpoint when Hugging Face access is enabled."""
    tokenizer = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(repo_id, trust_remote_code=True).to(DEVICE)
    model.eval()
    return tokenizer, model


@lru_cache(maxsize=1)
def _get_spacy_nlp():
    try:
        return spacy.load("en_core_web_sm")
    except OSError:
        return spacy.blank("en")


def normalize_audio_ffmpeg(input_path: str, output_path: str) -> None:
    """Convert any phone recording into 16 kHz mono WAV using FFmpeg."""
    if not shutil.which("ffmpeg"):
        raise RuntimeError("FFmpeg binary is not installed on PATH.")
    subprocess.run(
        ["ffmpeg", "-y", "-i", input_path, "-ar", "16000", "-ac", "1", output_path],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )


def transcribe_regional_audio(wav_path: str, lang_code: str) -> str:
    """Transcribe regional speech using faster-whisper."""
    model = _get_whisper_model()
    segments, _ = model.transcribe(wav_path, language=lang_code, beam_size=5)
    return " ".join(seg.text.strip() for seg in segments).strip()


def translate_indictrans2(text: str, src_lang: str, tgt_lang: str) -> str:
    """Translate text via IndicTrans2 (requires IndicTransToolkit pre/post-processing for full tag formatting)."""
    if not text.strip():
        return ""
    repo_id = (
        "ai4bharat/indictrans2-indic-en-1B"
        if tgt_lang == "eng_Latn"
        else "ai4bharat/indictrans2-en-indic-1B"
    )
    tokenizer, model = _get_indictrans_model(repo_id)
    prefixed = f"{src_lang} {tgt_lang} {text}"
    inputs = tokenizer(prefixed, return_tensors="pt", truncation=True, max_length=256).to(DEVICE)
    with torch.no_grad():
        generated = model.generate(**inputs, max_length=256, num_beams=4)
    return tokenizer.batch_decode(generated, skip_special_tokens=True)[0].strip()


def refine_with_quantized_llm(transcript_en: str) -> Optional[dict]:
    """Optional GGUF quantized LLM extraction hook (set QUANTIZED_LLM_PATH to enable)."""
    model_path = os.getenv("QUANTIZED_LLM_PATH")
    if not model_path or not os.path.exists(model_path):
        return None

    from llama_cpp import Llama  # Optional dependency when running local quantized LLM

    llm = Llama(model_path=model_path, n_ctx=1024, verbose=False)
    prompt = (
        "Extract product title, short craft story, material_cost, labor_hours, and 5 SEO tags "
        f"from this artisan description:\n{transcript_en}\n"
    )
    result = llm(prompt, max_tokens=200, temperature=0.2)
    return {"raw_llm_output": result["choices"][0]["text"].strip()}


def extract_catalog_fields(text_en: str, text_hi: str) -> dict:
    """Extract structured title, story, cost, labor hours, and SEO tags via spaCy + regex."""
    nlp = _get_spacy_nlp()
    doc = nlp(text_en)

    cost_match = re.search(r"(?:rs\.?|inr|₹|rupees?)\s*(\d+(?:[.,]\d+)?)", text_en, re.IGNORECASE)
    if not cost_match:
        cost_match = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:rs\.?|inr|rupees?)", text_en, re.IGNORECASE)

    hours_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:hrs?|hours?|ghante)", text_en, re.IGNORECASE)

    keywords: list[str] = []
    for token in doc:
        if token.is_alpha and len(token.text) > 2 and not token.is_stop:
            if getattr(token, "pos_", "") in {"NOUN", "PROPN", ""}:
                word = token.text.lower()
                if word not in keywords:
                    keywords.append(word)

    title_en = " ".join(text_en.split()[:7]).strip(" ,.") or "Handcrafted Artisan Product"
    title_hi = " ".join(text_hi.split()[:7]).strip(" ,.") or "हस्तनिर्मित शिल्प उत्पाद"

    return {
        "title": {"en": title_en, "hi": title_hi},
        "story": {"en": text_en, "hi": text_hi},
        "extracted_material_cost_inr": float(cost_match.group(1).replace(",", "")) if cost_match else None,
        "extracted_labor_hours": float(hours_match.group(1)) if hours_match else None,
        "seo_tags": keywords[:8],
    }


@router.post("/voice")
async def voice_to_catalog(
    audio: UploadFile = File(...),
    language: str = Form("hi"),
):
    if language not in SUPPORTED_LANGUAGES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported language '{language}'. Use one of: {list(SUPPORTED_LANGUAGES.keys())}",
        )

    suffix = os.path.splitext(audio.filename or "note.webm")[1] or ".webm"
    raw_path = ""
    wav_path = ""

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as raw_tmp:
            raw_tmp.write(await audio.read())
            raw_path = raw_tmp.name

        wav_path = f"{raw_path}.wav"
        normalize_audio_ffmpeg(raw_path, wav_path)

        transcript_src = transcribe_regional_audio(wav_path, language)
        indic_code = SUPPORTED_LANGUAGES[language]
        text_en = translate_indictrans2(transcript_src, indic_code, "eng_Latn")
        text_hi = transcript_src if language == "hi" else translate_indictrans2(text_en, "eng_Latn", "hin_Deva")

        fields = extract_catalog_fields(text_en, text_hi)
        llm_notes = refine_with_quantized_llm(text_en)

        return {
            "language": language,
            "device": DEVICE,
            "raw_transcript": transcript_src,
            "catalog": fields,
            "quantized_llm_enrichment": llm_notes,
        }
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        for path in (raw_path, wav_path):
            if path and os.path.exists(path):
                os.remove(path)