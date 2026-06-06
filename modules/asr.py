import time
import os
import sys

from groq import Groq

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import GROQ_API_KEY, ASR_MODEL_NAME, ASR_LANGUAGE, TARGET_KEYWORDS


class ArabicASR:

    def __init__(self):
        self.client = Groq(api_key=GROQ_API_KEY)
        self.model_name = ASR_MODEL_NAME

    def transcribe(self, audio_path: str) -> dict:
        print(f"[ASR] Transcribing via Groq API: {audio_path}")
        start = time.time()

        with open(audio_path, "rb") as audio_file:
            transcription = self.client.audio.transcriptions.create(
                file=(os.path.basename(audio_path), audio_file.read()),
                model=self.model_name,
                language=ASR_LANGUAGE,
                response_format="verbose_json",
            )

        elapsed = time.time() - start
        print(f"[ASR] Transcription completed in {elapsed:.1f}s")

        return {
            "text": transcription.text.strip(),
            "segments": getattr(transcription, "segments", []),
            "processing_time": round(elapsed, 2),
            "model": self.model_name,
        }

    def detect_keywords(self, segments: list) -> list:
        """Detect keywords in transcription segments."""
        detected = []
        for seg in segments:
            text = seg.get("text", "").lower()
            for kw in TARGET_KEYWORDS:
                if kw in text:
                    detected.append({
                        "keyword": kw,
                        "timestamp": f"{seg.get('start', 0):.1f}s",
                        "context": text
                    })
        return detected

    def transcribe_with_segments(self, audio_path: str) -> dict:
        result = self.transcribe(audio_path)

        segments = []
        raw_segments = result.get("segments", [])

        if raw_segments:
            for i, seg in enumerate(raw_segments):
                if hasattr(seg, "start"):
                    segments.append({
                        "id": i + 1,
                        "start": seg.start,
                        "end": seg.end,
                        "text": seg.text.strip(),
                    })
                elif isinstance(seg, dict):
                    segments.append({
                        "id": int(i + 1),
                        "start": float(seg.get("start", 0)),
                        "end": float(seg.get("end", 0)),
                        "text": str(seg.get("text", "")).strip(),
                    })

        # Advanced Task: Keyword Spotting
        detected_keywords = self.detect_keywords(segments)

        return {
            "text": result["text"],
            "segments": segments,
            "detected_keywords": detected_keywords,
            "processing_time": result["processing_time"],
        }
