"""
speech_service.py
=================
Speech-to-text processing using Sarvam AI API.
Supports Hindi, Gujarati, English and other Indian languages.
"""

import os
import base64
import tempfile
from pathlib import Path
from typing import Optional
import requests
from dotenv import load_dotenv

load_dotenv()


class SpeechService:
    """
    Handles speech-to-text conversion and translation using Sarvam AI.

    Features:
    - Speech-to-text for Indian languages (Hindi, Gujarati, etc.)
    - Automatic language detection
    - Translation to English for LLM processing
    """

    # Language codes supported by Sarvam AI
    SUPPORTED_LANGUAGES = {
        'hi': 'Hindi',
        'gu': 'Gujarati',
        'en': 'English',
        'bn': 'Bengali',
        'kn': 'Kannada',
        'ml': 'Malayalam',
        'mr': 'Marathi',
        'pa': 'Punjabi',
        'ta': 'Tamil',
        'te': 'Telugu',
        'ur': 'Urdu',
    }

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("SARVAM_API_KEY")
        if not self.api_key:
            print("Warning: SARVAM_API_KEY not set. Speech features will be disabled.")

        self.stt_url = "https://api.sarvam.ai/speech-to-text"
        self.translate_url = "https://api.sarvam.ai/translate"

    def is_available(self) -> bool:
        """Check if the service is configured and available."""
        return bool(self.api_key)

    def speech_to_text(self, audio_file_path: str) -> dict:
        """
        Transcribe audio file to text with language detection.

        Args:
            audio_file_path: Path to the audio file

        Returns:
            dict with:
                - text: Transcribed text
                - language_code: Detected language code (e.g., 'gu', 'hi', 'en')
                - language_name: Language name in English
        """
        if not self.api_key:
            raise ValueError("SARVAM_API_KEY not configured")

        # Determine MIME type based on file extension
        ext = Path(audio_file_path).suffix.lower()
        mime_types = {
            '.webm': 'audio/webm',
            '.wav': 'audio/wav',
            '.mp3': 'audio/mpeg',
            '.ogg': 'audio/ogg',
            '.m4a': 'audio/mp4',
            '.aac': 'audio/aac',
        }
        mime_type = mime_types.get(ext, 'audio/webm')

        with open(audio_file_path, "rb") as f:
            # Include filename with extension for proper type detection
            filename = f"recording{ext}"
            files = {"file": (filename, f, mime_type)}
            headers = {"Authorization": f"Bearer {self.api_key}"}

            print(f"[Speech API] Sending to Sarvam: file={filename}, mime={mime_type}, size={Path(audio_file_path).stat().st_size} bytes")

            response = requests.post(self.stt_url, files=files, headers=headers, timeout=30)

        if response.status_code != 200:
            print(f"[Speech API] Error: {response.status_code} - {response.text}")
            raise Exception(f"Speech-to-text failed: {response.text}")

        data = response.json()
        print(f"[Speech API] Response: {data}")

        # Sarvam returns 'transcript' or 'text'
        lang_code = data.get("language_code", data.get("language", "en"))
        text = data.get("transcript", data.get("text", ""))

        if not text:
            # Check for alternative response formats
            text = data.get("result", "") or data.get("output", "")

        if not text:
            print(f"[Speech API] Warning: Empty transcription. Full response: {data}")

        return {
            "text": text,
            "language_code": lang_code,
            "language_name": self.SUPPORTED_LANGUAGES.get(lang_code, "Unknown"),
        }

    def translate_text(self, text: str, source_lang: str, target_lang: str = "en") -> str:
        """
        Translate text between languages.

        Args:
            text: Text to translate
            source_lang: Source language code (e.g., 'gu', 'hi')
            target_lang: Target language code (default: 'en' for English)

        Returns:
            Translated text
        """
        if not self.api_key:
            raise ValueError("SARVAM_API_KEY not configured")

        # If source and target are same, return as-is
        if source_lang == target_lang:
            return text

        # If already English and translating to English, return as-is
        if source_lang == "en" and target_lang == "en":
            return text

        # Convert short codes to full codes (gu -> gu-IN)
        lang_code_map = {
            "gu": "gu-IN",
            "hi": "hi-IN",
            "en": "en-IN",
            "bn": "bn-IN",
            "ta": "ta-IN",
            "te": "te-IN",
            "mr": "mr-IN",
            "kn": "kn-IN",
            "ml": "ml-IN",
            "pa": "pa-IN",
        }
        source_code = lang_code_map.get(source_lang, f"{source_lang}-IN")
        target_code = lang_code_map.get(target_lang, f"{target_lang}-IN")

        payload = {
            "input": text,
            "source_language_code": source_code,
            "target_language_code": target_code,
        }

        headers = {
            "api-subscription-key": self.api_key,
            "Content-Type": "application/json"
        }

        print(f"[Translate API] {source_code} -> {target_code}: '{text}'")

        response = requests.post(self.translate_url, json=payload, headers=headers, timeout=30)

        if response.status_code != 200:
            print(f"[Translate API] Failed: {response.status_code} - {response.text[:200]}")
            return text  # Return original text if translation fails

        data = response.json()
        translated = data.get("translated_text") or data.get("output") or data.get("text", text)
        print(f"[Translate API] Result: '{translated}'")
        return translated

    def detect_text_language(self, text: str) -> str:
        """
        Detect the language of text input.

        Uses character analysis to detect Indian languages quickly.
        Returns language code: 'gu' (Gujarati), 'hi' (Hindi), 'en' (English)
        """
        if not text:
            return "en"

        # Count characters from different scripts
        gujarati_chars = sum(1 for c in text if '\u0A80' <= c <= '\u0AFF')
        hindi_chars = sum(1 for c in text if '\u0900' <= c <= '\u097F')
        english_chars = sum(1 for c in text if c.isascii() and c.isalpha())

        total_alpha = gujarati_chars + hindi_chars + english_chars
        if total_alpha == 0:
            return "en"

        # Determine dominant language
        if gujarati_chars > hindi_chars and gujarati_chars > english_chars:
            return "gu"
        elif hindi_chars > gujarati_chars and hindi_chars > english_chars:
            return "hi"
        else:
            return "en"

    def process_audio_file(self, file_path: str) -> dict:
        """
        Full pipeline: transcribe audio and prepare for LLM processing.

        Args:
            file_path: Path to the audio file

        Returns:
            dict with:
                - original_text: Transcribed text (original language)
                - detected_language: Language code (e.g., 'gu', 'hi', 'en')
                - language_name: Language name
                - english_text: English translation (for LLM)
        """
        # Step 1: Speech to text with language detection
        stt_result = self.speech_to_text(file_path)
        original_text = stt_result["text"]
        lang_code = stt_result["language_code"]

        # Normalize language code (gu-IN -> gu, en-IN -> en)
        lang_base = lang_code.split("-")[0] if lang_code else "en"

        # Allow empty transcription - will return friendly message
        if not original_text:
            print(f"[Speech] Empty transcription, language detected: {lang_code}")
            original_text = ""
            english_text = ""
        elif lang_base == "en":
            english_text = original_text
            print(f"[Speech] Already in English: {original_text}")
        else:
            # Step 2: Translate to English if not already in English
            print(f"[Speech] Translating from {lang_base} to English: {original_text}")
            english_text = self.translate_text(original_text, lang_base, "en")
            print(f"[Speech] Translated to: {english_text}")

        return {
            "original_text": original_text,
            "detected_language": lang_base,
            "language_name": stt_result["language_name"],
            "english_text": english_text
        }

    def process_base64_audio(self, base64_data: str, audio_format: str = "webm") -> dict:
        """
        Process base64-encoded audio data.

        Args:
            base64_data: Base64-encoded audio data
            audio_format: Audio format (webm, wav, mp3, etc.)

        Returns:
            Same as process_audio_file
        """
        # Decode base64 to bytes
        try:
            audio_bytes = base64.b64decode(base64_data)
        except Exception as e:
            raise ValueError(f"Invalid base64 data: {e}")

        # Ensure format is supported by Sarvam
        # Map common formats to proper extensions
        format_map = {
            'webm': 'webm',
            'wav': 'wav',
            'mp3': 'mp3',
            'ogg': 'ogg',
            'm4a': 'm4a',
        }
        audio_format = format_map.get(audio_format.lower(), 'webm')

        # Write to temp file with proper extension
        suffix = f".{audio_format}"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix, mode='wb') as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        print(f"[Speech] Processing audio file: {tmp_path} (format: {audio_format}, size: {len(audio_bytes)} bytes)")

        try:
            result = self.process_audio_file(tmp_path)
        finally:
            # Cleanup temp file
            try:
                os.unlink(tmp_path)
            except:
                pass

        return result

    def translate_response(self, text: str, target_lang: str) -> str:
        """
        Translate LLM response to user's language.

        Args:
            text: English response text
            target_lang: Target language code (e.g., 'gu', 'hi')

        Returns:
            Translated text in target language
        """
        if target_lang == "en" or not target_lang:
            return text

        return self.translate_text(text, "en", target_lang)
