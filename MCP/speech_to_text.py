import os
import requests
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

API_KEY = os.getenv("SARVAM_API_KEY")

if not API_KEY:
    raise ValueError("SARVAM_API_KEY not found in environment variables")


# Step 1: Speech to Text
def speech_to_text(audio_file):
    url = "https://api.sarvam.ai/speech-to-text"
    
    files = {"file": open(audio_file, "rb")}
    headers = {
        "Authorization": f"Bearer {API_KEY}"
    }
    
    response = requests.post(url, files=files, headers=headers)
    data = response.json()
    
    return data.get("text"), data.get("language")


# Step 2: Translate to English
def translate_to_english(text, source_lang):
    if source_lang == "en":
        return text
    
    url = "https://api.sarvam.ai/translate"
    
    payload = {
        "source_language": source_lang,
        "target_language": "en",
        "text": text
    }
    
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }
    
    response = requests.post(url, json=payload, headers=headers)
    data = response.json()
    
    return data.get("translated_text")


# Full Pipeline
def process_audio(audio_file):
    text, lang = speech_to_text(audio_file)
    
    if not text:
        raise Exception("Speech-to-text failed")
    
    final_text = translate_to_english(text, lang)
    
    return {
        "original_text": text,
        "detected_language": lang,
        "english_text": final_text
    }


# Example usage
if __name__ == "__main__":
    result = process_audio("input.ogg")
    print(result)