import os
import time
import json
import asyncio
import subprocess
import requests
import edge_tts
from faster_whisper import WhisperModel
from google import genai
from google.genai import types
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
PIXABAY_API_KEY = os.environ["PIXABAY_API_KEY"]
YOUTUBE_CLIENT_ID = os.environ["YOUTUBE_CLIENT_ID"]
YOUTUBE_CLIENT_SECRET = os.environ["YOUTUBE_CLIENT_SECRET"]
YOUTUBE_REFRESH_TOKEN = os.environ["YOUTUBE_REFRESH_TOKEN"]

HISTORY_FILE = "history.json"


def load_history():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r") as f:
            return json.load(f)
    return []


def save_history(history):
    with open(HISTORY_FILE, "w") as f:
        json.dump(history, f, indent=2)


def generate_with_fallback(client, prompt, config=None):
    models_to_try = [
        ("gemini-3.8-flash", "LOW"),
        ("gemini-3.8-flash", "LOW"),
        ("gemini-3.5-flash", None),
        ("gemini-3.5-flash-lite", None),
    ]
    last_error = None
    for attempt, (model_name, thinking_lvl) in enumerate(models_to_try, start=1):
        try:
            print(f"Attempt {attempt}: Generating script with {model_name}...")
            attempt_cfg = types.GenerateContentConfig(
                response_mime_type=config.response_mime_type if config else "application/json",
                temperature=config.temperature if config else 1.0,
            )
            if thinking_lvl:
                attempt_cfg.thinking_config = types.ThinkingConfig(thinking_level=thinking_lvl)

            return client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=attempt_cfg,
            )
        except Exception as e:
            print(f"{model_name} failed ({e}). Retrying in 8s...")
            last_error = e
            time.sleep(8)

    raise RuntimeError(f"All Gemini models failed after retries: {last_error}")


def generate_viral_script(used_topics):
    client = genai.Client(api_key=GEMINI_API_KEY)
    prompt = f"""
You are a viral YouTube Shorts creator known for high-retention, fast-paced, curiosity-driven stories and facts.

1. Review these already-used topics and pick a completely fresh, high-retention angle: {used_topics[-40:]}
2. Write a 115-to-130-word script (about 40-45 seconds spoken):
   - Hook (Sentence 1): Start immediately with a pattern-interrupt or shocking premise that stops viewers from scrolling.
   - Body (Sentences 2-5): Deliver fast, punchy, escalating beats with short conversational sentences. No fluff or filler.
   - Loop Ending (Final Sentence): End with a sharp twist or punchline that connects seamlessly back into Sentence 1.
3. Never include stage directions, emojis, or speaker labels inside the script text.
4. Provide 6 simple 1-to-2-word English stock video search queries for visually engaging vertical background clips.

Return ONLY valid JSON matching this schema:
{{
  "topic": "Short 4-word topic summary",
  "title": "Catchy YouTube Shorts title under 50 chars #Shorts",
  "description": "1-sentence hook summary followed by #shorts #facts #storytime",
  "tags": ["shorts", "viral", "facts", "storytime", "interesting"],
  "script": "Full spoken voiceover script",
  "search_queries": ["q1", "q2", "q3", "q4", "q5", "q6"]
}}
"""
    cfg = types.GenerateContentConfig(
        response_mime_type="application/json",
        temperature=1.0,
    )
    response = generate_with_fallback(client, prompt, cfg)
    return json.loads(response.text)


async def generate_voiceover(text, output_audio="voice.mp3"):
    communicate = edge_tts.Communicate(
        text,
        "en-US-BrianMultilingualNeural",
        rate="+10%",
        pitch="+1Hz"
    )
    await communicate.save(output_audio)


def download_pixabay_clips(queries, target_count=6):
    headers = {"User-Agent": "Mozilla/5.0"}
    fallback_queries = ["abstract", "nature", "city night", "space", "ocean", "technology"]
    all_queries = queries + fallback_queries
    clip_paths = []
    used_ids = set()

    for q in all_queries:
        if len(clip_paths) >= target_count:
            break
        url = (
            f"https://pixabay.com/api/videos/?key={PIXABAY_API_KEY}"
            f"&q={requests.utils.quote(q)}&orientation=vertical&per_page=5"
        )
        try:
            res = requests.get(url, headers=headers, timeout=10).json()
            for
