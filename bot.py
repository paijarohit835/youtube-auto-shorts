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
        encoded_q = requests.utils.quote(q)
        url = f"https://pixabay.com/api/videos/?key={PIXABAY_API_KEY}&q={encoded_q}&orientation=vertical&per_page=5"
        try:
            res = requests.get(url, headers=headers, timeout=10).json()
            for hit in res.get("hits", []):
                vid_id = hit["id"]
                if vid_id in used_ids:
                    continue
                videos = hit.get("videos", {})
                vid_url = videos.get("small", {}).get("url") or videos.get("medium", {}).get("url")
                if vid_url:
                    path = f"clip_{len(clip_paths)}.mp4"
                    vid_data = requests.get(vid_url, headers=headers, timeout=15).content
                    with open(path, "wb") as f:
                        f.write(vid_data)
                    clip_paths.append(path)
                    used_ids.add(vid_id)
                    break
        except Exception as e:
            print(f"Pixabay query '{q}' skipped: {e}")

    if not clip_paths:
        raise RuntimeError("No background video clips could be downloaded.")
    return clip_paths


def format_ass_time(seconds):
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    cs = int((seconds - int(seconds)) * 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def generate_ass_subtitles(audio_path, ass_path="subs.ass"):
    model = WhisperModel("tiny", device="cpu", compute_type="int8")
    segments, _ = model.transcribe(audio_path, word_timestamps=True)

    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,DejaVu Sans,84,&H0000FFFF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,8,3,5,40,40,40,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header]
    for seg in segments:
        if not seg.words:
            continue
        words = seg.words
        for i in range(0, len(words), 2):
            chunk = words[i:i + 2]
            start = format_ass_time(chunk[0].start)
            end = format_ass_time(chunk[-1].end)
            text = " ".join(w.word.strip().upper() for w in chunk)
            lines.append(f"Dialogue: 0,{start},{end},Default,,0,0,0,,{text}\n")

    with open(ass_path, "w", encoding="utf-8") as f:
        f.writelines(lines)


def assemble_video(clip_paths, audio_path, ass_path, output_video="final_short.mp4"):
    probe_cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", audio_path
    ]
    audio_duration = float(subprocess.check_output(probe_cmd).decode().strip())
    clip_duration = (audio_duration / len(clip_paths)) + 0.3

    norm_clips = []
    vf_filter = "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,fps=30,format=yuv420p"

    for i, path in enumerate(clip_paths):
        norm_path = f"norm_{i}.mp4"
        cmd = [
            "ffmpeg", "-y", "-stream_loop", "-1", "-i", path,
            "-t", str(clip_duration), "-vf", vf_filter,
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23",
            "-an", norm_path
        ]
        subprocess.run(cmd, check=True)
        norm_clips.append(norm_path)

    with open("concat.txt", "w") as f:
        for p in norm_clips:
            f.write(f"file '{p}'\n")

    concat_cmd = [
        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
        "-i", "concat.txt", "-c", "copy", "merged_video.mp4"
    ]
    subprocess.run(concat_cmd, check=True)

    final_cmd = [
        "ffmpeg", "-y", "-i", "merged_video.mp4", "-i", audio_path,
        "-vf", f"ass={ass_path}", "-c:v", "libx264", "-preset", "veryfast",
        "-crf", "23", "-c:a", "aac", "-b:a", "192k", "-shortest", output_video
    ]
    subprocess.run(final_cmd, check=True)


def upload_to_youtube(video_path, title, description, tags):
    creds = Credentials(
        token=None,
        refresh_token=YOUTUBE_REFRESH_TOKEN,
        token_uri="https://oauth2.googleapis.com/token",
        client_id=YOUTUBE_CLIENT_ID,
        client_secret=YOUTUBE_CLIENT_SECRET,
    )
    youtube = build("youtube", "v3", credentials=creds)

    body = {
        "snippet": {
            "title": title[:100],
            "description": description,
            "tags": ["Shorts"] + tags,
            "categoryId": "22"
        },
        "status": {
            "privacyStatus": "public",
            "selfDeclaredMadeForKids": False,
            "containsSyntheticMedia": False
        }
    }

    media = MediaFileUpload(video_path, chunksize=-1, resumable=True, mimetype="video/mp4")
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
    response = request.execute()
    print(f"Uploaded successfully! Video ID: {response['id']}")


def main():
    used_topics = load_history()
    data = generate_viral_script(used_topics)
    print(f"Topic: {data['topic']} | Title: {data['title']}")

    print("Generating voiceover...")
    asyncio.run(generate_voiceover(data["script"]))

    print("Downloading clips...")
    clips = download_pixabay_clips(data["search_queries"])

    print("Generating captions...")
    generate_ass_subtitles("voice.mp3")

    print("Rendering final Short...")
    assemble_video(clips, "voice.mp3", "subs.ass")

    print("Uploading to YouTube...")
    upload_to_youtube(
        "final_short.mp4",
        data["title"],
        data["description"],
        data.get("tags", [])
    )

    used_topics.append(data["topic"])
    save_history(used_topics)


if __name__ == "__main__":
    main()
