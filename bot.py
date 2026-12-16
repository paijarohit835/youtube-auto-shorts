import os
import json
import time
import asyncio
import subprocess
import requests
import edge_tts
from google import genai
from google.genai import types
from faster_whisper import WhisperModel
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

# Load environment secrets
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
PIXABAY_API_KEY = os.environ["PIXABAY_API_KEY"]
YT_CLIENT_ID = os.environ["YOUTUBE_CLIENT_ID"]
YT_CLIENT_SECRET = os.environ["YOUTUBE_CLIENT_SECRET"]
YT_REFRESH_TOKEN = os.environ["YOUTUBE_REFRESH_TOKEN"]

HISTORY_FILE = "history.json"


def load_history():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, dict):
                return data.get("used_topics", [])
            if isinstance(data, list):
                return data
    return []


def save_history(topics):
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump({"used_topics": topics[-100:]}, f, indent=2)


def generate_viral_script(used_topics):
    client = genai.Client(api_key=GEMINI_API_KEY)
    prompt = f"""
You are a viral YouTube Shorts producer optimizing for 80%+ swipe-through retention and 110% watch-time loops.

1. Review these already covered topics and pick a completely new, specific story or paradox: {used_topics[-30:]}
2. Focus on ONE mind-blowing historical event, psychological experiment, or scientific paradox where every sentence builds toward a surprising payoff.
3. Structure the 105-to-120-word script (38 to 44 seconds spoken) into four strict beats:
   - Beat 1 (0-2s Hook): Start with a shocking contradiction or high-stakes moment. No "Did you know" or greetings.
   - Beat 2 (Setup): Set the scene in 2 short, concrete sentences.
   - Beat 3 (Twist): Reveal the unexpected truth using natural spoken transitions ("turns out," "the catch was," "but here's what happened").
   - Beat 4 (Loop Payoff): End on a sharp realization whose final words flow grammatically straight back into the very first word of Beat 1 when the video replays.
4. Provide 7 simple 1-to-2-word English stock video search queries matching the action beat by beat.
5. Generate 6 topic-specific SEO tags (without # symbols) and 3 hashtags.

Return ONLY valid JSON matching this schema:
{{
  "topic": "Short topic label",
  "title": "High-curiosity title under 45 characters #Shorts",
  "description": "1-sentence hook summary followed by 3 niche hashtags including #Shorts",
  "tags": ["tag1", "tag2", "tag3", "tag4", "tag5", "tag6"],
  "script": "Full spoken script with natural contractions and varied pacing",
  "search_queries": ["q1", "q2", "q3", "q4", "q5", "q6", "q7"]
}}
"""
    models_to_try = [
        ("gemini-3.8-flash", "LOW"),
        ("gemini-3.5-flash", None),
        ("gemini-3.5-flash-lite", None),
        ("gemini-3.5-flash-lite", None),
    ]
    last_error = None
    for attempt, (model_name, thinking_lvl) in enumerate(models_to_try, start=1):
        try:
            print(f"Attempt {attempt}: Calling {model_name}...")
            cfg = types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.95,
            )
            if thinking_lvl:
                cfg.thinking_config = types.ThinkingConfig(thinking_level=thinking_lvl)

            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=cfg,
            )
            return json.loads(response.text)
        except Exception as e:
            print(f"{model_name} failed ({e}). Retrying in 8s...")
            last_error = e
            time.sleep(8)

    raise RuntimeError(f"All Gemini models failed after retries: {last_error}")


async def generate_voiceover(text, output_audio="voice.mp3"):
    # Warm, natural conversational voice with slight pacing boost
    communicate = edge_tts.Communicate(
        text,
        "en-US-AndrewMultilingualNeural",
        rate="+6%",
        pitch="-2Hz"
    )
    await communicate.save(output_audio)


def download_pixabay_clips(queries):
    clip_paths = []
    used_ids = set()

    for idx, q in enumerate(queries):
        url = f"https://pixabay.com/api/videos/?key={PIXABAY_API_KEY}&q={requests.utils.quote(q)}&orientation=vertical&per_page=10"
        res = requests.get(url, timeout=15).json()
        hits = res.get("hits", [])

        # Fallback query if niche keyword returns zero hits
        if not hits:
            fallback_url = f"https://pixabay.com/api/videos/?key={PIXABAY_API_KEY}&q=abstract+dark+background&orientation=vertical&per_page=10"
            hits = requests.get(fallback_url, timeout=15).json().get("hits", [])

        chosen_url = None
        for hit in hits:
            if hit["id"] not in used_ids:
                videos = hit.get("videos", {})
                # Prefer medium/large HD mp4
                video_obj = videos.get("medium") or videos.get("large") or videos.get("small")
                if video_obj and video_obj.get("url"):
                    chosen_url = video_obj["url"]
                    used_ids.add(hit["id"])
                    break

        if chosen_url:
            path = f"raw_{idx}.mp4"
            r = requests.get(chosen_url, timeout=30)
            with open(path, "wb") as f:
                f.write(r.content)
            clip_paths.append(path)

    return clip_paths


def generate_ass_subtitles(audio_path, ass_path="subs.ass"):
    model = WhisperModel("tiny.en", device="cpu", compute_type="int8")
    segments, _ = model.transcribe(audio_path, word_timestamps=True)

    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Viral,Arial,95,&H0000FFFF,&H00FFFFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,6,3,5,60,60,100,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    def fmt_time(t):
        h = int(t // 3600)
        m = int((t % 3600) // 60)
        s = int(t % 60)
        cs = int((t - int(t)) * 100)
        return f"{h}:{m:02d}:{s:02d}.{cs:02d}"

    events = []
    words = []
    for seg in segments:
        if seg.words:
            words.extend(seg.words)

    # Group into fast 2-word punchy captions
    for i in range(0, len(words), 2):
        chunk = words[i:i+2]
        start = fmt_time(chunk[0].start)
        end = fmt_time(chunk[-1].end)
        text = " ".join(w.word.strip().upper() for w in chunk)
        events.append(f"Dialogue: 0,{start},{end},Viral,,0,0,0,,{text}")

    with open(ass_path, "w", encoding="utf-8") as f:
        f.write(header + "\n".join(events))


def assemble_video(clip_paths, audio_path, ass_path, output_video="final_short.mp4"):
    probe = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", audio_path
    ]).decode().strip()
    audio_duration = float(probe)
    clip_duration = (audio_duration / len(clip_paths)) + 0.4

    norm_clips = []
    for i, path in enumerate(clip_paths):
        norm_path = f"norm_{i}.mp4"
        # Scale up slightly and apply a smooth continuous zoom-in motion
        vf_filter = (
            "scale=1200:2134:force_original_aspect_ratio=increase,"
            "crop=1200:2134,"
            "zoompan=z='min(zoom+0.0015,1.12)':d=1:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s=1080x1920:fps=30,"
            "format=yuv420p"
        )
        subprocess.run([
            "ffmpeg", "-y", "-stream_loop", "-1", "-i", path,
            "-t", str(clip_duration),
            "-vf", vf_filter,
            "-an", norm_path
        ], check=True)
        norm_clips.append(norm_path)

    with open("concat.txt", "w") as f:
        for p in norm_clips:
            f.write(f"file '{p}'\n")

    subprocess.run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", "concat.txt",
        "-c", "copy", "merged_video.mp4"
    ], check=True)

    subprocess.run([
        "ffmpeg", "-y", "-i", "merged_video.mp4", "-i", audio_path,
        "-vf", f"ass={ass_path}",
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest", output_video
    ], check=True)


def upload_to_youtube(video_path, title, description, tags):
    creds = Credentials(
        token=None,
        refresh_token=YT_REFRESH_TOKEN,
        token_uri="https://oauth2.googleapis.com/token",
        client_id=YT_CLIENT_ID,
        client_secret=YT_CLIENT_SECRET,
    )
    youtube = build("youtube", "v3", credentials=creds)

    body = {
        "snippet": {
            "title": title[:100],
            "description": description,
            "tags": ["Shorts"] + tags,
            "categoryId": "27"
        },
        "status": {
            "privacyStatus": "public",
            "selfDeclaredMadeForKids": False,
            "containsSyntheticMedia": True
        }
    }

    media = MediaFileUpload(video_path, chunksize=-1, resumable=True, mimetype="video/mp4")
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
    response = request.execute()
    print(f"Uploaded successfully! Video ID: {response['id']}")


def main():
    used_topics = load_history()
    print("Generating viral script...")
    data = generate_viral_script(used_topics)
    print(f"Chosen Topic: {data['topic']} | Title: {data['title']}")

    print("Generating voiceover...")
    asyncio.run(generate_voiceover(data["script"]))

    print("Downloading vertical stock videos...")
    clips = download_pixabay_clips(data["search_queries"])

    print("Generating word-level captions...")
    generate_ass_subtitles("voice.mp3")

    print("Rendering final 1080x1920 Short...")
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
