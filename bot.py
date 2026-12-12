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
            return json.load(f).get("used_topics", [])
    return []


def save_history(topics):
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump({"used_topics": topics[-100:]}, f, indent=2)


def generate_viral_script(used_topics):
    client = genai.Client(api_key=GEMINI_API_KEY)
    prompt = f"""
You are a master short-form storyteller for YouTube Shorts. Write a script that sounds like a sharp, engaging human creator explaining ONE fascinating story or idea, not a list of random trivia.

1. Review these previously used topics and choose a completely new, specific subject: {used_topics[-30:]}
2. Focus on ONE single story, psychological experiment, historical event, or scientific paradox. Every single sentence must connect directly to the previous sentence to prove one clear point.
3. Structure the 115-to-130-word script into four strict beats:
   - Beat 1 (The Hook, 1 sentence): A bold, specific claim or question that creates immediate curiosity in 2 seconds.
   - Beat 2 (The Setup, 2 sentences): Explain what happened or what people normally assume.
   - Beat 3 (The Twist, 2 sentences): Reveal the unexpected turning point, flaw, or hidden truth using natural transitions like "but," "turns out," or "the problem was."
   - Beat 4 (The Payoff, 1 sentence): Deliver the final takeaway that ties back to the opening hook so the story feels complete and meaningful.
4. Writing style rules:
   - Write in natural spoken English using contractions (don't, didn't, it's, that's).
   - Vary sentence length. Mix short 5-word punchy sentences with normal explanatory sentences.
   - Never use clichés like "Did you know," "In this video," "Imagine this," or "Let's dive in."
   - Do not list disconnected facts. Tell one cohesive mini-story from start to finish.
5. Provide 6 simple 1-to-2-word visual search queries for vertical stock videos that match each beat in chronological order.

Return ONLY valid JSON matching this exact schema:
{{
  "topic": "Short specific topic label",
  "title": "Catchy curiosity title under 50 characters #Shorts",
  "description": "2-sentence summary of the point of the video with 4 relevant hashtags",
  "script": "Full spoken voiceover script without beat labels or stage directions",
  "search_queries": ["query 1", "query 2", "query 3", "query 4", "query 5", "query 6"]
}}
"""
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.9,
        ),
    )
    return json.loads(response.text)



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
    # Get exact audio duration
    probe = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", audio_path
    ]).decode().strip()
    audio_duration = float(probe)
    clip_duration = (audio_duration / len(clip_paths)) + 0.5

    norm_clips = []
    for i, path in enumerate(clip_paths):
        norm_path = f"norm_{i}.mp4"
        # Standardize every clip to 1080x1920, 30fps, trimmed to equal slice
        subprocess.run([
            "ffmpeg", "-y", "-stream_loop", "-1", "-i", path,
            "-t", str(clip_duration),
            "-vf", "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,fps=30,format=yuv420p",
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

    # Combine video, voiceover, and burn bold centered subtitles
    subprocess.run([
        "ffmpeg", "-y", "-i", "merged_video.mp4", "-i", audio_path,
        "-vf", f"ass={ass_path}",
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest", output_video
    ], check=True)


def upload_to_youtube(video_path, title, description):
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
            "tags": ["Shorts", "viral", "facts", "mindblowing"],
            "categoryId": "27"  # Education
        },
        "status": {
            "privacyStatus": "public",
            "selfDeclaredMadeForKids": False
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
    upload_to_youtube("final_short.mp4", data["title"], data["description"])

    used_topics.append(data["topic"])
    save_history(used_topics)


if __name__ == "__main__":
    main()
