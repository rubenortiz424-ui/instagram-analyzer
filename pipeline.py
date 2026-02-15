import asyncio
import base64
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import urlparse

import anthropic
import openai


DOWNLOADS_DIR = Path(__file__).parent / "downloads"
DOWNLOADS_DIR.mkdir(exist_ok=True)

COOKIE_FILE = Path(__file__).parent / "cookies.txt"


def extract_shortcode(url: str) -> str:
    """Extract the post shortcode from an Instagram URL."""
    # Handles /p/CODE/, /reel/CODE/, /reels/CODE/, /tv/CODE/
    match = re.search(r'/(p|reel|reels|tv)/([A-Za-z0-9_-]+)', url)
    if match:
        return match.group(2)
    raise ValueError(f"Could not extract shortcode from URL: {url}")


def clean_url(url: str) -> str:
    """Strip query params and normalize the Instagram URL."""
    parsed = urlparse(url)
    # Keep just scheme + host + path (no query params)
    clean = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
    if not clean.endswith("/"):
        clean += "/"
    return clean


async def analyze_instagram_link(url: str) -> dict:
    """Full pipeline: download → transcribe/analyze → label."""
    url = clean_url(url)

    result = {
        "url": url,
        "caption": "",
        "transcription": "",
        "frame_analyses": [],
        "labeled_content": [],
        "raw_title": "",
        "error": None,
        "warnings": [],
    }

    # Step 1: Download content (video or images)
    try:
        content = await download_content(url)
        result["caption"] = content.get("caption", "")
        result["raw_title"] = content.get("title", "")
    except Exception as e:
        result["error"] = f"Download failed: {e}"
        return result

    content_type = content.get("type", "unknown")

    if content_type == "video":
        video_path = content["video_path"]

        # Step 2: Transcribe audio
        try:
            result["transcription"] = await transcribe_audio(video_path)
        except Exception as e:
            result["warnings"].append(f"Transcription skipped: {e}")
            result["transcription"] = ""

        # Step 3 & 4: Extract frames and analyze with Claude Vision
        frame_paths = []
        try:
            frame_paths = await extract_frames(video_path)
            result["frame_analyses"] = await analyze_frames(frame_paths)
        except Exception as e:
            result["warnings"].append(f"Frame analysis failed: {e}")

        # Cleanup video + frames
        _cleanup_files([video_path, video_path.with_suffix(".info.json")] + frame_paths)

    elif content_type == "images":
        image_paths = content["image_paths"]

        # Analyze images directly with Claude Vision
        try:
            result["frame_analyses"] = await analyze_frames(image_paths)
        except Exception as e:
            result["warnings"].append(f"Image analysis failed: {e}")

        _cleanup_files(image_paths)

    # Step 5: Synthesize and label
    has_data = result["caption"] or result["transcription"] or result["frame_analyses"]
    if has_data:
        try:
            result["labeled_content"] = await label_content(
                caption=result["caption"],
                transcription=result["transcription"],
                frame_analyses=result["frame_analyses"],
                url=url,
            )
        except Exception as e:
            result["warnings"].append(f"Labeling failed: {e}")

    return result


async def download_content(url: str) -> dict:
    """Download content — tries yt-dlp first, falls back to instaloader."""
    # Try yt-dlp first (best for public video reels)
    try:
        return await _download_ytdlp(url)
    except Exception as ytdlp_err:
        pass

    # Fall back to instaloader (handles auth, carousels, images)
    try:
        return await _download_instaloader(url)
    except Exception as insta_err:
        raise RuntimeError(
            f"All download methods failed.\n"
            f"  yt-dlp: {ytdlp_err}\n"
            f"  instaloader: {insta_err}\n"
            f"If the post requires login, run: instaloader --login YOUR_USERNAME "
            f"(one-time setup to save your session)"
        )


async def _download_ytdlp(url: str) -> dict:
    """Download via yt-dlp (best for public video content)."""
    output_template = str(DOWNLOADS_DIR / "%(id)s.%(ext)s")

    cmd = [
        "yt-dlp",
        "--no-playlist",
        "--write-info-json",
        "-o", output_template,
        "--print-json",
    ]

    # Use cookie file if available
    if COOKIE_FILE.exists():
        cmd.extend(["--cookies", str(COOKIE_FILE)])

    cmd.append(url)

    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await proc.communicate()

    if proc.returncode != 0:
        raise RuntimeError(stderr.decode().strip())

    stdout_text = stdout.decode().strip()
    if not stdout_text:
        raise RuntimeError("yt-dlp returned empty output")

    metadata = json.loads(stdout_text)
    video_filename = metadata.get("_filename") or metadata.get("filename")

    if not video_filename:
        video_id = metadata.get("id", "")
        for f in DOWNLOADS_DIR.iterdir():
            if video_id in f.name and f.suffix in (".mp4", ".webm", ".mkv"):
                video_filename = str(f)
                break

    if not video_filename or not Path(video_filename).exists():
        raise RuntimeError("Could not find downloaded video file")

    return {
        "type": "video",
        "video_path": Path(video_filename),
        "caption": metadata.get("description", ""),
        "title": metadata.get("title", ""),
    }


async def _download_instaloader(url: str) -> dict:
    """Download via instaloader (handles auth, carousels, images)."""
    import instaloader

    shortcode = extract_shortcode(url)

    def _do_download():
        L = instaloader.Instaloader(
            dirname_pattern=str(DOWNLOADS_DIR / "{shortcode}"),
            filename_pattern="{shortcode}_{mediaid}",
            download_video_thumbnails=False,
            download_geotags=False,
            download_comments=False,
            save_metadata=False,
            compress_json=False,
        )

        # Try to load a saved session
        ig_user = os.environ.get("INSTAGRAM_USERNAME", "")
        if ig_user:
            try:
                L.load_session_from_file(ig_user)
            except FileNotFoundError:
                ig_pass = os.environ.get("INSTAGRAM_PASSWORD", "")
                if ig_pass:
                    L.login(ig_user, ig_pass)

        post = instaloader.Post.from_shortcode(L.context, shortcode)
        caption = post.caption or ""
        title = f"Post by {post.owner_username}"

        # Download the post
        L.download_post(post, target=shortcode)

        # Find downloaded files
        post_dir = DOWNLOADS_DIR / shortcode
        video_files = list(post_dir.glob("*.mp4"))
        image_files = list(post_dir.glob("*.jpg")) + list(post_dir.glob("*.png"))

        if video_files:
            return {
                "type": "video",
                "video_path": video_files[0],
                "caption": caption,
                "title": title,
            }
        elif image_files:
            return {
                "type": "images",
                "image_paths": sorted(image_files),
                "caption": caption,
                "title": title,
            }
        else:
            raise RuntimeError("No media files found after download")

    return await asyncio.to_thread(_do_download)


async def transcribe_audio(video_path: Path) -> str:
    """Extract audio and transcribe using OpenAI Whisper API."""
    audio_path = video_path.with_suffix(".mp3")

    cmd = [
        "ffmpeg", "-i", str(video_path),
        "-vn", "-acodec", "libmp3lame", "-q:a", "4",
        "-y", str(audio_path),
    ]
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    await proc.communicate()

    if not audio_path.exists() or audio_path.stat().st_size == 0:
        return "(no audio track found)"

    client = openai.OpenAI()

    def _transcribe():
        with open(audio_path, "rb") as f:
            response = client.audio.transcriptions.create(
                model="whisper-1",
                file=f,
                response_format="text",
            )
        return response

    try:
        transcription = await asyncio.to_thread(_transcribe)
    finally:
        audio_path.unlink(missing_ok=True)

    return transcription.strip() if isinstance(transcription, str) else str(transcription).strip()


async def extract_frames(video_path: Path, max_frames: int = 6) -> list[Path]:
    """Extract key frames evenly spaced throughout the video."""
    probe_cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "json",
        str(video_path),
    ]
    proc = await asyncio.create_subprocess_exec(
        *probe_cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, _ = await proc.communicate()
    duration = float(json.loads(stdout.decode())["format"]["duration"])

    if duration <= 0:
        return []

    interval = duration / (max_frames + 1)
    timestamps = [interval * (i + 1) for i in range(max_frames)]

    frame_paths = []
    for i, ts in enumerate(timestamps):
        frame_path = video_path.parent / f"{video_path.stem}_frame_{i:02d}.jpg"
        cmd = [
            "ffmpeg", "-ss", str(ts),
            "-i", str(video_path),
            "-vframes", "1",
            "-q:v", "2",
            "-y", str(frame_path),
        ]
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        await proc.communicate()
        if frame_path.exists():
            frame_paths.append(frame_path)

    return frame_paths


async def analyze_frames(frame_paths: list[Path]) -> list[str]:
    """Analyze frames/images using Claude Vision to read on-screen text."""
    if not frame_paths:
        return []

    client = anthropic.Anthropic()

    content = [
        {"type": "text", "text": (
            "These are images/frames from an Instagram post or reel. "
            "For each image, describe ALL text visible on screen, including: "
            "titles, names, descriptions, lists, captions, watermarks, and any other readable text. "
            "Also describe what is visually shown (movie posters, book covers, products, etc.). "
            "Be thorough — capture every piece of text you can read."
        )}
    ]

    for i, fp in enumerate(frame_paths):
        suffix = fp.suffix.lower()
        media_type = "image/png" if suffix == ".png" else "image/jpeg"
        with open(fp, "rb") as f:
            img_data = base64.b64encode(f.read()).decode()
        content.append({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": media_type,
                "data": img_data,
            },
        })
        content.append({
            "type": "text",
            "text": f"Image {i + 1} of {len(frame_paths)}:",
        })

    def _analyze():
        response = client.messages.create(
            model="claude-sonnet-4-5-20250929",
            max_tokens=4096,
            messages=[{"role": "user", "content": content}],
        )
        return response.content[0].text

    analysis = await asyncio.to_thread(_analyze)
    return [analysis]


async def label_content(
    caption: str,
    transcription: str,
    frame_analyses: list[str],
    url: str,
) -> list[dict]:
    """Use Claude to synthesize all extracted info and produce labeled content items."""
    client = anthropic.Anthropic()

    frame_text = "\n\n".join(frame_analyses) if frame_analyses else "(no frame analysis available)"

    prompt = f"""You are analyzing content from an Instagram post ({url}).

Below is everything extracted from this post across three sources. Your job is to identify ALL distinct content items mentioned (movies, TV shows, books, products, songs, places, recipes, tips, etc.) and return them as a clearly labeled JSON array.

## Source 1: Post Caption
{caption or "(no caption)"}

## Source 2: Audio Transcription
{transcription or "(no audio)"}

## Source 3: Visual Analysis (on-screen text and imagery)
{frame_text}

## Instructions
1. Cross-reference all three sources to find every content item mentioned.
2. For each item, extract:
   - "type": the category (e.g., "Movie", "TV Show", "Book", "Product", "Song", "Restaurant", "Tip", etc.)
   - "name": the title or name
   - "details": any additional info mentioned (year, director, author, description, why it was recommended, etc.)
   - "confidence": "high" if clearly stated/shown, "medium" if inferred, "low" if uncertain
3. Remove duplicates (same item mentioned in multiple sources).
4. Order items in the sequence they appear in the post.

Return ONLY a JSON array. No other text. Example:
[
  {{"type": "Movie", "name": "The Shawshank Redemption", "details": "1994 drama, described as a must-watch", "confidence": "high"}},
  {{"type": "Book", "name": "Atomic Habits", "details": "by James Clear, recommended for productivity", "confidence": "high"}}
]"""

    def _label():
        response = client.messages.create(
            model="claude-sonnet-4-5-20250929",
            max_tokens=4096,
            messages=[{"role": "user", "content": prompt}],
        )
        text = response.content[0].text.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        return json.loads(text)

    items = await asyncio.to_thread(_label)
    return items


def _cleanup_files(paths: list[Path]):
    """Remove temporary files."""
    for p in paths:
        if p and p.exists():
            if p.is_dir():
                import shutil
                shutil.rmtree(p, ignore_errors=True)
            else:
                p.unlink(missing_ok=True)
