#!/usr/bin/env python3
"""
extract_vtt_fast.py
===================
Extracts Hindi (.vtt) captions for all videos in new_videos.json directly
using YouTubeTranscriptApi with robust fallback, rate limiting, and state tracking.
"""

import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

# Force UTF-8 stdout
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

try:
    from youtube_transcript_api import YouTubeTranscriptApi
    from youtube_transcript_api.formatters import WebVTTFormatter
except ImportError:
    raise SystemExit("Please run: pip install youtube-transcript-api")


def process_video(video, output_dir, api, formatter, langs=["hi", "hi-IN", "en"]):
    video_id = video.get("id")
    title = video.get("title", "")
    if not video_id:
        return video_id, "no_id", "No ID"

    out_file = os.path.join(output_dir, f"{video_id}.hi.vtt")
    if os.path.exists(out_file) and os.path.getsize(out_file) > 100:
        return video_id, "cached", title

    try:
        # Pacing
        time.sleep(random.uniform(0.8, 1.8))
        
        # List available transcripts
        transcript_list = api.list(video_id)
        
        target_transcript = None
        
        # 1. Try manual Hindi
        try:
            target_transcript = transcript_list.find_manually_created_transcript(["hi", "hi-IN"])
        except Exception:
            pass
            
        # 2. Try auto-generated Hindi
        if not target_transcript:
            try:
                target_transcript = transcript_list.find_generated_transcript(["hi", "hi-IN"])
            except Exception:
                pass
                
        # 3. If still not found, try any Hindi or English
        if not target_transcript:
            try:
                target_transcript = transcript_list.find_transcript(langs)
            except Exception:
                pass

        if not target_transcript:
            return video_id, "no_transcript", title

        data = target_transcript.fetch()
        if not data:
            return video_id, "empty", title

        vtt_content = formatter.format_transcript(data)
        
        with open(out_file, "w", encoding="utf-8") as f:
            f.write(vtt_content)

        return video_id, "success", f"{title} ({target_transcript.language_code}{'*' if target_transcript.is_generated else ''})"

    except Exception as e:
        return video_id, "error", f"{title} -> {e}"


def main():
    parser = argparse.ArgumentParser(description="Fast VTT caption extractor for YouTube videos.")
    parser.add_argument("input_json", default="new_videos.json", nargs="?", help="Path to input JSON")
    parser.add_argument("-o", "--output-dir", default="new_videos", help="Output directory")
    parser.add_argument("--workers", type=int, default=2, help="Number of worker threads")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.input_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    videos = data.get("videos", data if isinstance(data, list) else [])
    print(f"Loaded {len(videos)} videos from {args.input_json}")

    api = YouTubeTranscriptApi()
    formatter = WebVTTFormatter()

    success_count = 0
    skipped_count = 0
    fail_count = 0
    cached_count = 0

    print(f"Starting extraction using {args.workers} workers into '{args.output_dir}'...\n")

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(process_video, v, args.output_dir, api, formatter): v for v in videos}
        
        for future in as_completed(futures):
            vid, status, msg = future.result()
            if status == "success":
                success_count += 1
                print(f"[OK] {vid} : {msg}", flush=True)
            elif status == "cached":
                cached_count += 1
                print(f"[CACHED] {vid} : {msg}", flush=True)
            elif status == "no_transcript":
                skipped_count += 1
                print(f"[NO-CAPTION] {vid} : {msg}", flush=True)
            else:
                fail_count += 1
                print(f"[ERROR] {vid} : {msg}", flush=True)

    print(f"\n==========================================", flush=True)
    print(f"Extraction Summary:", flush=True)
    print(f"  Successfully extracted: {success_count}", flush=True)
    print(f"  Already cached:        {cached_count}", flush=True)
    print(f"  No captions on YT:     {skipped_count}", flush=True)
    print(f"  Failed with errors:    {fail_count}", flush=True)
    print(f"==========================================", flush=True)


if __name__ == "__main__":
    main()
