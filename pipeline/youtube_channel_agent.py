#!/usr/bin/env python3
"""
youtube_channel_agent.py
=========================
A small "agent" that visits a YouTube channel, iteratively walks through its
video list (paginating under the hood), and stores every video link it finds
in a local JSON file. Re-running it later will pick up only the *new*
videos, so you can also run it in a loop (--watch) to keep the file updated.

Requirements:
    pip install yt-dlp

Usage:
    # One-time scrape of every video on a channel
    python3 youtube_channel_agent.py "https://www.youtube.com/@SomeChannel"

    # Save to a custom file
    python3 youtube_channel_agent.py "https://www.youtube.com/@SomeChannel" -o videos.json

    # Keep checking for new uploads every 10 minutes (agent-style loop)
    python3 youtube_channel_agent.py "https://www.youtube.com/@SomeChannel" --watch --interval 600

No YouTube API key is required — this uses yt-dlp's flat playlist extraction,
which just walks the channel's "Videos" tab and returns id/title/url for
every video, without downloading anything.
"""

import argparse
import json
import os
import time
from datetime import datetime, timezone

try:
    import yt_dlp
except ImportError:
    raise SystemExit(
        "yt-dlp is not installed. Install it first:\n"
        "    pip install yt-dlp"
    )


class YouTubeChannelAgent:
    """Iteratively collects video links from a YouTube channel."""

    def __init__(self, channel_url: str, output_file: str = "channel_videos.json"):
        self.channel_url = self._normalize_channel_url(channel_url)
        self.output_file = output_file
        self.videos: dict[str, dict] = self._load_existing()

    # ---------- helpers ----------

    @staticmethod
    def _normalize_channel_url(url: str) -> str:
        """Make sure we're pointing at the channel's videos tab."""
        url = url.rstrip("/")
        if url.endswith(("/videos", "/streams", "/shorts")):
            return url
        return url + "/videos"

    def _load_existing(self) -> dict:
        if os.path.exists(self.output_file):
            with open(self.output_file, "r", encoding="utf-8") as f:
                try:
                    data = json.load(f)
                    return {v["id"]: v for v in data.get("videos", [])}
                except (json.JSONDecodeError, KeyError):
                    return {}
        return {}

    def _save(self):
        payload = {
            "channel_url": self.channel_url,
            "last_updated": datetime.now(timezone.utc).isoformat(),
            "video_count": len(self.videos),
            "videos": list(self.videos.values()),
        }
        with open(self.output_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    # ---------- core ----------

    def fetch_all(self, batch_size: int = 50, max_consecutive_existing: int = 20, full_scan: bool = False) -> int:
        """
        Walk the channel and collect every video link.
        Uses 'extract_flat' in batches. For incremental updates, stops once
        max_consecutive_existing already-recorded videos are encountered.
        Returns the number of *new* videos found this run.
        """
        new_count = 0
        start_idx = 1
        consecutive_existing = 0
        new_entries = []

        while True:
            end_idx = start_idx + batch_size - 1
            items_range = f"{start_idx}:{end_idx}"
            ydl_opts = {
                "extract_flat": "in_playlist",
                "playlist_items": items_range,
                "quiet": True,
                "skip_download": True,
                "user_agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
                ),
            }

            try:
                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                    info = ydl.extract_info(self.channel_url, download=False)
                    entries = info.get("entries", []) if info else []
            except Exception as e:
                print(f"[warn] Fetch failed for items {items_range}: {e}")
                break

            if not entries:
                break

            batch_new = 0
            for entry in entries:
                if entry is None:
                    continue
                video_id = entry.get("id")
                if not video_id:
                    continue

                if video_id in self.videos:
                    consecutive_existing += 1
                else:
                    consecutive_existing = 0
                    video_data = {
                        "id": video_id,
                        "title": entry.get("title"),
                        "url": entry.get("url") or f"https://www.youtube.com/watch?v={video_id}",
                        "duration": entry.get("duration"),
                    }
                    new_entries.append(video_data)
                    self.videos[video_id] = video_data
                    new_count += 1
                    batch_new += 1

            if not full_scan and len(self.videos) > batch_size and consecutive_existing >= max_consecutive_existing:
                break

            start_idx = end_idx + 1

        if new_count > 0:
            # Re-order: newest first
            ordered_videos = {v["id"]: v for v in (new_entries + list(self.videos.values()))}
            self.videos = ordered_videos
            self._save()

        return new_count

    # ---------- run modes ----------

    def run_once(self, full_scan: bool = False):
        print(f"Fetching videos from: {self.channel_url}")
        new_count = self.fetch_all(full_scan=full_scan)
        print(f"Done. {new_count} new video(s) found. "
              f"Total stored: {len(self.videos)} -> {self.output_file}")

    def watch(self, interval: int):
        print(f"Watching {self.channel_url} every {interval}s. Ctrl+C to stop.")
        try:
            while True:
                new_count = self.fetch_all()
                stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                print(f"[{stamp}] +{new_count} new | total {len(self.videos)}")
                time.sleep(interval)
        except KeyboardInterrupt:
            print("\nStopped watching.")


def main():
    parser = argparse.ArgumentParser(description="Collect all video links from a YouTube channel.")
    parser.add_argument("channel_url", help="e.g. https://www.youtube.com/@SomeChannel")
    parser.add_argument("-o", "--output", default="channel_videos.json",
                         help="Output JSON file (default: channel_videos.json)")
    parser.add_argument("--watch", action="store_true",
                         help="Keep running and periodically check for new uploads")
    parser.add_argument("--interval", type=int, default=600,
                         help="Seconds between checks when using --watch (default: 600)")
    parser.add_argument("--full", action="store_true",
                         help="Scan the entire channel playlist instead of early-stopping on known items")
    args = parser.parse_args()

    agent = YouTubeChannelAgent(args.channel_url, args.output)

    if args.watch:
        agent.watch(args.interval)
    else:
        agent.run_once(full_scan=args.full)


if __name__ == "__main__":
    main()