"""
🌐 Dharmic Real-Time Web Search Tool for CrewAI in Samvaad AI
=============================================================
Strictly operates as a LAST RESORT tool for the Multi-Agent Crew:
- Used ONLY when the devotee is inquiring about real-time, live, or temporal events
  (e.g., current year's Ekadashi dates, live Grahan/Eclipse sutak hours, festival timings,
   current Panchang/tithis, or Vrindavan temple darshan schedules) that cannot exist in ancient scriptures.
- NEVER used for timeless spiritual philosophy, Gita shlokas, or Naam Jaap.
- REJECTS worldly, political, entertainment, or irrelevant non-spiritual queries.
"""

import json
import logging
import re
import urllib.parse
import urllib.request
from typing import Type
from crewai.tools import BaseTool
from pydantic import BaseModel, Field

logger = logging.getLogger("DharmicWebSearchTool")

# Keywords for genuine live/temporal spiritual queries
LIVE_DHARMIC_PATTERNS = [
    r"(?:ekadashi|एकादशी|vrat|व्रत|parana|पारण)",
    r"(?:grahan|ग्रहण|sutak|सूतक|solar\s*eclipse|lunar\s*eclipse)",
    r"(?:panchang|पंचांग|tithi|तिथि|muhurat|मुहूर्त|choghadiya)",
    r"(?:purnima|पूर्णिमा|amavasya|अमावस्या|pradosh|प्रदोष|shivratri|शिवरात्रि)",
    r"(?:when\s*is|kab\s*hai|कब\s*है|date\s*of|timing|darshan\s*time|दर्शन\s*समय)",
    r"(?:janmashtami|जन्माष्टमी|radhashtami|राधाष्टमी|holi|होली|diwali|दीपावली|navratri|नवरात्रि)",
    r"(?:vrindavan|वृंदावन|bankey\s*bihari|बांके\s*बिहारी|radha\s*vallabh|राधावल्लभ|temple|मंदिर)",
]

# Irrelevant worldly topic filters
WORLDLY_PATTERNS = [
    r"(?:cricket|match|ipl|football|score|cinema|bollywood|hollywood|movie|actor|actress)",
    r"(?:stock|share\s*market|crypto|bitcoin|trading|forex|invest|nifty|sensex)",
    r"(?:politics|election|vote|bjp|congress|minister|modi|rahul|government)",
    r"(?:coding|python|javascript|bug|debug|api|server|software|hack)",
]


class DharmicWebSearchInput(BaseModel):
    query: str = Field(
        description=(
            "The specific real-time or calendar search query in Hindi or English. "
            "Example: 'Ekadashi date October 2026', 'next Surya Grahan sutak time', 'Bankey Bihari temple darshan timings today'."
        )
    )


class DharmicWebSearchTool(BaseTool):
    name: str = "Dharmic Real-Time Web Search Tool"
    description: str = (
        "LAST-RESORT tool for real-time temporal and calendar inquiries ONLY. "
        "Use this tool ONLY IF the devotee is asking about live current events, current calendar dates (e.g., when is Ekadashi, "
        "Grahan/Sutak timings, upcoming festival dates, today's Panchang/Tithi, or temple darshan schedules) "
        "that cannot be found in static ancient scriptures. "
        "STRICT RULE: Do NOT use this tool for timeless spiritual philosophy, Gita shlokas, Naam Jaap, or soul inquiry. "
        "Do NOT use this tool for worldly, political, or non-spiritual queries."
    )
    args_schema: Type[BaseModel] = DharmicWebSearchInput

    def _is_worldly(self, query: str) -> bool:
        q_lower = query.lower()
        return any(re.search(pat, q_lower) for pat in WORLDLY_PATTERNS)

    def _is_dharmic_temporal(self, query: str) -> bool:
        q_lower = query.lower()
        return any(re.search(pat, q_lower) for pat in LIVE_DHARMIC_PATTERNS)

    def _run(self, query: str) -> str:
        clean_q = query.strip()
        if not clean_q:
            return "No search query provided."

        # Guardrail 1: Block worldly / irrelevant internet queries
        if self._is_worldly(clean_q):
            return (
                "Guardrail Alert: This is a worldly/non-spiritual topic. "
                "Samvaad AI only provides spiritual guidance and Dharmic calendar information. "
                "Web search aborted."
            )

        # Guardrail 2: Enforce Last Resort rule (must have temporal or calendar intent)
        if not self._is_dharmic_temporal(clean_q):
            return (
                "Guardrail Advisory: The query appears to be a general spiritual or philosophical inquiry. "
                "Web search is reserved strictly as a LAST RESORT for live calendar/temporal events. "
                "Please use the Scripture Search Tool to retrieve authentic verses instead of the public web."
            )

        # Step 3: Perform live search via Dharmic Real-Time Search Service
        try:
            from backend.services.dharmic_search import fetch_dharmic_web_results
            results = fetch_dharmic_web_results(clean_q)
            formatted = results.get("formatted_context", "").strip()

            if formatted:
                return (
                    f"Verified Real-Time Search & Calendar Guidance for '{clean_q}':\n\n"
                    + formatted
                    + "\n\nNote for Guru Agent: Synthesize these factual timings/dates with Maharaj Ji's devotional wisdom."
                )

            # Fallback for dynamic calendar events
            return (
                f"Live search for '{clean_q}' completed without public abstracts. "
                "Guidance: For tithi, Ekadashi, and Grahan, convey standard Dharmic principles (Shukla/Krishna Paksha, "
                "Naam Jaap during Sutak, Sattvic fasting) and advise checking the local temple panchang."
            )

        except Exception as err:
            logger.warning(f"Web search error for '{clean_q}': {err}")
            return (
                f"Web search temporary error: {err}. "
                "Proceed with traditional Dharmic knowledge and Maharaj Ji's experiential satsang guidance."
            )
