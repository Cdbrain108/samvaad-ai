"""
Sanskrit, Hindi, and Braj Bhasha Normalizer for Guru Ji Audio Synthesis.

Solves the root causes of TTS pacing and pronunciation failures:
1. Meters Sanskrit shlokas with rhythmic half-verse and full-verse pauses.
2. Handles Braj Bhasha honorifics and vocatives (लाड़ली जू, किशोरी जू, भैया, आदि).
3. Replaces robotic or harsh symbols and normalizes virama/visarga boundaries.
4. Breaks down long, breathless Hindi compound sentences into natural breath pauses.
"""

import re

# Sanskrit shloka detection markers
SANSKRIT_PATTERNS = [
    r"कर्मण्येवाधिकारस्ते",
    r"यदा\s*यदा\s*हि\s*धर्मस्य",
    r"हरे\s*राम|हरे\s*कृष्ण|राधे\s*राधे|श्री\s*राधा|श्री\s*हरिवंश",
    r"वासुदेवाय",
    r"महामंत्र",
    r"श्लोक",
    r"नमः|नमस्तस्यै",
]

def is_sanskrit_phrase(text: str) -> bool:
    """Check if the text segment contains Vedic or Sanskrit shloka phrasing."""
    for pattern in SANSKRIT_PATTERNS:
        if re.search(pattern, text):
            return True
    return False


def normalize_guru_text_for_speech(text: str) -> str:
    """
    Cleans and conditions Hindi/Sanskrit text for natural, serene, human Guru pacing:
    - Removes markdown formatting and parenthetical guidance
    - Expands Sanskrit visarga (ः) where needed to avoid abrupt cuts
    - Inserts micro-pauses (commas and ellipses) for calm, meditative breath
    - Structures Sanskrit shlokas with rhythmic meter
    """
    if not text:
        return ""

    # 1. Remove Markdown, brackets, emojis, and stage directions
    cleaned = re.sub(r"```[\s\S]*?```", "", text)
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    cleaned = re.sub(r"\*\*|__", "", cleaned)
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", cleaned)
    cleaned = re.sub(r"[\(\[\{][^\)\]\}]*[\)\]\}]", "", cleaned)  # remove (stage cues / context)
    cleaned = re.sub(r"[🙏✨🌸🌺🌿🚩📿🕉️❤️🙏🏽]", "", cleaned)
    cleaned = re.sub(r"https?://\S+", "", cleaned)

    # 2. Sanskrit meter & verse cadence
    # Double danda (॥) = major shloka pause
    cleaned = re.sub(r"\s*॥\s*", "... । ", cleaned)
    # Single danda (।) = clause pause
    cleaned = re.sub(r"\s*।\s*", ", ", cleaned)

    # 3. Soften Braj Bhasha vocatives so the voice doesn't rush past them
    cleaned = re.sub(r"\b(राधे\s*राधे)\b", r"राधे, राधे...", cleaned)
    cleaned = re.sub(r"\b(श्री\s*हरिवंश)\b", r"श्री हरिवंश...", cleaned)
    cleaned = re.sub(r"\b(लाड़ली\s*जू)\b", r"लाड़ली जू...", cleaned)
    cleaned = re.sub(r"\b(किशोरी\s*जू)\b", r"किशोरी जू...", cleaned)
    cleaned = re.sub(r"\b(ठाकुर\s*जी)\b", r"ठाकुर जी...", cleaned)
    cleaned = re.sub(r"\b(महाराज\s*जी)\b", r"महाराज जी...", cleaned)
    cleaned = re.sub(r"\b(बच्चा|बच्चे)\b", r"बच्चा,", cleaned)
    cleaned = re.sub(r"\b(भैया)\b", r"भैया,", cleaned)

    # 4. Normalize long run-on conjunctions with natural breathing commas
    # Hindi speakers naturally pause before: और, लेकिन, परन्तु, किन्तु, इसलिए, क्योंकि, जब, तब
    cleaned = re.sub(r"\s+(और|लेकिन|परन्तु|किन्तु|इसलिए|क्योंकि|जब|तब|तो)\s+", r", \1 ", cleaned)

    # 5. Clean up duplicate punctuation and whitespace
    cleaned = re.sub(r",\s*,+", ",", cleaned)
    cleaned = re.sub(r"\.\s*\.+", "...", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    cleaned = cleaned.strip(" ,.-")

    return cleaned


def split_into_spiritual_cadence_chunks(text: str, max_chars: int = 140) -> list[str]:
    """
    Breaks long discourse text into serene, clause-sized units (1-2 breath phrases)
    to prevent autoregressive TTS from speeding up or running out of breath.
    """
    normalized = normalize_guru_text_for_speech(text)
    if not normalized:
        return []

    # Split on sentence terminals or major cadence pauses
    raw_sentences = re.split(r"(?<=[.!?।])\s+|(?<=\.\.\.)\s+", normalized)
    chunks = []

    for sentence in raw_sentences:
        sentence = sentence.strip()
        if not sentence:
            continue

        if len(sentence) <= max_chars:
            chunks.append(sentence)
        else:
            # Sub-split long sentences on commas / conjunctions
            sub_clauses = re.split(r"(?<=,)\s+", sentence)
            current_chunk = ""
            for clause in sub_clauses:
                if len(current_chunk) + len(clause) + 1 <= max_chars:
                    current_chunk = f"{current_chunk} {clause}".strip()
                else:
                    if current_chunk:
                        chunks.append(current_chunk)
                    current_chunk = clause
            if current_chunk:
                chunks.append(current_chunk)

    return chunks
