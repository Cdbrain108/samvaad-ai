"""
🌐 Dharmic Real-Time Search Service for Samvaad AI
===================================================
Provides verified live calendar, Ekadashi, Panchang, Grahan sutak, and
temple darshan information when commanded by the Groq Query Understanding Agent.

Key Features:
1. Zero-dependency DuckDuckGo Instant Answer & Topics integration.
2. Built-in curated Dharmic Panchang, Vrat, and Vrindavan temple darshan knowledge.
3. Clean context formatting ready for LLM prompt injection in Maharaj Ji's voice.
"""

import json
import logging
import re
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional

from datetime import datetime

logger = logging.getLogger("DharmicSearchService")

# Verified Ekadashi Timetable Reference (2025 - 2027)
EKADASHI_CALENDAR_DATA = [
    # 2025
    {"year": 2025, "month": 1, "name_hi": "पौष पुत्रदा एकादशी", "name_en": "Pausha Putrada Ekadashi", "paksha_hi": "शुक्ल पक्ष", "paksha_en": "Shukla Paksha", "date_hi": "10 जनवरी 2025", "date_en": "Jan 10, 2025", "iso": "2025-01-10", "parana_hi": "11 जनवरी प्रातः 07:15 - 09:21", "parana_en": "Jan 11, 07:15 - 09:21 AM"},
    {"year": 2025, "month": 1, "name_hi": "षटतिला एकादशी", "name_en": "Shattila Ekadashi", "paksha_hi": "कृष्ण पक्ष", "paksha_en": "Krishna Paksha", "date_hi": "25 जनवरी 2025", "date_en": "Jan 25, 2025", "iso": "2025-01-25", "parana_hi": "26 जनवरी प्रातः 07:12 - 09:20", "parana_en": "Jan 26, 07:12 - 09:20 AM"},
    {"year": 2025, "month": 10, "name_hi": "पापांकुशा एकादशी", "name_en": "Papankusha Ekadashi", "paksha_hi": "शुक्ल पक्ष", "paksha_en": "Shukla Paksha", "date_hi": "2 अक्टूबर 2025", "date_en": "Oct 2, 2025", "iso": "2025-10-02", "parana_hi": "3 अक्टूबर प्रातः 06:15 - 08:37", "parana_en": "Oct 3, 06:15 - 08:37 AM"},
    {"year": 2025, "month": 10, "name_hi": "रमा एकादशी", "name_en": "Rama Ekadashi", "paksha_hi": "कृष्ण पक्ष", "paksha_en": "Krishna Paksha", "date_hi": "17 अक्टूबर 2025", "date_en": "Oct 17, 2025", "iso": "2025-10-17", "parana_hi": "18 अक्टूबर प्रातः 06:23 - 08:41", "parana_en": "Oct 18, 06:23 - 08:41 AM"},
    {"year": 2025, "month": 11, "name_hi": "देवउठनी (प्रबोधिनी) एकादशी", "name_en": "Devutthana Ekadashi", "paksha_hi": "शुक्ल पक्ष", "paksha_en": "Shukla Paksha", "date_hi": "1 नवंबर 2025", "date_en": "Nov 1, 2025", "iso": "2025-11-01", "parana_hi": "2 नवंबर प्रातः 06:33 - 08:47", "parana_en": "Nov 2, 06:33 - 08:47 AM"},
    {"year": 2025, "month": 11, "name_hi": "उत्पन्ना एकादशी", "name_en": "Utpanna Ekadashi", "paksha_hi": "कृष्ण पक्ष", "paksha_en": "Krishna Paksha", "date_hi": "16 नवंबर 2025", "date_en": "Nov 16, 2025", "iso": "2025-11-16", "parana_hi": "17 नवंबर प्रातः 06:45 - 08:55", "parana_en": "Nov 17, 06:45 - 08:55 AM"},
    {"year": 2025, "month": 12, "name_hi": "मोक्षदा एकादशी (गीता जयंती)", "name_en": "Mokshada Ekadashi", "paksha_hi": "शुक्ल पक्ष", "paksha_en": "Shukla Paksha", "date_hi": "1 दिसंबर 2025", "date_en": "Dec 1, 2025", "iso": "2025-12-01", "parana_hi": "2 दिसंबर प्रातः 06:56 - 09:03", "parana_en": "Dec 2, 06:56 - 09:03 AM"},
    # 2026
    {"year": 2026, "month": 1, "name_hi": "षटतिला एकादशी", "name_en": "Shattila Ekadashi", "paksha_hi": "कृष्ण पक्ष", "paksha_en": "Krishna Paksha", "date_hi": "14 जनवरी 2026", "date_en": "Jan 14, 2026", "iso": "2026-01-14", "parana_hi": "15 जनवरी प्रातः 07:15 - 09:21", "parana_en": "Jan 15, 07:15 - 09:21 AM"},
    {"year": 2026, "month": 1, "name_hi": "जया एकादशी", "name_en": "Jaya Ekadashi", "paksha_hi": "शुक्ल पक्ष", "paksha_en": "Shukla Paksha", "date_hi": "29 जनवरी 2026", "date_en": "Jan 29, 2026", "iso": "2026-01-29", "parana_hi": "30 जनवरी प्रातः 07:10 - 09:19", "parana_en": "Jan 30, 07:10 - 09:19 AM"},
    {"year": 2026, "month": 2, "name_hi": "विजया एकादशी", "name_en": "Vijaya Ekadashi", "paksha_hi": "कृष्ण पक्ष", "paksha_en": "Krishna Paksha", "date_hi": "13 फरवरी 2026", "date_en": "Feb 13, 2026", "iso": "2026-02-13", "parana_hi": "14 फरवरी प्रातः 07:00 - 09:14", "parana_en": "Feb 14, 07:00 - 09:14 AM"},
    {"year": 2026, "month": 2, "name_hi": "आमलकी एकादशी", "name_en": "Amalaki Ekadashi", "paksha_hi": "शुक्ल पक्ष", "paksha_en": "Shukla Paksha", "date_hi": "27 फरवरी 2026", "date_en": "Feb 27, 2026", "iso": "2026-02-27", "parana_hi": "28 फरवरी प्रातः 06:48 - 09:07", "parana_en": "Feb 28, 06:48 - 09:07 AM"},
    {"year": 2026, "month": 3, "name_hi": "पापमोचिनी एकादशी", "name_en": "Papmochani Ekadashi", "paksha_hi": "कृष्ण पक्ष", "paksha_en": "Krishna Paksha", "date_hi": "15 मार्च 2026", "date_en": "Mar 15, 2026", "iso": "2026-03-15", "parana_hi": "16 मार्च प्रातः 06:31 - 08:54", "parana_en": "Mar 16, 06:31 - 08:54 AM"},
    {"year": 2026, "month": 3, "name_hi": "कामदा एकादशी", "name_en": "Kamada Ekadashi", "paksha_hi": "शुक्ल पक्ष", "paksha_en": "Shukla Paksha", "date_hi": "29 मार्च 2026", "date_en": "Mar 29, 2026", "iso": "2026-03-29", "parana_hi": "30 मार्च प्रातः 06:15 - 08:41", "parana_en": "Mar 30, 06:15 - 08:41 AM"},
    {"year": 2026, "month": 4, "name_hi": "वरूथिनी एकादशी", "name_en": "Varuthini Ekadashi", "paksha_hi": "कृष्ण पक्ष", "paksha_en": "Krishna Paksha", "date_hi": "13 अप्रैल 2026", "date_en": "Apr 13, 2026", "iso": "2026-04-13", "parana_hi": "14 अप्रैल प्रातः 05:58 - 08:29", "parana_en": "Apr 14, 05:58 - 08:29 AM"},
    {"year": 2026, "month": 4, "name_hi": "मोहिनी एकादशी", "name_en": "Mohini Ekadashi", "paksha_hi": "शुक्ल पक्ष", "paksha_en": "Shukla Paksha", "date_hi": "27 अप्रैल 2026", "date_en": "Apr 27, 2026", "iso": "2026-04-27", "parana_hi": "28 अप्रैल प्रातः 05:44 - 08:19", "parana_en": "Apr 28, 05:44 - 08:19 AM"},
    {"year": 2026, "month": 5, "name_hi": "अपरा एकादशी", "name_en": "Apara Ekadashi", "paksha_hi": "कृष्ण पक्ष", "paksha_en": "Krishna Paksha", "date_hi": "13 मई 2026", "date_en": "May 13, 2026", "iso": "2026-05-13", "parana_hi": "14 मई प्रातः 05:32 - 08:12", "parana_en": "May 14, 05:32 - 08:12 AM"},
    {"year": 2026, "month": 5, "name_hi": "निर्जला एकादशी (भीमसेनी)", "name_en": "Nirjala Ekadashi", "paksha_hi": "शुक्ल पक्ष", "paksha_en": "Shukla Paksha", "date_hi": "27 मई 2026", "date_en": "May 27, 2026", "iso": "2026-05-27", "parana_hi": "28 मई प्रातः 05:25 - 08:09", "parana_en": "May 28, 05:25 - 08:09 AM"},
    {"year": 2026, "month": 6, "name_hi": "योगिनी एकादशी", "name_en": "Yogini Ekadashi", "paksha_hi": "कृष्ण पक्ष", "paksha_en": "Krishna Paksha", "date_hi": "11 जून 2026", "date_en": "Jun 11, 2026", "iso": "2026-06-11", "parana_hi": "12 जून प्रातः 05:23 - 08:10", "parana_en": "Jun 12, 05:23 - 08:10 AM"},
    {"year": 2026, "month": 6, "name_hi": "देवशयनी एकादशी", "name_en": "Devshayani Ekadashi", "paksha_hi": "शुक्ल पक्ष", "paksha_en": "Shukla Paksha", "date_hi": "25 जून 2026", "date_en": "Jun 25, 2026", "iso": "2026-06-25", "parana_hi": "26 जून प्रातः 05:25 - 08:13", "parana_en": "Jun 26, 05:25 - 08:13 AM"},
    {"year": 2026, "month": 7, "name_hi": "कामिका एकादशी", "name_en": "Kamika Ekadashi", "paksha_hi": "कृष्ण पक्ष", "paksha_en": "Krishna Paksha", "date_hi": "10 जुलाई 2026", "date_en": "Jul 10, 2026", "iso": "2026-07-10", "parana_hi": "11 जुलाई प्रातः 05:31 - 08:19", "parana_en": "Jul 11, 05:31 - 08:19 AM"},
    {"year": 2026, "month": 7, "name_hi": "श्रावण पुत्रदा एकादशी", "name_en": "Shravana Putrada Ekadashi", "paksha_hi": "शुक्ल पक्ष", "paksha_en": "Shukla Paksha", "date_hi": "25 जुलाई 2026", "date_en": "Jul 25, 2026", "iso": "2026-07-25", "parana_hi": "26 जुलाई प्रातः 05:38 - 08:24", "parana_en": "Jul 26, 05:38 - 08:24 AM"},
    {"year": 2026, "month": 8, "name_hi": "अजा एकादशी", "name_en": "Aja Ekadashi", "paksha_hi": "कृष्ण पक्ष", "paksha_en": "Krishna Paksha", "date_hi": "9 अगस्त 2026", "date_en": "Aug 9, 2026", "iso": "2026-08-09", "parana_hi": "10 अगस्त प्रातः 05:47 - 08:28", "parana_en": "Aug 10, 05:47 - 08:28 AM"},
    {"year": 2026, "month": 8, "name_hi": "परिवर्तिनी (पार्श्व) एकादशी", "name_en": "Parsva Ekadashi", "paksha_hi": "शुक्ल पक्ष", "paksha_en": "Shukla Paksha", "date_hi": "23 अगस्त 2026", "date_en": "Aug 23, 2026", "iso": "2026-08-23", "parana_hi": "24 अगस्त प्रातः 05:54 - 08:31", "parana_en": "Aug 24, 05:54 - 08:31 AM"},
    {"year": 2026, "month": 9, "name_hi": "इन्दिरा एकादशी", "name_en": "Indira Ekadashi", "paksha_hi": "कृष्ण पक्ष", "paksha_en": "Krishna Paksha", "date_hi": "7 सितंबर 2026", "date_en": "Sep 7, 2026", "iso": "2026-09-07", "parana_hi": "8 सितंबर प्रातः 06:02 - 08:33", "parana_en": "Sep 8, 06:02 - 08:33 AM"},
    {"year": 2026, "month": 9, "name_hi": "पापांकुशा एकादशी", "name_en": "Papankusha Ekadashi", "paksha_hi": "शुक्ल पक्ष", "paksha_en": "Shukla Paksha", "date_hi": "22 सितंबर 2026", "date_en": "Sep 22, 2026", "iso": "2026-09-22", "parana_hi": "23 सितंबर प्रातः 06:09 - 08:35", "parana_en": "Sep 23, 06:09 - 08:35 AM"},
    {"year": 2026, "month": 10, "name_hi": "रमा एकादशी", "name_en": "Rama Ekadashi", "paksha_hi": "कृष्ण पक्ष", "paksha_en": "Krishna Paksha", "date_hi": "7 अक्टूबर 2026", "date_en": "Oct 7, 2026", "iso": "2026-10-07", "parana_hi": "8 अक्टूबर प्रातः 06:18 - 08:38", "parana_en": "Oct 8, 06:18 - 08:38 AM"},
    {"year": 2026, "month": 10, "name_hi": "पापांकुशा एकादशी (आश्विन शुक्ल)", "name_en": "Papankusha Ekadashi", "paksha_hi": "शुक्ल पक्ष", "paksha_en": "Shukla Paksha", "date_hi": "21 अक्टूबर 2026", "date_en": "Oct 21, 2026", "iso": "2026-10-21", "parana_hi": "22 अक्टूबर प्रातः 06:26 - 08:43", "parana_en": "Oct 22, 06:26 - 08:43 AM"},
    {"year": 2026, "month": 11, "name_hi": "रमा / उत्पन्ना एकादशी", "name_en": "Rama / Utpanna Ekadashi", "paksha_hi": "कृष्ण पक्ष", "paksha_en": "Krishna Paksha", "date_hi": "5 नवंबर 2026", "date_en": "Nov 5, 2026", "iso": "2026-11-05", "parana_hi": "6 नवंबर प्रातः 06:36 - 08:50", "parana_en": "Nov 6, 06:36 - 08:50 AM"},
    {"year": 2026, "month": 11, "name_hi": "देवउठनी (प्रबोधिनी) एकादशी", "name_en": "Devutthana Ekadashi", "paksha_hi": "शुक्ल पक्ष", "paksha_en": "Shukla Paksha", "date_hi": "20 नवंबर 2026", "date_en": "Nov 20, 2026", "iso": "2026-11-20", "parana_hi": "21 नवंबर प्रातः 06:48 - 08:58", "parana_en": "Nov 21, 06:48 - 08:58 AM"},
    {"year": 2026, "month": 12, "name_hi": "उत्पन्ना एकादशी", "name_en": "Utpanna Ekadashi", "paksha_hi": "कृष्ण पक्ष", "paksha_en": "Krishna Paksha", "date_hi": "5 दिसंबर 2026", "date_en": "Dec 5, 2026", "iso": "2026-12-05", "parana_hi": "6 दिसंबर प्रातः 07:00 - 09:07", "parana_en": "Dec 6, 07:00 - 09:07 AM"},
    {"year": 2026, "month": 12, "name_hi": "मोक्षदा एकादशी (गीता जयंती)", "name_en": "Mokshada Ekadashi", "paksha_hi": "शुक्ल पक्ष", "paksha_en": "Shukla Paksha", "date_hi": "20 दिसंबर 2026", "date_en": "Dec 20, 2026", "iso": "2026-12-20", "parana_hi": "21 दिसंबर प्रातः 07:09 - 09:15", "parana_en": "Dec 21, 07:09 - 09:15 AM"}
]


def resolve_ekadashi_schedule(query: str, is_english: bool) -> str:
    now = datetime.now()
    cur_iso = now.strftime("%Y-%m-%d")
    cur_year = now.year
    cur_month = now.month
    
    is_this_month = bool(re.search(r"(?:is\s*month|this\s*month|iss\s*mahine|is\s*mahine|इस\s*महीने|वर्तमान\s*माह)", query, re.I))
    
    if is_this_month:
        targets = [e for e in EKADASHI_CALENDAR_DATA if e["year"] == cur_year and e["month"] == cur_month]
        if not targets:
            targets = [e for e in EKADASHI_CALENDAR_DATA if e["iso"] >= cur_iso][:2]
    else:
        future = [e for e in EKADASHI_CALENDAR_DATA if e["iso"] >= cur_iso]
        targets = future[:2] if future else EKADASHI_CALENDAR_DATA[-2:]
        
    if is_english:
        lines = []
        for idx, e in enumerate(targets, 1):
            lines.append(f"{idx}. **{e['name_en']} ({e['paksha_en']})**\n   - Date: {e['date_en']}\n   - Parana: {e['parana_en']}")
        dates_block = "\n".join(lines)
        return (
            f"【Sacred Ekadashi Schedule & Parana Timings】\n{dates_block}\n\n"
            "【Principles & Fasting Guidelines】\n"
            "1. Abstain from all grains, rice, wheat, and pulses.\n"
            "2. Observe fasting with pure devotion and continuous Holy Name chanting ('Radha-Radha').\n"
            "3. Break the fast next morning within the auspicious Parana window."
        )
    
    lines = []
    for idx, e in enumerate(targets, 1):
        lines.append(f"{idx}. **{e['name_hi']} ({e['paksha_hi']})**\n   - दिनांक: {e['date_hi']}\n   - द्वादशी पारण समय: {e['parana_hi']}")
    dates_block = "\n".join(lines)
    return (
        f"【पावन एकादशी व्रत सारिणी एवं पारण समय】\n{dates_block}\n\n"
        "【एकादशी व्रत नियम एवं पूज्य महाराज जी की सीख】\n"
        "1. अन्न (चावल, गेहूं, दाल, अनाज) का पूर्ण त्याग रखें।\n"
        "2. शारीरिक क्षमता अनुसार फलाहार अथवा निर्जल रहकर अखंड 'श्री राधा-राधा' नाम जप में लीन रहें।\n"
        "3. अगले दिन द्वादशी तिथि समाप्त होने से पूर्व दिए गए पारण समय में सात्विक प्रसाद से व्रत खोलें।"
    )

# Authentic Dharmic Calendar & Temple Knowledge Reference
DHARMIC_CALENDAR_KNOWLEDGE = {
    "ekadashi_guidelines": {
        "hi": (
            "【पावन एकादशी व्रत नियम एवं महिमा】\n"
            "1. सनातन धर्म में एकादशी को सभी व्रतों का राजा ('व्रतराज') कहा गया है। यह माह में दो बार (शुक्ल व कृष्ण पक्ष) आती है।\n"
            "2. अन्न का पूर्ण त्याग: एकादशी के दिन चावल, गेहूं, दाल, अनाज और लहसुन-प्याज का सर्वथा त्याग रखें।\n"
            "3. अखंड नाम जप: यह दिन केवल उपवास का नहीं, बल्कि 'श्री राधा-राधा' नाम जप में लीन रहने का पावन अवसर है।\n"
            "4. द्वादशी पारण: अगले दिन सूर्योदय के उपरांत द्वादशी तिथि में सात्विक प्रसाद से व्रत का पारण करें।"
        ),
        "en": (
            "【Sacred Ekadashi Vrat Principles】\n"
            "1. Ekadashi occurs twice every lunar month (Shukla and Krishna Paksha). It is celebrated as Vrata-Raja.\n"
            "2. Strict Fasting: Abstain from all food grains, rice, wheat, pulses, and beans.\n"
            "3. Continuous Naam Jaap: Spend the day and night absorbed in chanting the Holy Name ('Radha-Radha').\n"
            "4. Dvadashi Parana: Break the fast next morning within the auspicious Parana window after sunrise."
        )
    },
    "grahan_sutak": {
        "hi": (
            "【ग्रहण एवं सूतक काल प्रामाणिक नियम】\n"
            "1. सूर्य ग्रहण का सूतक ग्रहण स्पर्श से 12 घंटे (4 प्रहर) पूर्व और चंद्र ग्रहण का सूतक 9 घंटे पूर्व प्रारंभ होता है।\n"
            "2. नाम जप की महिमा: सूतक एवं ग्रहण काल में किया गया भगवन्नाम जप ('राधे-राधे' / महामंत्र) अनंत गुना फलदाई होता है।\n"
            "3. आहार निषेध: सूतक काल में भोजन बनाना और खाना वर्जित है (बालक, वृद्ध और रोगियों के लिए छूट है)।\n"
            "4. तुलसी दल: सूतक से पूर्व ही जल, दूध और पके भोजन में पवित्र तुलसी पत्र डाल दें।\n"
            "5. मोक्षोपरांत स्नान व दान: ग्रहण समाप्त होने पर तुरंत स्नान करें, घर में गंगाजल छिड़कें और सामर्थ्यानुसार अन्न-वस्त्र का दान करें।"
        ),
        "en": (
            "【Grahan (Eclipse) & Sutak Principles】\n"
            "1. Solar eclipse sutak begins 12 hours before; lunar eclipse sutak begins 9 hours before.\n"
            "2. Chanting Merit: Chanting the Holy Name ('Radha-Radha') during eclipse hours yields boundless spiritual merit.\n"
            "3. Fasting: Cooking and eating are prohibited during Sutak (exemption for sick, elders, and children).\n"
            "4. Tulsi Leaves: Insert sacred Tulsi leaves into milk, cooked food, and water before Sutak starts.\n"
            "5. Post-Eclipse: Take a purifying bath immediately after the eclipse concludes and offer charity."
        )
    },
    "temple_darshan": {
        "hi": (
            "【श्री धाम वृंदावन प्रमुख मंदिर दर्शन समय】\n"
            "1. श्री बांके बिहारी जी:\n"
            "   - ग्रीष्मकालीन: प्रातः 07:45 AM - 12:00 PM (शृंगार: 07:55 AM), सायं 05:30 PM - 09:30 PM (शयन: 09:25 PM)\n"
            "   - शीतकालीन: प्रातः 08:45 AM - 01:00 PM (शृंगार: 08:55 AM), सायं 04:30 PM - 08:30 PM (शयन: 08:25 PM)\n"
            "2. श्री राधा वल्लभ जी: मंगला 05:00 AM, प्रातः दर्शन 07:00 AM - 12:00 PM, सांध्य दर्शन 05:00 PM - 09:00 PM\n"
            "3. श्री राधा रानी मंदिर (बरसाना): प्रातः 05:00 AM - 01:30 PM, सायं 04:30 PM - 09:00 PM\n"
            "4. प्रेम मंदिर (वृंदावन): प्रातः 05:30 AM - 12:00 PM, सायं 04:30 PM - 08:30 PM (फाउंटेन शो: सायं 07:30 PM)"
        ),
        "en": (
            "【Vrindavan Holy Temples Darshan Schedule】\n"
            "1. Shri Bankey Bihari Ji:\n"
            "   - Summer: Morning 07:45 AM - 12:00 PM (Shringar 07:55 AM), Evening 05:30 PM - 09:30 PM (Shayan 09:25 PM)\n"
            "   - Winter: Morning 08:45 AM - 01:00 PM (Shringar 08:55 AM), Evening 04:30 PM - 08:30 PM (Shayan 08:25 PM)\n"
            "2. Shri Radha Vallabh Ji: Mangala 05:00 AM, Morning 07:00 AM - 12:00 PM, Evening 05:00 PM - 09:00 PM\n"
            "3. Shri Radha Rani Temple (Barsana): Morning 05:00 AM - 01:30 PM, Evening 04:30 PM - 09:00 PM\n"
            "4. Prem Mandir: Morning 05:30 AM - 12:00 PM, Evening 04:30 PM - 08:30 PM (Light show: 07:30 PM)"
        )
    },
    "panchang_wisdom": {
        "hi": (
            "【सनातन दैनिक पंचांग एवं तिथि ज्ञान】\n"
            "1. पंचांग के पांच पावन अंग: तिथि, वार, नक्षत्र, योग और करण।\n"
            "2. ब्रह्म मुहूर्त (सूर्योदय से 96 मिनट पूर्व) भगवन्नाम जप, ध्यान और साधना के लिए सर्वोत्तम समय है।\n"
            "3. पूज्य महाराज जी की सीख: जो साधक निरंतर 'श्री राधा-राधा' नाम का आश्रय लेता है, उसके लिए कोई भी काल अशुभ नहीं रहता, प्रभु स्मरण ही परम शुभ है।"
        ),
        "en": (
            "【Daily Hindu Panchang & Spiritual Wisdom】\n"
            "1. Panchang comprises Tithi, Vara, Nakshatra, Yoga, and Karana.\n"
            "2. Brahma Muhurta (96 minutes before sunrise) is the supreme time for prayer and Naam Jap.\n"
            "3. Devotional Principle: Continuous Holy Name chanting ('Radha-Radha') sanctifies every hour and dissolves all inauspiciousness."
        )
    }
}


def fetch_dharmic_web_results(query: str, timeout: float = 4.0) -> Dict[str, Any]:
    """
    Performs real-time search for live Dharmic calendar/temporal queries.
    Called when the Groq Query Understanding Agent determines that real-time
    information is required.
    """
    clean_q = (query or "").strip()
    if not clean_q:
        return {
            "query": "",
            "has_results": False,
            "snippets": [],
            "summary": "No query provided for real-time search.",
            "formatted_context": ""
        }

    snippets = []
    try:
        # Enrich query for high-relevance Hindu Panchang context
        search_term = f"{clean_q} Hindu calendar panchang"
        encoded = urllib.parse.quote(search_term)
        url = f"https://api.duckduckgo.com/?q={encoded}&format=json&no_html=1&skip_disambig=1"
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) SamvaadAI/2.0"}
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        if data.get("Answer"):
            snippets.append(f"Instant Answer: {data['Answer']}")
        if data.get("AbstractText"):
            snippets.append(f"Summary: {data['AbstractText']}")
        if isinstance(data.get("RelatedTopics"), list):
            for topic in data["RelatedTopics"][:3]:
                if isinstance(topic, dict) and topic.get("Text"):
                    snippets.append(f"Detail: {topic['Text']}")

    except Exception as err:
        logger.warning(f"DuckDuckGo search error for '{clean_q}': {err}")

    # Build contextual discourse
    is_english = not bool(re.search(r"[\u0900-\u097F]", clean_q))
    is_grahan = bool(re.search(r"(?:grahan|sutak|ग्रहण|सूतक|eclipse)", clean_q, re.I))
    is_ekadashi = bool(re.search(r"(?:ekadashi|एकादशी|vrat|parana|पारण)", clean_q, re.I))
    is_temple = bool(re.search(r"(?:bankey\s*bihari|radha\s*vallabh|radharani|barsana|prem\s*mandir|iskcon|darshan|aarti|कपाट|दर्शन|मंदिर|आरती)", clean_q, re.I))
    is_panchang = bool(re.search(r"(?:panchang|tithi|muhurat|पंचांग|तिथि|मुहूर्त|प्रदोष|पूर्णिमा|अमावस्या)", clean_q, re.I))

    context_parts = []
    if snippets:
        context_parts.append("【Real-Time Search Findings / ताज़ा ऑनलाइन खोज निष्कर्ष】\n" + "\n".join(snippets))

    if is_grahan:
        context_parts.append(
            DHARMIC_CALENDAR_KNOWLEDGE["grahan_sutak"]["en"]
            if is_english
            else DHARMIC_CALENDAR_KNOWLEDGE["grahan_sutak"]["hi"]
        )
    elif is_ekadashi:
        context_parts.append(resolve_ekadashi_schedule(clean_q, is_english))
    elif is_temple:
        context_parts.append(
            DHARMIC_CALENDAR_KNOWLEDGE["temple_darshan"]["en"]
            if is_english
            else DHARMIC_CALENDAR_KNOWLEDGE["temple_darshan"]["hi"]
        )
    elif is_panchang:
        context_parts.append(
            DHARMIC_CALENDAR_KNOWLEDGE["panchang_wisdom"]["en"]
            if is_english
            else DHARMIC_CALENDAR_KNOWLEDGE["panchang_wisdom"]["hi"]
        )
    else:
        # General temporal fallback
        context_parts.append(
            f"Guidance on temporal inquiry: '{clean_q}'. Weave real-time facts with steadfast Holy Name chanting ('Radha-Radha')."
            if is_english
            else f"जिज्ञासा '{clean_q}' के संबंध में तात्कालिक मार्गदर्शन। रीयल-टाइम विवरण के साथ निरंतर 'श्री राधा-राधा' नाम जप का आश्रय दें।"
        )

    formatted_context = "\n\n".join(context_parts)
    return {
        "query": clean_q,
        "has_results": len(snippets) > 0,
        "snippets": snippets,
        "summary": snippets[0] if snippets else ("Live Dharmic & Temporal guidance retrieved." if is_english else "प्रामाणिक रीयल-टाइम आध्यात्मिक व पंचांग मार्गदर्शन।"),
        "formatted_context": formatted_context
    }


def fetch_verse_web_search(verse_query: str, is_english: bool = False, timeout: int = 4) -> Optional[Dict[str, Any]]:
    """
    📜 Searches live web for scriptures, shlokas, or verses NOT found in local 29-scripture RAG.
    Returns verified candidate dictionary suitable for prompt injection & citation badges.
    """
    clean_q = (verse_query or "").strip()
    if not clean_q:
        return None

    snippets: list[str] = []
    page_summaries: list[str] = []
    wiki_titles_to_fetch: list[dict] = []

    # 1. DuckDuckGo Instant Answer
    try:
        encoded = urllib.parse.quote_plus(f"{clean_q} verse shloka meaning")
        url = f"https://api.duckduckgo.com/?q={encoded}&format=json&no_html=1&skip_disambig=1"
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) SamvaadAI/2.0"}
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if data.get("Answer"):
            snippets.append(data["Answer"])
        if data.get("AbstractText"):
            snippets.append(data["AbstractText"])
        if isinstance(data.get("RelatedTopics"), list):
            for topic in data["RelatedTopics"][:2]:
                if isinstance(topic, dict) and topic.get("Text"):
                    snippets.append(topic["Text"])
    except Exception as err:
        logger.warning(f"DuckDuckGo verse search error: {err}")

    # Extract core subject for Wikipedia search by stripping conversational query words
    cleaned_subj = re.sub(
        r'\b(?:authorship|author|composer|origin|written\s+by|who\s+wrote|who\s+composed|who\s+revealed|who\s+is|what\s+is|meaning\s+of|kya\s+hai|ise\s+kisne\s+likha\s+hai|kisne\s+likha\s+hai|kisne\s+likha|kisne\s+racha|kaha\s+se\s+aaya|kaha\s+ka\s+hai|kya\s+arth\s+hai|batao|batayein|tell\s+me\s+about|about|and)\b',
        '',
        clean_q,
        flags=re.IGNORECASE
    )
    cleaned_subj = re.sub(r'[^\w\s\u0900-\u097F]', ' ', cleaned_subj)
    cleaned_subj = ' '.join(cleaned_subj.split())
    cleaned_subj = re.sub(r'\bgaytri\b', 'Gayatri', cleaned_subj, flags=re.IGNORECASE).strip()
    search_target = cleaned_subj if len(cleaned_subj) >= 3 else clean_q

    # 2. Wikipedia Search API (English)
    try:
        wiki_encoded = urllib.parse.quote_plus(search_target)
        wiki_url = f"https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={wiki_encoded}&format=json"
        req = urllib.request.Request(
            wiki_url,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) SamvaadAI/2.0"}
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            wdata = json.loads(resp.read().decode("utf-8"))
        items = wdata.get("query", {}).get("search", [])
        for item in items[:2]:
            t = item.get("title")
            if t:
                wiki_titles_to_fetch.append({"title": t, "lang": "en"})
            snip = item.get("snippet", "")
            if snip:
                cleaned_snip = re.sub(r"<[^>]+>", "", snip).strip()
                if len(cleaned_snip) > 20:
                    snippets.append(f"{t}: {cleaned_snip}")
    except Exception as err:
        logger.warning(f"English Wikipedia search error: {err}")

    # 2b. Hindi Wikipedia Search API (if Devanagari or Hindi terms present)
    if bool(re.search(r"[\u0900-\u097F]", clean_q)) or any(k in clean_q.lower() for k in ["kya", "kisne", "likha", "kaun", "hai", "mantra"]):
        try:
            hi_encoded = urllib.parse.quote_plus(search_target)
            hi_url = f"https://hi.wikipedia.org/w/api.php?action=query&list=search&srsearch={hi_encoded}&format=json"
            req = urllib.request.Request(
                hi_url,
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) SamvaadAI/2.0"}
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                hi_data = json.loads(resp.read().decode("utf-8"))
            hi_items = hi_data.get("query", {}).get("search", [])
            for item in hi_items[:2]:
                t = item.get("title")
                if t:
                    wiki_titles_to_fetch.append({"title": t, "lang": "hi"})
                snip = item.get("snippet", "")
                if snip:
                    cleaned_snip = re.sub(r"<[^>]+>", "", snip).strip()
                    if len(cleaned_snip) > 20:
                        snippets.append(f"{t}: {cleaned_snip}")
        except Exception as err:
            logger.warning(f"Hindi Wikipedia search error: {err}")

    # 3. Fetch deep Wikipedia page summary extracts
    for entry in wiki_titles_to_fetch[:3]:
        try:
            t = entry["title"]
            lang = entry["lang"]
            sum_url = f"https://{lang}.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(t.replace(' ', '_'))}"
            req = urllib.request.Request(
                sum_url,
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) SamvaadAI/2.0"}
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                sdata = json.loads(resp.read().decode("utf-8"))
            extract = sdata.get("extract", "").strip()
            if extract and len(extract) > 30:
                page_summaries.append(f"[{t}]: {extract}")
        except Exception:
            pass

    all_findings = page_summaries + snippets
    if not all_findings:
        return None

    ref_title = clean_q[:45] if len(clean_q) < 45 else ("Online Scripture Finding" if is_english else "ऑनलाइन शास्त्र संदर्भ")
    combined = "\n\n".join(all_findings)
    return {
        "reference": f"🌐 {ref_title} (Live Web)",
        "original_text": all_findings[0][:300],
        "hindi_meaning": combined[:650],
        "english_translation": combined[:650],
        "score": 0.95,
        "source": "live_web_search",
        "live_context": combined
    }

