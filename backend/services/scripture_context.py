"""
🌸 Scripture Context & Grounding Service
========================================
This module handles retrieving and formatting sacred Hindu scripture verses (RAG)
to ground the AI Guru's responses in authentic spiritual wisdom.

Key Responsibilities:
1. Candidate Retrieval: Queries the live AWS Qdrant 1024-d RAG Gateway with local fallback.
2. Dialogue Formatting: Injects authentic context ('जैसे गीता में भगवान श्रीकृष्ण अर्जुन से कहते हैं...').
3. Prompt Grounding: Inserts the Sanskrit shloka and Hindi meaning cleanly into the LLM prompt.
"""

import os
import re
import time
import logging
from typing import Any, Optional
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("ScriptureContextService")

# High-Concurrency RAG Cache: Stores retrieved scripture groundings to eliminate
# repeated vector searches and network overhead across concurrent seekers.
_GROUNDING_CACHE = {}
_GROUNDING_CACHE_TTL = 3600  # 1 hour
_MAX_GROUNDING_CACHE_SIZE = 500


def clean_verse_text(text: str) -> str:
    """Normalizes Sanskrit/Awadhi verse text onto a clean single line without jagged breaks."""
    if not text:
        return ""
    cleaned = " ".join(text.replace("\r", " ").replace("\n", " ").split())
    cleaned = cleaned.replace("||", "॥").replace("|", "।")
    return cleaned.strip()


def clean_meaning_text(text: str) -> str:
    """Cleans verse meaning by removing verse ID prefixes, OCR artifacts, and normalizing archaic 'Kali' to 'Kaliyug'."""
    if not text:
        return ""
    cleaned = re.sub(r"^[।\d\s.-]+", "", text).strip()
    cleaned = cleaned.replace("? ", ", ").replace("?", "।")
    # Normalize 'age of Kali' / 'in Kali' to 'Kaliyug' / 'Kaliyuga' so seekers never confuse it with Maa Kali
    cleaned = re.sub(r"\b(?:in\s+the\s+age\s+of\s+kali|in\s+the\s+kali\s+age)\b", "in Kaliyug", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b(?:sins\s+of\s+the\s+age\s+of\s+kali|sins\s+of\s+the\s+kali\s+age)\b", "sins of Kaliyug", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b(?:the\s+age\s+of\s+kali|the\s+kali\s+age)\b", "Kaliyug", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b(?:sins\s+of\s+kali)\b", "sins of Kaliyug", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b(?:afflictions\s+of\s+kali)\b", "afflictions of Kaliyug", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b(?:terrors\s+of\s+kali)\b", "terrors of Kaliyug", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b(?:evils\s+of\s+kali)\b", "evils of Kaliyug", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b(?:age\s+of\s+kali)\b", "Kaliyug", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b(?:in\s+kali)\b", "in Kaliyug", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bkali\s+yuga\b", "Kaliyuga", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bkali\s+yug\b", "Kaliyug", cleaned, flags=re.IGNORECASE)
    cleaned = " ".join(cleaned.split())
    return cleaned.strip()


def _normalize_gateway_hit(best: dict) -> dict:
    """Formats a raw hit from the AWS RAG gateway into standard dictionary schema."""
    diag = best.get("dialogue") or {}
    return {
        "id": best.get("id"),
        "reference": best.get("reference"),
        "original_text": best.get("original_text", ""),
        "hindi_meaning": best.get("hindi_meaning", ""),
        "english_translation": best.get("english_translation", ""),
        "discourse_role": diag,
        "dialogue": diag,
        "scripture_id": best.get("scripture_id", ""),
        "match_type": "sota_rerank",
        "score": best.get("blended_score") or best.get("rerank_score") or best.get("vector_score", 0.0),
    }


def retrieve_scripture_candidates(
    query: str,
    perf: Any = None,
    top_k: int = 1,
) -> list[dict]:
    """
    Retrieves scripture verses via Universal Query Perfection + Dual Retrieval:
    1. Primary: Live AWS 1024-d SOTA RAG Gateway (Qdrant on EC2).
    2. Fallback: Local Hybrid Vector + BM25 retrieval.
    """
    search_query = query
    scripture_filter = "all"
    filter_is_exact = False

    if perf is None:
        try:
            from rag_engine.query_perfection import perfect_query
            perf = perfect_query(query)
        except Exception as e:
            logger.warning(f"Query perfection skipped: {e}")

    if perf is not None:
        search_query = getattr(perf, "combined_search_query", "") or query
        scripture_filter = getattr(perf, "scripture_filter", "all") or "all"
        filter_is_exact = bool(getattr(perf, "scripture_is_exact", False))

    # 1. Try Live AWS 1024-d SOTA RAG Gateway (if configured and active)
    rag_url = os.getenv("RAG_GATEWAY_URL", "").strip()
    if rag_url:
        try:
            import requests
            r = requests.post(
                rag_url,
                json={
                    "query": search_query,
                    "scripture": scripture_filter or "all",
                    "top_k": max(1, top_k),
                    "rerank": True,
                },
                timeout=8.0
            )
            if r.status_code == 200:
                data = r.json()
                results = data.get("results", [])
                if results:
                    logger.info(f"[+] Successfully retrieved {len(results)} verses from AWS RAG Gateway ({rag_url})")
                    return [_normalize_gateway_hit(hit) for hit in results[:max(1, top_k)]]
                if data.get("rejected"):
                    logger.warning(f"[!] Gateway rejected scripture filter '{scripture_filter}'.")
                    return []
        except Exception as e:
            logger.warning(f"[!] AWS RAG gateway ({rag_url}) lookup failed: {e}. Trying Oracle Fallback...")

    # 1b. Try Cloud Run / Fallback RAG Gateway (only when primary RAG_GATEWAY_URL wasn't set or failed)
    oracle_rag_url = os.getenv("ORACLE_RAG_URL", "https://samvaad-rag-923160450523.us-central1.run.app/rag/search")

    if oracle_rag_url and oracle_rag_url != rag_url:
        try:
            import requests
            r = requests.post(
                oracle_rag_url,
                json={
                    "query": search_query,
                    "scripture": scripture_filter or "all",
                    "top_k": max(1, top_k),
                    "rerank": True,
                },
                headers={"ngrok-skip-browser-warning": "true"},
                timeout=6.0
            )
            if r.status_code == 200:
                data = r.json()
                results = data.get("results", [])
                if results:
                    logger.info(f"[+] Successfully retrieved {len(results)} verses from Oracle Fallback RAG ({oracle_rag_url})")
                    return [_normalize_gateway_hit(hit) for hit in results[:max(1, top_k)]]
                if data.get("rejected"):
                    return []
        except Exception as e:
            logger.warning(f"[!] Oracle Fallback RAG ({oracle_rag_url}) failed: {e}. Falling back to local engine...")

    # 2. Local Agentic RAG Loop Engine (Autonomous Multi-Iteration Search, Evaluation, & Refinement)
    try:
        from samvaad_rag_system.engine.agentic_rag_router import SamvaadQueryUnderstandingAgent
        agent = SamvaadQueryUnderstandingAgent()
        dataset = agent.execute_agentic_rag_loop(query=query, max_iterations=3)
        if dataset.is_perfect_dataset and dataset.reference:
            diag = dataset.dialogue or {}
            return [{
                "id": dataset.id,
                "reference": dataset.reference,
                "original_text": dataset.original_text,
                "hindi_meaning": dataset.hindi_meaning,
                "english_translation": dataset.english_translation,
                "discourse_role": diag,
                "dialogue": diag,
                "dialogue_intro": dataset.dialogue_intro,
                "practical_application": dataset.practical_application,
                "scripture_id": dataset.scripture_id,
                "match_type": "agentic_rag_loop",
                "score": dataset.score,
                "relevance_grade": dataset.relevance_grade,
                "iteration_count": dataset.iteration_count,
                "is_perfect_dataset": dataset.is_perfect_dataset,
                "agent_reflections": dataset.agent_reflections,
            }]
    except Exception as e:
        logger.warning(f"Agentic RAG loop lookup error: {e}")

    # 3. Direct Fallback to Local Hybrid Retrieval
    try:
        from rag_scriptures.code.retrieve_hybrid import retrieve
        hit = retrieve(search_query)
        if hit:
            diag = hit.get("dialogue") or hit.get("discourse_role") or {}
            return [{
                "id": hit.get("id"),
                "reference": hit.get("reference"),
                "original_text": hit.get("original_text", ""),
                "hindi_meaning": hit.get("hindi_meaning", ""),
                "english_translation": hit.get("english_translation", ""),
                "discourse_role": diag,
                "dialogue": diag,
                "scripture_id": hit.get("scripture_id", ""),
                "match_type": hit.get("_retrieval", {}).get("match_type", "semantic"),
                "score": hit.get("_retrieval", {}).get("score", 0.0),
            }]
    except Exception as e:
        logger.warning(f"Local scripture grounding lookup skipped: {e}")

    if filter_is_exact:
        logger.info(f"[*] No verse found within explicitly requested '{scripture_filter}'.")
    return []


def get_scripture_grounding(query: str, perf: Any = None) -> dict | None:
    """Returns the single best scripture verse for the query."""
    hits = retrieve_scripture_candidates(query, perf=perf, top_k=1)
    return hits[0] if hits else None


def get_scripture_context_intro(scripture: dict | None, query_lang: str = "hindi") -> str:
    """
    Generates authentic narrative introduction mimicking dialogue context in holy scriptures:
    e.g. 'जैसे श्रीमद्भगवद्गीता में भगवान श्रीकृष्ण अर्जुन से कहते हैं कि —'
    """
    if not scripture:
        return ""
    
    sc_id = str(scripture.get("scripture_id", "")).lower()
    ref = scripture.get("reference", "")
    role = scripture.get("dialogue") or scripture.get("discourse_role") or {}
    speaker = str(role.get("speaker", "")).lower() if isinstance(role, dict) else ""
    is_eng = query_lang == "english"

    # Shrimad Bhagavad Gita
    if "gita" in sc_id or "gita" in ref.lower():
        if "dhritarashtra" in speaker:
            return "Just as King Dhritarashtra asks Sanjaya at the beginning of the Bhagavad Gita —" if is_eng else "जैसे श्रीमद्भगवद्गीता के आरंभ में राजा धृतराष्ट्र संजय से पूछते हैं कि —"
        elif "arjuna" in speaker:
            return "Just as Arjuna speaks his heartfelt anguish to Shri Krishna in the Bhagavad Gita —" if is_eng else "जैसे श्रीमद्भगवद्गीता में व्याकुल होकर अर्जुन भगवान श्रीकृष्ण से कहते हैं कि —"
        elif "sanjaya" in speaker:
            return "Just as Sanjaya describes the divine scene to King Dhritarashtra in the Bhagavad Gita —" if is_eng else "जैसे श्रीमद्भगवद्गीता में संजय राजा धृतराष्ट्र से कहते हैं कि —"
        return "Just as Bhagavan Shri Krishna reveals to Arjuna in the Shrimad Bhagavad Gita —" if is_eng else "जैसे श्रीमद्भगवद्गीता में भगवान श्रीकृष्ण अर्जुन से कहते हैं कि —"

    # Shri Ramcharitmanas
    if "ramcharitmanas" in sc_id or "ramcharitmanas" in ref.lower() or "manas" in ref.lower():
        if "shiva" in speaker:
            return "Just as Lord Shiva enlightens Devi Parvati in the Ramcharitmanas —" if is_eng else "जैसे श्री रामचरितमानस में भगवान शिव माता पार्वती को समझाते हुए कहते हैं कि —"
        elif "bhushundi" in speaker:
            return "Just as Kakabhushundi Ji narrates the divine glory to Garuda Ji in the Ramcharitmanas —" if is_eng else "जैसे श्री रामचरितमानस में काकभुशुण्डि जी गरुड़ जी को समझाते हुए कहते हैं कि —"
        return "Just as Goswami Tulsidas Ji proclaims in the Shri Ramcharitmanas —" if is_eng else "जैसे गोस्वामी तुलसीदास जी श्री रामचरितमानस में कहते हैं कि —"

    return ""


def inject_scripture_prompt(
    system_prompt: str,
    scripture: dict | None,
    query_lang: str = "hindi",
    supporting_scriptures: list[dict] | None = None
) -> str:
    """Injects formatted scripture grounding or real-time live calendar facts into the system prompt."""
    if not scripture:
        return system_prompt

    is_english = query_lang == "english"

    # 1. Live Online Search Context (Injected when Groq Query Understanding Agent requested real-time facts or external scriptures)
    if scripture.get("live_context") or scripture.get("source") == "live_web_search":
        live_info = scripture.get("live_context") or scripture.get("hindi_meaning") or scripture.get("english_translation") or ""
        ref_name = scripture.get("reference", "Live Web Search")
        if is_english:
            block = f"""
================================================================================
【VERIFIED LIVE ONLINE SCRIPTURE & KNOWLEDGE FINDINGS ({ref_name})】
{live_info}

INSTRUCTION: Address the seeker with warmth and fatherly affection in Pujya Maharaj Ji's voice.
Accurately communicate the authentic facts from the verified findings above (such as the authentic
author/revealer/rishi, the sacred text/mandal/veda, and spiritual meaning). Never invent or confuse
unrelated authors or scriptures (e.g. do not misattribute to Tulsidas unless asked about Ramcharitmanas).
Weave holy devotion, duty, and steadfast Holy Name chanting ('Radha-Radha') into your guidance.
================================================================================
"""
        else:
            block = f"""
================================================================================
【सत्यापित लाइव ऑनलाइन शास्त्र एवं प्रामाणिक ज्ञान ({ref_name})】
{live_info}

निर्देश: साधक को पूज्य महाराज जी की वात्सल्यमयी व करुणामयी वाणी में उत्तर दें।
उपरोक्त सत्यापित ऑनलाइन तथ्यों (जैसे मन्त्र/ग्रन्थ के प्रामाणिक दृष्टा ऋषि, वेद/मंडल/शास्त्र का नाम, और आध्यात्मिक मर्म)
को स्पष्ट, सत्य व प्रामाणिक रूप से समझाएं। किसी असंबंधित रचयिता या ग्रन्थ का भ्रम न फैलाएं (जैसे गायत्री मन्त्र के दृष्टा
ब्रह्मर्षि विश्वामित्र हैं, ऋग्वेद ३.६२.१०; इसमें तुलसीदास जी या किसी अन्य ग्रन्थ को न जोड़ें)।
साधक को निष्काम भाव और निरंतर भगवन्नाम ('श्री राधा-राधा') जप का दृढ़ आश्रय प्रदान करें।
================================================================================
"""
        return system_prompt + "\n" + block

    orig_text = clean_verse_text(scripture.get("original_text", ""))
    
    if is_english:
        meaning = (
            clean_meaning_text(scripture.get("english_translation", ""))
            or clean_meaning_text(scripture.get("hindi_meaning", ""))
        )
    else:
        meaning = (
            clean_meaning_text(scripture.get("hindi_meaning", ""))
            or clean_meaning_text(scripture.get("english_translation", ""))
        )

    ref = scripture.get("reference", "Sacred Scripture")
    context_intro = get_scripture_context_intro(scripture, query_lang)

    if is_english:
        block = f"""
================================================================================
【MANDATORY SCRIPTURAL GROUNDING (RAG)】
Scripture: {ref}
Narrative Context: {context_intro}
Original Verse: **« {orig_text} »**
Meaning: **Meaning —** "{meaning}"

INSTRUCTION: You MUST organically weave this exact Sanskrit verse **« {orig_text} »**
and its meaning into your spiritual response. Never omit it.
================================================================================
"""
    else:
        block = f"""
================================================================================
【अनिवार्य शास्त्र प्रमाण (RAG)】
ग्रंथ: {ref}
कथा प्रसंग: {context_intro}
मूल श्लोक: **« {orig_text} »**
भावार्थ: **अर्थात् —** "{meaning}"

निर्देश: आपको अपने उत्तर में इस पावन श्लोक **« {orig_text} »** और इसके भावार्थ को 
सत्संग की शैली में अनिवार्य रूप से समाहित करना है।
================================================================================
"""
    return system_prompt + "\n" + block


def prepare_grounding(user_query: str, conversation_history: Optional[list] = None) -> dict:
    """
    Agentic RAG Grounding with In-Memory Concurrency Caching:
    1. Checks _GROUNDING_CACHE to serve concurrent seekers in 0ms for common inquiries.
    2. Uses Groq Query Understanding Agent with Conversational History Memory to decide:
       - Should we retrieve or skip? (Avoids forced shlokas on greetings).
       - Does this query or ongoing dialogue state demand live online facts? (Ekadashi dates, Sutak timings, temple darshan).
       - What strategy? (Exact citation vs Dense Hybrid vs Satsang QA vs Live Online Search).
    3. Iterative reflection: Rejects low-confidence verses (< 0.25) to eliminate hallucinations.
    """
    # 0. Check In-Memory RAG Concurrency Cache
    normalized_q = " ".join(user_query.strip().lower().split())
    now = time.time()
    if normalized_q in _GROUNDING_CACHE:
        cached_entry = _GROUNDING_CACHE[normalized_q]
        if now - cached_entry["ts"] < _GROUNDING_CACHE_TTL:
            logger.info(f"[*] RAG Cache Hit for query: '{normalized_q[:35]}' (0ms instant return)")
            return cached_entry["data"]

    perf = None
    verse_count = 1
    wants_multiple = False
    decision = None

    # Step 1: Agentic Query Understanding & Plan
    try:
        from samvaad_rag_system.engine.agentic_rag_router import SamvaadQueryUnderstandingAgent
        agent = SamvaadQueryUnderstandingAgent()
        decision = agent.analyze_and_plan(user_query, conversation_history)

        # A: If Groq agent decides to skip retrieval (e.g. casual greeting "राधे राधे"), return immediately
        if decision.retrieval_strategy == "SKIP":
            logger.info(f"[*] Agentic RAG: Skipped retrieval for query '{user_query}' ({decision.agent_reasoning})")
            res = {
                "perf": None,
                "primary": None,
                "supporting": [],
                "verse_count": 0,
                "wants_multiple": False,
                "retrieved": 0,
                "agent_decision": None,
            }
            _GROUNDING_CACHE[normalized_q] = {"ts": now, "data": res}
            return res

        # B: If Agent decides that dynamic online facts/verses are required
        if getattr(decision, "needs_online_search", False) or decision.retrieval_strategy == "LIVE_WEB_SEARCH":
            logger.info(f"[*] Agentic RAG: Agent commanded LIVE ONLINE SEARCH for: '{user_query}'")
            from backend.services.dharmic_search import fetch_verse_web_search, fetch_dharmic_web_results
            search_query = getattr(decision, "online_search_query", "") or user_query
            
            # If the factual inquiry relates to a verse, mantra, or sacred text, fetch verse commentary
            web_verse = fetch_verse_web_search(search_query)
            if web_verse:
                res = {
                    "perf": None,
                    "primary": web_verse,
                    "supporting": [],
                    "verse_count": 1,
                    "wants_multiple": False,
                    "retrieved": 1,
                    "agent_decision": decision,
                    "needs_online_search": True,
                    "live_search": web_verse,
                }
                _GROUNDING_CACHE[normalized_q] = {"ts": now, "data": res}
                return res

            web_results = fetch_dharmic_web_results(search_query)
            fake_primary = {
                "reference": "Hindu Panchang & Live Dharmic Calendar",
                "live_context": web_results.get("formatted_context", ""),
                "original_text": "",
                "hindi_meaning": web_results.get("summary", ""),
            }
            res = {
                "perf": None,
                "primary": fake_primary,
                "supporting": [],
                "verse_count": 0,
                "wants_multiple": False,
                "retrieved": 1,
                "agent_decision": decision,
                "needs_online_search": True,
                "live_search": web_results,
            }
            _GROUNDING_CACHE[normalized_q] = {"ts": now, "data": res}
            return res


    except Exception as e:
        logger.warning(f"Agentic router fallback: {e}")

    # Step 2: Query Perfection (if available)
    try:
        from rag_engine.query_perfection import perfect_query
        perf = perfect_query(user_query)
        verse_count = max(1, int(getattr(perf, "verse_count", 1) or 1))
        wants_multiple = bool(getattr(perf, "wants_multiple", False))
    except Exception as e:
        logger.warning(f"Query perfection unavailable, defaulting to single verse: {e}")

    # Step 3: Retrieve candidate verses using Agent's enriched search query
    search_query = getattr(decision, "optimized_search_query", "") or user_query
    hits = retrieve_scripture_candidates(search_query, perf=perf, top_k=verse_count)

    # Step 4: Iterative Agent Reflection (Filter low-confidence verses < 0.25 to prevent hallucinations)
    rerank_floor = 0.25
    filtered_hits = []
    for h in hits:
        score = float(h.get("score", 0.0) or 0.0)
        # Rerank floor 0.25 confirms genuine scriptural relevance
        if score >= rerank_floor or not h.get("match_type"):
            filtered_hits.append(h)
        else:
            logger.info(f"[!] Agentic RAG rejected low-confidence verse {h.get('reference')} (Score: {score:.4f} < {rerank_floor})")

    primary = filtered_hits[0] if filtered_hits else None
    supporting = filtered_hits[1:] if (wants_multiple and len(filtered_hits) > 1) else []

    # 🌟 DYNAMIC KNOWLEDGE GAP RESOLUTION FOR SCRIPTURES:
    # If seeker asked for a verse/shloka or scriptural proof that was NOT found in local 29 scriptures,
    # autonomously search live web for authentic shloka & commentary
    if not primary:
        seeker_wants_verse = bool(re.search(
            r"(?:verse|verses|shlok|shloka|shlokas|doha|chaupai|stotram|mantra|सूक्त|श्लोक|दोहा|चौपाई|अर्थ|मंत्र|proof|प्रमाण|gita|ramayan|ashtavakra|yoga\s*vasistha|upanishad|gayatri|गायत्री|kisne|likha|who\s*wrote|ved|veda|rigveda|samaveda)",
            user_query,
            re.I
        )) or getattr(decision, "needs_scripture_shlok", False)

        if seeker_wants_verse:
            try:
                from backend.services.dharmic_search import fetch_verse_web_search
                web_verse = fetch_verse_web_search(search_query or user_query)
                if web_verse:
                    logger.info(f"[*] Agentic RAG: Retrieved missing scripture verse via Live Web Search: {web_verse.get('reference')}")
                    primary = web_verse
                    filtered_hits = [web_verse]
            except Exception as e:
                logger.warning(f"Live web verse search fallback error: {e}")

    # Safe isolated result: Only contains pure scripture citations, never user queries
    result = {
        "perf": None,
        "primary": primary,
        "supporting": supporting,
        "verse_count": len(filtered_hits),
        "wants_multiple": wants_multiple,
        "retrieved": len(filtered_hits),
        "agent_decision": None,
    }

    # Store in concurrency cache (with LRU eviction if oversized)
    if len(_GROUNDING_CACHE) >= _MAX_GROUNDING_CACHE_SIZE:
        oldest_keys = sorted(_GROUNDING_CACHE.keys(), key=lambda k: _GROUNDING_CACHE[k]["ts"])[:100]
        for k in oldest_keys:
            _GROUNDING_CACHE.pop(k, None)
    _GROUNDING_CACHE[normalized_q] = {"ts": now, "data": result}

    return result
