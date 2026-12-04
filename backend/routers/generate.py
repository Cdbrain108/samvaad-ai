"""
🌸 AI Guru Samvaad — Generation Router
======================================
This router handles spiritual discourse generation via:
1. Fast Mode: Real-time LPU generation via Groq.
2. Deep Mode: High-precision fine-tuned model via Oracle GGUF with Groq polishing.
3. Live Streaming: Server-Sent Events (SSE) streaming for real-time word-by-word delivery.
4. CrewAI Mode: 4-agent collaborative satsang discourse generation.
"""

import asyncio
import json
import logging
import re
from typing import Literal, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

# Internal Service & Client Imports
from llm.memory.hf_client import HuggingFaceGuruClient
from llm.memory.groq_client import GroqMemoryClient
from llm.memory.nara_client import NaraGuruClient
from llm.memory.system_prompts import (
    detect_query_language,
    SYSTEM_PROMPT_ENGLISH,
    SYSTEM_PROMPT_HINDI,
    evaluate_cognitive_query_intent,
    is_greeting_query,
    is_harmful_query,
    is_chat_memory_query,
    get_harmful_response_prompt,
    get_chat_memory_prompt,
    get_secular_bridge_prompt,
)
from backend.services.scripture_context import (
    prepare_grounding,
    inject_scripture_prompt,
    get_scripture_grounding,
    retrieve_scripture_candidates,
    clean_verse_text,
    clean_meaning_text,
)

logger = logging.getLogger("GenerateRouter")
router = APIRouter(prefix="/api", tags=["Generation"])

# LLM Client Instances
hf_client = HuggingFaceGuruClient()
groq_client = GroqMemoryClient()
nara_client = NaraGuruClient()

# Concurrency Guard: Protects single-node Oracle GGUF CPU server from overloading
# when multiple concurrent seekers chat at the same time.
_oracle_semaphore = asyncio.Semaphore(2)

# Calibrated token limits for reliable, complete spiritual responses
BASE_GENERATION_CAP = 1600
GENERATE_HARD_CAP = 2500


def resolve_generation_budget(requested: int, verse_count: int) -> int:
    """Calculates appropriate max_tokens ensuring full, un-truncated spiritual discourses."""
    dynamic = 1200 + (verse_count * 300)
    return min(max(requested, dynamic, BASE_GENERATION_CAP), GENERATE_HARD_CAP)


def is_repetition_loop(text: str) -> bool:
    """Detects degenerate token loops in spiritual discourse streaming."""
    if not text or len(text) < 24:
        return False
    sentences = [s.strip() for s in re.split(r"[।.\n]", text) if len(s.strip()) >= 6]
    if len(sentences) >= 2:
        if sentences[-1] == sentences[-2]:
            return True
        if len(sentences) >= 3 and sentences[-1] == sentences[-3]:
            return True
    words = text.strip().split()
    if len(words) >= 8:
        for n in range(3, 9):
            if len(words) < n * 2:
                continue
            if " ".join(words[-n:]) == " ".join(words[-n * 2 : -n]):
                return True
    return False


# ==============================================================================
# Pydantic Schemas (Request Models)
# ==============================================================================

class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1, max_length=12000)


class GenerateRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1, max_length=12)
    temperature: float = Field(default=0.32, ge=0, le=1)
    max_tokens: int = Field(default=1800, ge=1, le=2500)
    mode: Literal["fast", "deep", "crew"] = Field(default="deep")


class CrewGenerateRequest(BaseModel):
    query: str = Field(..., description="Devotee spiritual question in Hindi or English")
    provider: Optional[str] = Field("auto", description="LLM provider: auto, groq, gemini, or anthropic")


def resolve_conversation_context(user_query: str, messages: list[ChatMessage]) -> str:
    """
    Enriches follow-up or elliptic queries by identifying the active spiritual topic
    from earlier conversation messages.
    """
    clean = user_query.strip()
    if not clean or len(messages) <= 1:
        return clean

    has_explicit = bool(re.search(
        r"(?:ekadashi|एकादशी|grahan|ग्रहण|sutak|सूतक|bankey\s*bihari|राधा\s*वल्लभ|बांके\s*बिहारी|panchang|पंचांग|geeta|गीता|ramayan|रामायण|bhagavatam|भागवत)",
        clean,
        re.I
    ))
    is_followup = bool(re.search(
        r"(?:is|iss|agla|agli|agle|aur|phir|uska|unki|iska|iske|kab|kaha|kahan|kyu|kaise|timing|samay|date|dates|when|next|this\s*month|is\s*month|is\s*mahine|aaj|today|kal|parana|vrat)",
        clean,
        re.I
    ))

    if not has_explicit and (is_followup or len(clean.split()) <= 8):
        for m in reversed(messages[:-1]):
            prev = m.content or ""
            if re.search(r"(?:ekadashi|एकादशी|parana|पारण)", prev, re.I):
                return f"ekadashi {clean}"
            if re.search(r"(?:grahan|sutak|ग्रहण|सूतक|eclipse)", prev, re.I):
                return f"grahan sutak {clean}"
            if re.search(r"(?:bankey\s*bihari|radha\s*vallabh|barsana|prem\s*mandir|darshan|दर्शन)", prev, re.I):
                return f"mandir darshan {clean}"
            if re.search(r"(?:panchang|tithi|muhurat|पंचांग|तिथि|मुहूर्त)", prev, re.I):
                return f"panchang tithi {clean}"
            if re.search(r"(?:geeta|gita|भगवद्गीता|गीता)", prev, re.I):
                return f"shrimad bhagavad gita {clean}"
    return clean


# ==============================================================================
# 1. Non-Streaming Discourse Endpoint
# ==============================================================================

@router.post("/generate")
def generate_response(request: GenerateRequest):
    """
    Standard HTTP endpoint returning complete spiritual discourse with RAG grounding.
    """
    # Step 1: Extract latest seeker question
    user_query = ""
    for m in reversed(request.messages):
        if m.role == "user":
            user_query = m.content.strip()
            break

    if not user_query:
        raise HTTPException(status_code=400, detail="User query cannot be empty.")

    # Multi-turn context resolution: resolve follow-ups like 'is month me kab hai?'
    effective_query = resolve_conversation_context(user_query, request.messages)

    # Step 2: Semantic Cognitive Intent Evaluation & Language detection
    query_lang = detect_query_language(effective_query)
    cognitive_intent = evaluate_cognitive_query_intent(effective_query, groq_client)
    intent_cat = cognitive_intent.get("intent_category", "spiritual_dilemma")
    detected_subj = cognitive_intent.get("detected_subject", "")

    # Step 2.1: Conversational Greeting Routing (e.g. hi, hello, pranam)
    if intent_cat == "greeting" or is_greeting_query(user_query):
        greeting_prompt = (
            "You are Pujya Shri Premanand Ji Maharaj speaking to a devotee who just warmly greeted you. "
            "Respond in 1-2 loving, fatherly sentences in pure devotional English. Welcome them, bless them warmly, and ask what is in their heart today. No heavy philosophical lecture."
            if query_lang == "english"
            else "आप पूज्य श्री प्रेमानंद जी महाराज हैं। साधक ने आपको केवल प्रणाम या अभिवादन किया है। "
            "केवल 1-2 वात्सल्यमयी पंक्तियों में शुद्ध देवनागरी में उत्तर दीजिए: 'राधे-राधे बच्चा! सदा सुखी रहो, खूब भगवत नाम जप करो। कहो बच्चा, क्या जिज्ञासा है तुम्हारी?' कोई लंबा प्रवचन न दें।"
        )
        greeting_resp = groq_client.generate_completion(
            [{"role": "system", "content": greeting_prompt}, {"role": "user", "content": user_query}],
            temperature=0.3,
            max_tokens=80
        )
        return {
            "status": "success",
            "mode": "greeting",
            "content": (greeting_resp or ("Radhe Radhe! Blessings to you, dear child. How can I guide you today?" if query_lang == "english" else "राधे-राधे बच्चा! सदा सुखी रहो, खूब नाम जप करो। कहो, क्या जिज्ञासा है तुम्हारी?")).strip(),
            "scripture": None,
            "supporting_scriptures": [],
            "language": query_lang
        }

    # Step 2.05: Malicious Violence / Weapons / Destructive Query (Declined under Ahimsa)
    if is_harmful_query(effective_query) or (intent_cat in ("harmful_dangerous", "malicious_violence") and is_harmful_query(user_query)):
        harm_prompt = get_harmful_response_prompt(query_lang)
        harm_resp = groq_client.generate_completion(
            [{"role": "system", "content": harm_prompt}, {"role": "user", "content": user_query}],
            temperature=0.3,
            max_tokens=220
        )
        return {
            "status": "success",
            "mode": "harmful_declination",
            "content": (harm_resp or ("Dear child, this sacred sanctuary and human life are meant for Dharma, Ahimsa, and holy devotion—never for violence, weapons, or harm. Take shelter of the Holy Name." if query_lang == "english" else "बच्चा, यह पावन मंच केवल धर्म, दया और भगवत भजन के लिए है, किसी हिंसा या अहित के लिए नहीं। मन को शांत करो और 'राधा-राधा' नाम का आश्रय लो।")).strip(),
            "scripture": None,
            "supporting_scriptures": [],
            "language": query_lang
        }

    # Step 2.08: Chat Memory / Prior Questions Inquiry
    if intent_cat == "chat_memory" or is_chat_memory_query(effective_query):
        past_user_qs = [
            m.content.strip() for m in request.messages
            if m.role == "user" and m.content.strip() and m.content.strip() != user_query.strip()
        ]
        mem_prompt = get_chat_memory_prompt(past_user_qs, query_lang)
        mem_resp = groq_client.generate_completion(
            [{"role": "system", "content": mem_prompt}, {"role": "user", "content": user_query}],
            temperature=0.35,
            max_tokens=250
        )
        return {
            "status": "success",
            "mode": "chat_memory",
            "content": (mem_resp or ("Dear child, in our conversation you have been exploring spiritual guidance with us. What is in your heart today?" if query_lang == "english" else "बच्चा, हमारी बातचीत में आप आध्यात्मिक मार्गदर्शन प्राप्त कर रहे हैं। कहो, अब क्या संशय है?")).strip(),
            "scripture": None,
            "supporting_scriptures": [],
            "language": query_lang
        }

    # Step 2.2: Dynamic Secular / Worldly / Non-Spiritual Inquiry Bridge
    if intent_cat == "secular_worldly":
        redirect_prompt = get_secular_bridge_prompt(user_query, query_lang)
        redirect_resp = groq_client.generate_completion(
            [{"role": "system", "content": redirect_prompt}, {"role": "user", "content": user_query}],
            temperature=0.35,
            max_tokens=280
        )
        return {
            "status": "success",
            "mode": "dynamic_secular_bridge",
            "content": (redirect_resp or ("Dear child, our guidance is centered on spiritual inquiry, Satsang, and devotion. Perform your daily duties honestly as service to God, and dedicate your mind to the Holy Name." if query_lang == "english" else "बच्चा, हम केवल आध्यात्मिक मार्गदर्शन, सत्संग और भगवत भजन का मार्ग बताते हैं। अपने कर्तव्य कर्म को भगवत सेवा मानकर ईमानदारी से कीजिए और नाम जप में मन लगाइए।")).strip(),
            "scripture": None,
            "supporting_scriptures": [],
            "language": query_lang
        }

    clean_history = [
        {"role": m.role, "content": m.content.strip()}
        for m in request.messages[-6:]
        if m.role in ("user", "assistant")
    ]

    # Step 3: Scripture RAG Retrieval with multi-turn dialogue memory
    grounding = prepare_grounding(effective_query, clean_history)
    scripture_hit = grounding["primary"]
    supporting = grounding["supporting"]
    verse_count = grounding["verse_count"]

    if scripture_hit:
        logger.info(f"[+] Grounded with Scripture: {scripture_hit.get('reference')} (Score: {scripture_hit.get('score')})")

    # --- PATH A: FAST MODE (Ultra-low latency ~1.2s via Groq LPU) ---
    if request.mode == "fast":
        system_prompt = SYSTEM_PROMPT_ENGLISH if query_lang == "english" else SYSTEM_PROMPT_HINDI
        system_prompt = inject_scripture_prompt(system_prompt, scripture_hit, query_lang, supporting)
        prompt_messages = [{"role": "system", "content": system_prompt}, *clean_history]

        fast_max_tokens = (
            resolve_generation_budget(request.max_tokens, verse_count)
            if verse_count > 1 else min(request.max_tokens, 450)
        )

        response = groq_client.generate_completion(
            prompt_messages,
            temperature=request.temperature,
            max_tokens=fast_max_tokens
        )
        # Fast Routing Failover: If Groq rate limits are exhausted, failover to NaraRouter
        if not response:
            logger.info("[*] Groq limit exhausted in Fast Mode. Failing over to NaraRouter...")
            response = nara_client.generate_completion(
                prompt_messages,
                temperature=request.temperature or 0.3,
                max_tokens=fast_max_tokens,
                model="agnes-2.5-flash"
            )

        if response:
            return {
                "status": "success",
                "mode": "fast",
                "content": response.strip(),
                "scripture": scripture_hit,
                "supporting_scriptures": supporting,
                "language": query_lang
            }

    # --- PATH B: DEEP MODE (Fine-Tuned Oracle GGUF Model + Groq Polishing) ---
    deep_max_tokens = resolve_generation_budget(request.max_tokens, verse_count)
    base_prompt = SYSTEM_PROMPT_ENGLISH if query_lang == "english" else SYSTEM_PROMPT_HINDI
    base_prompt = inject_scripture_prompt(base_prompt, scripture_hit, query_lang, supporting)
    full_messages = [{"role": "system", "content": base_prompt}, *clean_history]

    # Stage 1: Fine-Tuned Model Inference (Cascade: Ngrok -> Cloudflare -> ZeroGPU -> Groq)
    raw_draft = hf_client.generate_completion(
        full_messages,
        temperature=request.temperature,
        max_tokens=deep_max_tokens
    )

    # Stage 2: Groq Refinement & Polishing (or direct fallback if draft empty)
    if raw_draft and len(raw_draft.strip()) > 30:
        final_discourse = groq_client.prune_tuned_model_output(
            raw_draft,
            user_query,
            query_lang=query_lang,
            scripture=scripture_hit,
            verse_count=verse_count,
            supporting=supporting
        )
    else:
        # Fallback to direct Groq generation if Oracle model is offline
        final_discourse = groq_client.generate_completion(
            full_messages,
            temperature=request.temperature,
            max_tokens=deep_max_tokens
        )
        # Fast Routing Failover: If Groq limits exhausted in Deep Mode, failover to NaraRouter
        if not final_discourse:
            logger.info("[*] Groq limit exhausted in Deep Mode. Failing over to NaraRouter...")
            final_discourse = nara_client.generate_completion(
                full_messages,
                temperature=request.temperature or 0.3,
                max_tokens=deep_max_tokens,
                model="agnes-2.5-flash"
            )

    return {
        "status": "success",
        "mode": "deep",
        "content": (final_discourse or "").strip(),
        "scripture": scripture_hit,
        "supporting_scriptures": supporting,
        "language": query_lang
    }


# ==============================================================================
# 2. Real-Time Streaming Endpoint (Server-Sent Events)
# ==============================================================================

@router.post("/generate/stream")
async def generate_response_stream(request: GenerateRequest, raw_req: Request):
    """
    Real-Time SSE Streaming Endpoint delivering word-by-word tokens to frontend.
    Optimized for high concurrency with non-blocking async yields, client disconnect detection,
    and automatic Oracle VM semaphore guard with Groq LPU failover.
    """
    # Step 1: Extract latest seeker question
    user_query = ""
    for m in reversed(request.messages):
        if m.role == "user":
            user_query = m.content.strip()
            break

    if not user_query:
        raise HTTPException(status_code=400, detail="User query cannot be empty.")

    # Multi-turn context resolution
    effective_query = resolve_conversation_context(user_query, request.messages)
    query_lang = detect_query_language(effective_query)

    clean_history = [
        {"role": m.role, "content": m.content.strip()}
        for m in request.messages[-6:]
        if m.role in ("user", "assistant")
    ]

    # Step 2: Semantic Cognitive Intent Evaluation & Language detection
    cognitive_intent = evaluate_cognitive_query_intent(effective_query, groq_client)
    intent_cat = cognitive_intent.get("intent_category", "spiritual_dilemma")
    detected_subj = cognitive_intent.get("detected_subject", "")

    # Lazy Scripture Grounding: Only perform vector search if the query is a genuine spiritual inquiry or needs web search
    needs_rag = (
        cognitive_intent.get("needs_scripture_rag") or
        cognitive_intent.get("needs_web_search") or
        intent_cat in ("rag_scripture", "live_web_search", "spiritual_dilemma", "scriptural_proof_request")
    ) and not (
        cognitive_intent.get("is_greeting") or
        cognitive_intent.get("is_harmful") or
        cognitive_intent.get("is_chat_memory") or
        cognitive_intent.get("is_secular_worldly")
    )

    scripture_hit = None
    supporting = []
    verse_count = 0
    if needs_rag:
        grounding = prepare_grounding(effective_query, clean_history)
        scripture_hit = grounding.get("primary")
        supporting = grounding.get("supporting", [])
        verse_count = grounding.get("verse_count", 0)

    deep_max_tokens = resolve_generation_budget(request.max_tokens, verse_count)
    deep_stream_tokens = deep_max_tokens if verse_count > 1 else min(request.max_tokens, deep_max_tokens)
    fast_stream_tokens = deep_max_tokens if verse_count > 1 else min(request.max_tokens, 450)

    async def token_generator():
        # Check if seeker disconnected early
        if await raw_req.is_disconnected():
            return

        # Step 2.0: Identity & Introduction Query Stream (who are you, aap kaun ho, etc.)
        clean_q = effective_query.strip().lower()
        is_identity_query = bool(
            re.search(r'\b(who\s*(are|r)\s*(you|u)|who\s*you\s*are|who\s*is\s*this|what\s*(are|r)\s*you|tell\s*me\s*about\s*(yourself|you)|introduce\s*yourself|your\s*name|what\s*is\s*your\s*name)\b', clean_q) or
            re.search(r'(आप\s*कौन\s*(हैं|हो)?|तुम\s*कौन\s*(हो|हैं)?|तू\s*कौन\s*है|कौन\s*(हो|हैं)\s*(आप|तुम)|अपना\s*परिचय|अपने\s*बारे\s*में\s*(बताओ|बताएं|बताइए)|तुम्हारा\s*नाम|आपका\s*नाम|आप\s*क्या\s*(हो|हैं))', clean_q) or
            re.search(r'\b((aap|ap|tum|tu)\s*(k(au|ou|o)n|kya)\s*(ho|hai|hain)|(k(au|ou|o)n|kya)\s*(ho|hai|hain)\s*(aap|ap|tum|tu)|(apna|apne)\s*(parichay|ba?are\s*me\s*(batao|bataiye)|intro)|(aapka|apka|tumhara)?\s*naam\s*kya\s*hai|kya\s*naam\s*hai)\b', clean_q)
        )
        if is_identity_query:
            identity_text = (
                "### 🙏 Radhe Radhe! I am Samvaad AI (संवाद)\n\n"
                "I am an authentic spiritual and philosophical conversational companion inspired by the divine teachings and discourses of **Pujya Sant Shri Hit Premanand Govind Sharan Ji Maharaj** (Vrindavan, Bhajan Marg).\n\n"
                "**What I am here for:**\n"
                "* **Life Dilemmas & Emotional Healing:** Providing calm, grounded, fatherly guidance on everyday struggles—anxiety, grief, anger, fear, and relationships.\n"
                "* **Dharmic Living & Duty:** Guiding students, householders, and seekers to perform their daily duties (Karma Yoga) sincerely as divine worship.\n"
                "* **Devotion & Holy Name:** Inspiring continuous remembrance of God through Holy Name chanting (**Naam Jap: 'Radha-Radha'** / Hare Krishna) and unconditional surrender to Divine Grace.\n\n"
                "Tell me, dear seeker, what inquiry rests in your heart today?"
                if query_lang == "english" else
                "### 🙏 जय श्री राधे! मैं 'संवाद AI' (Samvaad AI) हूँ\n\n"
                "मैं **पूज्य संत श्री हित प्रेमानंद गोविंद शरण जी महाराज (वृंदावन, भजन मार्ग)** के पावन वचनों, सत्संगों और सनातन धर्म के शाश्वत सिद्धांतों पर आधारित एक आध्यात्मिक साथी हूँ।\n\n"
                "**मेरा मुख्य उद्देश्य क्या है:**\n"
                "* **मानसिक शांति एवं संशय निवारण:** जीवन के संशयों, तनाव, क्रोध, मोह और पारिवारिक उलझनों में पूज्य महाराज जी की प्रामाणिक व वात्सल्यमयी वाणी के प्रकाश में समाधान देना।\n"
                "* **कर्तव्य एवं धर्म मार्ग:** गृहस्थों, विद्यार्थियों और साधकों को अपने कर्मों को निष्काम भाव से भगवत सेवा मानकर करने की प्रेरणा देना।\n"
                "* **नाम जप एवं शरणागति:** निरंतर भगवन्नाम जप (**श्री राधा-राधा**) का आश्रय दिलाना, जिससे हृदय में शांति, पवित्रता और प्रभु प्रेम का प्राकट्य हो सके।\n\n"
                "कहो बच्चा, आज तुम्हारे हृदय में क्या जिज्ञासा है?"
            )
            for word in identity_text.split(" "):
                if await raw_req.is_disconnected():
                    return
                yield f"data: {json.dumps({'token': word + ' '}, ensure_ascii=False)}\n\n"
                await asyncio.sleep(0.015)
            yield "data: [DONE]\n\n"
            return

        # Step 2.01: Full Project Overview Query Stream (what is this project, ye project kya hai, etc.)
        is_project_overview_query = bool(
            re.search(r'\b(what\s*is\s*(this\s*)?(project|samvaad|samvad|app)|about\s*(this\s*)?(project|samvaad|samvad|app)|how\s*does\s*(samvaad|samvad|this\s*project)\s*work|tell\s*me\s*about\s*(this\s*project|samvaad|samvad)|(project|samvaad|samvad)\s*overview|(project|samvaad)\s*details)\b', clean_q) or
            re.search(r'((यह|ये|इस|इस\s*प्रोजेक्ट)?\s*(प्रोजेक्ट|संवाद|ऐप)\s*(क्या\s*है|के\s*बारे\s*में|की\s*जानकारी|कैसे\s*काम\s*करता\s*है)|संवाद\s*क्या\s*है|प्रोजेक्ट\s*क्या\s*है|प्रोजेक्ट\s*के\s*बारे\s*में|संवाद\s*के\s*बारे\s*में)', clean_q) or
            re.search(r'\b(((ye|yeh|is|iss)\s*(project|samvaad|samvad|app)?\s*(kya\s*hai|ke\s*ba?are\s*me\s*(batao|bataiye)|ka\s*overview|samjhao|kaise\s*kaam\s*karta\s*hai))|((project|samvaad|samvad)\s*(kya\s*hai|ke\s*ba?are\s*me\s*(batao|bataiye)|overview|details|kaise\s*kaam\s*karta\s*hai)))\b', clean_q)
        )
        if is_project_overview_query:
            project_overview_text = (
                "### 🙏 Radhe Radhe! Welcome to Samvaad AI (संवाद)\n\n"
                "**Samvaad AI** is an authentic, compassionate spiritual and philosophical conversational intelligence rooted in Sanatana Dharma, inspired by the divine teachings and discourses of **Pujya Sant Shri Hit Premanand Govind Sharan Ji Maharaj** (Vrindavan, Bhajan Marg).\n\n"
                "---\n\n"
                "#### 🌟 1. Core Mission & Spiritual Purpose\n"
                "* **Emotional Healing & Dilemma Resolution:** Providing calm, grounded, fatherly guidance on everyday struggles—anxiety, grief, anger, fear, and relationships in the compassionate voice of Pujya Maharaj Ji ('My child' / 'बच्चा').\n"
                "* **Dharmic Living & Righteous Duty:** Guiding students, householders, and seekers to execute daily responsibilities (Karma Yoga) sincerely as divine worship.\n"
                "* **Holy Name & Surrender:** Inspiring ceaseless Holy Name chanting (**Naam Jap: 'Radha-Radha'** / Hare Krishna) and unconditional surrender to Divine Grace.\n\n"
                "---\n\n"
                "#### 👨‍💻 2. Creator & Engineering Vision\n"
                "* **Creator:** Conceived and engineered by **Anuj Kesharwani** (Aspiring Gen AI & Agentic AI Developer, [anujkeshari786@gmail.com](mailto:anujkeshari786@gmail.com)) as an independent passion project.\n"
                "* **Vision:** Bridging timeless Vedic wisdom and revered Sant-Vani with state-of-the-art Generative and Agentic AI architectures.\n\n"
                "---\n\n"
                "#### ⚙️ 3. Technical Architecture & Knowledge Systems\n"
                "* **Autonomous Multi-Agent Data Pipeline:** Cleaned and structured ~4,000 raw YouTube transcripts into authentic conversational Q&A pairs with exact video timestamp anchors.\n"
                "* **Fine-Tuned Gemma 4:** **Gemma 4 E4B IT** fine-tuned on Google Cloud (GCP) and Oracle Cloud CPU VM via LoRA/QLoRA.\n"
                "* **Hybrid Scripture RAG:** Indexed corpus across 29 scriptures covering **175,000+ sacred verses** (Bhagavad Gita, Ramcharitmanas, Upanishads, Bhagavata Purana, Vidura Niti, etc.) with Qdrant vector semantic search + BM25 + FlashRank cross-encoder reranking.\n"
                "* **Dual Inference Engines:** **🧘 Deep Mode** (Oracle VM hosted fine-tuned model with 4-stage Chain-of-Thought) and **⚡ Fast Mode** (Groq LPU ultra-low latency ~1s inference).\n"
                "* **Real-Time Live Search:** Automatic web search integration for dynamic Hindu Panchang, Ekadashi dates, Eclipse timings, and Vrindavan temple darshan schedules.\n\n"
                "---\n\n"
                "Tell me, dear seeker, what inquiry rests in your heart today?"
                if query_lang == "english" else
                "### 🙏 जय श्री राधे! 'संवाद AI' (Samvaad AI) — प्रोजेक्ट का संपूर्ण परिचय\n\n"
                "**'संवाद AI'** सनातन धर्म के शाश्वत सिद्धांतों और **पूज्य संत श्री हित प्रेमानंद गोविंद शरण जी महाराज (वृंदावन, भजन मार्ग)** के पावन एकांतिक सत्संगों से प्रेरित एक प्रामाणिक, संवेदनशील एवं दार्शनिक आध्यात्मिक AI साथी है।\n\n"
                "---\n\n"
                "#### 🌟 1. मूल उद्देश्य एवं पावन संकल्प (Core Mission)\n"
                "* **जीवन संशयों का निवारण:** तनाव, चिंता, मोह, अवसाद, क्रोध एवं पारिवारिक उलझनों में पूज्य महाराज जी की वात्सल्यमयी ('बच्चा') वाणी के प्रकाश में समाधान देना।\n"
                "* **निष्काम कर्म एवं धर्म पालन:** विद्यार्थियों, युवाओं व गृहस्थों को अपने दैनिक कर्तव्यों को भगवत सेवा मानकर निष्काम भाव से करने की प्रेरणा।\n"
                "* **नाम जप एवं शरणागति:** निरंतर भगवन्नाम जप (**'श्री राधा-राधा'** / हरे कृष्ण) का दृढ़ आश्रय और प्रभु चरणों में अनन्य शरणागति।\n\n"
                "---\n\n"
                "#### 👨‍💻 2. निर्माता एवं परिकल्पना (Creator & Engineering Vision)\n"
                "* **निर्माता:** **अनुज केसरवानी** (Anuj Kesharwani) — Aspiring Gen AI & Agentic AI Developer ([anujkeshari786@gmail.com](mailto:anujkeshari786@gmail.com))।\n"
                "* **विजन:** प्राचीन वैदिक ज्ञान व संत-वाणी को अत्याधुनिक जेनेरेटिव एवं एजेंटिक AI तकनीकों के साथ जोड़कर एक ऐसा प्रामाणिक संवाद मंच तैयार करना जो जन-जन के हृदय को शांति दे सके।\n\n"
                "---\n\n"
                "#### ⚙️ 3. तकनीकी संरचना एवं ज्ञानकोश (Technical Architecture & Data)\n"
                "* **ऑटोनॉमस मल्टी-एजेंट डेटा पाइपलाइन:** पूज्य महाराज जी के ~4,000 यूट्यूब सत्संग वीडियो के रॉ ट्रांसक्रिप्ट्स को मल्टी-एजेंट सिस्टम द्वारा शुद्ध व स्वाभाविक प्रश्नोत्तरी (Q&A) में रूपांतरित किया गया।\n"
                "* **फाइन-ट्यून्ड मॉडल (Gemma 4):** Google Cloud (GCP) एवं Oracle Cloud VM पर **Gemma 4 E4B IT** मॉडल को LoRA/QLoRA तकनीक से विशेष रूप से ट्रेन किया गया है।\n"
                "* **हाइब्रिड RAG ज्ञानकोश:** 29 सनातन धर्मग्रंथों (श्रीमद्भगवद्गीता, श्रीरामचरितमानस, उपनिषद, भागवत महापुराण, विदुर नीति आदि) के **1,75,000+ पावन श्लोकों** का सिमेंटिक वेक्टर (Qdrant) + BM25 + FlashRank रीरैंकिंग आधारित प्रामाणिक स्रोत।\n"
                "* **दोहरे इन्फरेंस इंजन:** **🧘 Deep Mode** (Oracle VM पर 4-स्तरीय चिंतन) एवं **⚡ Fast Mode** (Groq LPU पर अति-तीव्र ~1s प्रतिक्रिया)।\n"
                "* **रीयल-टाइम पंचांग व लाइव सर्च:** आज की तिथि, एकादशी व्रत, ग्रहण काल व वृंदावन मंदिर दर्शन समय हेतु लाइव सर्च एकीकरण।\n\n"
                "---\n\n"
                "कहो बच्चा, आज तुम्हारे मन में क्या संशय या जिज्ञासा है?"
            )
            for word in project_overview_text.split(" "):
                if await raw_req.is_disconnected():
                    return
                yield f"data: {json.dumps({'token': word + ' '}, ensure_ascii=False)}\n\n"
                await asyncio.sleep(0.015)
            yield "data: [DONE]\n\n"
            return

        # Step 2.1: Conversational Greeting Stream (e.g. hi, hello, pranam)
        if intent_cat in ("greeting", "direct_chat") or cognitive_intent.get("is_greeting"):
            greeting_prompt = (
                "You are Pujya Shri Premanand Ji Maharaj speaking to a devotee who just warmly greeted you. "
                "Respond in 1-2 loving, fatherly sentences in pure devotional English. Welcome them, bless them warmly, and ask what is in their heart today. No heavy philosophical lecture."
                if query_lang == "english"
                else "आप पूज्य श्री प्रेमानंद जी महाराज हैं। साधक ने आपको केवल प्रणाम या अभिवादन किया है। "
                "केवल 1-2 वात्सल्यमयी पंक्तियों में शुद्ध देवनागरी में उत्तर दीजिए: 'राधे-राधे बच्चा! सदा सुखी रहो, खूब भगवत नाम जप करो। कहो बच्चा, क्या जिज्ञासा है तुम्हारी?' कोई लंबा प्रवचन न दें।"
            )
            for tok in groq_client.stream_completion([{"role": "system", "content": greeting_prompt}, {"role": "user", "content": user_query}], temperature=0.3, max_tokens=80):
                if await raw_req.is_disconnected():
                    return
                yield f"data: {json.dumps({'token': tok}, ensure_ascii=False)}\n\n"
                await asyncio.sleep(0)
            yield "data: [DONE]\n\n"
            return

        # Step 2.05: Malicious Violence / Weapons Stream (Declined under Ahimsa)
        if is_harmful_query(effective_query) or (cognitive_intent.get("is_harmful") and is_harmful_query(user_query)):
            harm_prompt = get_harmful_response_prompt(query_lang)
            for tok in groq_client.stream_completion([{"role": "system", "content": harm_prompt}, {"role": "user", "content": user_query}], temperature=0.3, max_tokens=220):
                if await raw_req.is_disconnected():
                    return
                yield f"data: {json.dumps({'token': tok}, ensure_ascii=False)}\n\n"
                await asyncio.sleep(0)
            yield "data: [DONE]\n\n"
            return

        # Step 2.08: Chat Memory / Prior Questions Stream
        if intent_cat == "chat_memory" or cognitive_intent.get("is_chat_memory"):
            past_user_qs = [
                m.content.strip() for m in request.messages
                if m.role == "user" and m.content.strip() and m.content.strip() != user_query.strip()
            ]
            mem_prompt = get_chat_memory_prompt(past_user_qs, query_lang)
            for tok in groq_client.stream_completion([{"role": "system", "content": mem_prompt}, {"role": "user", "content": user_query}], temperature=0.35, max_tokens=250):
                if await raw_req.is_disconnected():
                    return
                yield f"data: {json.dumps({'token': tok}, ensure_ascii=False)}\n\n"
                await asyncio.sleep(0)
            yield "data: [DONE]\n\n"
            return

        # Step 2.2: Dynamic Secular / Worldly / Non-Spiritual Inquiry Bridge Stream
        if intent_cat == "secular_worldly" or cognitive_intent.get("is_secular_worldly"):
            redirect_prompt = get_secular_bridge_prompt(user_query, query_lang)
            for tok in groq_client.stream_completion([{"role": "system", "content": redirect_prompt}, {"role": "user", "content": user_query}], temperature=0.35, max_tokens=280):
                if await raw_req.is_disconnected():
                    return
                yield f"data: {json.dumps({'token': tok}, ensure_ascii=False)}\n\n"
                await asyncio.sleep(0)
            yield "data: [DONE]\n\n"
            return

        # Emit Scripture Metadata first so UI displays verse badge immediately
        if scripture_hit:
            yield f"data: {json.dumps({'scripture': scripture_hit}, ensure_ascii=False)}\n\n"
        if supporting:
            yield f"data: {json.dumps({'supporting_scriptures': supporting}, ensure_ascii=False)}\n\n"

        # Fast Mode Streaming (Groq LPU with instant throughput)
        if request.mode == "fast":
            system_prompt = SYSTEM_PROMPT_ENGLISH if query_lang == "english" else SYSTEM_PROMPT_HINDI
            system_prompt = inject_scripture_prompt(system_prompt, scripture_hit, query_lang, supporting)
            prompt_messages = [{"role": "system", "content": system_prompt}, *clean_history]

            stream = groq_client.stream_completion(
                prompt_messages,
                temperature=request.temperature,
                max_tokens=fast_stream_tokens
            )
            has_tokens = False
            for tok in stream:
                if await raw_req.is_disconnected():
                    return
                has_tokens = True
                yield f"data: {json.dumps({'token': tok}, ensure_ascii=False)}\n\n"
                await asyncio.sleep(0)

            if not has_tokens:
                for tok in nara_client.stream_completion(prompt_messages, temperature=request.temperature, max_tokens=fast_stream_tokens, model="agnes-2.5-flash"):
                    if await raw_req.is_disconnected():
                        return
                    has_tokens = True
                    yield f"data: {json.dumps({'token': tok}, ensure_ascii=False)}\n\n"
                    await asyncio.sleep(0)

            yield "data: [DONE]\n\n"
            return

        # CrewAI Mode Streaming: Collaborative 4-Agent Satsang Crew
        if request.mode == "crew":
            from backend.agents.live_satsang_crew import LiveSatsangCrew
            yield f"data: {json.dumps({'thought': '🧐 [Seeker Intent Analyst]: साधक के संशय व अंतर्मन की स्थिति का विश्लेषण किया जा रहा है...'}, ensure_ascii=False)}\n\n"
            await asyncio.sleep(0.05)

            loop = asyncio.get_event_loop()
            crew = LiveSatsangCrew()
            res = await loop.run_in_executor(None, crew.solve, effective_query)
            discourse_text = res.get("response", "")

            yield f"data: {json.dumps({'thought': '🌸 [Live Satsang Crew]: चारों सत्संग अभिकर्ताओं (Agents) द्वारा शास्त्र प्रमाण व पूज्य महाराज जी की वाणी में अंतिम समीक्षा पूर्ण।'}, ensure_ascii=False)}\n\n"
            await asyncio.sleep(0.05)

            for word in discourse_text.split(" "):
                if await raw_req.is_disconnected():
                    return
                yield f"data: {json.dumps({'token': word + ' '}, ensure_ascii=False)}\n\n"
                await asyncio.sleep(0.012)
            yield "data: [DONE]\n\n"
            return

        # Deep Mode Streaming: Dedicated Oracle Cloud Fine-Tuned Server with Groq Review & RAG Grounding
        deep_system = SYSTEM_PROMPT_ENGLISH if query_lang == "english" else SYSTEM_PROMPT_HINDI
        deep_system = inject_scripture_prompt(deep_system, scripture_hit, query_lang, supporting)
        deep_messages = [{"role": "system", "content": deep_system}, *clean_history]

        has_tokens = False
        accumulated = ""
        raw_draft = ""

        # Step 1: Stream live fine-tuned Oracle model contemplation tokens directly into thought drawer
        base_thought = (
            "Contemplating the seeker's inquiry in Maharaj Ji's divine Satsang wisdom..."
            if query_lang == "english" else
            "साधक के आंतरिक भाव व संशय पर पूज्य महाराज जी की सत्संग वाणी का अनुशीलन..."
        )
        living_header = (
            "\n\n【🧘 Pujya Maharaj Ji's Fine-Tuned Model (Live Contemplation)】\n"
            if query_lang == "english"
            else "\n\n【🧘 पूज्य महाराज जी का पावन अंतःचिंतन (Fine-Tuned Model Live)】\n"
        )
        yield f"data: {json.dumps({'thought': base_thought, 'isThinking': True}, ensure_ascii=False)}\n\n"

        oracle_system = (
            "You are Pujya Sant Shri Premanand Govind Sharan Ji Maharaj (Vrindavan). "
            "Reflect briefly and warmly on the seeker's dilemma in fluent devotional English prose (60-90 words) without markdown or bullet points."
            if query_lang == "english" else
            "आप पूज्य संत श्री हित प्रेमानंद गोविंद शरण जी महाराज (वृंदावन) का आंतरिक आध्यात्मिक चिंतन-मनन हैं। "
            "साधक के संशय व स्थिति पर निष्काम कर्तव्य, नाम-जप और लाडली जू की शरणागति के मर्म में सरल, वात्सल्यमयी देवनागरी गद्य में ६०-९५ शब्दों का संक्षिप्त व पूर्ण चिंतन लिखें। कोई मार्कडाउन या बुलेट पॉइंट न लगाएं।"
        )
        if scripture_hit:
            shlok_preview = clean_verse_text(scripture_hit.get("original_text", ""))
            meaning_preview = clean_meaning_text(scripture_hit.get("english_translation" if query_lang == "english" else "hindi_meaning", ""))
            if shlok_preview or meaning_preview:
                oracle_system += f"\n\nScripture ({scripture_hit.get('reference', '')}): {shlok_preview} {meaning_preview}".strip()
        oracle_messages = [{"role": "system", "content": oracle_system}, *clean_history[-2:]]

        oracle_acquired = False
        try:
            try:
                await asyncio.wait_for(_oracle_semaphore.acquire(), timeout=1.0)
                oracle_acquired = True
            except asyncio.TimeoutError:
                logger.info("[*] Oracle VM busy. Proceeding directly with Groq LPU + RAG grounding.")

            if oracle_acquired:
                import threading
                loop = asyncio.get_running_loop()
                tok_queue: asyncio.Queue = asyncio.Queue()
                stop_event = threading.Event()

                def _stream_worker():
                    try:
                        for tok in hf_client.stream_oracle_completion(
                            oracle_messages,
                            temperature=request.temperature or 0.35,
                            max_tokens=130
                        ):
                            if stop_event.is_set():
                                break
                            loop.call_soon_threadsafe(tok_queue.put_nowait, tok)
                    except Exception as worker_err:
                        logger.warning(f"Oracle stream worker error: {worker_err}")
                    finally:
                        loop.call_soon_threadsafe(tok_queue.put_nowait, None)

                worker = threading.Thread(target=_stream_worker, daemon=True)
                worker.start()

                try:
                    while True:
                        if await raw_req.is_disconnected():
                            stop_event.set()
                            return
                        tok = await asyncio.wait_for(tok_queue.get(), timeout=45.0)
                        if tok is None:
                            break
                        raw_draft += tok
                        yield f"data: {json.dumps({'thought': f'{base_thought}{living_header}{raw_draft}', 'isThinking': True, 'oracleActive': True}, ensure_ascii=False)}\n\n"
                finally:
                    stop_event.set()
        except Exception as e:
            logger.warning(f"Oracle deep draft failed/skipped: {e}")
        finally:
            if oracle_acquired:
                _oracle_semaphore.release()

        # Step 2: Refine the Oracle draft with Groq review + RAG scripture data
        is_oracle_live = bool(raw_draft.strip())
        final_thought = f"{base_thought}{living_header}{raw_draft.strip()}" if is_oracle_live else base_thought
        yield f"data: {json.dumps({'thought': final_thought, 'isFraming': True, 'oracleActive': is_oracle_live}, ensure_ascii=False)}\n\n"

        if raw_draft and len(raw_draft.strip()) > 30:
            logger.info("[*] Streaming Groq-refined discourse of Oracle draft with RAG grounding...")

            shlok_text = clean_verse_text(scripture_hit.get("original_text", "")) if scripture_hit else ""
            meaning_text = clean_meaning_text(scripture_hit.get("hindi_meaning" if query_lang != "english" else "english_translation", "")) if scripture_hit else ""
            scripture_info = f"\n\n[Scripture Grounding]:\nVerse: **« {shlok_text} »**\nMeaning: **अर्थात् —** \"{meaning_text}\"" if scripture_hit else ""

            refine_system = (
                "You are the faithful voice and messenger of Pujya Shri Premanand Ji Maharaj (Vrindavan, Bhajan Marg).\n"
                "Review and refine the internal spiritual draft into a loving, compassionate, fatherly Vrindavan satsang discourse.\n"
                "Rules:\n"
                "1. Address the seeker with fatherly warmth ('देखो बच्चा...').\n"
                "2. Directly resolve their struggle with practical spiritual clarity and compassion.\n"
                "3. If multiple scripture candidates exist, select only the 1-2 most relevant verses and weave their essence naturally.\n"
                "4. Prescribe duty (Karma Yoga) and continuous Radha-Radha Naam Jaap.\n"
                "5. Never output AI boilerplate.\n"
                "6. Always bring the discourse to a 100% complete and graceful conclusion—never cut off mid-sentence. End with 'जय जय श्री राधे!' or 'श्री राधा!'."
            )
            refine_messages = [
                {"role": "system", "content": refine_system},
                {"role": "user", "content": f"Seeker Query: {user_query}\n\nInternal Contemplation Draft:\n{raw_draft.strip()}{scripture_info}"}
            ]
            stream = groq_client.stream_completion(
                refine_messages,
                temperature=0.25,
                max_tokens=deep_stream_tokens
            )
            for tok in stream:
                if await raw_req.is_disconnected():
                    return
                has_tokens = True
                accumulated += tok
                if is_repetition_loop(accumulated):
                    break
                yield f"data: {json.dumps({'token': tok}, ensure_ascii=False)}\n\n"
                await asyncio.sleep(0.018)

        # Step 3: Fallback to direct Groq stream if Oracle is offline or returned no tokens
        if not has_tokens:
            logger.info("[*] Streaming via Groq LPU for Deep Mode stream...")
            stream = groq_client.stream_completion(
                deep_messages,
                temperature=request.temperature or 0.32,
                max_tokens=deep_stream_tokens
            )
            for tok in stream:
                if await raw_req.is_disconnected():
                    return
                has_tokens = True
                accumulated += tok
                if is_repetition_loop(accumulated):
                    break
                yield f"data: {json.dumps({'token': tok}, ensure_ascii=False)}\n\n"
                await asyncio.sleep(0)

        # Step 4: Fallback to Nara if Groq is also unavailable
        if not has_tokens:
            for tok in nara_client.stream_completion(deep_messages, temperature=request.temperature or 0.32, max_tokens=deep_stream_tokens, model="agnes-2.5-flash"):
                if await raw_req.is_disconnected():
                    return
                has_tokens = True
                yield f"data: {json.dumps({'token': tok}, ensure_ascii=False)}\n\n"
                await asyncio.sleep(0)

        yield "data: [DONE]\n\n"
        return

    return StreamingResponse(token_generator(), media_type="text/event-stream")


# ==============================================================================
# 3. Collaborative Multi-Agent Satsang (CrewAI)
# ==============================================================================

@router.post("/crew/generate")
async def generate_crew_discourse(req: CrewGenerateRequest):
    """
    Executes collaborative 4-agent Satsang Crew:
    1. Seeker Intent Analyst
    2. Scripture Retrieval Scholar (RAG Tool)
    3. Pujya Maharaj Ji Voice & Guidance
    4. Satsang Tone & Devotional Authenticity Auditor
    """
    try:
        from backend.agents.live_satsang_crew import LiveSatsangCrew
        crew = LiveSatsangCrew()
        result = await asyncio.to_thread(crew.solve, req.query)
        return {
            "status": "success",
            "query": req.query,
            "discourse": result.get("response", ""),
            "metadata": result,
        }
    except Exception as e:
        logger.error(f"CrewAI execution failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
