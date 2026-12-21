# 🕉️ Samvaad AI

**Samvaad AI** is a scripture-grounded spiritual companion inspired by the satsang discourses of **Pujya Sant Shri Hit Premanand Govind Sharan Ji Maharaj** (Vrindavan). It combines a fine-tuned domain persona, a **hybrid Qdrant Scripture RAG** engine across **170,000+ canonical verses**, a **4-agent CrewAI** pipeline, and a **guarded live search** fallback for real-time calendar queries.

[![Live Web App](https://img.shields.io/badge/Live%20App-cdbrain108.github.io%2Fsamvaad--ai-F59E0B?style=for-the-badge&logo=githubpages&logoColor=white)](https://cdbrain108.github.io/samvaad-ai/)
[![Hugging Face GGUF](https://img.shields.io/badge/Model-ai--guru--samvaad--v10--4--GGUF-ff6f00?style=for-the-badge&logo=huggingface)](https://huggingface.co/AnujKeshari108/ai-guru-samvaad-v10-4-GGUF)
[![RAG](https://img.shields.io/badge/RAG-Qdrant%20Hybrid%20%2B%20Rerank-326de6?style=for-the-badge&logo=qdrant)](https://qdrant.tech)
[![Model Card](https://img.shields.io/badge/Docs-MODEL__CARD.md-10B981?style=for-the-badge)](MODEL_CARD.md)

- **Live Web App:** [https://cdbrain108.github.io/samvaad-ai/](https://cdbrain108.github.io/samvaad-ai/)
- **Fine-Tuned Model (GGUF):** [AnujKeshari108/ai-guru-samvaad-v10-4-GGUF](https://huggingface.co/AnujKeshari108/ai-guru-samvaad-v10-4-GGUF)
- **Fine-Tuned Model Repo:** [Cdbrain108/samvaad-gemma4-finetuned](https://github.com/Cdbrain108/samvaad-gemma4-finetuned)
- **System Architecture:** [ARCHITECTURE.md](ARCHITECTURE.md)
- **Model Card:** [MODEL_CARD.md](MODEL_CARD.md)

---

## 1. How Samvaad AI Works (Simple Architecture)

Samvaad AI is organized into two clean pipelines: an **offline pipeline** that transforms raw satsang recordings into curated Q&A training data and a fine-tuned model, and an **online runtime** that handles intent routing, scripture retrieval, multi-agent reasoning, and real-time streaming.

```mermaid
flowchart TD
    subgraph Offline["Offline: Video-to-Q&A & Fine-Tuning"]
        YT["YouTube Satsang Videos"] --> VTT["pipeline/extract_vtt_fast.py<br/>& youtube_channel_agent.py"]
        VTT -->|"Raw ASR Transcripts"| C1["1. Segmenter Agent"]
        C1 --> C2["2. Question Refiner Agent"]
        C2 --> C3["3. Discourse Extractor Agent"]
        C3 --> C4["4. Golden Rule Critic Agent"]
        C4 -->|"50k+ Verified Q&A Pairs"| SFT["QLoRA Fine-Tuning (r=16)<br/>llm/finetune/train_gemma4.py"]
        SFT --> GGUF["Quantized GGUF Artifact<br/>(Hugging Face Hub)"]
    end

    subgraph Online["Online: Request & RAG Runtime"]
        U(["Seeker Query<br/>Hindi / English / Hinglish"]) --> IC["Intent & Language Gate<br/>backend/routers/generate.py"]
        IC -->|"greeting / memory / safety"| FAST["Direct Guarded Reply"]
        IC -->|"secular / worldly"| BRIDGE["Spiritual Scope Guard"]
        IC -->|"live calendar / dates"| WEB["DharmicWebSearchTool"]
        IC -->|"spiritual / scripture"| RAG["Scripture RAG Engine<br/>(170k+ Atomic Verses)"]
        RAG --> CREW["LiveSatsangCrew<br/>(4 Sequential CrewAI Agents)"]
        WEB --> CREW
        CREW --> OUT(["SSE Streamed Response<br/>« Shloka » + अर्थात् — + Voice"])
    end
```

---

## 2. How the Scripture RAG System Works

Instead of blindly splitting texts into arbitrary token windows, Samvaad AI uses **verse-level atomic indexing**: **1 shloka / verse / chaupai = 1 structured record = 1 vector point**, enriched with speaker, dialogue context, meaning, themes, and real-world life situations.

```mermaid
flowchart TD
    Q["User Query"] --> G{"Casual Greeting?"}
    G -- Yes --> DIRECT["Skip Retrieval → Direct Reply"]
    G -- No --> T1["Tier 1: Exact Citation & Alias Lookup — O(1)<br/>e.g. 'Gita 2.47', 'गीता 6.35'"]
    T1 -- "Valid Match" --> HIT["Verified Verse + Speaker Context"]
    T1 -- "Out of Range" --> NONE["Return None (No Guessing)"]
    T1 -- Miss --> T2["Tier 2: Hybrid Semantic Search<br/>Qdrant Vectors + Cross-Encoder Rerank"]
    T2 -- "Fallback" --> BM["Weighted Keyword Search + Rank Fusion"]
    T2 & BM --> GATE{"Confidence Threshold &<br/>Safety Quarantine"}
    GATE -- Pass --> HIT
    GATE -- "Below Floor" --> NONE
```

### Why It Avoids Hallucinated Citations
1. **Exact Citations First (`O(1)`):** Recognizes direct chapter/verse queries and spelling/Devanagari aliases instantly; invalid references (like *Gita 19.1*) are rejected cleanly.
2. **Parallel Semantic Retrieval + Reranking:** Matches the meaning of a seeker's emotional or philosophical question across scripture collections in Qdrant, then reranks top candidates for contextual fit.
3. **Weighted Keyword & Rank-Fusion Fallback:** Handles rare Sanskrit terms and Hinglish queries even when exact wording differs from English translations.
4. **Abstain Over Guessing:** Candidates below the calibrated relevance floor — or spoken from an adversary/ego perspective — are blocked so the system gives honest counsel without forcing an irrelevant verse.
5. **Verbatim Injection:** Matched verses are placed into the prompt with explicit `**« ... »**` and `**अर्थात् —**` markers so the UI renders the verified scripture card intact.

---

## 3. Offline Pipeline: Video / ASR to Verified Q&A Data

Raw satsang recordings are continuous, unpunctuated spoken Hindi with introductions and topic shifts. Converting them into clean fine-tuning data happens in two stages:

1. **Channel Ingestion & Transcript Extraction** ([pipeline/youtube_channel_agent.py](pipeline/youtube_channel_agent.py), [pipeline/extract_vtt_fast.py](pipeline/extract_vtt_fast.py)):
   - Discovers channel videos into `new_videos.json` and extracts Hindi `.vtt` transcripts (`hi`, `hi-IN`, `en`) concurrently via `YouTubeTranscriptApi` with state tracking.
2. **4-Agent Dataset Curation Crew** (`CrewAIDatasetCurationSystem` in [backend/agents/crewai_qa_curator.py](backend/agents/crewai_qa_curator.py)):
   - **`segmenter`:** Marks exact boundaries between `DEVOTEE_RAW` and `MAHARAJ_RAW`.
   - **`question_refiner`:** Rewrites raw spoken questions into clean standalone Hindi while preserving emotional intent.
   - **`discourse_extractor`:** Restores Hindi punctuation (`।`) and keeps every parable, Sanskrit shloka, and couplet verbatim.
   - **`critic`:** Audits every pair against four Golden Rules (clarity, verbatim fidelity, shloka completeness, and Hindi syntax) before exporting JSONL training data.

---

## 4. Fine-Tuning with LoRA Adapters

The curated 50,000+ Q&A pairs are fine-tuned using 4-bit QLoRA ([llm/finetune/train_gemma4.py](llm/finetune/train_gemma4.py), [llm/finetune/gemma4_finetune_sagemaker.ipynb](llm/finetune/gemma4_finetune_sagemaker.ipynb), [llm/finetune/evaluate_gcp_model.py](llm/finetune/evaluate_gcp_model.py)):

- **LoRA Config:** Rank `r = 16`, `lora_alpha = 16`, `lora_dropout = 0`, applied across attention and MLP projections.
- **Training Settings:** `max_seq_length = 4096`, `learning_rate = 2e-4` (cosine schedule), `warmup_ratio = 0.05`, `optim = "adamw_8bit"`, mixed precision via TRL `SFTTrainer`.
- **Export:** Merged into `bfloat16` weights and quantized via `llama.cpp` to **`Q8_0`** (`7.48 GB`) — published on [Hugging Face](https://huggingface.co/AnujKeshari108/ai-guru-samvaad-v10-4-GGUF).

---

## 5. Intent Routing, 4-Agent Live CrewAI & Guarded Search

### Cognitive Intent Classification ([backend/routers/generate.py](backend/routers/generate.py))

Every query passes through `resolve_conversation_context()` and `evaluate_cognitive_query_intent()`:
- **`greeting` / `chat_memory`:** Fast direct reply without invoking RAG or CrewAI.
- **`harmful_dangerous` / `malicious_violence`:** Blocked by the Ahimsa guardrail (`is_harmful_query()`).
- **`secular_worldly`:** Gently redirected back to a dharmic perspective.
- **`spiritual_dilemma` / `rag_scripture`:** Routed to Qdrant Scripture RAG + `LiveSatsangCrew`.
- **`live_web_search`:** Last-resort lookup via `DharmicWebSearchTool` ([backend/agents/tools/web_search_tool.py](backend/agents/tools/web_search_tool.py)) strictly for real-time dates (Ekadashi, Grahan/Sutak, Panchang, temple schedules) after rejecting unrelated worldly topics.

### 4-Agent Live Crew (`LiveSatsangCrew` in [backend/agents/live_satsang_crew.py](backend/agents/live_satsang_crew.py))

| # | Agent | Role | Token Budget | Responsibility |
| :--- | :--- | :--- | :---: | :--- |
| 1 | `intent_analyst` | *Devotee Intent & Emotion Analyst* | `220` | Maps emotional state (anxiety, grief, restlessness) to spiritual themes (`Naam Jaap`, `Karma`, `Sharanagati`, `Vairagya`). |
| 2 | `scripture_scholar` | *Scripture Retrieval Specialist* | `320` | Examines verbatim verses returned by `ScriptureSearchTool` without fabricating citations. |
| 3 | `guru_agent` | *Compassionate Guru Voice* | `500` | Drafts practical, comforting guidance rooted in devotion and selfless duty. |
| 4 | `auditor_agent` | *Satsang Tone & Quality Auditor* | `480` | Removes robotic phrasing, checks Hindi punctuation, and preserves authentic warmth. |

---

## 6. Sample Responses

### Hindi — Restless Mind During Chanting
> **Seeker:** *"महाराज जी, नाम जप में मन नहीं लगता, बार-बार सांसारिक विषयों में भटकता है। मन को शांत करके प्रभु चरणों में कैसे लगाएं?"*

```text
[ Live Deliberation ]
✓ साधक भाव अध्ययन: चित्त की चंचलता और अभ्यास का अभाव।
✓ शास्त्र संदर्भ: श्रीमद्भगवद्गीता (6.35) सत्यापित संदर्भ प्राप्त।
✓ मार्गदर्शन संकलित किया जा रहा है...
```

- **Verified Shloka:** *« असंशयं महाबाहो मनो दुर्निग्रहं चलम् । अभ्यासेन तु कौन्तेय वैराग्येण च गृह्यते ॥ »*
- **अर्थात् —** *हे महाबाहो! निःसंदेह मन बड़ा चंचल और कठिनता से वश में होने वाला है; परन्तु अभ्यास और वैराग्य से यह वश में हो जाता है।*
- **Response:** *"देखो बच्चा, घबराओ मत! यह मन का स्वभाव ही भटकना है। तुम मन को मत देखो, अपनी जिह्वा को देखो — जैसे औषधि अपना कार्य करती है, वैसे ही भगवन्नाम परम औषधि है। नित्य अभ्यास करो और निष्काम भाव से कर्तव्य निभाते हुए निरंतर नाम जपते रहो। जय जय श्री राधे!"*

### English — Exam Anxiety
> **Seeker:** *"I am preparing for competitive exams and feel intense anxiety about failure. How should I calm my mind and focus?"*

```text
[ Live Deliberation ]
✓ Analyzing Intent: Performance anxiety and fear of future outcomes.
✓ Scripture Match: Shrimad Bhagavad Gita (2.47) retrieved.
✓ Composing calm, practical guidance...
```

- **Verified Shloka:** *« कर्मण्येवाधिकारस्ते मा फलेषु कदाचन । मा कर्मफलहेतुर्भूर्मा ते सङ्गोऽस्त्वकर्मणि ॥ »*
- **Meaning:** *You have a right only to work, never to its fruits. Let not the fruit of action be your motive, nor let your attachment be to inaction.*
- **Response:** *"Dear child, calm your heart. Anxiety arises when you grip tomorrow's outcome while forgetting today's duty. Offer your honest study hours as sacred service, stay steady in practice, and release the obsession with rankings. Jai Jai Shri Radhe!"*

---

## 7. Tech Stack & Repository Layout

| Layer | Technologies |
| :--- | :--- |
| **Frontend** | React, Vite, Firebase Auth & Firestore, GitHub Pages CI/CD ([.github/workflows/deploy.yml](.github/workflows/deploy.yml)) |
| **Backend API** | FastAPI, SSE Streaming, Multi-Provider Failover ([backend/agents/llm_factory.py](backend/agents/llm_factory.py)) |
| **Scripture RAG** | Qdrant Vector DB (170k+ verses across 27 texts), FastEmbed / E5 Embeddings, Cross-Encoder Reranking |
| **Multi-Agent Flow** | CrewAI (`CrewAIDatasetCurationSystem`, `LiveSatsangCrew`), `ScriptureSearchTool`, `DharmicWebSearchTool` |
| **Fine-Tuning** | Unsloth QLoRA (`r=16`), TRL `SFTTrainer`, `llama.cpp` (`Q8_0` GGUF) |
| **Voice** | Multi-layer TTS with text normalization & browser speech fallback |

```text
.
├── src/                                    # React + Vite frontend
│   ├── App.jsx
│   ├── components/                         # ReasoningBlock, RagVersesDropdown, VoiceMode, etc.
│   └── services/                           # guruService.js, scriptureService.js, ttsService.js
├── backend/
│   ├── main.py                             # FastAPI entrypoint
│   ├── agents/
│   │   ├── live_satsang_crew.py            # 4-agent LiveSatsangCrew
│   │   ├── crewai_qa_curator.py            # 4-agent Video/ASR-to-Q&A curation crew
│   │   ├── llm_factory.py                  # Key rotation & provider factory
│   │   └── tools/
│   │       ├── scripture_tool.py           # Qdrant scripture retrieval tool
│   │       └── web_search_tool.py          # Guarded DharmicWebSearchTool
│   ├── routers/
│   │   ├── generate.py                     # Intent classification & SSE streaming router
│   │   ├── memory_chat.py
│   │   └── tts.py
│   └── services/
│       ├── scripture_context.py            # RAG context builder & prompt grounding
│       └── dharmic_search.py
├── llm/finetune/
│   ├── train_gemma4.py                     # LoRA SFT training script
│   ├── evaluate_gcp_model.py               # Evaluation script
│   └── gemma4_finetune_sagemaker.ipynb     # Training notebook
├── pipeline/
│   ├── youtube_channel_agent.py            # Channel video discovery
│   └── extract_vtt_fast.py                 # Concurrent Hindi VTT transcript extractor
├── ARCHITECTURE.md                         # Frontend & request flow guide
├── MODEL_CARD.md                           # Model card & prompt specifications
└── index.html / package.json / vite.config.js
```

---

## Disclaimer

*Samvaad AI is an independent, non-commercial educational project created to explore RAG engineering, multi-agent systems, and respectful preservation of classical scriptures. It is not affiliated with any ashram or trust.*
