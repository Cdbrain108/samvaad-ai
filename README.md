# Samvaad AI

**Samvaad AI** is a domain-adapted spiritual guidance and scripture-grounded conversational system inspired by the satsang discourses of **Pujya Sant Shri Hit Premanand Govind Sharan Ji Maharaj** (Vrindavan). It pairs a LoRA fine-tuned **Google Gemma 4 E4B-IT** model with a **Qdrant Scripture RAG** index (170k+ verses across 27 canonical texts), a **4-agent CrewAI** pipeline, and a **guarded real-time web search** fallback for out-of-scope temporal/calendar queries.

- **Live Web App:** [https://cdbrain108.github.io/samvaad-ai/](https://cdbrain108.github.io/samvaad-ai/)
- **Fine-Tuned Model (Hugging Face GGUF):** [AnujKeshari108/ai-guru-samvaad-v10-4-GGUF](https://huggingface.co/AnujKeshari108/ai-guru-samvaad-v10-4-GGUF)
- **Oracle Inference Proxy (Cloud Run):** `https://samvaad-oracle-proxy-923160450523.us-central1.run.app`
- **Scripture RAG Service (Cloud Run):** `https://samvaad-rag-923160450523.us-central1.run.app/rag/search`
- **Model Card:** [MODEL_CARD.md](MODEL_CARD.md)

---

## 1. End-to-End System Architecture

Samvaad AI has two distinct pipelines: an **offline data & fine-tuning pipeline** that turns raw YouTube satsang videos into a LoRA-tuned Gemma 4 E4B-IT model, and an **online inference & multi-agent runtime** that handles intent routing, scripture retrieval, web search, and response streaming.

```mermaid
flowchart TD
    subgraph Offline["Offline: Video-to-Q&A & Fine-Tuning Pipeline"]
        YT[YouTube Satsang Videos] --> VTT[pipeline/extract_vtt_fast.py & youtube_channel_agent.py]
        VTT -->|Raw Unpunctuated ASR| C1[1. Segmenter Agent]
        C1 --> C2[2. Question Refiner Agent]
        C2 --> C3[3. Discourse Extractor Agent]
        C3 --> C4[4. Golden Rule Critic Agent]
        C4 -->|50k+ Verified Q&A Pairs| SFT[Vertex AI / Unsloth SFT + LoRA r=16]
        SFT -->|Gemma 4 E4B-IT| GGUF[llama.cpp Q8_0 GGUF -> Hugging Face]
    end

    subgraph Online["Online: Runtime Request & CrewAI Flow"]
        U([Seeker Query: Hindi / English / Hinglish]) --> IC[Cognitive Intent & Language Gate]
        IC -->|greeting / chat_memory / harmful| FAST[Direct Guarded Response]
        IC -->|secular_worldly| BRIDGE[Spiritual Bridge / Scope Guard]
        IC -->|temporal / calendar out-of-scope| WEB[DharmicWebSearchTool]
        IC -->|spiritual_dilemma / rag_scripture| RAG[ScriptureSearchTool: Qdrant 170k+ Verses]
        RAG --> CREW[LiveSatsangCrew - 4 CrewAI Agents]
        WEB --> CREW
        CREW --> OUT([SSE Streamed Satsang Response])
    end
```

---

## 2. Extracting Unstructured Video Descriptions & ASR into Q&A Pairs

Raw satsang recordings and video descriptions are continuous, unpunctuated spoken Hindi (ASR) with devotee introductions, mic checks, and multi-topic tangents. Converting them into clean Supervised Fine-Tuning (SFT) data runs in two stages:

1. **Channel Ingestion & Transcript Extraction ([pipeline/youtube_channel_agent.py](pipeline/youtube_channel_agent.py), [pipeline/extract_vtt_fast.py](pipeline/extract_vtt_fast.py)):**
   - Enumerates channel videos into `new_videos.json` and extracts Hindi `.vtt` captions (`hi`, `hi-IN`, `en`) concurrently via `YouTubeTranscriptApi` with randomized pacing and cached state tracking.
2. **4-Agent CrewAI Curation System (`CrewAIDatasetCurationSystem` in [backend/agents/crewai_qa_curator.py](backend/agents/crewai_qa_curator.py)):**
   Initializes four sequential CrewAI `Agent` instances (`Process.sequential`, `allow_delegation=False`) via `get_crewai_llm()`:
   - **Agent 1 — `segmenter` (*ASR Spiritual Discourse Segmenter*):** Parses continuous, unpunctuated ASR transcripts to mark the exact boundary between `DEVOTEE_RAW` (the seeker's problem) and `MAHARAJ_RAW` (the answer).
   - **Agent 2 — `question_refiner` (*Devotee Question Synthesizer & Grammatical Editor*):** Converts `DEVOTEE_RAW` into a clean, standalone Hindi question—stripping boilerplate greetings and fixing ASR homophone stutters while preserving emotional intent.
   - **Agent 3 — `discourse_extractor` (*Maharaj Ji Discourse Formatter & Verbatim Preserver*):** Punctuates `MAHARAJ_RAW` with proper Hindi full stops (`।`) and preserves every parable, Sanskrit shloka, and couplet verbatim without summarizing.
   - **Agent 4 — `critic` (*Dataset Quality Gatekeeper & Golden Rule Auditor*):** Audits each pair against four Golden Rules (question clarity, verbatim fidelity, shloka completeness, and Hindi syntax) before exporting into Vertex AI Gemma JSONL (`{messages: [system, user, model]}`).

---

## 3. Fine-Tuning Google Vertex AI Gemma 4 E4B-IT with LoRA Adapters

The curated 50,000+ Q&A pairs are fine-tuned on **Google Gemma 4 E4B-IT** (`unsloth/gemma-4-e4b-it-bnb-4bit` / `gemma-4-e4b-it`) using 4-bit QLoRA ([llm/finetune/train_gemma4.py](llm/finetune/train_gemma4.py), [llm/finetune/gemma4_finetune_sagemaker.ipynb](llm/finetune/gemma4_finetune_sagemaker.ipynb), [llm/finetune/evaluate_gcp_model.py](llm/finetune/evaluate_gcp_model.py)):

- **LoRA Adapter Configuration:** Rank `r = 16`, `lora_alpha = 16`, `lora_dropout = 0`, `bias = "none"`, applied across all attention and MLP projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`).
- **Training Hyperparameters:** `max_seq_length = 4096`, `learning_rate = 2e-4` with cosine schedule, `warmup_ratio = 0.05`, `optim = "adamw_8bit"`, `per_device_train_batch_size = 2`, `gradient_accumulation_steps = 4`, `bfloat16`/`fp16` mixed precision via TRL `SFTTrainer`.
- **Merge & Quantization:** LoRA adapters are merged back into full `bfloat16` weights and quantized with `llama.cpp` into **`Q8_0`** (`ai-guru-v10-4-Q8_0.gguf`, 7.48 GB) for serving on Cloud Run / Oracle ARM VMs via `llama-server`.
- **Published Artifact:** [AnujKeshari108/ai-guru-samvaad-v10-4-GGUF](https://huggingface.co/AnujKeshari108/ai-guru-samvaad-v10-4-GGUF)

---

## 4. Intent Classification, 4-Agent Live CrewAI & Out-of-Scope Web Search

### Cognitive Intent Classification ([backend/routers/generate.py](backend/routers/generate.py))

Every incoming query first passes through `resolve_conversation_context()` (for multi-turn follow-ups) and `evaluate_cognitive_query_intent()`:
- **`greeting` / `chat_memory`:** Handled immediately with a lightweight response without invoking heavy RAG or CrewAI.
- **`harmful_dangerous` / `malicious_violence`:** Blocked by the Ahimsa guardrail (`is_harmful_query()`).
- **`secular_worldly`:** Redirected or gently bridged back to dharmic perspective.
- **`spiritual_dilemma` / `rag_scripture` / `scriptural_proof_request`:** Routed to Qdrant Scripture RAG + `LiveSatsangCrew`.
- **`live_web_search` (Out-of-Scope Temporal Queries):** When a user asks about live, real-world dates or schedules that cannot exist in ancient scriptures (e.g., *this year's Ekadashi date, Grahan/Sutak timings, Panchang tithi, or Vrindavan temple darshan hours*), it triggers **`DharmicWebSearchTool`**.

### Guarded Web Search (`DharmicWebSearchTool` in [backend/agents/tools/web_search_tool.py](backend/agents/tools/web_search_tool.py))

`DharmicWebSearchTool` operates strictly as a **last-resort tool**:
1. Checks `WORLDLY_PATTERNS` to reject off-topic internet queries (cricket, stock market, politics, software debugging).
2. Checks `LIVE_DHARMIC_PATTERNS` (Ekadashi, Grahan/Sutak, Panchang, festival dates, Vrindavan temple schedules) before issuing a live search.
3. Never overrides timeless scripture philosophy or Naam Jaap questions.

### How the 4 Live CrewAI Agents Are Initialized & Executed (`LiveSatsangCrew` in [backend/agents/live_satsang_crew.py](backend/agents/live_satsang_crew.py))

`LiveSatsangCrew.__init__()` instantiates `ScriptureSearchTool` and `DharmicWebSearchTool`, rotates a `base_offset` across API keys so concurrent requests avoid rate-limit collisions, and initializes four sequential CrewAI `Agent` instances (`max_iter=1`, `allow_delegation=False`):

| # | Agent Attribute | Role | Token Budget | Responsibility |
| :--- | :--- | :--- | :---: | :--- |
| 1 | `self.intent_analyst` | *Devotee Intent & Emotion Analyst* | `220` | Identifies emotional turmoil (grief, restlessness, anxiety) and maps it to core spiritual themes (`Naam Jaap`, `Karma`, `Sharanagati`, `Vairagya`). |
| 2 | `self.scripture_scholar` | *Vedic & Vaishnava Scripture Retrieval Specialist* | `320` | Analyzes verbatim shlokas/dohas retrieved by `ScriptureSearchTool` (170k+ verses in Qdrant) without fabricating citations. |
| 3 | `self.guru_agent` | *Pujya Shri Hit Premanand Govind Sharan Ji Maharaj Voice* | `500` | Crafts compassionate, practical counsel rooted in `Radha Naam Jaap` and selfless duty. |
| 4 | `self.auditor_agent` | *Satsang Tone & Devotional Authenticity Auditor* | `480` | Strips robotic AI boilerplate, enforces clean Hindi punctuation, and closes with an authentic Vrindavan blessing. |

`solve()` pre-retrieves top-2 verified scripture passages via `ScriptureSearchTool._run()`, chains `task_intent → task_scripture → task_guidance → task_audit` in `Process.sequential`, and returns the audited discourse.

---

## 5. Tech Stack & Exposed Repository Layout

| Layer | Technologies |
| :--- | :--- |
| **Fine-Tuned LLM** | Google Gemma 4 E4B-IT, Unsloth QLoRA (`r=16`), TRL `SFTTrainer`, Google Vertex AI, `llama.cpp` (`Q8_0` GGUF) |
| **Multi-Agent Orchestration** | CrewAI (`CrewAIDatasetCurationSystem`, `LiveSatsangCrew`), `DharmicWebSearchTool`, `ScriptureSearchTool` |
| **Scripture RAG** | Qdrant Vector DB (170k+ verses across 27 texts), Multilingual-E5-Large / FastEmbed, Cloud Run RAG Gateway |
| **Backend & Inference** | FastAPI, SSE Streaming, Groq / Mistral failover cascade ([backend/agents/llm_factory.py](backend/agents/llm_factory.py)), Oracle Cloud ARM VM + GCP Cloud Run |
| **Frontend** | React 18, Vite, Firebase Auth, GitHub Pages CI/CD ([.github/workflows/deploy.yml](.github/workflows/deploy.yml)) |

```text
.
├── src/                                    # React + Vite frontend (deployed to GitHub Pages)
│   ├── App.jsx
│   ├── components/                         # ReasoningBlock, RagVersesDropdown, VoiceMode, etc.
│   └── services/                           # guruService.js, scriptureService.js, ttsService.js
├── backend/
│   ├── main.py                             # FastAPI entrypoint
│   ├── agents/
│   │   ├── live_satsang_crew.py            # 4-agent LiveSatsangCrew initialization & flow
│   │   ├── crewai_qa_curator.py            # 4-agent Video/ASR-to-Q&A dataset curation crew
│   │   ├── llm_factory.py                  # Rotating key & provider factory for CrewAI
│   │   └── tools/
│   │       ├── scripture_tool.py           # Qdrant scripture retrieval tool
│   │       └── web_search_tool.py          # Guarded last-resort DharmicWebSearchTool
│   ├── routers/
│   │   ├── generate.py                     # Cognitive intent classification & streaming router
│   │   ├── memory_chat.py
│   │   └── tts.py
│   └── services/
│       ├── scripture_context.py            # Cloud Run / Qdrant RAG context builder
│       └── dharmic_search.py
├── llm/finetune/
│   ├── train_gemma4.py                     # Unsloth + Gemma 4 E4B-IT LoRA SFT script
│   ├── evaluate_gcp_model.py               # Vertex AI / GCP model evaluation script
│   └── gemma4_finetune_sagemaker.ipynb     # Training notebook
├── pipeline/
│   ├── youtube_channel_agent.py            # Channel video discovery
│   └── extract_vtt_fast.py                 # Concurrent Hindi VTT transcript extractor
├── MODEL_CARD.md                           # Detailed Gemma 4 E4B-IT Q8_0 model card
└── index.html / package.json / vite.config.js
```
