# 🏛️ Samvaad AI — System & Frontend Architecture Guide

> A clear developer guide explaining how Samvaad's React interface, client services, FastAPI backend, RAG engine, and real-time SSE streaming fit together.

---

## 1. High-Level Request Flow

```mermaid
graph TD
    User(["Seeker / User"]) -->|Types Question| Composer["Composer.jsx"]
    Composer -->|Submit| App["App.jsx"]

    subgraph Client["Client Services (src/services/)"]
        App --> QI["queryIntent.js"]
        QI -->|Classifies intent| Gating{"Casual Greeting?"}
        Gating -->|Yes| DirectPrompt["Skip Verse Lookup"]
        Gating -->|No| SS["scriptureService.js"]
        SS -->|Lookup| DB[("scriptureDatabase.js")]
        SS -->|Matched Shlokas| PromptAugment["Context Injection"]
    end

    subgraph Backend["Backend & RAG Pipeline (backend/)"]
        PromptAugment --> GS["guruService.js"]
        GS -->|"POST /api/generate/stream"| FastAPI["FastAPI Backend"]
        FastAPI --> RAG["Qdrant Scripture RAG<br/>(Exact → Vector + Rerank)"]
        RAG --> Crew["LiveSatsangCrew<br/>(4 CrewAI Agents)"]
        FastAPI -.->|Failover if busy| Fallback["Backup Inference Provider"]
    end

    subgraph UI["Streaming & UI Rendering"]
        FastAPI -->|"Server-Sent Events (SSE)"| GS
        GS -->|Stream tokens + verse| App
        App --> RB["ReasoningBlock.jsx"]
        App --> RD["RagVersesDropdown.jsx"]
        App --> RT["RichText.jsx"]
        App --> TTS["ttsService.js"]
    end
```

---

## 2. File Organization

```text
src/
├── App.jsx                  # Main application orchestrator & state manager
├── main.jsx                 # React root mounting
├── components/              # Modular UI components
│   ├── LandingPage.jsx      # Hero & overview page
│   ├── Composer.jsx         # Input bar, voice trigger & quick prompts
│   ├── RichText.jsx         # Markdown, Sanskrit cards & typewriter renderer
│   ├── ReasoningBlock.jsx   # 4-stage live deliberation stepper
│   ├── RagVersesDropdown.jsx# Expandable retrieved scripture citations panel
│   ├── ChatHistory.jsx      # Saved conversations drawer (Firestore)
│   ├── Login.jsx            # Authentication dialog (Google & Email)
│   ├── Sidebar.jsx          # Left navigation drawer
│   ├── OnboardingModal.jsx  # Initial preferences modal
│   ├── Welcome.jsx          # Greeting & starter prompts
│   ├── TempleNightCanvas.jsx# Day/night temple canvas backdrop
│   └── VoiceMode/           # Fullscreen voice conversation UI
├── services/                # Business logic & API interfaces
│   ├── guruService.js       # SSE streaming connection & failover
│   ├── scriptureService.js  # Multilingual search, scoring & topic gating
│   ├── queryIntent.js       # Intent classification (greeting / life / spiritual)
│   ├── ttsService.js        # Multi-layer voice playback
│   └── firebase.js          # Firebase Auth & Firestore persistence
├── data/
│   └── scriptureDatabase.js # Curated scripture dataset for fast client grounding
└── utils/
    └── formatters.jsx       # Formatting & message segmentation helpers
```

---

## 3. Key Components

- **`App.jsx`:** Central state container holding `messages`, `activeSessionId` (synced with Firestore), `isGenerating`, and day/night `theme`. Coordinates `analyzeQuery()` → scripture grounding → SSE token streaming.
- **`RichText.jsx`:** Renders formatted markdown, illuminated Sanskrit shloka cards (`« ... »` + `अर्थात् —`), and progressive typewriter delivery.
- **`ReasoningBlock.jsx`:** Live 4-stage contemplation stepper (*Analyzing Intent → Retrieving Verses → Deliberating Counsel → Harmonizing Guidance*) for transparency into every response.
- **`RagVersesDropdown.jsx`:** Shows retrieved scripture references and match scores.
- **`Composer.jsx`:** Auto-expanding bottom input bar with Enter-to-send, voice mode launch, and quick prompt chips.

---

## 4. Services

- **`guruService.js`:** Connects to the backend via `POST /api/generate/stream` (SSE), handles keep-alives, retries, and graceful failover if the primary endpoint is unreachable.
- **`scriptureService.js` & `scriptureDatabase.js`:** Client-side query normalization, n-gram matching, and topic gating across Gita, Ramcharitmanas, Bhagavatam, and Radha Sudha Nidhi.
- **`ttsService.js`:** Converts written discourse into spoken audio using neural voice synthesis with browser Web Speech API fallback.
- **`firebase.js`:** Handles Google/Email authentication and persists chat sessions in Cloud Firestore across devices.

---

## 5. Run & Build Locally

```powershell
# Development
npm install
npm run dev       # http://localhost:5173

# Production build
npm run build     # outputs dist/
```

Configure the backend URL via `.env.local`:

```javascript
const API_BASE_URL = import.meta.env.VITE_BACKEND_URL || 'http://localhost:8000';
```

---

*See [README.md](README.md) for the complete RAG, CrewAI, and fine-tuning overview.*
