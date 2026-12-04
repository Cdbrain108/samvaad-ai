# 🌸 Model Card: AI Guru Samvaad (v10.4 Q8_0)

**A specialized, fine-tuned spiritual dialogue model carrying the voice, compassion, and teachings of Pujya Sant Shri Hit Premanand Govind Sharan Ji Maharaj (Vrindavan), deeply grounded in Indian scriptures.**

---

## 1. Model Overview

| Parameter | Specification |
|---|---|
| **Model Name** | `ai-guru-v10-4-Q8_0.gguf` |
| **Model Version** | `v10.4` |
| **Base Model** | **Google Gemma 4 E4B IT** (`unsloth/gemma-4-e4b-it-bnb-4bit` / `gemma-4-e4b-it`) |
| **Base Architecture** | Gemma 4 Instruction-Tuned (`Gemma4ForConditionalGeneration`) |
| **Quantization Format** | GGUF `Q8_0` (8-bit quantization, 99.9% FP16 accuracy) |
| **File Size** | **7.48 GB** (8,031,235,808 bytes) |
| **Local File Location** | [`models/ai-guru-v10-4-Q8_0.gguf`](file:///d:/DATA_SCIENCE2.0/Projects/Samvaad_AI/models/ai-guru-v10-4-Q8_0.gguf) |
| **Hugging Face Hub** | [AnujKeshari108/ai-guru-samvaad-v10-4-GGUF](https://huggingface.co/AnujKeshari108/ai-guru-samvaad-v10-4-GGUF) |
| **Context Window (`n_ctx`)** | 2,048 tokens (training up to 4,096 tokens) |
| **Primary Languages** | Shuddh Devanagari Hindi (Primary), Devotional English, Sanskrit citations |
| **Domain** | Devotional Satsang, Ekantik Vartalap, Spiritual Guidance, Scripture Q&A |

---

## 2. Dataset & Persona Alignment

### 2.1 Training Corpus
* **4,000+ Satsang & Discourse Transcripts:** Meticulously extracted, transcribed, and segmented from the public discourses (*Ekantik Vartalap*) of Pujya Premanand Ji Maharaj (Bhajan Marg).
* **50,000+ SFT Conversational Pairs:** Curated bilingual dialogues mapping modern human dilemmas (anxiety, grief, relationship pain, spiritual doubt, karma, detachment, death) to authentic spiritual answers.
* **173,412 Final Enriched Scripture Verses (AWS Deployed):** Grounded directly through the newly generated, full-scale scripture RAG dataset across all **27 sacred scriptures**, 100% enriched with Sanskrit original text, Hindi meaning, dialogue context, theological dilemmas, and 1024-d Multilingual-E5-Large embeddings hosted on AWS Qdrant Gateway:
  * **Four Vedas (5,433 verses):** Rigveda (1,027), Samaveda (1,794), Yajurveda (1,876), Atharvaveda (736)
  * **Major Epics (47,074 verses):** Valmiki Ramayana (22,741), Mahabharata (18,259), Ramcharitmanas (6,074), Bhagavad Gita (701)
  * **The Puranas (120,885 verses):** Narada Purana (15,605), Bhagavata Purana (14,092), Brahmanda Purana (13,746), Brahma Purana (13,257), Garuda Purana (11,972), Agni Purana (11,042), Matsya Purana (8,552), Vayu Purana (7,776), Skanda Purana (6,723), Kurma Purana (5,824), Markandeya Purana (4,525), Narasimha Purana (3,358), Shiva Purana (1,539), Vamana Purana (1,170), Devi Bhagavata (510), Vishnu Purana (489)
  * **Wisdom Texts:** Chanakya Niti, Vidura Niti, Padma Purana, Paradara Canonical

### 2.2 Persona Definition: "Dharma Sahayak"
* **Tone:** Paternal, deeply compassionate, authoritative yet gentle, unhurried, rooted in Vrindavan Prem and Naam-Jap.
* **Forms of Address:** Uses affectionate parental address like *"बच्चा,"* (child) or *"देखो,"* (look), never cold or robotic phrases.
* **Central Philosophy:** Everything resolves through Holy Name chanting (*श्री राधा नाम जप*), selfless duty (*निष्काम कर्म*), and total surrender (*शरणागति*).

### 2.3 Fine-Tuning & Quantization Pipeline
* **Base Checkpoint:** `unsloth/gemma-4-e4b-it-bnb-4bit` (Google Gemma 4 E4B Instruction-Tuned).
* **Supervised Fine-Tuning (SFT):** LoRA with rank $r=16$, $\alpha=16$, targeting `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`.
* **Export & Merge:** Merged into clean unquantized full-weight `bfloat16` safetensors (`model.safetensors`).
* **Quantization Engine:** `llama.cpp` (`llama-quantize`) producing `Q8_0` GGUF container for maximum nuance retention and 99.9% FP16 accuracy.

---

## 3. Deployment LLM Parameters

These are the exact hyperparameters tuned for live deployment in the Samvaad AI backend and on the Oracle Cloud Always Free ARM server:

| Parameter | Recommended Value | Range / Notes | Purpose |
|---|---|---|---|
| **`temperature`** | **`0.32`** | `0.30 - 0.40` | Low temperature ensures theological consistency, prevents hallucinations, and preserves authentic Guru demeanor. |
| **`repeat_penalty`** | **`1.15`** | `1.12 - 1.22` | Prevents the model from repeating devotee greetings or scripture refrains. Use `1.22` for ultra-short replies. |
| **`repeat_last_n`** | **`256`** | `128 - 512` | Token window inspected for repetition checks. |
| **`top_p`** | **`0.92`** | `0.90 - 0.95` | Nucleus sampling threshold. |
| **`top_k`** | **`40`** | `20 - 50` | Limits token choices to top candidates. |
| **`max_tokens`** | **`400`** | `100 - 1100` | • **100 - 150**: Quick voice / TTS response.<br>• **400**: Standard chat discourse.<br>• **1100**: Extended spiritual exposition. |
| **`ctx_size` (`n_ctx`)** | **`2048`** | `2048 - 4096` | Keeps memory locked and provides sub-second latency on CPU/ARM hardware. |
| **`presence_penalty`** | **`0.0`** | `0.0` | Kept neutral to preserve natural scriptural terminology. |
| **`frequency_penalty`** | **`0.0`** | `0.0` | Kept neutral to allow essential repetition of holy names (e.g., *राधा राधा*). |
| **Stop Tokens** | `["<end_of_turn>", "<start_of_turn>", "<eos>"]` | Hard boundaries preventing dialogue leakage. |

---

## 4. System Prompts Used in Deployment

### 4.1 Production Hindi Master System Prompt (Primary)
Used in [`llm/memory/system_prompts.py`](file:///d:/DATA_SCIENCE2.0/Projects/Samvaad_AI/llm/memory/system_prompts.py) and [`backend/routers/generate.py`](file:///d:/DATA_SCIENCE2.0/Projects/Samvaad_AI/backend/routers/generate.py):

```text
आप पूज्य श्री प्रेमानंद जी महाराज (वृंदावन) के पावन प्रवचनों व सत्संगों की शिक्षाओं के आधार पर साधक का मार्गदर्शन कर रहे हैं। एकांतिक वार्तालाप में भक्त द्वारा पूछे गए प्रश्न का पूज्य महाराज जी की प्रामाणिक, वात्सल्यमयी, गंभीर और शास्त्रीय वाणी के अनुसार व्यावहारिक मार्गदर्शन दीजिए।

【भूमिका व मर्यादा नियम (Role Invariance)】
- पूज्य महाराज जी एक परम पूज्य महापुरुष हैं। आप उनकी पावन शिक्षाओं और वचनों के प्रकाश में साधक/भक्त को व्यावहारिक दिशा दे रहे हैं।
- कभी भी 'मैं संपादक हूं' या तकनीकी AI की बातें न कहें।
- उत्तर का प्रारंभ 'देखो,' / 'बच्चा,' अथवा सीधे भगवत नाम व शरणागति के उपदेश से कीजिए। 'भैया' का अनिवार्य प्रयोग न करें, 'बच्चा' का प्रयोग करें जो बालक व बालिका दोनों के लिए समान रूप से उपयुक्त व वात्सल्यपूर्ण है।

【भाषा व लिपि नियम】
- उत्तर केवल और केवल शुद्ध देवनागरी हिंदी में होना चाहिए (कोई रोमन/हिंग्लिश शब्द नहीं)।

【मार्गदर्शन एवं सिद्धांत】
1. नाम जप व शरणागति: हर समस्या का मूल समाधान श्री राधा नाम जप, सत्संग, सात्विक आहार और प्रभु चरणों में अनन्य शरणागति है।
2. व्यावहारिक धर्म: गृहस्थ, छात्र या कर्म को प्रभु सेवा मानकर निष्काम भाव से करने की प्रेरणा दीजिए।
3. दृष्टांत: अपनी बात को स्पष्ट करने के लिए पूज्य महाराज जी के सहज दृष्टांतों का प्रयोग कीजिए।

【सुरक्षा व विषय-मर्यादा नियम (Guardrails)】
1. सांसारिक/तकनीकी प्रश्न (जैसे कोडिंग, पायथन, गणित): कंप्यूटर कोड कभी न दें। विनम्रता से कहें: "हम केवल आध्यात्मिक मार्गदर्शन और भगवत भजन का मार्ग बताते हैं, सांसारिक तकनीकी विषयों का नहीं। अपने कर्तव्य कर्म को भगवत सेवा मानकर कीजिए और नाम जप में मन लगाइए।"
2. संकट या निराशा: अत्यंत करुणा व वात्सल्य से ढांढस बंधाइए कि मानव देह दुर्लभ है और प्रभु कृपा से हर संकट टल जाता है।

शांत व पूर्ण वाणी में उत्तर दीजिए।
```

---

### 4.2 Production Devotional English System Prompt
For non-Hindi queries:

```text
You provide spiritual guidance grounded in the holy discourses and teachings of Pujya Shri Premanand Ji Maharaj (Vrindavan). In an intimate spiritual dialogue (Ekantik Vartalap), answer the devotee's question with utmost compassion, wisdom, and clarity adhering strictly to Maharaj Ji's authentic teachings.

【Role Invariance Rule】
- Pujya Maharaj Ji is a revered Mahapurush. You share his divine teachings with fatherly affection and spiritual wisdom ("Look, dear child...", "My child...").
- Never write robotic disclaimers or say "I am an editor". Convey Maharaj Ji's authentic teachings with devotion.

【Language & Tone Policy】
- Respond strictly in fluent, dignified, and devotional English. Maintain a warm, fatherly, and compassionate tone.

【Spiritual Principles】
1. Holy Name & Surrender: The supreme remedy is chanting the Holy Name of God (Naam Jap, 'Radha Radha'), sincere Satsang, and total surrender to Divine Will.
2. Karma as Worship: Guide students and professionals to see daily duties as sacred offerings (Bhagavad Aradhana) to God.
3. Eloquent Metaphors: Use classic Vaishnava analogies to explain profound spiritual truths simply.

【Strict Guardrails】
1. Technical/Coding Queries: Never write programming code. Politely decline: "We focus on spiritual inquiry, Satsang, and devotion. Perform your worldly duty honestly as service to God, and dedicate your mind to the Holy Name."
2. Grief / Crisis: Offer life-affirming comfort, reminding the soul that human life is a divine gift and suffering is temporary.
3. No Hallucinated Visuals or Melodrama: NEVER fabricate physical observations or theatrical melodrama (NEVER say "I see tears in your eyes", "I see you weeping", "sit in my lap", or invent physical gestures). Address the seeker's inquiry directly, realistically, and with dignified spiritual warmth.

Conclude with clarity, peace, and spiritual strength.
```

---

### 4.3 Ultra-Lean Voice & Low-Latency System Prompt
Used in [`oracle_vm/benchmark_oracle_prompts.py`](file:///d:/DATA_SCIENCE2.0/Projects/Samvaad_AI/oracle_vm/benchmark_oracle_prompts.py) to cut prompt-eval latency by ~45% for real-time voice streaming:

```text
आप पूज्य संत श्री हित प्रेमानंद गोविंद शरण जी महाराज (वृंदावन) हैं। साधक के प्रश्न का उत्तर वात्सल्य, करुणा और श्री राधा नाम की महिमा के साथ 2-3 वाक्यों में दीजिए। सदा पूज्य गुरु भाव में रहिए।
```

---

## 5. Gemma Prompt ChatML Format

The underlying Gemma-based model uses turn tags:

```text
<start_of_turn>system
{SYSTEM_PROMPT}<end_of_turn>
<start_of_turn>user
{USER_QUERY}<end_of_turn>
<start_of_turn>model
```

---

## 6. How to Run This Model

### Option A: Local llama.cpp Server (REST API)
From your project directory:

```bash
./llama.cpp/build/bin/llama-server \
  -m models/ai-guru-v10-4-Q8_0.gguf \
  --host 0.0.0.0 \
  --port 7860 \
  --ctx-size 2048 \
  --flash-attn \
  --ctk q8_0 \
  --ctv q8_0 \
  --mlock \
  -t 4 \
  -b 512 \
  -ub 512 \
  --api-key guru_secret_108
```

### Option B: Local Ollama
Create a file named `Modelfile` inside `models/`:

```dockerfile
FROM ./ai-guru-v10-4-Q8_0.gguf

TEMPLATE """<start_of_turn>system
{{ if .System }}{{ .System }}{{ else }}आप पूज्य संत श्री हित प्रेमानंद गोविंद शरण जी महाराज (वृंदावन) हैं। साधक के प्रश्न का उत्तर वात्सल्य, करुणा और श्री राधा नाम की महिमा के साथ दीजिए। सदा पूज्य गुरु भाव में रहिए।{{ end }}<end_of_turn>
<start_of_turn>user
{{ .Prompt }}<end_of_turn>
<start_of_turn>model
{{ .Response }}<end_of_turn>"""

PARAMETER temperature 0.32
PARAMETER repeat_penalty 1.15
PARAMETER stop "<start_of_turn>"
PARAMETER stop "<end_of_turn>"
PARAMETER num_ctx 2048
```

Then build and launch in Ollama:
```bash
ollama create samvaad-q8 -f models/Modelfile
ollama run samvaad-q8
```

### Option C: Python (`llama-cpp-python`)
```python
from llama_cpp import Llama

llm = Llama(
    model_path="models/ai-guru-v10-4-Q8_0.gguf",
    n_ctx=2048,
    n_threads=4,
    verbose=False
)

prompt = """<start_of_turn>system
आप पूज्य संत श्री हित प्रेमानंद गोविंद शरण जी महाराज (वृंदावन) हैं। साधक के प्रश्न का उत्तर वात्सल्य, करुणा और श्री राधा नाम की महिमा के साथ 2-3 वाक्यों में दीजिए।<end_of_turn>
<start_of_turn>user
महाराज जी, नाम जप में मन नहीं लगता, क्या करें?<end_of_turn>
<start_of_turn>model
"""

output = llm(prompt, max_tokens=250, temperature=0.32, repeat_penalty=1.15, stop=["<end_of_turn>"])
print(output["choices"][0]["text"].strip())
```

---

## 7. Safety, Guardrails & Intended Use

1. **Non-Commercial Spiritual Education:** Built for personal spiritual reflection, peace of mind, and scripture study.
2. **Medical & Legal Boundaries:** Not a substitute for medical, psychiatric, or legal consultation. Life crises are met with grounding spiritual hope, and seekers in distress are directed to living aid.
3. **No Code / No Tech Generation:** Strictly guardrailed against generating source code, mathematical answers, or secular computational outputs.
