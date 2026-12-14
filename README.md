---
title: Davan-Core AI Lab
emoji: 🧠
colorFrom: blue
colorTo: indigo
sdk: streamlit
sdk_version: 1.41.0
app_file: app.py
pinned: false
---

# 🧠 Davan-Core: Intellektual Tizimlar va Avtonom Agentlar Laboratoriyasi

> **Master Software Requirements Specification (Master SRS)** va **Hugging Face Spaces Deployment Manifest**  
> **Fan:** *Intellektual tizimlar va dasturiy loyihalar (ITDL)*  
> **Qamrov:** 10 ta amaliy laboratoriya ishi (**A1–A6**, **A9–A12**) yagona modulli **Streamlit** web-platformasida

---

## 1. Loyiha Haqida Umumiy Ma’lumot (Executive Summary & Objectives)

**Davan-Core** — bu klassik ramziy sun’iy intellekt (**Symbolic AI / GOFAI — Good Old-Fashioned AI**) algoritmlari hamda zamonaviy avtonom katta til modellari (**Agentic LLM Systems**) yondashuvlarini yagona interaktiv laboratoriya platformasiga birlashtiruvchi yaxlit dasturiy tizimdir.

Ko‘pgina o‘quv loyihalarida har bir laboratoriya ishi alohida, o‘zaro bog‘lanmagan skriptlar ko‘rinishida yoziladi. **Davan-Core** esa ushbu muammoni hal qilib, **ITDL** fanining **10 ta amaliy mashg‘ulotini (A1–A6 va A9–A12)** uchta mustahkam arxitekturaviy qatlamga ajratilgan bitta ishlab chiqarish darajasidagi (**production-grade**) Streamlit ilovasiga jamlaydi.

> **Eslatma (A7–A8 qamrovi):** Og‘ir GPU hisoblashlarini talab qiluvchi mashinaviy o‘qitish va chuqur o‘qitish (**ML/DL**) tajribalari (**A7–A8**) ushbu yengil web-ilova operativ xotirasini yuklamaslik maqsadida alohida **Kaggle Notebooks** va **Hugging Face Hub** muhitida saqlanadi.

### Asosiy Maqsadlar (Core Objectives)
1. **Gibrid Intellekt Sintezini Ko‘rsatish (Neuro-Symbolic Integration):** Deterministik algoritmlar (qidiruv, mantiqiy xulosa chiqarish, ko‘p mezonli tahlil) va probabilistik til modellari (**LLM**) qanday qilib **Tool-Calling (ReAct)** mexanizmi orqali birgalikda ishlashini amalda namoyish etish.
2. **Resurslarga Tejamkor Arxitektura (Lightweight Footprint):** Oddiy noutbuklarda (**Intel Core i5, 8 GB RAM**) hamda **Hugging Face Spaces (Free Tier)** serverlarida barqaror ishlash uchun lokal og‘ir neyron tarmoq vaznlaridan voz kechib, **< 300 MB RAM** chegarasida ishlash.
3. **O‘zbek Tili Moslashuvchanligi (Uzbek Cross-Script Support):** O‘zbek tilining **Lotin** va **Kirill** alifbolari o‘rtasida shaffof qidiruv va bilimlar grafi bilan ishlash imkoniyatini ta’minlash.
4. **Ochiq va Tekshiriladigan Telemetriya (Observability & Evaluation):** Agentning fikrlash zanjiri (**Thought → Action → Observation**), kechikish vaqti (**latency**), token sarfi va javob sifatini real vaqtda o‘lchash.

### Amaliy Ishlar va Arxitekturaviy Qatlamlar Xaritasi (Academic Scope Mapping)

| Lab ID | Amaliy Ish Mavzusi | Qatlam (Layer) | Backend Moduli | Asosiy Algoritm va Texnologiyalar |
| :--- | :--- | :--- | :--- | :--- |
| **A1** | Intellektual Agentlar va Muhit | **1-Qatlam:** Avtonom Navigatsiya va Rejalashtirish | `core/planning_search.py` | Model-Based Reflex Grid Agent, ichki holat xaritasi (Internal State Map) |
| **A2** | Holatlar Fazosida Qidiruv | **1-Qatlam:** Avtonom Navigatsiya va Rejalashtirish | `core/planning_search.py` | Noldan yozilgan (scratch) **BFS**, **DFS** va evristik **A\*** (Manhattan/Euclidean) |
| **A6** | Ramziy Rejalashtirish (Automated Planning) | **1-Qatlam:** Avtonom Navigatsiya va Rejalashtirish | `core/planning_search.py` | **STRIPS** Symbolic Planner (Preconditions, Add/Delete Effects, Goal-Directed Plan) |
| **A3** | Bilimga Asoslangan Ekspert Tizimlar | **2-Qatlam:** Bilimlar Bazasi va Qaror Qabul Qilish | `core/knowledge_decision.py` | **Forward Chaining** va **Backward Chaining** qoidalar dvigateli (Rule Engine) |
| **A4** | Bilimlar Grafi (Knowledge Graph) | **2-Qatlam:** Bilimlar Bazasi va Qaror Qabul Qilish | `core/knowledge_decision.py` | **NetworkX** asosidagi O‘zbekcha Bilimlar Grafi (Triples, Subgraph Traversal) |
| **A5** | Ko‘p Mezonli Qaror Qabul Qilish (MCDM) | **2-Qatlam:** Bilimlar Bazasi va Qaror Qabul Qilish | `core/knowledge_decision.py` | **NumPy TOPSIS** (Vektor normallash, vaznli ideal/anti-ideal masofa, reyting) |
| **A9** | Gibrid Savol-Javob va Routing | **3-Qatlam:** UzHybrid-Agent (Agentic LLM & RAG) | `core/agent_rag.py` | Lokal **TF-IDF FAQ Router** (Cosine Similarity) + **OpenRouter API** Fallback |
| **A10** | Qidiruvga Asoslangan Generatsiya (RAG) | **3-Qatlam:** UzHybrid-Agent (Agentic LLM & RAG) | `core/agent_rag.py` | O‘zbek Lotin–Kirill **Cross-Script Hybrid RAG** (**BM25 + TF-IDF** RRF Fusion) |
| **A11** | Avtonom ReAct Agent va Xotira | **3-Qatlam:** UzHybrid-Agent (Agentic LLM & RAG) | `core/agent_rag.py` | Scratch **ReAct Tool-Calling Agent** (1- va 2-qatlam funksiyalarini chaqirish + Memory) |
| **A12** | Agentni Baholash va Telemetriya | **3-Qatlam:** UzHybrid-Agent (Agentic LLM & RAG) | `core/agent_rag.py` | Avtomatlashtirilgan **Evaluation Suite**, Latency/Token/Accuracy Dashboard |

---

## 2. Yaxlit Tizim Arxitekturasi (Unified System Architecture & Data Flow)

Tizim **uch qatlamli modulli arxitektura (3-Layer Modular Architecture)** asosida qurilgan. Barcha foydalanuvchi interfeysi **Streamlit (`app.py`)** orqali boshqariladi. Muhim jihati shundaki, **3-Qatlamdagi ReAct AI Agent (`core/agent_rag.py`)** nafaqat matnli suhbat olib boradi, balki **1-Qatlam** va **2-Qatlam** funksiyalarini **Python Callable Tools** sifatida dinamik ravishda chaqirib, deterministik natijalarni tabiiy tilda tushuntirib beradi.

### Tizim Arxitekturasi Diagrammasi (Mermaid)

```mermaid
flowchart TD
    User(["Foydalanuvchi (Browser / HF Spaces)"]) --> UI["Streamlit Web UI (app.py)<br/>Tablar: Navigatsiya | Bilim & TOPSIS | UzHybrid-Agent | Telemetriya"]

    subgraph Layer1["1-Qatlam: Avtonom Navigatsiya va Rejalashtirish (core/planning_search.py)"]
        L1_A1["A1: Model-Based Grid Agent"]
        L1_A2["A2: Scratch BFS / DFS / A* Search"]
        L1_A6["A6: STRIPS Symbolic Planner"]
    end

    subgraph Layer2["2-Qatlam: Bilimlar Bazasi va Qaror Qabul Qilish (core/knowledge_decision.py)"]
        L2_A3["A3: Forward / Backward Chaining Engine"]
        L2_A4["A4: NetworkX Uzbek Knowledge Graph"]
        L2_A5["A5: NumPy TOPSIS Decision Maker"]
    end

    subgraph Layer3["3-Qatlam: UzHybrid-Agent (core/agent_rag.py)"]
        L3_A9["A9: Local TF-IDF FAQ Router"]
        L3_A10["A10: Latin-Cyrillic Hybrid RAG (BM25 + TF-IDF)"]
        L3_A11["A11: Scratch ReAct Tool-Calling Agent + Memory"]
        L3_A12["A12: Eval & Telemetry Logger"]
    end

    Data[("Lokal Ma'lumotlar (data/)<br/>FAQ JSON | Corpus | KG Triples | Rules | Maps")]
    OpenRouter(["OpenRouter API<br/>(openrouter.ai/api/v1)"])

    UI --> Layer1
    UI --> Layer2
    UI --> Layer3

    L3_A9 -- "Yuqori o'xshashlik (Score >= Threshold)" --> UI
    L3_A9 -- "Past o'xshashlik (Fallback)" --> L3_A11
    L3_A11 <--> L3_A10
    L3_A11 <--> OpenRouter
    L3_A11 -. "Tool Call: find_path / run_strips" .-> Layer1
    L3_A11 -. "Tool Call: infer_rules / query_kg / rank_topsis" .-> Layer2

    Layer1 <--> Data
    Layer2 <--> Data
    Layer3 <--> Data
    Layer3 --> L3_A12
    L3_A12 --> UI
```

### Qatlamlar Tavsifi va Ma’lumotlar Oqimi (Data Flow)

#### 🔹 1-Qatlam: Avtonom Navigatsiya va Rejalashtirish (`core/planning_search.py` — A1, A2, A6)
- **A1 (Model-Based Grid Agent):** 2D to‘rsimon muhitda (grid) to‘siqlar, nishonlar va sensor kuzatuvlari asosida ichki dunyo modelini (**internal state**) yangilab boruvchi agent.
- **A2 (Scratch Search Engine):** Tashqi kutubxonalarsiz (pure Python) amalga oshirilgan **BFS**, **DFS** va **A\*** algoritmlari. Har bir qidiruv uchun kengaytirilgan tugunlar soni (**nodes expanded**), yo‘l uzunligi va bajarilish vaqtini qaytaradi.
- **A6 (STRIPS Symbolic Planner):** Boshlang‘ich holat (**Initial State**), maqsad holati (**Goal State**) va operatorlar (**Action Schemas: preconditions, add_list, delete_list**) asosida ketma-ket harakatlar rejasini tuzadi.

#### 🔹 2-Qatlam: Bilimlar Bazasi va Qaror Qabul Qilish (`core/knowledge_decision.py` — A3, A4, A5)
- **A3 (Rule-Based Inference Engine):** `IF-THEN` qoidalar bazasi ustida **Forward Chaining** (faktlardan xulosaga) va **Backward Chaining** (gipotezani isbotlashga) mexanizmlari hamda qaror tushuntirish izi (**Explanation Trace**).
- **A4 (Uzbek Knowledge Graph):** **NetworkX** yordamida qurilgan yo‘naltirilgan graf (`Subject —[Predicate]→ Object`). O‘zbekcha terminlar bo‘yicha qo‘shni tugunlarni izlash, eng qisqa semantik yo‘lni topish va vizualizatsiya qilish.
- **A5 (NumPy TOPSIS MCDM):** Muqobil variantlarni bir nechta foyda (**benefit**) va xarajat (**cost**) mezonlari bo‘yicha normallash, vaznlash hamda ideal yechimga yaqinlik koeffitsienti ($C_i \in [0, 1]$) bo‘yicha tartiblash.

#### 🔹 3-Qatlam: UzHybrid-Agent (`core/agent_rag.py` — A9, A10, A11, A12)
- **A9 (Local TF-IDF FAQ Router + Fallback):** Foydalanuvchi savoli avval lokal **TF-IDF** vektorizatori orqali FAQ bazasi bilan solishtiriladi. Agar o‘xshashlik belgilangan chegaradan ($\tau \ge 0.72$) yuqori bo‘lsa, **0 token** sarflab darhol javob beriladi; aks holda so‘rov **OpenRouter LLM** oqimiga uzatiladi.
- **A10 (Cross-Script Hybrid RAG):** O‘zbekcha **Lotin ↔ Kirill** transliteratsiya normalizatori orqali har ikki alifbodagi so‘rovlarni yagona ko‘rinishga keltiradi va **BM25 + TF-IDF** gibrid qidiruv (Reciprocal Rank Fusion) yordamida eng mos hujjat bo‘laklarini (**chunks**) ajratib oladi.
- **A11 (Scratch ReAct Tool-Calling Agent + Memory):** Qisqa muddatli suhbat xotirasi (**Sliding Window Memory**) va tizimli `Thought → Action → Action Input → Observation → Final Answer` sikli. Agent quyidagi ichki vositalarni (**tools**) chaqira oladi:
  - `tool_grid_pathfind` → 1-Qatlam (**A2**)
  - `tool_strips_plan` → 1-Qatlam (**A6**)
  - `tool_rule_infer` → 2-Qatlam (**A3**)
  - `tool_kg_query` → 2-Qatlam (**A4**)
  - `tool_topsis_rank` → 2-Qatlam (**A5**)
  - `tool_rag_search` → 3-Qatlam (**A10**)
- **A12 (Automated Evaluation & Telemetry Dashboard):** Har bir so‘rov bo‘yicha javob manbasi (`Local FAQ` vs `RAG + LLM` vs `ReAct Tool`), kechikish (**ms**), taxminiy token sarfi va oldindan tayyorlangan test to‘plami (**benchmark dataset**) asosida aniqlik (**Hit@K / Tool Accuracy**) ko‘rsatkichlarini qayd etadi.

---

## 3. Loyiha Papkalar Tuzilmasi (Repository Directory Structure)

```text
ITDL/
├── README.md                              # Master SRS va Hugging Face Spaces manifesti (ushbu fayl)
├── app.py                                 # Asosiy Streamlit UI (4 ta asosiy bo'lim/tab va session state)
├── requirements.txt                       # Yengil Python kutubxonalari (torch/transformers kiritilmaydi)
├── .env.example                           # Muhit o'zgaruvchilari shabloni (OPENROUTER_API_KEY va b.)
├── .gitignore                             # .env, __pycache__, .venv va vaqtinchalik fayllar uchun
│
├── core/                                  # Asosiy backend mantiqiy qatlamlari (UI dan mustaqil)
│   ├── __init__.py
│   ├── planning_search.py                 # 1-Qatlam: A1 (Grid Agent), A2 (BFS/DFS/A*), A6 (STRIPS)
│   ├── knowledge_decision.py              # 2-Qatlam: A3 (Rule Engine), A4 (NetworkX KG), A5 (TOPSIS)
│   ├── agent_rag.py                       # 3-Qatlam: A9 (FAQ Router), A10 (Hybrid RAG), A11 (ReAct), A12 (Eval)
│   ├── translit_uz.py                     # Yordamchi: O'zbek Lotin <-> Kirill normalizatsiya moduli
│   └── llm_client.py                      # OpenRouter API wrapper (retry, timeout, token/latency tracking)
│
├── data/                                  # Yengil lokal ma'lumotlar bazalari (JSON / TXT / CSV)
│   ├── grid_presets.json                  # A1/A2 uchun tayyor 2D labirint va xarita namunalari
│   ├── strips_domains.json                # A6 uchun STRIPS domenlari (masalan: Logistics / Blocks World)
│   ├── rules_uz.json                      # A3 uchun o'zbekcha ekspert tizim qoidalari
│   ├── kg_triples_uz.json                 # A4 uchun o'zbekcha bilimlar grafi uchliklari
│   ├── topsis_samples.json                # A5 uchun ko'p mezonli qaror qabul qilish matritsalari
│   ├── faq_uz.json                        # A9 uchun lokal FAQ savol-javoblar bazasi
│   ├── rag_corpus_uz/                     # A10 uchun Lotin va Kirill alifbosidagi matn hujjatlari
│   └── eval_benchmark.json                # A12 uchun avtomatik baholash test savollari
│
├── docs/                                  # Har bir qatlam uchun batafsil texnik topshiriqlar (SRS)
│   ├── SRS_Module1_Navigation_Planning.md # 1-Qatlam batafsil SRS (A1, A2, A6)
│   ├── SRS_Module2_Knowledge_Decision.md  # 2-Qatlam batafsil SRS (A3, A4, A5)
│   └── SRS_Module3_Hybrid_Agent_RAG.md    # 3-Qatlam batafsil SRS (A9, A10, A11, A12)
│
└── tests/                                 # Avtomatlashtirilgan birlik va integratsiya testlari (pytest)
    ├── test_planning_search.py            # A1, A2, A6 algoritmik tekshiruvlari
    ├── test_knowledge_decision.py         # A3, A4, A5 mantiqiy va matematik tekshiruvlari
    └── test_agent_rag.py                  # A9, A10, A11, A12 (mock LLM bilan) tekshiruvlari
```

---

## 4. Texnik Talablar va Cheklovlar (High-Level Functional & Non-Functional Specs)

### Maqsadli Muhit va Resurs Cheklovlari (Target Environment & Constraints)
- **Lokal ishlab chiqish muhiti:** Intel Core i5, **8 GB RAM** (Windows 10/11 yoki Ubuntu 22.04+), Python **3.10+**.
- **Bulutli joylashtirish (Cloud Deployment):** **Hugging Face Spaces (Free Tier — 2 vCPU, 16 GB RAM shared, CPU-only, Streamlit SDK 1.41.0)**.
- **Xotira byudjeti (Memory Budget):** Ilovaning maksimal operativ xotira sarfi (**peak RAM**) **~300 MB** dan oshmasligi shart. Shu sababli `torch`, `tensorflow`, `sentence-transformers` kabi og‘ir kutubxonalar **taqiqlanadi**; o‘rniga `numpy`, `scikit-learn` (TF-IDF), `rank-bm25`, `networkx`, `openai` (OpenRouter client) ishlatiladi.

### Qatlamlar bo‘yicha Funksional va Unumdorlik Xususiyatlari

| Qatlam | Kirish Ma’lumotlari (Inputs) | Asosiy Algoritmlar | Chiqish Ma’lumotlari (Outputs) | Maqsadli Kechikish (Latency) | Xotira Byudjeti (RAM) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1-Qatlam** (`planning_search.py`) | 2D Grid xarita, start/goal nuqtalari, STRIPS holat va operatorlar | Model-Based Agent, BFS, DFS, A\*, Forward STRIPS | Optimal yo‘l koordinatalari, qadamlar animatsiyasi, STRIPS harakatlar rejasi, metrikalar | **< 100 ms** (30×30 grid / 20 ta operator) | **< 25 MB** |
| **2-Qatlam** (`knowledge_decision.py`) | Boshlang‘ich faktlar, maqsad gipoteza, KG so‘rovi, qaror matritsasi va vaznlar | Forward/Backward Chaining, NetworkX Graph Search, NumPy TOPSIS | Xulosa + isbot zanjiri, subgraph vizualizatsiyasi, TOPSIS reyting jadvali ($C_i$) | **< 150 ms** | **< 40 MB** |
| **3-Qatlam** (`agent_rag.py`) | Foydalanuvchi savoli (Lotin/Kirill), suhbat tarixi, benchmark to‘plami | TF-IDF Cosine Router, BM25 + TF-IDF RRF RAG, Scratch ReAct Loop | Javob matni, manba iqtiboslari (citations), ReAct izi, telemetriya grafiklari | **< 50 ms** (FAQ hit) / **1.5–4.5 s** (OpenRouter LLM) | **< 80 MB** |
| **UI & Runtime** (`app.py`) | Foydalanuvchi amallari, Streamlit Session State | `@st.cache_resource`, `@st.cache_data` | Interaktiv dashboardlar, grafiklar, yuklab olinadigan hisobotlar | **< 200 ms** (UI rerender) | **~120–150 MB** |

### OpenRouter API Konfiguratsiyasi va Token Tejash Strategiyasi
Tizim barcha LLM chaqiruvlari uchun **OpenAI-mos OpenRouter endpoint**idan (`https://openrouter.ai/api/v1`) foydalanadi:
1. **Lokal Birinchi Filtr (Local-First FAQ Routing — A9):** Takroriy va standart savollar lokal **TF-IDF** dvigateli orqali **API chaqiruvsiz (0 token)** hal qilinadi.
2. **Yengil va Tejamkor Modellar:** Asosiy model sifatida `google/gemini-2.0-flash-lite-001` yoki OpenRouter’ning bepul (`:free`) modellari (masalan, `meta-llama/llama-3.3-70b-instruct:free` / `google/gemma-3-27b-it:free`) konfiguratsiya qilinadi va UI orqali almashtirish imkoniyati beriladi.
3. **Kontekst va Qadam Cheklovlari:** ReAct agentida maksimal iteratsiya `MAX_STEPS = 5`, RAG kontekst oynasi `TOP_K = 3` bo‘lak bilan cheklanadi, bu esa ortiqcha token sarfi va cheksiz sikllarning oldini oladi.
4. **Xavfsiz Zaxira Rejimi (Graceful Degradation):** Agar `OPENROUTER_API_KEY` kiritilmagan bo‘lsa yoki API vaqtincha javob bermasa, **1-Qatlam**, **2-Qatlam**, **A9 (Lokal FAQ)** va **A10 (Lokal Qidiruv)** to‘liq oflayn rejimda ishlashda davom etadi.

---

## 5. Batafsil Hujjatlar Rejasi (Detailed SRS Roadmap in `docs/`)

Ushbu `README.md` hujjati umumiy tizim arxitekturasini belgilaydi. Har bir qatlamning sinf interfeyslari (**class/function signatures**), JSON ma’lumot sxemalari, chekka holatlari (**edge cases**) va qabul qilish mezonlari (**acceptance criteria**) quyidagi alohida SRS hujjatlarida ishlab chiqiladi:

| № | Hujjat Yo‘li (Path) | Qamrab Olinadigan Ishlar | Holat (Status) |
| :-: | :--- | :--- | :--- |
| 1 | [`docs/SRS_Module1_Navigation_Planning.md`](docs/SRS_Module1_Navigation_Planning.md) | **A1, A2, A6** — Grid muhit formati, BFS/DFS/A\* taqqoslash metrikalari, STRIPS parser va planner spetsifikatsiyasi | ⏳ Navbatdagi bosqich |
| 2 | [`docs/SRS_Module2_Knowledge_Decision.md`](docs/SRS_Module2_Knowledge_Decision.md) | **A3, A4, A5** — Qoidalar bazasi JSON sxemasi, Forward/Backward izohlash mexanizmi, NetworkX KG va TOPSIS matematik modeli | ⏳ Rejalashtirilgan |
| 3 | [`docs/SRS_Module3_Hybrid_Agent_RAG.md`](docs/SRS_Module3_Hybrid_Agent_RAG.md) | **A9, A10, A11, A12** — Lotin–Kirill normalizatsiya qoidalari, BM25+TF-IDF RRF formulasi, ReAct prompt shabloni, Tool Registry va Eval Dashboard | ⏳ Rejalashtirilgan |

---

## 6. O‘rnatish va Ishga Tushirish (Quickstart & HF Spaces Deployment Guide)

### A. Lokal Muhitda Ishga Tushirish (Local Setup)

**1. Repozitoriyni klonlash:**
```bash
git clone https://github.com/<username>/davan-core-ai-lab.git
cd davan-core-ai-lab
```

**2. Virtual muhit (`venv`) yaratish va faollashtirish:**
```bash
# Virtual muhit yaratish
python -m venv .venv

# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1

# Linux / macOS:
source .venv/bin/activate
```

**3. Kerakli kutubxonalarni o‘rnatish:**
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**4. Muhit o‘zgaruvchilarini (`.env`) sozlash:**
```bash
# .env.example faylidan nusxa oling
cp .env.example .env
```
`.env` faylini ochib, OpenRouter API kalitingizni kiriting:
```env
OPENROUTER_API_KEY=sk-or-v1-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
OPENROUTER_MODEL=google/gemini-2.0-flash-lite-001
```

**5. Streamlit ilovasini ishga tushirish:**
```bash
streamlit run app.py
```
Brauzerda avtomatik ravishda `http://localhost:8501` sahifasi ochiladi.

---

### B. Hugging Face Spaces’ga Joylashtirish (Cloud Deployment)

1. [Hugging Face Spaces](https://huggingface.co/spaces) sahifasida **Create new Space** tugmasini bosing.
2. **SDK** sifatida **Streamlit**, hardware sifatida **CPU basic (Free)** ni tanlang.
3. Ushbu repozitoriy fayllarini Space git repozitoriysiga yuklang (`git push`). `README.md` yuqorisidagi YAML frontmatter avtomatik ravishda `app.py` va `streamlit 1.41.0` sozlamalarini qo‘llaydi.
4. Space ichida **Settings → Variables and secrets → New secret** bo‘limiga o‘ting va quyidagi maxfiy kalitni qo‘shing:
   - **Name:** `OPENROUTER_API_KEY`
   - **Value:** `sk-or-v1-...` (OpenRouter kalitingiz)
5. *(Ixtiyoriy)* **Variables** bo‘limida `OPENROUTER_MODEL` o‘zgaruvchisini belgilashingiz mumkin (standart qiymat: `google/gemini-2.0-flash-lite-001`).
6. Space avtomatik qayta yig‘ilib (**Building → Running**), ommaviy havola orqali ishga tushadi.

---

### Litsenziya va Akademik Foydalanish
Ushbu loyiha **Intellektual tizimlar va dasturiy loyihalar (ITDL)** fani doirasida ta’lim va ilmiy-amaliy laboratoriya hisobotlari (**A1–A6**, **A9–A12**) uchun ishlab chiqilgan.
