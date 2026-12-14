# SRS — 3-Qatlam: UzHybrid-Agent, Cross-Script RAG va Telemetriya Moduli (`core/agent_rag.py`)

> **Loyiha:** Davan-Core: Intellektual Tizimlar va Avtonom Agentlar Laboratoriyasi  
> **Qamrov:** **A9** (Hybrid FAQ Router) + **A10** (Latin–Cyrillic Cross-Script Hybrid RAG) + **A11** (Scratch ReAct Tool-Calling Agent) + **A12** (Evaluation, Safety & Telemetry Dashboard)  
> **Bog‘liq Master Hujjat:** [`README.md`](../README.md)  
> **Maqsadli Backend Fayllar:** `core/agent_rag.py`, `core/translit_uz.py`, `core/llm_client.py` | **Test Fayli:** `tests/test_agent_rag.py`

---

## 1. Kirish va Maqsad (Introduction & UzHybrid-Agent Scope)

Ushbu hujjat **Davan-Core** platformasining eng yuqori — **3-Qatlami (`UzHybrid-Agent`)** uchun batafsil texnik topshiriqni (**Software Requirements Specification — SRS**) belgilaydi.

### A9, A10, A11 va A12 ning Yagona Agent Tizimida Birlashuvi
To‘rtta zamonaviy NLP/LLM laboratoriya ishi bitta ko‘p bosqichli, xarajatlarni optimallashtiruvchi intellektual agent tizimiga birlashtiriladi:

- **A9 (Hybrid Chatbot & Cost Router):** Foydalanuvchi savollarini avval lokal **TF-IDF + Cosine Similarity** FAQ bazasidan tekshiradi (`threshold >= 0.65` → **0 token**, darhol javob). Faqat murakkab yoki bazada yo‘q savollar **OpenRouter** LLM oqimiga yo‘naltiriladi.
- **A10 (Uzbek Latin ↔ Cyrillic Cross-Script Hybrid RAG):** O‘zbekcha ikki tomonlama transliterator va **BM25 + TF-IDF (RRF)** gibrid qidiruvi yordamida Lotin alifbosidagi so‘rov bilan Kirill alifbosidagi hujjatlarni (va aksincha) aniq topib, `[Manba #id]` iqtiboslari bilan asoslangan javob beradi.
- **A11 (ReAct AI Agent from Scratch):** LangChain’siz, sof Python’da yozilgan `Thought → Tool Call → Observation → Final Answer` sikli. Agent **1-Qatlam** (`run_grid_planner`), **2-Qatlam** (`consult_knowledge_system`), **A10** (`search_documents`) va xavfsiz **AST kalkulyator** (`python_calculator`) vositalarini mustaqil boshqaradi.
- **A12 (Evaluation, Safety & Telemetry Dashboard):** `data/eval_queries.json` benchmark to‘plami bo‘yicha `Recall@3`, `MRR`, alifbolararo sifat farqi ($\Delta$), kechikish vaqti (**latency**), token/xarajat hisobi va kirish xavfsizligi (**guardrails**) monitoringini amalga oshiradi.

### UzHybrid-Agent Ma’lumotlar Oqimi Diagrammasi (Mermaid)

```mermaid
flowchart TD
    User(["Foydalanuvchi Savoli<br/>(Lotin / Kirill)"]) --> Guard["A12: Input Guardrails<br/>(Uzunlik, Injection Tekshiruvi)"]
    Guard --> A9["A9: Local TF-IDF FAQ Router<br/>(data/faq_uz.json)"]

    A9 -->|"Cosine >= 0.65<br/>(0 Token)"| FastOut["Tezkor Javob<br/>source: local_faq"]
    A9 -->|"Cosine < 0.65<br/>(Fallback)"| A11["A11: Scratch ReAct Agent<br/>(Thought -> Tool -> Observation)"]

    A11 <--> LLM(["OpenRouter API<br/>(core/llm_client.py)"])
    A11 <--> Mem[("Short-Term Memory<br/>Sliding Window")]

    A11 --> T1["Tool 1: search_documents<br/>(A10: Cross-Script BM25+TF-IDF)"]
    A11 --> T2["Tool 2: run_grid_planner<br/>(1-Qatlam: A1/A2/A6)"]
    A11 --> T3["Tool 3: consult_knowledge_system<br/>(2-Qatlam: A3/A4/A5)"]
    A11 --> T4["Tool 4: python_calculator<br/>(Safe AST Math)"]

    T1 <--> Corpus[("data/uzbek_ai_docs.txt<br/>+ Yuklangan .txt/.pdf")]
    FastOut --> Telemetry["A12: Telemetry Logger<br/>& Eval Dashboard"]
    A11 --> Telemetry
```

---

## 2. Tashqi API va Resurs Cheklovlari (External API & Resource Constraints)

- **OpenRouter API Endpoint:** `https://openrouter.ai/api/v1` (`openai` Python mijoz kutubxonasi orqali `core/llm_client.py` da o‘raladi).
- **Tavsiya Etilgan Yengil Modellar:**
  - Standart tejamkor model: `google/gemini-2.0-flash-lite-001`
  - Muqobil arzon/yuqori sifatli model: `deepseek/deepseek-chat`
  - Bepul zaxira modellari (`:free`): `meta-llama/llama-3.3-70b-instruct:free`, `google/gemma-3-27b-it:free`
- **Xotira Cheklovi (Zero Heavy Local Weights):** `torch`, `transformers`, `sentence-transformers` va `langchain` kutubxonalari **ishlatilmaydi**. Barcha lokal vektorizatsiya va indekslash `scikit-learn` (`TfidfVectorizer`), `rank-bm25` va `pypdf` yordamida bajariladi. Natijada **Hugging Face Spaces Free Tier** va **8 GB RAM** noutbukda butun ilovaning maksimal xotira sarfi **< 300 MB** (3-Qatlam byudjeti **< 80 MB**) darajasida saqlanadi.
- **Xavfsiz Zaxira Rejimi (Graceful Fallback):** Agar `OPENROUTER_API_KEY` mavjud bo‘lmasa yoki tarmoq xatoligi yuz bersa:
  1. **A9 (Local FAQ)** va **A10 (Cross-Script Retrieval)** to‘liq oflayn ishlashda davom etadi.
  2. LLM talab qilinadigan so‘rovlarda tizim qulamasdan, eng mos topilgan RAG parchasini (**extractive fallback**) va `"error_code": "API_KEY_MISSING"` belgisini qaytaradi.

---

## 3. Ma’lumotlar Modellari (`core/agent_rag.py`)

| Klass / Model | Asosiy Maydonlar (Fields) | Vazifasi |
| :--- | :--- | :--- |
| **`DocumentChunk`** | `chunk_id: str`, `doc_id: str`, `source_file: str`, `original_text: str`, `latin_text: str`, `cyrillic_text: str`, `script: str`, `page: Optional[int]`, `chunk_index: int` | Ikki alifboda normallashtirilgan hujjat bo‘lagi |
| **`RetrievalHit`** | `chunk: DocumentChunk`, `bm25_score: float`, `tfidf_score: float`, `rrf_score: float`, `rank: int` | Gibrid qidiruvdan qaytgan bitta natija |
| **`ReActStep`** | `step_num: int`, `thought: str`, `tool_name: Optional[str]`, `tool_input: Optional[dict]`, `observation: Optional[str]`, `duration_ms: float` | Agent fikrlash siklining bir qadami |
| **`AgentResponse`** | `answer: str`, `source: str` (`"local_faq"` \| `"rag_llm"` \| `"react_agent"` \| `"offline_fallback"`), `citations: list[str]`, `react_trace: list[ReActStep]`, `similarity_score: Optional[float]`, `prompt_tokens: int`, `completion_tokens: int`, `estimated_cost_usd: float`, `latency_ms: float`, `error_code: Optional[str]` | UI va Telemetriya uchun yagona javob obyekti |
| **`EvalReport`** | `total_queries: int`, `recall_at_3: float`, `mrr: float`, `recall_lat_to_lat: float`, `recall_lat_to_cyr: float`, `cross_script_drop_delta: float`, `avg_latency_ms: float`, `per_query_results: list[dict]` | A12 avtomatik benchmark hisoboti |

---

## 4. Funksional Talablar (Functional Requirements — FR)

### FR-1: A9 — Gibrid Chatbot va Xarajat Routeri (`HybridFAQRouter`)

- **FR-1.1 (Lokal FAQ Indekslash):** `data/faq_uz.json` faylidan kamida **20 ta** tez-tez beriladigan savol-javob (ITDL kursi, Davan-Core arxitekturasi, STRIPS, TOPSIS, RAG haqida) yuklanadi va o‘zbekcha transliterator orqali yagona Lotin normallashtirilgan ko‘rinishda `TfidfVectorizer(ngram_range=(1, 2))` bilan indekslanadi.
- **FR-1.2 (Chegara Bo‘yicha Yo‘naltirish):**
  - Foydalanuvchi so‘rovi normallashtiriladi va barcha FAQ savollari bilan **Cosine Similarity** hisoblanadi.
  - Agar `max_similarity >= 0.65` bo‘lsa:
    - OpenRouter API **umuman chaqirilmaydi** (`prompt_tokens = 0`, `completion_tokens = 0`, `estimated_cost_usd = 0.0`).
    - Javob `"source": "local_faq"` va aniq `similarity_score` bilan **< 50 ms** ichida qaytariladi.
  - Agar `max_similarity < 0.65` bo‘lsa, so‘rov suhbat tarixi (**conversation history**) bilan birga **OpenRouter LLM / ReAct Agent** oqimiga uzatiladi.

### FR-2: A10 — O‘zbekcha Lotin ↔ Kirill Cross-Script Hybrid RAG (`CrossScriptRAG`)

- **FR-2.1 (Ikki Tomonlama Transliterator — `core/translit_uz.py`):**
  - O‘zbek alifbosining barcha murakkab birikmalari va apostrof turlarini (`'`, `‘`, `’`, `` ` ``) to‘g‘ri qayta ishlashi shart:
    - Digraflar: `o'`/`o‘` ↔ `ў`, `g'`/`g‘` ↔ `ғ`, `sh` ↔ `ш`, `ch` ↔ `ч`, `yo` ↔ `ё`, `yu` ↔ `ю`, `ya` ↔ `я`, `ts` ↔ `ц`, `ng` ↔ `нг`.
    - Pozitsion `e/э` qoidasi: so‘z boshi va unlidan keyin `э` ↔ `e`, undoshdan keyin `е` ↔ `e`; `ye` ↔ `е` (so‘z boshida).
  - `to_latin(text)`, `to_cyrillic(text)` va `detect_script(text) -> "latin" | "cyrillic" | "mixed"` funksiyalari ta’minlanadi.
- **FR-2.2 (Hujjat Bo‘laklash — Chunker):**
  - `.txt` va `.pdf` (`pypdf.PdfReader`) fayllarini qabul qiladi.
  - Bo‘lak hajmi `chunk_size = 500` belgi, ustma-ust tushish `overlap = 80` belgi; har bir `DocumentChunk` ga `doc_id`, `source_file`, `script`, `page`, `chunk_index` metama’lumotlari biriktiriladi.
- **FR-2.3 (Dual-Script Indekslash va BM25 + TF-IDF RRF Fusion):**
  - Har bir bo‘lakning `latin_text` (normallashtirilgan Lotin) matni ustida bir vaqtda **BM25Okapi** va **TF-IDF (word + char_wb n-gram)** indekslari quriladi.
  - Qidiruv vaqtida foydalanuvchi so‘rovi qaysi alifboda bo‘lishidan qat’i nazar (`Lotin` yoki `Kirill`) normallashtirilgan Lotinga o‘tkaziladi, ikkala dvigateldan `top_n = 10` natija olinadi va **Reciprocal Rank Fusion (RRF)** bilan birlashtiriladi:
    $$\text{RRF}(d) = \frac{1}{60 + r_{\text{BM25}}(d)} + \frac{1}{60 + r_{\text{TF-IDF}}(d)}$$
- **FR-2.4 (Asoslangan Generatsiya va Iqtiboslar):**
  - Topilgan `top_k = 3` bo‘lak kontekst sifatida `[Manba #<doc_id>]` teglari bilan promptga qo‘yiladi.
  - LLM javobda faqat berilgan kontekstga tayanishi va har bir fakt yonida aniq **`[Manba #<doc_id>]`** iqtibosini keltirishi shart.
- **FR-2.5 (Standart Korpus Sxemasi — `data/uzbek_ai_docs.txt`):**
  Korpus ichida kamida **10 ta** hujjat (50% Lotin, 50% Kirill alifbosida) quyidagi standart ajratkich formatida saqlanadi:
  ```text
  === DOC_ID: DOC-01 | SCRIPT: latin | TOPIC: STRIPS Rejalashtirish ===
  STRIPS (Stanford Research Institute Problem Solver) — sun'iy intellektda...

  === DOC_ID: DOC-02 | SCRIPT: cyrillic | TOPIC: ВДР ва Ҳужжатларни Тушуниш ===
  Визуал бой ҳужжатларни тушуниш (VDR) ва қидириш тизимлари...
  ```

### FR-3: A11 — Noldan Yozilgan ReAct AI Agent (`ReActAgent`)

- **FR-3.1 (Pure Python ReAct Sikli — LangChain’siz):**
  - Agent tizim promptida qat’iy JSON/strukturali formatda javob berishga yo‘naltiriladi:
    1. `Thought`: Foydalanuvchi vazifasini tahlil qilish va qaysi vosita kerakligini tanlash.
    2. `Action` + `Action Input`: Ro‘yxatdan o‘tgan vositani JSON argumentlar bilan chaqirish.
    3. `Observation`: Python vositasidan qaytgan haqiqiy deterministik natijani kontekstga qo‘shish.
    4. `Final Answer`: Barcha kuzatuvlarni jamlab, o‘zbek tilida yakuniy javob berish.
  - Maksimal iteratsiya chegarasi: `MAX_STEPS = 5`. Agar LLM noto‘g‘ri JSON qaytarsa, 1 marta tuzatish so‘rovi (**self-correction retry**) yuboriladi.
- **FR-3.2 (Qisqa Muddatli Xotira):** `ConversationMemory(max_turns=6)` oxirgi 6 ta foydalanuvchi-agent juftligini saqlaydi va kontekst oynasini ortiqcha to‘ldirmaydi.
- **FR-3.3 (Ro‘yxatdan O‘tgan 4 ta Vosita — `ToolRegistry`):**

| № | Vosita Nomi | Bog‘langan Modul | Vazifasi va Xavfsizligi |
| :-: | :--- | :--- | :--- |
| 1 | **`search_documents`** | A10 (`CrossScriptRAG`) | O‘zbekcha Lotin/Kirill hujjatlar korpusidan `top_k` bo‘laklarni `[Manba #id]` bilan qidirish |
| 2 | **`run_grid_planner`** | 1-Qatlam (`core/planning_search.py`) | `12×12` kampus xaritasida `BFS`/`DFS`/`A*` va `STRIPS` rejasini hisoblash |
| 3 | **`consult_knowledge_system`** | 2-Qatlam (`core/knowledge_decision.py`) | Forward/Backward qoidalar, NetworkX KG semantik yo‘li va TOPSIS reytingini hisoblash |
| 4 | **`python_calculator`** | Ichki (`ast` moduli) | Xavfsiz matematik hisoblash (`+ - * / ** // %`, `sqrt`, `log`, `abs`, `round`); `eval()`/`exec()` **taqiqlanadi** |

### FR-4: A12 — Baholash, Xavfsizlik va Telemetriya Dashboard (`EvaluationSuite` & `SafetyGuard`)

- **FR-4.1 (Avtomatlashtirilgan Benchmark — `data/eval_queries.json`):**
  Kamida **12 ta** test so‘rovini o‘z ichiga olgan JSON fayl sxemasi:
  ```json
  [
    {
      "query_id": "Q01",
      "query": "VDR va hujjatlarni tushunish tizimlari qanday ishlaydi?",
      "query_script": "latin",
      "target_doc_ids": ["DOC-02"],
      "target_script": "cyrillic",
      "pair_type": "lat_to_cyr"
    }
  ]
  ```
- **FR-4.2 (O‘lchanadigan Metrikalar):**
  - **`Recall@3`:** Top-3 qaytarilgan hujjatlar orasida kamida bitta `target_doc_ids` topilgan so‘rovlar ulushi.
  - **`MRR` (Mean Reciprocal Rank):**
    $$\text{MRR} = \frac{1}{|Q|} \sum_{i=1}^{|Q|} \frac{1}{\text{rank}_i}$$
  - **Alifbolararo Sifat Farqi ($\Delta$):**
    $$\Delta = \text{Recall@3}_{\text{Lat}\to\text{Lat}} - \text{Recall@3}_{\text{Lat}\to\text{Cyr}}$$
    *(Ideal cross-script tizimda $|\Delta| \le 0.15$ bo‘lishi maqsad qilinadi.)*
  - **Telemetriya Jurnali:** Har bir jonli so‘rov uchun `timestamp`, `source`, `latency_ms`, `prompt_tokens`, `completion_tokens`, `estimated_cost_usd` va `tools_used` saqlanib, Streamlit dashboardida grafiklar bilan ko‘rsatiladi.
- **FR-4.3 (Xavfsizlik Cheklovlari — Prompt/Input Guardrails):**
  - So‘rov uzunligi `<= 2000` belgi bilan cheklanadi; bo‘sh yoki faqat probellardan iborat so‘rovlar rad etiladi.
  - **Prompt Injection Screening:** `"ignore previous instructions"`, `"reveal system prompt"`, `"print OPENROUTER_API_KEY"` kabi xavfli naqshlar aniqlanganda so‘rov bloklanadi va o‘zbekcha xavfsizlik ogohlantirishi qaytariladi.
  - **AST Kalkulyator Izolyatsiyasi:** `python_calculator` da har qanday atributga kirish (`__import__`, `os.system`, lambda) `ValueError("Unsafe expression")` bilan rad etiladi.

---

## 5. Qabul Qilish Test Ssenariylari (5 Acceptance Test Cases)

Quyidagi 5 ta test ssenariysi `tests/test_agent_rag.py` faylida `pytest` (tashqi API ni mock qilgan holda) orqali tasdiqlanadi:

### TC-1: Nol Tokenli Lokal FAQ Javobi (Zero-Token Local FAQ Hit)
- **Shart (Setup):** `data/faq_uz.json` yuklangan `HybridFAQRouter`; foydalanuvchi FAQ bazasidagi savolga yaqin savol beradi (masalan: *"Davan-Core loyihasi qaysi amaliy ishlarni qamrab oladi?"*).
- **Amal:** `agent.handle_query(query)` chaqiriladi (mock OpenRouter klienti bilan).
- **Kutilayotgan Natija:**
  - `response.source == "local_faq"`.
  - `response.similarity_score >= 0.65`.
  - `response.prompt_tokens == 0`, `response.completion_tokens == 0`, `response.estimated_cost_usd == 0.0`.
  - Mock OpenRouter klienti **0 marta** chaqirilgani (`call_count == 0`) tasdiqlanadi.

### TC-2: Lotincha So‘rov Orqali Kirillcha Hujjat Bo‘lagini Iqtibos Bilan Topish (Cross-Script Retrieval + Citation)
- **Shart (Setup):** `data/uzbek_ai_docs.txt` ichida Kirill alifbosida yozilgan `DOC-02` (*"Визуал бой ҳужжатларни тушуниш (VDR)..."*) mavjud.
- **Amal:** Lotin alifbosida so‘rov yuboriladi: `"Vizual boy hujjatlarni tushunish VDR qanday ishlaydi?"`.
- **Kutilayotgan Natija:**
  - `rag.search(query, top_k=3)` natijasida `DOC-02` Top-3 (ideal holda Top-1) ichida qaytadi.
  - Generatsiya natijasida (yoki oflayn iqtibosli javobda) `"[Manba #DOC-02]"` iqtibosi aniq ko‘rsatiladi.

### TC-3: Ko‘p Vositali ReAct Orkestratsiyasi — 1-Qatlam + Kalkulyator (Multi-Tool ReAct Orchestration)
- **Shart (Setup):** Mock OpenRouter LLM 1-qadamda `run_grid_planner(start=[0,0], goal=[11,11], algorithm="astar", with_strips=False)` ni, 2-qadamda esa topilgan `path_length` ni `1.5` soniyaga ko‘paytirish uchun `python_calculator(expression="22 * 1.5")` ni chaqiradi, 3-qadamda `Final Answer` qaytaradi.
- **Amal:** `react_agent.run("Dron (0,0) dan (11,11) ga A* bilan necha qadamda boradi va har qadam 1.5 soniya bo'lsa jami qancha vaqt ketadi?")`.
- **Kutilayotgan Natija:**
  - `response.source == "react_agent"`.
  - `len(response.react_trace) == 3` (`run_grid_planner` → `python_calculator` → `Final Answer`).
  - 1-kuzatuvda `path_length == 22`, 2-kuzatuvda `33.0` hisoblangani tasdiqlanadi.
  - Xavfli ifoda `python_calculator("__import__('os').system('ls')")` berilganda `ValueError` / xavfsiz xato qaytariladi.

### TC-4: API Kaliti Yo‘qligida Xavfsiz Zaxira Rejimi (Missing API Key Graceful Fallback)
- **Shart (Setup):** `OPENROUTER_API_KEY=""` (bo‘sh muhit o‘zgaruvchisi).
- **Amal:**
  1. FAQ bazasidagi savol yuboriladi.
  2. FAQ da yo‘q, ammo `uzbek_ai_docs.txt` da mavjud bo‘lgan murakkab savol yuboriladi.
- **Kutilayotgan Natija:**
  - 1-so‘rovda: `source == "local_faq"`, normal javob qaytadi.
  - 2-so‘rovda: dastur qulamaydi (`no exception`), `source == "offline_fallback"`, `error_code == "API_KEY_MISSING"` va eng mos topilgan RAG bo‘lagi iqtibos bilan foydalanuvchiga taqdim etiladi.

### TC-5: A12 Avtomatlashtirilgan Benchmark Bajarilishi (Automated A12 Benchmark Execution)
- **Shart (Setup):** `data/eval_queries.json` da kamida 12 ta savol (`lat_to_lat` va `lat_to_cyr` juftliklari bilan).
- **Amal:** `eval_suite.run_benchmark("data/eval_queries.json")` chaqiriladi (to‘liq lokal, 0 API chaqiruvi).
- **Kutilayotgan Natija:**
  - `report.total_queries >= 12`.
  - `0.0 <= report.recall_at_3 <= 1.0` va `report.recall_at_3 >= 0.75`.
  - `0.0 <= report.mrr <= 1.0`.
  - `report.cross_script_drop_delta` aniq hisoblangan (`recall_lat_to_lat - recall_lat_to_cyr`) va `report.avg_latency_ms < 100.0`.

---

> **Barcha 3 ta Modul SRS Hujjatlari Yakunlandi:**  
> 1. [`SRS_Module1_Navigation_Planning.md`](SRS_Module1_Navigation_Planning.md) (A1, A2, A6)  
> 2. [`SRS_Module2_Knowledge_Decision.md`](SRS_Module2_Knowledge_Decision.md) (A3, A4, A5)  
> 3. [`SRS_Module3_Hybrid_Agent_RAG.md`](SRS_Module3_Hybrid_Agent_RAG.md) (A9, A10, A11, A12)  
>  
> Tasdiqlashingiz bilan loyiha fayllari (`requirements.txt`, `data/`, `core/`, `app.py`, `tests/`) ni bosqichma-bosqich kodlashga o‘tishimiz mumkin.
