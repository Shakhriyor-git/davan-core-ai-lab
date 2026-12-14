# SRS — 2-Qatlam: Bilimlar Bazasi va Qaror Qabul Qilish Moduli (`core/knowledge_decision.py`)

> **Loyiha:** Davan-Core: Intellektual Tizimlar va Avtonom Agentlar Laboratoriyasi  
> **Qamrov:** **A3** (Rule-Based Inference Engine) + **A4** (Uzbek Semantic Knowledge Graph) + **A5** (TOPSIS Multi-Criteria Decision Making)  
> **Bog‘liq Master Hujjat:** [`README.md`](../README.md)  
> **Maqsadli Backend Fayl:** `core/knowledge_decision.py` | **Test Fayli:** `tests/test_knowledge_decision.py`

---

## 1. Kirish va Maqsad (Introduction & Unified Expert System Scope)

Ushbu hujjat **Davan-Core** tizimining **2-Qatlami** — ramziy mantiqiy xulosa chiqarish, semantik bilimlar grafi va ko‘p mezonli qaror qabul qilish modulining batafsil texnik topshirig‘ini (**Software Requirements Specification — SRS**) belgilaydi.

### A3, A4 va A5 ning Yagona Ssenariyda Birlashuvi
Uchta amaliy laboratoriya ishi bitta **Academic & Tech Advisory Expert System** (Ilmiy-Akademik va Texnologik Maslahatchi Ekspert Tizimi) doirasida birlashtiriladi. Tizim tadqiqotchi va talabalar profillarini, IT/AI apparat konfiguratsiyalarini (masalan, 8 GB RAM noutbuk vs bulutli GPU), hamda ilmiy yo‘nalishlarni (**AI, NLP, VDR, FDTU akademik treklari**) kompleks baholaydi:

- **A3 (Rule-Based Inference Engine from Scratch):** Foydalanuvchining joriy sharoitlari (masalan: `ram_8gb`, `uzbek_nlp_interest`, `no_local_gpu`) asosida `IF-THEN` qoidalaridan foydalanib yangi tavsiyalarni chiqaradi (**Forward Chaining**) yoki muayyan tavsiya/gipotezaning asosliligini isbotlab beradi (**Backward Chaining**).
- **A4 (Uzbek Semantic Knowledge Graph):** `networkx` asosida qurilgan O‘zbekcha semantik tarmoq orqali **AI/NLP/VDR** (Visually-Rich Document Understanding / Retrieval) tushunchalari va **FDTU** akademik yo‘nalishlari o‘rtasidagi bog‘liqliklarni, eng qisqa semantik yo‘llarni va markaziy tushunchalarni (**PageRank**) aniqlaydi.
- **A5 (Multi-Criteria Decision Making via TOPSIS):** Sof **NumPy** yordamida bir nechta muqobil texnologik yechimlar (masalan: *OpenRouter Cloud LLM*, *Local Quantized SLM*, *Kaggle GPU Notebook*, *HF Spaces Free Tier*) yoki ilmiy yo‘nalishlarni foyda/xarajat mezonlari va foydalanuvchi vaznlari bo‘yicha matematik tartiblab, o‘zbek tilida avtomatik tushuntirish beradi.

### Modul Ichki Arxitekturasi va Integratsiya Diagrammasi

```mermaid
flowchart LR
    M3["3-Qatlam: ReAct AI Agent<br/>(core/agent_rag.py)"] -->|"Tool Call:<br/>consult_knowledge_system(...)"| Facade["Modul 2 Fasadi<br/>consult_knowledge_system()"]
    UI["Streamlit UI<br/>(app.py)"] --> Facade

    Facade --> A3["A3: Rule Engine<br/>Forward & Backward Chaining"]
    Facade --> A4["A4: KnowledgeGraphEngine<br/>NetworkX Triples + PageRank"]
    Facade --> A5["A5: NumPy TOPSIS<br/>MCDM Ranking + Izoh"]

    A3 <--> Rules[("data/rules_uz.json")]
    A4 <--> Triples[("data/kg_triples_uz.json")]
    A5 <--> Samples[("data/topsis_samples.json")]
```

---

## 2. Ma’lumotlar Modellari va Klasslar (`core/knowledge_decision.py`)

Barcha ma’lumot tuzilmalari Python `dataclasses` va `typing` yordamida qat’iy tiplangan holda aniqlanadi.

### 2.1. `Rule` Klassi (A3)

Bitta `IF-THEN` ishlab chiqarish qoidasini (**production rule**) ifodalaydi.

| Maydon | Turi (Type) | Tavsif |
| :--- | :--- | :--- |
| `rule_id` | `str` | Noyob qoida identifikatori (masalan: `"R01"`) |
| `name` | `str` | Qoidaning qisqa o‘zbekcha nomi |
| `conditions` | `tuple[str, ...]` | `AND` mantiqi bilan bog‘langan shart faktlar (masalan: `("ram_8gb", "cpu_only")`) |
| `conclusion` | `str` | Barcha shartlar bajarilganda hosil bo‘ladigan yangi fakt (masalan: `"use_cloud_api"`) |
| `priority` | `int` | Ustuvorlik darajasi (yuqori son birinchi ishga tushadi; standart: `1`) |
| `explanation_uz` | `str` | Qoida nima sababdan ishlaganini tushuntiruvchi o‘zbekcha matn |

### 2.2. `FactBase` Klassi (A3)

Boshlang‘ich va xulosa orqali olingan faktlar bazasini hamda ziddiyatlarni boshqaradi.

| Maydon / Metod | Turi (Type) | Tavsif |
| :--- | :--- | :--- |
| `initial_facts` | `set[str]` | Foydalanuvchi kiritgan boshlang‘ich faktlar |
| `derived_facts` | `set[str]` | Xulosa jarayonida qo‘shilgan yangi faktlar |
| `conflict_pairs` | `list[tuple[str, str]]` | O‘zaro zid faktlar juftliklari (masalan: `("ram_8gb", "ram_32gb")`, `("cpu_only", "local_gpu_available")`) |
| `all_facts()` | `-> set[str]` | `initial_facts | derived_facts` birlashmasini qaytaradi |
| `add_derived(fact)` | `-> bool` | Yangi fakt bo‘lsa qo‘shadi va `True` qaytaradi |
| `detect_conflicts()` | `-> list[tuple[str, str]]` | Joriy faktlar bazasidagi barcha ziddiyatli juftliklarni qaytaradi |

### 2.3. `InferenceTrace` Klassi (A3)

`forward_chaining()` va `backward_chaining()` natijalarini to‘liq izohlash izi bilan saqlaydi.

| Maydon | Turi (Type) | Tavsif |
| :--- | :--- | :--- |
| `mode` | `str` | Rejim: `"forward"` yoki `"backward"` |
| `goal` | `Optional[str]` | Tekshirilayotgan maqsad gipoteza (`backward` rejimida) |
| `goal_proven` | `Optional[bool]` | Maqsad isbotlanganligi (`True` / `False`, `forward` da `None`) |
| `initial_facts` | `list[str]` | Saralangan boshlang‘ich faktlar ro‘yxati |
| `derived_facts` | `list[str]` | Xulosa natijasida topilgan yangi faktlar ro‘yxati |
| `fired_rules` | `list[dict]` | Har bir qadamda ishlagan qoidalar (`step`, `rule_id`, `conditions`, `conclusion`, `explanation_uz`) |
| `proof_tree` | `Optional[dict]` | `backward_chaining` uchun rekursiv isbot daraxti (`fact`, `status`, `rule_id`, `children`) |
| `missing_facts` | `list[str]` | Gipoteza isbotlanmaganda yetishmagan barg faktlar ro‘yxati |
| `warnings` | `list[str]` | Bo‘sh faktlar bazasi yoki ziddiyatli faktlar haqidagi ogohlantirishlar |
| `execution_time_ms` | `float` | Bajarilish vaqti (millisekundlarda) |

### 2.4. `KnowledgeGraphEngine` Klassi (A4)

`networkx.DiGraph` ustida ishlovchi O‘zbekcha semantik bilimlar grafi dvigateli.

| Maydon / Metod | Turi (Type) | Tavsif |
| :--- | :--- | :--- |
| `graph` | `nx.DiGraph` | Tugunlar (tushunchalar) va `predicate` atributli yo‘naltirilgan qirralar |
| `triples` | `list[tuple[str, str, str]]` | Asl `(Subject, Predicate, Object)` uchliklar ro‘yxati |
| `load_from_json(path)` | `-> int` | `data/kg_triples_uz.json` dan uchliklarni yuklaydi va yuklangan sonini qaytaradi |
| `get_neighbors(entity, depth=1)` | `-> dict` | Berilgan tugunning chiquvchi (`outgoing`) va kiruvchi (`incoming`) bog‘lanishlarini qaytaradi |
| `shortest_semantic_path(source, target)` | `-> dict` | Ikki tushuncha orasidagi eng qisqa semantik yo‘lni (`nodes`, `edges_with_predicates`, `hops`, `found`) qaytaradi |
| `pagerank_scores(top_k=10)` | `-> list[tuple[str, float]]` | `nx.pagerank(self.graph)` asosida eng muhim tushunchalar reytingini qaytaradi |

### 2.5. `TOPSISResult` Klassi (A5)

Ko‘p mezonli qaror qabul qilish (**MCDM**) hisob-kitoblarining barcha oraliq va yakuniy natijalarini saqlaydi.

| Maydon | Turi (Type) | Tavsif |
| :--- | :--- | :--- |
| `alternatives` | `list[str]` | Baholanayotgan muqobil variantlar nomlari ($m$ ta) |
| `criteria` | `list[str]` | Baholash mezonlari nomlari ($n$ ta) |
| `weights` | `list[float]` | Normallashtirilgan vaznlar ($\sum w_j = 1.0$) |
| `impacts` | `list[str]` | Har bir mezon turi: `"benefit"` (yuqorisi yaxshi) yoki `"cost"` (pasti yaxshi) |
| `normalized_matrix` | `list[list[float]]` | Vektor-normallangan qaror matritsasi $R$ |
| `weighted_matrix` | `list[list[float]]` | Vaznli normallangan matritsa $V$ |
| `ideal_best` | `list[float]` | Ideal eng yaxshi yechim vektori $A^+$ |
| `ideal_worst` | `list[float]` | Ideal eng yomon yechim vektori $A^-$ |
| `distance_best` | `list[float]` | Ideal yechimgacha Yevklid masofasi $S_i^+$ |
| `distance_worst` | `list[float]` | Anti-ideal yechimgacha Yevklid masofasi $S_i^-$ |
| `closeness_scores` | `list[float]` | Nisbiy yaqinlik koeffitsientlari $C_i \in [0, 1]$ |
| `ranking` | `list[dict]` | Kamayish tartibida saralangan reyting (`rank`, `alternative`, `score`) |
| `best_alternative` | `str` | 1-o‘rinni egallagan muqobil variant |
| `explanation_uz` | `str` | G‘olib variant nima sababdan tanlangani haqidagi avtomatik o‘zbekcha tushuntirish |
| `execution_time_ms` | `float` | NumPy hisoblash vaqti (ms) |

### 2.6. 3-Qatlam AI Agent Uchun Tool Interfeysi (`consult_knowledge_system`)

3-Qatlamdagi (**`core/agent_rag.py`**) **ReAct Agent** 2-Qatlamning barcha uchta dvigatelini quyidagi yagona callable Python funksiyasi orqali chaqira oladi:

```python
def consult_knowledge_system(
    facts: Optional[list[str]] = None,
    goal: Optional[str] = None,
    alternatives: Optional[list[dict]] = None,
    weights: Optional[list[float]] = None,
    impacts: Optional[list[str]] = None,
    kg_source: Optional[str] = None,
    kg_target: Optional[str] = None,
) -> dict:
    ...
```

**Chiqish JSON Sxemasi (Tool Return Payload):**
```json
{
  "success": true,
  "inference": {
    "mode": "forward",
    "derived_facts": ["use_cloud_api", "recommended_track_uzbek_rag"],
    "goal_proven": true,
    "fired_rules_count": 3,
    "warnings": []
  },
  "knowledge_graph": {
    "found": true,
    "path": [
      {"from": "FDTU_ITDL", "predicate": "o'rgatadi", "to": "RAG"},
      {"from": "RAG", "predicate": "qo'llaniladi", "to": "VDR"}
    ],
    "hops": 2
  },
  "topsis": {
    "best_alternative": "OpenRouter + HF Spaces",
    "ranking": [
      {"rank": 1, "alternative": "OpenRouter + HF Spaces", "score": 0.842},
      {"rank": 2, "alternative": "Local Quantized LLM", "score": 0.415}
    ],
    "explanation_uz": "OpenRouter + HF Spaces varianti RAM tejamkorligi va tezkorlik mezonlari bo'yicha eng yuqori (0.842) natijani ko'rsatdi."
  },
  "summary_uz": "Ekspert tizim tahlili yakunlandi.",
  "error_code": null
}
```

---

## 3. Funksional Talablar (Functional Requirements — FR)

### FR-1: A3 — Qoidalarga Asoslangan Xulosa Chiqarish Dvigateli (`RuleEngine`)

- **FR-1.1 (`IF-THEN` Qoidalar Bazasi):** `data/rules_uz.json` faylida kamida **18 ta** domen qoidasi saqlanadi (apparat cheklovlari, talaba/tadqiqotchi malakasi, AI/NLP/VDR trek tanlovi va joylashtirish strategiyasi bo‘yicha). Qoidalar ko‘p qadamli (**multi-hop**, 3–4 darajali zanjir) xulosa chiqarishni qo‘llab-quvvatlashi shart.
- **FR-1.2 (`forward_chaining(fact_base)` — Ma’lumotlarga Asoslangan Deduksiya):**
  - Barcha shartlari (`conditions`) joriy `FactBase` ichida mavjud bo‘lgan va xulosasi (`conclusion`) hali qo‘shilmagan qoidalarni `priority` kamayishi bo‘yicha tanlab ishga tushiradi.
  - Yangi fakt qo‘shilmay qolguncha (**fixed point**) yoki `MAX_ITERATIONS = 100` chegarasigacha davom etadi.
  - Har bir ishga tushgan qoidani tartib raqami va o‘zbekcha izohi bilan `fired_rules` ga yozadi.
- **FR-1.3 (`backward_chaining(goal, fact_base)` — Maqsadga Yo‘naltirilgan Isbotlash):**
  - Agar `goal` allaqachon `FactBase` da bo‘lsa, darhol `goal_proven = True` qaytaradi.
  - Aks holda `conclusion == goal` bo‘lgan qoidalarni topib, ularning har bir shartini rekursiv ravishda isbotlashga urinadi.
  - Siklik qoidalardan himoyalanish uchun `visited_goals: set[str]` to‘plamini yuritadi.
  - Natijada to‘liq **Proof Tree** (har bir tugunda `PROVEN_FACT`, `PROVEN_RULE`, yoki `UNPROVEN`) va yetishmagan barg faktlar (`missing_facts`) ro‘yxatini qaytaradi.
- **FR-1.4 (Bo‘sh va Ziddiyatli Faktlarni Boshqarish):**
  - `initial_facts` bo‘sh bo‘lsa, tizim istisnosiz ishlaydi, `derived_facts = []` qaytaradi va `warnings` ga `"Boshlang'ich faktlar kiritilmagan"` xabarini qo‘shadi.
  - Ziddiyatli faktlar (masalan, `ram_8gb` va `ram_32gb` bir vaqtda berilganda) aniqlansa, `warnings` ga aniq ziddiyat juftligi yoziladi.

### FR-2: A4 — O‘zbekcha Semantik Bilimlar Grafi (`KnowledgeGraphEngine`)

- **FR-2.1 (Uchliklar Bazasi va Graf Qurish):** `data/kg_triples_uz.json` faylida kamida **35 ta** `(Subject, Predicate, Object)` uchlik saqlanadi. Unda **AI, NLP, VDR, RAG, ReAct, STRIPS, TOPSIS, OpenRouter** tushunchalari hamda **FDTU** (Farg‘ona Davlat Texnika Universiteti) akademik fanlari va tadqiqot yo‘nalishlari qamrab olinadi.
- **FR-2.2 (Eng Qisqa Semantik Yo‘l):** `shortest_semantic_path(source, target)` avval yo‘naltirilgan grafda (`nx.shortest_path`), agar yo‘naltirilgan yo‘l topilmasa, yo‘naltirilmagan proyeksiyada (`self.graph.to_undirected()`) qidiradi va qirra yo‘nalishi hamda `predicate` yorliqlarini saqlagan holda qaytaradi.
- **FR-2.3 (Qo‘shnilarni Tadqiq Qilish):** `get_neighbors(entity, depth=1)` berilgan tushunchaga kiruvchi va undan chiquvchi barcha semantik aloqalarni hamda vizualizatsiya uchun kichik graf (**subgraph**) ma’lumotlarini qaytaradi.
- **FR-2.4 (Markaziylik Bahosi — PageRank):** `pagerank_scores(top_k)` `networkx.pagerank` orqali bilimlar grafidagi eng tayanch tushunchalarni aniqlaydi (barcha tugunlar bo‘yicha $\sum PR(v) \approx 1.0$).

### FR-3: A5 — NumPy Asosidagi TOPSIS Ko‘p Mezonli Qaror Qabul Qilish (`run_topsis`)

Barcha hisob-kitoblar faqat **NumPy** (`np.ndarray`) yordamida quyidagi 6 bosqichda bajariladi:

1. **Vektor Normallash (Vector Normalization):**
   $$r_{ij} = \frac{x_{ij}}{\sqrt{\sum_{k=1}^{m} x_{kj}^2}}$$
   *(Agar biror ustunning normasi `0` ga teng bo‘lsa, bo‘lishda xatolik bermaslik uchun ustun `0.0` bilan to‘ldiriladi.)*
2. **Vaznli Normallangan Matritsa (Weighted Normalized Matrix):**
   Foydalanuvchi vaznlari avtomatik normallashtiriladi ($\tilde{w}_j = \frac{w_j}{\sum w_k}$) va:
   $$v_{ij} = \tilde{w}_j \cdot r_{ij}$$
3. **Ideal ($A^+$) va Anti-Ideal ($A^-$) Yechimlar:**
   - `benefit` mezoni uchun: $A_j^+ = \max_i v_{ij}$, $A_j^- = \min_i v_{ij}$
   - `cost` mezoni uchun: $A_j^+ = \min_i v_{ij}$, $A_j^- = \max_i v_{ij}$
4. **Yevklid Ajralish Masofalari (Euclidean Separation Distances):**
   $$S_i^+ = \sqrt{\sum_{j=1}^{n} (v_{ij} - A_j^+)^2}, \qquad S_i^- = \sqrt{\sum_{j=1}^{n} (v_{ij} - A_j^-)^2}$$
5. **Nisbiy Yaqinlik Koeffitsienti (Relative Closeness):**
   $$C_i = \frac{S_i^-}{S_i^+ + S_i^-} \in [0, 1]$$
   *(Agar barcha variantlar bir xil bo‘lib $S_i^+ + S_i^- = 0$ chiqsa, $C_i = 0.5$ qilib belgilanadi.)*
6. **Avtomatik O‘zbekcha Tushuntirish (`explanation_uz`):** G‘olib muqobil (`best_alternative`), uning $C_i$ ko‘rsatkichi, 2-o‘rindan ustunlik farqi ($\Delta C$) va eng katta vaznga ega bo‘lgan hal qiluvchi mezon(lar) nomi o‘zbek tilida matn ko‘rinishida shakllantiriladi.

---

## 4. Nofunksional Talablar (Non-Functional Requirements — NFR)

| Ko‘rsatkich | Talab | Tekshirish Usuli |
| :--- | :--- | :--- |
| **Kechikish (Latency)** | Rule Engine + KG qidiruv + TOPSIS birgalikda **< 150 ms** | `time.perf_counter()` testlari |
| **Xotira Sarfi (RAM)** | Modul va graf xotirada **< 40 MB** | `tracemalloc` profili |
| **Matematik Aniqlik** | TOPSIS $C_i$ qiymatlari $[0.0, 1.0]$ oralig‘ida, `NaN`/`Inf` chiqmasligi shart | Chekka holat testlari |
| **UI dan Mustaqillik** | `core/knowledge_decision.py` ichida `streamlit` importi bo‘lmasligi shart | Statik import tekshiruvi |
| **Lokal Ma’lumotlar** | `data/rules_uz.json`, `data/kg_triples_uz.json`, `data/topsis_samples.json` UTF-8 formatida | JSON schema tekshiruvi |

---

## 5. Qabul Qilish Test Ssenariylari (5 Acceptance Test Cases)

Quyidagi 5 ta test ssenariysi `tests/test_knowledge_decision.py` faylida `pytest` yordamida tekshiriladi:

### TC-1: Ko‘p Qadamli To‘g‘ridan-To‘g‘ri Xulosa Chiqarish (Multi-Hop Forward Chaining)
- **Shart (Setup):** Boshlang‘ich faktlar: `{"ram_8gb", "cpu_only", "uzbek_nlp_interest"}`. Qoidalar bazasida kamida 3 bosqichli zanjir mavjud (`ram_8gb + cpu_only → low_resource_env`, `low_resource_env → use_cloud_api`, `use_cloud_api + uzbek_nlp_interest → build_uzhybrid_rag`).
- **Amal:** `engine.forward_chaining(fact_base)` chaqiriladi.
- **Kutilayotgan Natija:**
  - `len(trace.fired_rules) >= 3`.
  - `"build_uzhybrid_rag" in trace.derived_facts`.
  - Har bir qadamda `rule_id`, `conditions`, `conclusion` va `explanation_uz` bo‘sh emas.

### TC-2: Teskari Xulosa Chiqarish — Rost va Yolg‘on Gipotezalar (Backward Chaining True/False Proof)
- **Shart (Setup):** TC-1 dagi faktlar va qoidalar bazasi.
- **Amal:**
  1. `engine.backward_chaining("build_uzhybrid_rag", fact_base)` (isbotlanishi mumkin bo‘lgan maqsad).
  2. `engine.backward_chaining("train_70b_llm_locally", fact_base)` (isbotlanmaydigan maqsad).
- **Kutilayotgan Natija:**
  - 1-chaqiruvda: `goal_proven == True`, `proof_tree` ildiz tuguni `"PROVEN_RULE"`, `missing_facts == []`.
  - 2-chaqiruvda: `goal_proven == False`, `len(missing_facts) >= 1` (masalan, `"multi_gpu_cluster"` yetishmayotgani ko‘rsatiladi).

### TC-3: Ikki AI Tushunchasi O‘rtasidagi Semantik Yo‘l va PageRank (Semantic Path & PageRank)
- **Shart (Setup):** `data/kg_triples_uz.json` dan yuklangan `KnowledgeGraphEngine`.
- **Amal:** `kg.shortest_semantic_path("FDTU_ITDL", "VDR")` va `kg.pagerank_scores(top_k=5)` chaqiriladi.
- **Kutilayotgan Natija:**
  - `result["found"] == True`, `result["hops"] >= 1`, va har bir qadamda `(from, predicate, to)` mavjud.
  - Mavjud bo‘lmagan tugun (`"Nomalum_Tushuncha"`) berilganda istisnosiz `found == False` qaytadi.
  - Barcha tugunlar bo‘yicha PageRank yig‘indisi `abs(sum(scores) - 1.0) < 1e-4`.

### TC-4: Vazn O‘zgarishlariga TOPSIS Reytingining Sezgirligi (TOPSIS Ranking Sensitivity)
- **Shart (Setup):** 3 ta muqobil (*OpenRouter Cloud*, *Local Quantized SLM*, *Dedicated GPU Server*) va 3 ta mezon: `Narx (cost)`, `RAM_Sarfi (cost)`, `Aniqlik (benefit)`.
- **Amal:**
  1. Tejamkor vaznlar bilan: `weights = [0.45, 0.45, 0.10]` (Narx va RAM ustuvor).
  2. Sifat ustuvor vaznlar bilan: `weights = [0.05, 0.05, 0.90]` (Aniqlik ustuvor).
- **Kutilayotgan Natija:**
  - Har ikkala natijada barcha $C_i \in [0.0, 1.0]$ va `explanation_uz` to‘ldirilgan.
  - 1-holatda `best_alternative` tejamkor variant (*OpenRouter Cloud*), 2-holatda esa maksimal aniqlik beruvchi variant (*Dedicated GPU Server*) bo‘lib, reyting vazn o‘zgarishiga sezgir javob beradi.

### TC-5: Bo‘sh va Ziddiyatli Faktlarni Qayta Ishlash (Empty & Conflicting Fact Handling)
- **Shart (Setup):**
  1. Bo‘sh `FactBase(initial_facts=set())`.
  2. Ziddiyatli `FactBase(initial_facts={"ram_8gb", "ram_32gb", "cpu_only", "local_gpu_available"})`.
- **Amal:** Har ikkalasida `forward_chaining()` chaqiriladi.
- **Kutilayotgan Natija:**
  - 1-holatda: dastur qulamaydi, `derived_facts == []`, `len(warnings) >= 1`.
  - 2-holatda: `detect_conflicts()` har ikkala ziddiyat juftligini topadi va `trace.warnings` da ogohlantirish sifatida qayd etadi.

---

> **Keyingi Qadam:** Ushbu 2-Qatlam SRS hujjati tasdiqlangach, oxirgi modul hujjati — [`docs/SRS_Module3_Hybrid_Agent_RAG.md`](SRS_Module3_Hybrid_Agent_RAG.md) (**A9 + A10 + A11 + A12**) ishlab chiqiladi.
