# SRS — 1-Qatlam: Avtonom Navigatsiya va Rejalashtirish Moduli (`core/planning_search.py`)

> **Loyiha:** Davan-Core: Intellektual Tizimlar va Avtonom Agentlar Laboratoriyasi  
> **Qamrov:** **A1** (Model-Based Reflex Agent) + **A2** (Graph Search from Scratch) + **A6** (STRIPS Symbolic Planner)  
> **Bog‘liq Master Hujjat:** [`README.md`](../README.md)  
> **Maqsadli Backend Fayl:** `core/planning_search.py` | **Test Fayli:** `tests/test_planning_search.py`

---

## 1. Kirish va Maqsad (Introduction & Unified Simulation Scope)

Ushbu hujjat **Davan-Core** tizimining **1-Qatlami** — avtonom navigatsiya, holatlar fazosida qidiruv va ramziy rejalashtirish modulining batafsil texnik spetsifikatsiyasini (**Software Requirements Specification — SRS**) belgilaydi.

### A1, A2 va A6 ning Yagona Ssenariyda Birlashuvi
Uchta alohida laboratoriya ishi bitta interaktiv **2D Smart Campus / Autonomous Delivery Drone Simulation** (Aqlli Kampus Avtonom Yetkazib Berish Droni Simulyatsiyasi) muhitiga birlashtiriladi:

- **Muhit (Environment):** Standart o‘lchami **`12×12`** (sozlanuvchi: `6×6` dan `30×30` gacha) bo‘lgan 2D diskret to‘rsimon xarita (**Grid World**). Unda binolar/to‘siqlar (**Obstacles**), quvvatlash stansiyalari (**Chargers**), yuk nuqtalari (**Packages**) va yetkazib berish manzili (**Goal**) joylashadi.
- **A1 (Model-Based Reflex Agent):** Dronning joriy pozitsiyasi, batareya zaryadi, ko‘tarayotgan yuki va kuzatilgan katakchalar xotirasini (**Internal State**) yuritadi hamda lokal sensorlar (**Percepts**) asosida xavfsiz qadam tashlaydi.
- **A2 (Graph Search from Scratch):** Tashqi qidiruv kutubxonalarisiz, sof Python’da yozilgan **BFS**, **DFS** va **A\*** (Manhattan/Euclidean) algoritmlari yordamida ikki nuqta orasidagi aniq katakchama-katakcha marshrutni hisoblaydi.
- **A6 (STRIPS Symbolic Planner):** Yuqori darajadagi vazifani (*"Avval zaryadla → yukni ol → manzilga yetkaz"*) mantiqiy predikatlar asosida rejalashtiradi va har bir ramziy `Move(from, to)` amalini bajarish uchun pastki darajadagi `astar()` qidiruv dvigateliga delegatsiya qiladi.

### Ierarxik O‘zaro Bog‘liqlik Diagrammasi (Hierarchical Integration)

```mermaid
flowchart LR
    M3["3-Qatlam: ReAct AI Agent<br/>(core/agent_rag.py)"] -->|"Tool Call:<br/>run_grid_planner(...)"| API["Modul 1 Fasadi<br/>run_grid_planner()"]
    UI["Streamlit UI<br/>(app.py)"] --> API

    API -->|"with_strips = True"| A6["A6: STRIPS Symbolic Planner<br/>(Yuqori darajadagi reja)"]
    API -->|"with_strips = False"| A2["A2: Scratch Search Engine<br/>(bfs / dfs / astar)"]

    A6 -->|"Har bir Move(u, v) uchun<br/>astar() chaqiruvi"| A2
    A2 -->|"Yo'l segmenti (path)"| A1["A1: Model-Based Grid Agent<br/>(Simulyatsiya, batareya, xotira)"]
    A1 <--> Env[("GridEnvironment<br/>12x12 Smart Campus")]
```

---

## 2. Ma’lumotlar Modellari va Klasslar (`core/planning_search.py`)

Barcha ma’lumot tuzilmalari Python standart kutubxonasidagi `dataclasses`, `enum` va `typing` yordamida qat’iy tiplangan (**strongly typed**) ko‘rinishda amalga oshiriladi.

### 2.1. Katakcha Turlari (`CellType`)

| Enum Qiymati | Belgisi (ASCII) | Tavsif | O‘tish Mumkinmi? |
| :--- | :---: | :--- | :---: |
| `CellType.EMPTY` | `.` | Ochiq kampus yo‘lagi | Ha |
| `CellType.OBSTACLE` | `#` | Bino, devor yoki taqiqlangan hudud | Yo‘q |
| `CellType.CHARGER` | `C` | Dron quvvatlash stansiyasi | Ha |
| `CellType.PACKAGE` | `P` | Yetkazib beriladigan yuk joylashgan nuqta | Ha |
| `CellType.GOAL` | `G` | Yakuniy yetkazib berish manzili | Ha |

### 2.2. `GridEnvironment` Klassi

2D xarita holati va koordinata amallarini boshqaruvchi asosiy muhit klassi.

| Maydon / Metod | Turi (Type) | Tavsif |
| :--- | :--- | :--- |
| `rows` | `int` | Qatorlar soni (standart: `12`, diapazon: `6..30`) |
| `cols` | `int` | Ustunlar soni (standart: `12`, diapazon: `6..30`) |
| `grid` | `list[list[CellType]]` | `rows × cols` o‘lchamli 2D matritsa |
| `start` | `tuple[int, int]` | Dronning boshlang‘ich `(row, col)` koordinatasi |
| `goal` | `tuple[int, int]` | Maqsad `(row, col)` koordinatasi |
| `chargers` | `list[tuple[int, int]]` | Xaritadagi barcha quvvatlash stansiyalari koordinatalari |
| `packages` | `dict[str, tuple[int, int]]` | Yuk identifikatori va uning koordinatasi (masalan: `{"pkg_1": (4, 7)}`) |
| `obstacles` | `set[tuple[int, int]]` | O‘tib bo‘lmaydigan katakchalar to‘plami |
| `in_bounds(pos)` | `-> bool` | `0 <= r < rows` va `0 <= c < cols` shartini tekshiradi |
| `is_passable(pos)` | `-> bool` | Chegara ichidaligi va `OBSTACLE` emasligini tekshiradi |
| `get_neighbors(pos)` | `-> list[tuple[int, int]]` | 4-yo‘nalishli (**Up, Right, Down, Left**) o‘tish mumkin bo‘lgan qo‘shnilarni qat’iy tartibda qaytaradi |
| `from_preset(data)` | `@classmethod -> GridEnvironment` | `data/grid_presets.json` dagi lug‘atdan muhit obyektini yaratadi |

### 2.3. `AgentState` Klassi (A1)

Model-Based Reflex Agent’ning ichki holati va xotirasini ifodalaydi.

| Maydon | Turi (Type) | Standart Qiymat | Tavsif |
| :--- | :--- | :---: | :--- |
| `position` | `tuple[int, int]` | `env.start` | Dronning joriy `(row, col)` koordinatasi |
| `battery` | `int` | `20` | Joriy batareya zaryadi (qadam birliklarida) |
| `max_battery` | `int` | `25` | Maksimal batareya sig‘imi |
| `cargo` | `Optional[str]` | `None` | Hozirda olib ketilayotgan yuk ID si (bo‘sh bo‘lsa `None`) |
| `visited_memory` | `set[tuple[int, int]]` | `{start}` | Agent tomonidan bosib o‘tilgan katakchalar xotirasi |
| `known_obstacles` | `set[tuple[int, int]]` | `set()` | Sensorlar orqali aniqlangan to‘siqlar ichki modeli |
| `delivered_packages` | `set[str]` | `set()` | Manzilga muvaffaqiyatli yetkazilgan yuklar to‘plami |
| `step_count` | `int` | `0` | Umumiy bajarilgan qadamlar soni |
| `status` | `str` | `"ACTIVE"` | Holat kodi: `"ACTIVE"`, `"COMPLETED"`, `"BATTERY_DEPLETED"`, `"STUCK"` |

### 2.4. `SearchResult` Klassi (A2)

Har bir qidiruv algoritmi (`bfs`, `dfs`, `astar`) qaytaradigan standartlashtirilgan natija va samaradorlik metrikalari.

| Maydon | Turi (Type) | Tavsif |
| :--- | :--- | :--- |
| `algorithm` | `str` | Algoritm nomi: `"bfs"`, `"dfs"`, `"astar"` |
| `heuristic` | `Optional[str]` | Evristika nomi: `"manhattan"`, `"euclidean"` yoki `None` (BFS/DFS uchun) |
| `success` | `bool` | Yo‘l topilganligi (`True` / `False`) |
| `path` | `list[tuple[int, int]]` | Boshlang‘ich nuqtadan maqsadgacha bo‘lgan koordinatalar ro‘yxati (topilmasa `[]`) |
| `path_length` | `int` | Qadamlar soni (`len(path) - 1`, yo‘l topilmasa `0`) |
| `nodes_explored` | `int` | Kengaytirilgan (closed/visited) tugunlar soni |
| `max_frontier` | `int` | Qidiruv davomida ochiq ro‘yxat (**queue / stack / priority queue**) ning maksimal o‘lchami |
| `execution_time_ms` | `float` | `time.perf_counter()` asosida millisekundlarda bajarilish vaqti |
| `error_code` | `Optional[str]` | Xatolik kodi (masalan: `"GOAL_UNREACHABLE"`, `"INVALID_COORDINATES"`, muvaffaqiyatli bo‘lsa `None`) |

### 2.5. `STRIPSAction` va `STRIPSPlan` Klasslari (A6)

Ramziy operatorlar va yakuniy bajariladigan reja tuzilmalari.

**`STRIPSAction`:**

| Maydon | Turi (Type) | Tavsif |
| :--- | :--- | :--- |
| `name` | `str` | Operator nomi (`"Move"`, `"Charge"`, `"PickUp"`, `"Deliver"`) |
| `params` | `tuple[str, ...]` | Parametrlar (masalan: `("Start", "Charger_1")` yoki `("pkg_1", "Goal")`) |
| `preconditions` | `frozenset[str]` | Amal bajarilishi uchun zarur bo‘lgan predikatlar to‘plami |
| `add_list` | `frozenset[str]` | Amaldan so‘ng holatga qo‘shiladigan yangi predikatlar |
| `delete_list` | `frozenset[str]` | Amaldan so‘ng holatdan o‘chiriladigan predikatlar |
| `cost` | `int` | Ramziy/taxminiy amal narxi (masalan, A\* masofasi yoki quvvatlash narxi) |

**`STRIPSPlan`:**

| Maydon | Turi (Type) | Tavsif |
| :--- | :--- | :--- |
| `success` | `bool` | Maqsad holatiga yetuvchi to‘liq reja topilganligi |
| `actions` | `list[STRIPSAction]` | Ketma-ket tanlangan STRIPS amallari ro‘yxati |
| `symbolic_steps` | `list[str]` | Inson o‘qishi uchun qulay satrlar (masalan: `"Move(Start -> Charger)"`) |
| `grid_segments` | `list[SearchResult]` | Har bir `Move` operatori uchun `astar()` qaytargan aniq segment natijalari |
| `full_path` | `list[tuple[int, int]]` | Barcha segmentlar birlashtirilgan to‘liq 2D koordinatalar marshruti |
| `total_steps` | `int` | Umumiy harakat qadamlari soni |
| `final_battery` | `int` | Reja yakunidagi qoldiq batareya miqdori |
| `execution_time_ms` | `float` | Umumiy STRIPS + A\* rejalashtirish vaqti (ms) |
| `failure_reason` | `Optional[str]` | Reja tuzilmaganda sabab kodi (`"GOAL_UNREACHABLE"`, `"INSUFFICIENT_BATTERY"`, `"PLAN_DEPTH_EXCEEDED"`) |

### 2.6. 3-Qatlam AI Agent Uchun Tool Interfeysi (`run_grid_planner`)

3-Qatlamdagi (**`core/agent_rag.py`**) **ReAct Agent** 1-Qatlam imkoniyatlaridan quyidagi yagona, JSON-serializatsiya qilinadigan Python funksiyasi orqali foydalanadi:

```python
def run_grid_planner(
    start: tuple[int, int],
    goal: tuple[int, int],
    algorithm: str = "astar",
    with_strips: bool = False,
    heuristic: str = "manhattan",
    preset_name: str = "smart_campus_default",
    initial_battery: int = 20,
    max_battery: int = 25,
) -> dict:
    ...
```

**Chiqish JSON Sxemasi (Tool Return Payload):**
```json
{
  "success": true,
  "mode": "strips_with_astar",
  "algorithm": "astar",
  "heuristic": "manhattan",
  "start": [0, 0],
  "goal": [11, 11],
  "path_length": 24,
  "nodes_explored": 41,
  "max_frontier": 18,
  "execution_time_ms": 1.84,
  "symbolic_plan": [
    "Move(Start -> Charger)",
    "Charge(Charger)",
    "Move(Charger -> Package)",
    "PickUp(pkg_1, Package)",
    "Move(Package -> Goal)",
    "Deliver(pkg_1, Goal)"
  ],
  "final_battery": 11,
  "path": [[0, 0], [0, 1], "..."],
  "summary_uz": "STRIPS rejasi muvaffaqiyatli tuzildi: dron avval zaryadlandi, yukni oldi va 24 qadamda manzilga yetkazdi.",
  "error_code": null
}
```

---

## 3. Funksional Talablar (Functional Requirements — FR)

### FR-1: A1 — Model-Based Reflex Agent (`ModelBasedDroneAgent`)

- **FR-1.1 (Katakchalar va Muhit):** Agent `12×12` standart to‘rda barcha 5 turdagi katakchani (`Empty`, `Obstacle`, `Charger`, `Package`, `Goal`) taniy olishi va foydalanuvchi UI orqali katakchalarni o‘zgartirganda (`GridEnvironment`) darhol moslashishi shart.
- **FR-1.2 (Sensor Kuzatuvlari — Percepts):** Har bir qadamda agent `perceive(env)` orqali quyidagi kuzatuv lug‘atini oladi:
  - `position`: joriy `(r, c)` koordinata;
  - `adjacent_cells`: 4 ta qo‘shni katakcha (`Up, Right, Down, Left`) holati;
  - `current_cell_type`: turgan katakcha turi;
  - `battery`: qoldiq zaryad;
  - `carrying_cargo`: yuk bor-yo‘qligi (`bool`).
- **FR-1.3 (Ichki Modelni Yangilash — Update State):** Agent kuzatuvlar asosida `visited_memory` to‘plamiga joriy nuqtani va `known_obstacles` to‘plamiga aniqlangan to‘siqlarni qo‘shadi. Refleks rejimida agent hali ko‘rilmagan va maqsadga yaqinroq qo‘shni katakchani ustuvor tanlab, cheksiz aylanish (**oscillation loop**) ning oldini oladi.
- **FR-1.4 (Batareya Sarfi va Quvvatlash Qoidalari):**
  - Har bir qo‘shni katakchaga siljish (**Move**): **`-1` batareya birligi** (yuk ko‘tarib harakatlanganda konfiguratsiya bo‘yicha `-1` standart, ixtiyoriy `cargo_extra_cost = 0` yoki `1`).
  - `CellType.CHARGER` katakchasida **`Charge`** amali bajarilganda: `battery = max_battery` (100% tiklanadi) va `step_count += 1`.
  - `battery <= 0` bo‘lib, agent `Goal` yoki `Charger` ustida bo‘lmasa, simulyatsiya zudlik bilan to‘xtaydi va `status = "BATTERY_DEPLETED"` qaytariladi.
- **FR-1.5 (Xatoliklarni Qayta Ishlash):** Noto‘g‘ri koordinata (`out of bounds` yoki `start/goal` to‘siq ustida), maksimal qadam limiti (`max_steps = rows * cols * 3`) oshib ketishi yoki barcha qo‘shnilar yopiq bo‘lishi holatlarida dastur qulamasdan aniq xato kodi (`INVALID_COORDINATES`, `STUCK`, `BATTERY_DEPLETED`) qaytarishi shart.

### FR-2: A2 — Noldan Yozilgan Graf Qidiruv Algoritmlari (`bfs`, `dfs`, `astar`)

- **FR-2.1 (Sof Python Cheklovi):** Qidiruv algoritmlari tashqi graf kutubxonalarisiz (`networkx` ishlatmasdan), faqat Python standart kutubxonalari (`collections.deque`, `heapq`, `math`, `time`) yordamida yoziladi.
- **FR-2.2 (`bfs(env, start, goal) -> SearchResult`):**
  - FIFO navbat (`deque`) va `visited` to‘plamidan foydalanadi.
  - Barcha qirralar vazni bir xil (`1`) bo‘lgan to‘rda **eng qisqa yo‘lni (optimal path)** kafolatlaydi.
- **FR-2.3 (`dfs(env, start, goal) -> SearchResult`):**
  - LIFO stek (`list`) yordamida iterativ (rekursiya chuqurligi xatosidan saqlanish uchun) amalga oshiriladi.
  - Yo‘l topishni kafolatlaydi (agar mavjud bo‘lsa), ammo **optimal emas** — boshi berk ko‘chalarga kirib ketishi mumkin.
- **FR-2.4 (`astar(env, start, goal, heuristic="manhattan") -> SearchResult`):**
  - Ustuvorlik navbati (`heapq`) orqali $f(n) = g(n) + h(n)$ funksiyasini minimallashtiradi.
  - Ikki xil ruxsat etilgan (**admissible**) evristikani qo‘llab-quvvatlaydi:
    - **Manhattan:** $h_M((r_1, c_1), (r_2, c_2)) = |r_1 - r_2| + |c_1 - c_2|$
    - **Euclidean:** $h_E((r_1, c_1), (r_2, c_2)) = \sqrt{(r_1 - r_2)^2 + (c_1 - c_2)^2}$
  - Deterministik taqqoslash uchun teng $f(n)$ qiymatlarida `(f, h, counter, node)` korotajidan foydalaniladi.
- **FR-2.5 (Yonma-yon Samaradorlik Taqqoslash):** `compare_algorithms(env, start, goal) -> list[SearchResult]` yordamchi funksiyasi bitta xaritada `BFS`, `DFS`, `A* (Manhattan)` va `A* (Euclidean)` ni ketma-ket ishga tushirib, `path_length`, `nodes_explored`, `max_frontier` va `execution_time_ms` ko‘rsatkichlarini taqqoslash jadvali uchun qaytaradi.

### FR-3: A6 — STRIPS Ramziy Rejalashtiruvchisi (`STRIPSPlanner`)

- **FR-3.1 (Predikat Mantiqiy Holatlar):** Dunyo holati `frozenset[str]` ko‘rinishidagi predikatlar bilan ifodalanadi:
  - `At(loc)` — dron `loc` nuqtasida (`Start`, `Charger`, `Package`, `Goal`).
  - `Holding(pkg)` — dron `pkg` yukini ko‘tarib turibdi; `HandEmpty` — dron bo‘sh.
  - `PackageAt(pkg, loc)` — yuk `loc` nuqtasida turibdi.
  - `ChargerAt(loc)` — `loc` nuqtasida quvvatlash stansiyasi mavjud.
  - `Charged` — batareya keyingi uzoq segment(lar) uchun yetarli darajada.
  - `Delivered(pkg)` — yuk belgilangan maqsadga yetkazildi.
- **FR-3.2 (STRIPS Operatorlari Sxemasi):**

| Operator | Preconditions (Shartlar) | Add-List (Qo‘shiladi) | Delete-List (O‘chiriladi) |
| :--- | :--- | :--- | :--- |
| **`Move(u, v)`** | `At(u)`, `Charged` *(yoki joriy batareya `dist(u, v)` ga yetarli)* | `At(v)` | `At(u)` *(va batareya kamaysa `Charged`)* |
| **`Charge(c)`** | `At(c)`, `ChargerAt(c)` | `Charged` | *(bo‘sh; simulyatorda `battery = max_battery`)* |
| **`PickUp(p, loc)`** | `At(loc)`, `PackageAt(p, loc)`, `HandEmpty` | `Holding(p)` | `PackageAt(p, loc)`, `HandEmpty` |
| **`Deliver(p, g)`** | `At(g)`, `Holding(p)` | `Delivered(p)`, `HandEmpty` | `Holding(p)` |

- **FR-3.3 (Rejalashtirish va A\* Delegatsiyasi):**
  1. Rejalashtiruvchi avval xaritadagi muhim nuqtalar (`Start`, `Chargers`, `Packages`, `Goal`) orasidagi haqiqiy qisqa yo‘llarni **`astar(env, u, v, heuristic="manhattan")`** yordamida oldindan hisoblaydi (**Pairwise Distance & Path Cache**).
  2. Agar biror nuqtaga `astar()` yo‘l topa olmasa (`success=False`), ushbu juftlik uchun `Move(u, v)` operatori yaroqsiz deb belgilanadi.
  3. **Forward State-Space Search** (holat + diskret batareya darajasi juftligi `(symbolic_state, battery)` bo‘yicha BFS/Dijkstra) yordamida maqsad predikati (`Delivered(pkg_1)` va `At(Goal)`) bajariladigan minimal narxli amallar ketma-ketligi topiladi.
  4. Reja topilgach, har bir `Move(u, v)` amali uchun keshlangan `astar()` segmentlari birlashtirilib `full_path` va `grid_segments` hosil qilinadi, natija `ModelBasedDroneAgent` orqali qadamma-qadam tekshirilib tasdiqlanadi.
- **FR-3.4 (Cheksiz Sikldan Himoya):** Maksimal qidiruv chuqurligi `MAX_PLAN_DEPTH = 15` va maksimal kengaytiriladigan ramziy holatlar soni `MAX_SYMBOLIC_STATES = 2000` bilan cheklanadi.

---

## 4. Nofunksional Talablar (Non-Functional Requirements — NFR)

| Ko‘rsatkich | Talab | Tekshirish Usuli |
| :--- | :--- | :--- |
| **Kechikish (Latency)** | `12×12` to‘rda barcha 4 ta algoritm + STRIPS rejalashtirish jami **< 100 ms** | `time.perf_counter()` unit testlarda |
| **Xotira Sarfi (RAM)** | Modul yuklanganda va ishlaganda **< 25 MB** qo‘shimcha RAM | `tracemalloc` profili |
| **Determinizm** | Bir xil xarita va parametrlarda `bfs`, `dfs`, `astar` va `STRIPS` har safar aynan bir xil yo‘l va metrikalarni qaytarishi shart | Qayta ishga tushirish testi |
| **UI dan Mustaqillik** | `core/planning_search.py` ichida `streamlit` importi **mutlaqo bo‘lmasligi** kerak | Statik import tekshiruvi |
| **Preset Ma’lumotlar** | Kamida 4 ta tayyor `12×12` ssenariy `data/grid_presets.json` faylida saqlanadi | JSON schema validatsiyasi |

---

## 5. Qabul Qilish Test Ssenariylari (5 Acceptance Test Cases)

Quyidagi 5 ta avtomatlashtirilgan test ssenariysi `tests/test_planning_search.py` faylida `pytest` orqali tasdiqlanishi shart:

### TC-1: Ochiq To‘rda Optimal Yo‘l (Open Grid Optimal Path)
- **Shart (Setup):** `12×12` to‘siqlarsiz ochiq xarita; `start = (0, 0)`, `goal = (11, 11)`.
- **Amal:** `bfs()` va `astar(heuristic="manhattan")` ishga tushiriladi.
- **Kutilayotgan Natija:**
  - Har ikkala algoritm `success == True` va aniq optimal uzunlik `path_length == 22` qaytaradi.
  - `astar.nodes_explored < bfs.nodes_explored` (A\* kamida 30% kamroq tugun kengaytiradi).
  - Har ikkalasida `execution_time_ms < 20.0`.

### TC-2: DFS Boshi Berk Ko‘cha Tuzog‘i va A\* Taqqoslash (DFS Dead-End Trap vs A\*)
- **Shart (Setup):** `12×12` labirintda `start = (0, 0)` dan `Up/Right` yo‘nalishida uzun ilonizi boshi berk yo‘lak (**dead-end trap**) va pastki tomonda `goal = (10, 10)` ga olib boruvchi qisqa ochiq yo‘l joylashtiriladi.
- **Amal:** `dfs()` va `astar(heuristic="manhattan")` bir xil xaritada ishga tushiriladi.
- **Kutilayotgan Natija:**
  - `astar.success == True` va `dfs.success == True`.
  - `astar.path_length < dfs.path_length` (DFS optimal bo‘lmagan uzun yo‘l topadi, A\* esa minimal yo‘lni topadi).
  - `astar.nodes_explored < dfs.nodes_explored`.

### TC-3: Kam Batareya Bilan STRIPS Orqali Majburiy Quvvatlash Burilishi (Low-Battery Mandatory Charger Detour)
- **Shart (Setup):** `12×12` kampus xaritasida `start = (0, 0)`, `charger = (2, 1)`, `package = (6, 6)`, `goal = (11, 11)`. To‘g‘ridan-to‘g‘ri `Start → Package → Goal` masofasi `22` qadam, ammo dronning boshlang‘ich batareyasi `initial_battery = 8`, `max_battery = 25`.
- **Amal:** `run_grid_planner(start=(0, 0), goal=(11, 11), algorithm="astar", with_strips=True, initial_battery=8, max_battery=25)`.
- **Kutilayotgan Natija:**
  - `success == True`.
  - `symbolic_plan` ichida `Charge` amali **`PickUp` va `Deliver` dan oldin** majburiy ravishda qatnashadi: `Move(Start -> Charger) → Charge(Charger) → Move(Charger -> Package) → PickUp → Move(Package -> Goal) → Deliver`.
  - Har bir `Move` segmenti `astar()` orqali hisoblanadi va `final_battery >= 0` sharti saqlanadi.
  - Xuddi shu vazifa `charger` olib tashlangan xaritada ishga tushirilganda `success == False` va `failure_reason == "INSUFFICIENT_BATTERY"` qaytadi.

### TC-4: To‘siqlar Bilan To‘liq Yopilgan Maqsad (Unreachable Blocked Goal)
- **Shart (Setup):** `12×12` xaritada `goal = (11, 11)` atrofi `CellType.OBSTACLE` (`(10, 11)`, `(11, 10)`) bilan to‘liq o‘rab olinadi.
- **Amal:** `bfs()`, `dfs()`, `astar()` hamda `STRIPSPlanner` ishga tushiriladi.
- **Kutilayotgan Natija:**
  - Barcha algoritmlar va STRIPS hech qanday istisnosiz (**no unhandled exception**) va cheksiz siklga tushmasdan yakunlanadi.
  - `success == False`, `path == []`, `path_length == 0`, `error_code == "GOAL_UNREACHABLE"`.

### TC-5: Evristika Taqqoslash (Heuristic Comparison: Manhattan vs Euclidean)
- **Shart (Setup):** `12×12` o‘rtacha zichlikdagi to‘siqli kampus xaritasi (`smart_campus_default`); `start = (0, 0)`, `goal = (11, 11)`.
- **Amal:** `astar(heuristic="manhattan")` va `astar(heuristic="euclidean")` ishga tushiriladi.
- **Kutilayotgan Natija:**
  - Har ikkala evristika ruxsat etilgan (**admissible**) bo‘lgani uchun bir xil optimal `path_length` qaytaradi (`res_manhattan.path_length == res_euclidean.path_length`).
  - 4-yo‘nalishli to‘rda Manhattan evristikasi aniqroq (**more informed**, $h_M(n) \ge h_E(n)$) bo‘lgani sababli `res_manhattan.nodes_explored <= res_euclidean.nodes_explored` sharti bajariladi.

---

> **Keyingi Qadam:** Ushbu 1-Qatlam SRS hujjati tasdiqlangach, navbatdagi bosqichda [`docs/SRS_Module2_Knowledge_Decision.md`](SRS_Module2_Knowledge_Decision.md) (**A3 + A4 + A5**) ishlab chiqiladi.
