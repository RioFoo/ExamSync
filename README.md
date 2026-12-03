<div align="center">

# 📅 ExamSync
### *Intelligent Examination Scheduling, Chessboard Seating & Resource Management*

![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.67-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data_Engine-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Status](https://img.shields.io/badge/Hard_Constraints-7%2F7_PASS-10B981?style=for-the-badge)
![Solve Time](https://img.shields.io/badge/Solve_Time-~0.94s-F59E0B?style=for-the-badge)

*Conflict-free timetables · Anti-cheating chessboard seating · Exact faculty quotas · Fair TA workloads · Clear infeasibility diagnostics*

</div>

---

## ✨ Why ExamSync?

Organizing end-semester university exams manually is fragile—one unavailable professor or closed classroom can break an entire timetable. **ExamSync** replaces complex black-box solvers with a **transparent 4-stage pipeline** and an **interactive Streamlit dashboard** that anyone can understand, audit, and customize in real time.

> [!TIP]
> **Built for Evaluator Clarity:** Every stage maps directly to a real-world rule—no obscure math solvers, just clean Python (`data_manager.py` + `scheduler.py` + `app.py`).

---

## 🚀 Quick Start

```powershell
# 1. Launch the interactive web app
streamlit run app.py

# 2. Run the automated verification & infeasibility test suite
python verify.py
```

---

## 🏗️ Architecture & Pipeline

```mermaid
flowchart LR
    A["📂 CSV Inputs & Policy"] --> B["🔍 Stage 0: Pre-Flight Check"]
    B -->|Shortage Found| X["❌ Clear Error Report"]
    B -->|Valid| C["🗓️ Stage 1: Gap-Max Timetable"]
    C --> D["♟️ Stage 2: Chessboard Seating"]
    D --> E["👩‍🏫 Stage 3: Faculty Roster + BFS Swap"]
    E --> F["🧑‍🎓 Stage 4: Fair TA Roster (diff <= 1)"]
    F --> G["✅ 7-Rule Independent Validator"]
    G --> H["📊 Streamlit UI & Excel / ZIP Exports"]
```

| Module | Purpose |
| :--- | :--- |
| 📥 **[data_manager.py](data_manager.py)** | Loads all 14 CSV tables, parses `policy.csv`, computes dynamic TA counts (`ceil(capacity / ratio)`), and rebuilds slots & availability matrices when dates, holidays, rooms, or unavailability change. |
| ⚙️ **[scheduler.py](scheduler.py)** | Runs pre-flight diagnostics, the 4-stage solver, and an independent 7-rule constraint auditor. |
| 🖥️ **[app.py](app.py)** | 5-tab interactive dashboard with editable tables, color-coded visual seat maps, workload charts, and `.xlsx` / `.zip` exports. |
| 🧪 **[verify.py](verify.py)** | Automated tests for Dataset V4, modified windows/holidays, and intentional infeasibility cases. |
| 📄 **[PROJECT_REPORT.md](PROJECT_REPORT.md)** | Full technical summary of problem scope, algorithms, and verified benchmarks. |

---

## 📊 Verified Benchmark (`Exam_Hackathon_Dataset_V4`)

Tested on **600 students**, **161 courses**, **3,016 registrations**, **6 regular rooms + 1 sick room**, **40 faculty**, **23 TAs**, and **20 slots**:

| Metric | Result | Target / Policy |
| :--- | :---: | :--- |
| ⚡ **Solve Time** | **942.7 ms** | Fast & interactive |
| 🗓️ **Active Slots / Rooms** | **20 / 20** slots · **88** rooms | Exact regular quota match (`108` incl. `20` sick-room) |
| 🏫 **Avg Classroom Occupancy** | **81.1%** | High utilization without waste |
| 📚 **Student Preparation Gap** | **3 slots min · 4.33 avg** | **0** same-day student exams |
| ♟️ **Seating Adjacency Conflicts** | **0** | No horizontal/vertical same-dept neighbors |
| ♿ **PwD Ground-Floor Violations** | **0** | `35` students, `2` faculty, `3` TAs compliant |
| 👩‍🏫 **Faculty Consecutive / Same-Day** | **2 / 2** | Exact individual regular & reserve quotas (`0` mismatches) |
| 🧑‍🎓 **TA Workload Spread** | **9–10 duties (`diff = 1`)** | `<= 1` allowed difference |

> [!NOTE]
> Extending the window to `17` calendar days with a holiday (`2027-01-13`) achieves **0 consecutive** and **0 same-day** faculty duties with a **4-slot minimum preparation gap** (`verify.py`).

---

## 🧠 How the 4 Stages Work (60-Second Evaluator Pitch)

1. **🔍 Pre-Flight Diagnostics:** Immediately catches impossible seat, ground-floor, slot-count, or faculty-quota shortages before running the scheduler.
2. **🗓️ Conflict-Free Timetable (Graph Coloring + Gap Spread):** Courses sharing students never share a slot; each course chooses the slot furthest from its conflicting courses, followed by a local gap-widening pass.
3. **♟️ Chessboard Seating `(row + column) % 2`:** Every classroom grid splits into Even ("White") and Odd ("Black") squares that never touch horizontally or vertically. Grouping `>= 2` departments across White and Black squares guarantees **zero adjacent same-department seats** (with a neighbor-checked fallback for 3+ way splits).
4. **🔄 Faculty & TA Rosters (Greedy + BFS Swap Chain):** Tightest staff (ground-floor needs & fewest free slots) are placed first on least-loaded days; a clean **Breadth-First Search (BFS) swap chain** resolves any leftover quota or TA load imbalance (`max - min <= 1`).

---

## 🖥️ Application Tabs & Exports

* **📊 Dashboard & Validation:** Live KPI cards, 7-rule PASS/FAIL audit table, slot load chart, TA distribution chart, and clear shortage alerts when infeasible.
* **🗓️ Exam Timetable:** Filterable by date, slot, department, and semester.
* **🏫 Rooms & Seating Map:** Room occupancy summary, interactive **color-coded chessboard seat grid** (with `♿` PwD badges), and student/course search.
* **👩‍🏫 Faculty & TA Roster:** Filter by slot, person, or duty type (`regular`, `sick_room`, `reserve`, `ta`) with quota verification tables.
* **⚙️ Manage Data & Policies:** Edit policies, dates, holidays, rooms, availability, personnel, students, courses, and registrations—or upload custom CSVs—and click **Generate / Regenerate Schedule**.
* **📥 One-Click Exports:**
  * `ExamSync_Schedule_Report.xlsx` — 7-sheet formatted Excel workbook
  * `ExamSync_Outputs.zip` — `exam_schedule.csv`, `daywise_course_timetable.csv`, `classroom_allocation.csv`, `seating_plan.csv`, `duty_roster.csv`, `validation_report.json`
