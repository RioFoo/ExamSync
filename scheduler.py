"""
ExamSync Scheduling & Validation Engine
---------------------------------------
Clean 4-stage solver designed to be transparent and easy to explain:
1. Timetable (Graph Coloring + Gap Maximization):
   Assigns each course to a conflict-free slot while maximizing preparation gaps.
2. Classroom Selection & Chessboard Seating:
   Selects active rooms matching capacity, ground-floor PwD needs, and exact
   faculty quota count, then places students using (row + col) % 2 chessboard
   coloring so no two horizontal/vertical neighbors share a department.
3. Faculty Duty Roster (Greedy Spread + BFS Swap Repair):
   Assigns exact regular, sick-room, and reserve quotas with ground-floor
   compliance and minimal consecutive/same-day duties.
4. TA Duty Roster (Min-Load First + BFS Swap Repair):
   Assigns ceil(capacity / ratio) TAs per regular room with workload spread <= 1.
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
import math
import time
from typing import Dict, List, Set, Tuple

import pandas as pd

from data_manager import parse_policy


# ---------------------------------------------------------------------------
# Stage 0: Pre-solve Feasibility Diagnostics
# ---------------------------------------------------------------------------

def preflight_diagnostics(data: Dict[str, pd.DataFrame], policy: Dict[str, object]) -> List[str]:
    """Detect obvious resource shortages before scheduling begins."""
    errors: List[str] = []

    students = data["students"]
    subjects = data["subjects"]
    regs = data["registrations"]
    rooms = data["rooms"]
    room_av = data["room_availability"]
    pers = data["personnel"]
    pers_av = data["personnel_availability"]
    slots = data["slots"]

    if slots.empty:
        errors.append("No active exam slots exist in the configured exam window.")
        return errors
    if subjects.empty or regs.empty:
        errors.append("No subjects or student registrations found.")
        return errors

    gf_floor = int(policy["ground_floor_number"])
    reg_rooms = rooms[rooms["room_type"].str.lower() == "regular"]
    sick_rooms = rooms[rooms["room_type"].str.lower() == "sick"]

    if reg_rooms.empty:
        errors.append("No regular classrooms are defined.")
        return errors
    if int(policy["faculty_per_sick_room"]) > 0 and sick_rooms.empty:
        errors.append("Policy requires sick-room faculty, but no sick room (room_type='sick') exists.")

    slot_ids = slots["slot_id"].astype(str).tolist()
    av_room_set = set(
        zip(
            room_av[room_av["available"] == 1]["room_id"].astype(str),
            room_av[room_av["available"] == 1]["slot_id"].astype(str),
        )
    )

    total_reg_seat_slots = 0
    total_gf_seat_slots = 0
    total_avail_reg_room_slots = 0
    for _, r in reg_rooms.iterrows():
        rid = str(r["room_id"])
        cap = int(r["exam_capacity"])
        is_gf = int(r["floor"]) == gf_floor and int(r["accessible"]) == 1
        for sid in slot_ids:
            if (rid, sid) in av_room_set:
                total_avail_reg_room_slots += 1
                total_reg_seat_slots += cap
                if is_gf:
                    total_gf_seat_slots += cap

    total_regs = len(regs)
    if total_regs > total_reg_seat_slots:
        errors.append(
            f"Seat shortage: {total_regs} student-exam registrations exceed total available "
            f"regular classroom capacity ({total_reg_seat_slots} seat-slots)."
        )

    gf_students = set(students[students["requires_ground_floor"] == 1]["student_id"].astype(str))
    gf_regs = int(regs["student_id"].astype(str).isin(gf_students).sum())
    if gf_regs > total_gf_seat_slots:
        errors.append(
            f"Accessible ground-floor shortage: {gf_regs} ground-floor student-exams exceed "
            f"available ground-floor capacity ({total_gf_seat_slots} seat-slots)."
        )

    # Check faculty quotas vs available slots and room-slots
    fac = pers[pers["designation"] != "Teaching Assistant"]
    tas = pers[pers["designation"] == "Teaching Assistant"]
    pav_counts = (
        pers_av[pers_av["available"] == 1].groupby("person_id")["slot_id"].count().to_dict()
        if not pers_av.empty
        else {}
    )

    total_reg_quota = 0
    total_res_quota = 0
    for _, f in fac.iterrows():
        pid = str(f["person_id"])
        rq = int(f["regular_quota"]) if pd.notna(f["regular_quota"]) else 0
        sq = int(f["reserve_quota"]) if pd.notna(f["reserve_quota"]) else 0
        total_reg_quota += rq
        total_res_quota += sq
        avail_cnt = int(pav_counts.get(pid, 0))
        if rq + sq > avail_cnt:
            errors.append(
                f"Faculty {pid} has quota {rq} regular + {sq} reserve = {rq + sq}, "
                f"but is only available for {avail_cnt} slots."
            )

    if fac.empty:
        errors.append("No faculty members found in personnel data.")
    if tas.empty and reg_rooms["required_tas"].sum() > 0:
        errors.append("No Teaching Assistants found in personnel data.")

    # Check minimum slots needed by largest conflict clique (any single student's exam count)
    max_exams_per_student = int(regs.groupby("student_id")["exam_id"].count().max())
    if max_exams_per_student > len(slot_ids):
        errors.append(
            f"Time window shortage: at least one student has {max_exams_per_student} exams, "
            f"but only {len(slot_ids)} exam slots exist."
        )

    # Check if reserve quota can fit within active slots * [min_res, max_res]
    min_res = int(policy["min_reserve_faculty_per_active_slot"])
    max_res = int(policy["max_reserve_faculty_per_active_slot"])
    if total_res_quota > len(slot_ids) * max_res:
        errors.append(
            f"Reserve quota mismatch: total reserve duties ({total_res_quota}) exceed "
            f"max possible ({len(slot_ids)} slots x {max_res} = {len(slot_ids) * max_res})."
        )
    if total_res_quota < max_exams_per_student * min_res:
        errors.append(
            f"Reserve faculty shortage: at least {max_exams_per_student} slots must be active, "
            f"requiring >= {max_exams_per_student * min_res} reserve duties, but total reserve quota is {total_res_quota}."
        )

    return errors


# ---------------------------------------------------------------------------
# Stage 1: Course-to-Slot Timetable (Conflict-Free + Max Preparation Gaps)
# ---------------------------------------------------------------------------

def assign_exam_slots(
    data: Dict[str, pd.DataFrame],
    policy: Dict[str, object],
) -> Tuple[Dict[str, str], List[str]]:
    """
    Assign every exam_id to a slot_id without student clashes while maximizing
    preparation gaps and respecting slot room/ground-floor/checkerboard capacities.
    """
    subjects = data["subjects"]
    regs = data["registrations"]
    students = data["students"]
    rooms = data["rooms"]
    room_av = data["room_availability"]
    slots = data["slots"]

    slot_ids = slots["slot_id"].astype(str).tolist()
    slot_dates = dict(zip(slots["slot_id"].astype(str), slots["date"].astype(str)))
    slot_index = {sid: i for i, sid in enumerate(slot_ids)}

    # Student metadata
    stu_dept = dict(zip(students["student_id"].astype(str), students["department"].astype(str)))
    stu_gf = dict(zip(students["student_id"].astype(str), students["requires_ground_floor"].astype(int)))

    # Exam -> list of students, dept counts, gf count
    exam_students: Dict[str, List[str]] = defaultdict(list)
    for _, r in regs.iterrows():
        exam_students[str(r["exam_id"])].append(str(r["student_id"]))

    all_exams = subjects["exam_id"].astype(str).tolist()
    exam_dept = dict(zip(subjects["exam_id"].astype(str), subjects["department"].astype(str)))

    # Build student -> exams and exam conflict adjacency
    stu_exams: Dict[str, List[str]] = defaultdict(list)
    for eid, sids in exam_students.items():
        for st in sids:
            stu_exams[st].append(eid)

    conflicts: Dict[str, Set[str]] = {eid: set() for eid in all_exams}
    for st, eids in stu_exams.items():
        for i in range(len(eids)):
            for j in range(i + 1, len(eids)):
                a, b = eids[i], eids[j]
                if a != b:
                    conflicts[a].add(b)
                    conflicts[b].add(a)

    # Compute available capacity per slot (total, ground-floor, max single-dept checkerboard capacity)
    gf_floor = int(policy["ground_floor_number"])
    reg_rooms = rooms[rooms["room_type"].str.lower() == "regular"]
    av_room_set = set(
        zip(
            room_av[room_av["available"] == 1]["room_id"].astype(str),
            room_av[room_av["available"] == 1]["slot_id"].astype(str),
        )
    )

    slot_cap = {}
    slot_gf_cap = {}
    slot_max_dept_cap = {}
    for sid in slot_ids:
        cap = 0
        gf_cap = 0
        dept_cap = 0
        for _, r in reg_rooms.iterrows():
            rid = str(r["room_id"])
            if (rid, sid) in av_room_set:
                c = int(r["exam_capacity"])
                rows_n = int(r["rows"])
                cols_n = int(r["columns"])
                cap += c
                dept_cap += (rows_n * cols_n + 1) // 2
                if int(r["floor"]) == gf_floor and int(r["accessible"]) == 1:
                    gf_cap += c
        slot_cap[sid] = cap
        slot_gf_cap[sid] = gf_cap
        slot_max_dept_cap[sid] = dept_cap

    # Per-exam stats
    exam_size = {e: len(exam_students[e]) for e in all_exams}
    exam_gf = {e: sum(stu_gf.get(st, 0) for st in exam_students[e]) for e in all_exams}

    # Group exams by cohort (same conflict clique / dept-semester) to spread them cleanly
    # Order exams: highest conflict degree & largest enrollment first
    ordered_exams = sorted(
        all_exams,
        key=lambda e: (len(conflicts[e]), exam_size[e]),
        reverse=True,
    )

    exam_slot: Dict[str, str] = {}
    slot_load = Counter()
    slot_gf_load = Counter()
    slot_dept_load: Dict[str, Counter] = {sid: Counter() for sid in slot_ids}
    slot_exams: Dict[str, List[str]] = {sid: [] for sid in slot_ids}

    def can_place(eid: str, sid: str) -> bool:
        for nb in conflicts[eid]:
            if exam_slot.get(nb) == sid:
                return False
        if slot_load[sid] + exam_size[eid] > slot_cap[sid]:
            return False
        if slot_gf_load[sid] + exam_gf[eid] > slot_gf_cap[sid]:
            return False
        d = exam_dept[eid]
        if slot_dept_load[sid][d] + exam_size[eid] > slot_max_dept_cap[sid]:
            return False
        return True

    def score_slot(eid: str, sid: str) -> Tuple[float, float, float]:
        """Higher score = better preparation gap & balanced slot load."""
        idx = slot_index[sid]
        d_cur = slot_dates[sid]
        min_gap = 999
        same_day_hits = 0
        for nb in conflicts[eid]:
            nb_sid = exam_slot.get(nb)
            if nb_sid is not None:
                gap = abs(idx - slot_index[nb_sid])
                if gap < min_gap:
                    min_gap = gap
                if slot_dates[nb_sid] == d_cur:
                    same_day_hits += 1
        # Strongly prefer: 0 same-day clashes, large min_gap, balanced slot load
        return (
            -same_day_hits * 1000.0 + min_gap * 100.0 - slot_load[sid] * 0.2,
            -len(slot_exams[sid]),
            -slot_index[sid],
        )

    for eid in ordered_exams:
        valid_slots = [sid for sid in slot_ids if can_place(eid, sid)]
        if not valid_slots:
            return {}, [
                f"Could not schedule exam {eid} ({exam_size[eid]} students) into any slot "
                "without student clashes or exceeding room/ground-floor/checkerboard capacity."
            ]
        best_sid = max(valid_slots, key=lambda sid: score_slot(eid, sid))
        exam_slot[eid] = best_sid
        slot_load[best_sid] += exam_size[eid]
        slot_gf_load[best_sid] += exam_gf[eid]
        slot_dept_load[best_sid][exam_dept[eid]] += exam_size[eid]
        slot_exams[best_sid].append(eid)

    # Ensure every active slot has at least min_departments_per_regular_room distinct departments
    min_depts = int(policy["min_departments_per_regular_room"])
    for sid in list(slot_ids):
        active_depts = [d for d, cnt in slot_dept_load[sid].items() if cnt > 0]
        if 0 < len(active_depts) < min_depts:
            # Move exams from this slot to other valid slots with >=1 other dept, or move an exam IN
            moved = False
            for eid in list(slot_exams[sid]):
                # Try moving eid to another valid slot that already has a different dept
                alt_slots = [
                    s2 for s2 in slot_ids
                    if s2 != sid and can_place(eid, s2) and len(slot_dept_load[s2]) >= 1
                ]
                if alt_slots:
                    s2 = max(alt_slots, key=lambda s: score_slot(eid, s))
                    slot_load[sid] -= exam_size[eid]
                    slot_gf_load[sid] -= exam_gf[eid]
                    slot_dept_load[sid][exam_dept[eid]] -= exam_size[eid]
                    if slot_dept_load[sid][exam_dept[eid]] == 0:
                        del slot_dept_load[sid][exam_dept[eid]]
                    slot_exams[sid].remove(eid)

                    exam_slot[eid] = s2
                    slot_load[s2] += exam_size[eid]
                    slot_gf_load[s2] += exam_gf[eid]
                    slot_dept_load[s2][exam_dept[eid]] += exam_size[eid]
                    slot_exams[s2].append(eid)
                    moved = True
                    break
            if not moved:
                return {}, [
                    f"Slot {sid} ended up with only {len(active_depts)} department(s), "
                    f"violating minimum {min_depts} departments per room."
                ]

    # Simple local improvement pass: try moving each exam to any slot that strictly improves min_gap
    for _ in range(2):
        improved = False
        for eid in ordered_exams:
            cur_sid = exam_slot[eid]
            # Temporarily remove eid
            slot_load[cur_sid] -= exam_size[eid]
            slot_gf_load[cur_sid] -= exam_gf[eid]
            slot_dept_load[cur_sid][exam_dept[eid]] -= exam_size[eid]
            slot_exams[cur_sid].remove(eid)

            cur_score = score_slot(eid, cur_sid)
            best_sid = cur_sid
            best_score = cur_score
            for sid in slot_ids:
                if sid == cur_sid:
                    continue
                # Don't create a 1-dept active slot
                if len(slot_exams[cur_sid]) > 0:
                    rem_depts = sum(1 for c in slot_dept_load[cur_sid].values() if c > 0)
                    if rem_depts < min_depts:
                        continue
                if can_place(eid, sid):
                    # Also ensure target slot won't be 1-dept if currently empty
                    if len(slot_exams[sid]) == 0 and min_depts > 1:
                        continue
                    sc = score_slot(eid, sid)
                    if sc[0] > best_score[0] + 1e-6:
                        best_score = sc
                        best_sid = sid

            exam_slot[eid] = best_sid
            slot_load[best_sid] += exam_size[eid]
            slot_gf_load[best_sid] += exam_gf[eid]
            slot_dept_load[best_sid][exam_dept[eid]] += exam_size[eid]
            slot_exams[best_sid].append(eid)
            if best_sid != cur_sid:
                improved = True
        if not improved:
            break

    return exam_slot, []


# ---------------------------------------------------------------------------
# Stage 2: Room Activation & Chessboard Seating
# ---------------------------------------------------------------------------

def _seat_room_chessboard(
    room_students: List[dict],
    n_rows: int,
    n_cols: int,
) -> List[dict] | None:
    """
    Place students on an n_rows x n_cols grid so no two horizontal or vertical
    neighbors share the same department.
    Uses simple 2-color chessboard coloring: even squares (r+c)%2==0 never
    touch each other, and odd squares (r+c)%2==1 never touch each other.
    """
    even_seats = [(r, c) for r in range(1, n_rows + 1) for c in range(1, n_cols + 1) if (r + c) % 2 == 0]
    odd_seats = [(r, c) for r in range(1, n_rows + 1) for c in range(1, n_cols + 1) if (r + c) % 2 == 1]

    by_dept: Dict[str, List[dict]] = defaultdict(list)
    for st in room_students:
        by_dept[st["department"]].append(st)

    depts_sorted = sorted(by_dept.keys(), key=lambda d: len(by_dept[d]), reverse=True)
    if len(by_dept[depts_sorted[0]]) > len(even_seats):
        return None

    # Try exact 2-color department partition first (zero possible conflicts)
    n_d = len(depts_sorted)
    sizes = [len(by_dept[d]) for d in depts_sorted]
    best_split = None

    def find_split(idx: int, e_used: int, o_used: int, mask: int) -> bool:
        nonlocal best_split
        if idx == n_d:
            best_split = mask
            return True
        sz = sizes[idx]
        if e_used + sz <= len(even_seats):
            if find_split(idx + 1, e_used + sz, o_used, mask | (1 << idx)):
                return True
        if o_used + sz <= len(odd_seats):
            if find_split(idx + 1, e_used, o_used + sz, mask):
                return True
        return False

    if n_d <= 15 and find_split(0, 0, 0, 0):
        e_idx = 0
        o_idx = 0
        assignments = []
        for i, d in enumerate(depts_sorted):
            grp = by_dept[d]
            if best_split & (1 << i):
                for st in grp:
                    r, c = even_seats[e_idx]
                    e_idx += 1
                    assignments.append({**st, "row": r, "column": c, "seat_id": f"{r}-{c}"})
            else:
                for st in grp:
                    r, c = odd_seats[o_idx]
                    o_idx += 1
                    assignments.append({**st, "row": r, "column": c, "seat_id": f"{r}-{c}"})
        return assignments

    # Fallback when 3+ departments can't partition cleanly into even/odd sets:
    # Fill largest dept in even_seats (top-down), second in odd_seats (bottom-up),
    # and place remaining departments on any seat with 0 same-dept neighbors.
    grid: Dict[Tuple[int, int], dict] = {}
    all_seats = [(r, c) for r in range(1, n_rows + 1) for c in range(1, n_cols + 1)]

    def neighbors_ok(r: int, c: int, dept: str) -> bool:
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nb = grid.get((r + dr, c + dc))
            if nb is not None and nb["department"] == dept:
                return False
        return True

    # Place largest on even, second largest on odd reversed (maximizes separation)
    for idx_s, st in enumerate(by_dept[depts_sorted[0]]):
        grid[even_seats[idx_s]] = st
    if n_d > 1:
        odd_rev = list(reversed(odd_seats))
        for idx_s, st in enumerate(by_dept[depts_sorted[1]]):
            grid[odd_rev[idx_s]] = st

    # Place remaining departments greedily on conflict-free seats (preferring matching parity blocks)
    for d in depts_sorted[2:]:
        for st in by_dept[d]:
            placed = False
            free_seats = [pos for pos in all_seats if pos not in grid and neighbors_ok(pos[0], pos[1], d)]
            if free_seats:
                # Prefer seat with most occupied opposite-dept neighbors to leave open space for later
                grid[free_seats[0]] = st
                placed = True
            if not placed:
                return None

    return [{**st, "row": r, "column": c, "seat_id": f"{r}-{c}"} for (r, c), st in grid.items()]


def assign_rooms_and_seats(
    data: Dict[str, pd.DataFrame],
    policy: Dict[str, object],
    exam_slot: Dict[str, str],
) -> Tuple[Dict[str, List[str]], List[dict], List[str]]:
    """
    Choose active regular rooms for each active slot and generate conflict-free
    seating assignments for every student.
    Returns (active_rooms_by_slot, seating_rows, errors).
    """
    students = data["students"]
    subjects = data["subjects"]
    regs = data["registrations"]
    rooms = data["rooms"]
    room_av = data["room_availability"]
    pers = data["personnel"]
    slots = data["slots"]

    gf_floor = int(policy["ground_floor_number"])
    min_depts = int(policy["min_departments_per_regular_room"])
    fac_per_reg = int(policy["faculty_per_regular_room"])
    fac_per_sick = int(policy["faculty_per_sick_room"])
    sick_counts = int(policy["sick_room_duty_counts_as_regular"])

    reg_rooms_df = rooms[rooms["room_type"].str.lower() == "regular"].copy()
    room_info = {
        str(r["room_id"]): {
            "room_id": str(r["room_id"]),
            "floor": int(r["floor"]),
            "capacity": int(r["exam_capacity"]),
            "rows": int(r["rows"]),
            "columns": int(r["columns"]),
            "accessible": int(r["accessible"]),
            "is_gf": int(r["floor"]) == gf_floor and int(r["accessible"]) == 1,
            "half_cap": (int(r["rows"]) * int(r["columns"]) + 1) // 2,
        }
        for _, r in reg_rooms_df.iterrows()
    }

    av_room_set = set(
        zip(
            room_av[room_av["available"] == 1]["room_id"].astype(str),
            room_av[room_av["available"] == 1]["slot_id"].astype(str),
        )
    )

    slot_ids = slots["slot_id"].astype(str).tolist()
    stu_map = students.set_index("student_id").to_dict("index")
    subj_map = subjects.set_index("exam_id").to_dict("index")

    # Group student-exam records by slot
    slot_students: Dict[str, List[dict]] = defaultdict(list)
    for _, r in regs.iterrows():
        eid = str(r["exam_id"])
        sid = exam_slot[eid]
        st_id = str(r["student_id"])
        st = stu_map[st_id]
        sb = subj_map[eid]
        slot_students[sid].append(
            {
                "slot_id": sid,
                "student_id": st_id,
                "department": str(st["department"]),
                "semester": int(st["semester"]),
                "requires_ground_floor": int(st["requires_ground_floor"]),
                "exam_id": eid,
                "subject_name": str(sb["subject_name"]),
            }
        )

    active_slots = [sid for sid in slot_ids if slot_students[sid]]

    # Calculate exact regular room activations needed to match total faculty regular quota
    fac = pers[pers["designation"] != "Teaching Assistant"]
    total_reg_quota = int(fac["regular_quota"].fillna(0).sum())
    sick_duties_needed = len(active_slots) * fac_per_sick * sick_counts
    rem_reg_duties = total_reg_quota - sick_duties_needed
    if rem_reg_duties < 0 or (fac_per_reg > 0 and rem_reg_duties % fac_per_reg != 0):
        return {}, [], [
            f"Faculty regular quota ({total_reg_quota}) cannot cleanly cover {len(active_slots)} "
            f"active sick-room duties ({sick_duties_needed}) and {fac_per_reg} faculty per regular room."
        ]
    target_total_rooms = rem_reg_duties // max(1, fac_per_reg)

    # Determine minimal rooms needed per slot (capacity + GF capacity + checkerboard dept cap)
    avail_by_slot: Dict[str, List[str]] = {}
    chosen_by_slot: Dict[str, List[str]] = {}

    for sid in active_slots:
        st_list = slot_students[sid]
        n_total = len(st_list)
        n_gf = sum(s["requires_ground_floor"] for s in st_list)
        max_dept = max(Counter(s["department"] for s in st_list).values())

        avail = [
            rid for rid in room_info
            if (rid, sid) in av_room_set
        ]
        # Sort largest capacity first
        avail.sort(key=lambda r: (room_info[r]["capacity"], room_info[r]["is_gf"]), reverse=True)
        avail_by_slot[sid] = avail

        # Pick minimal subset covering n_gf (GF rooms) + n_total + max_dept checkerboard bound
        picked: List[str] = []
        gf_avail = [r for r in avail if room_info[r]["is_gf"]]
        gf_cap_sum = 0
        for r in gf_avail:
            if gf_cap_sum >= n_gf:
                break
            picked.append(r)
            gf_cap_sum += room_info[r]["capacity"]

        if gf_cap_sum < n_gf:
            return {}, [], [
                f"Slot {sid}: {n_gf} ground-floor students require accessible ground-floor rooms, "
                f"but available ground-floor capacity is only {gf_cap_sum}."
            ]

        cap_sum = sum(room_info[r]["capacity"] for r in picked)
        half_sum = sum(room_info[r]["half_cap"] for r in picked)
        for r in avail:
            if r in picked:
                continue
            if cap_sum >= n_total and half_sum >= max_dept:
                break
            picked.append(r)
            cap_sum += room_info[r]["capacity"]
            half_sum += room_info[r]["half_cap"]

        if cap_sum < n_total or half_sum < max_dept:
            return {}, [], [
                f"Slot {sid}: insufficient room capacity ({cap_sum} seats, {half_sum} max-same-dept) "
                f"for {n_total} students (largest dept {max_dept})."
            ]
        chosen_by_slot[sid] = picked

    min_rooms_needed = sum(len(v) for v in chosen_by_slot.values())
    max_rooms_avail = sum(len(v) for v in avail_by_slot.values())

    if target_total_rooms < min_rooms_needed:
        return {}, [], [
            f"Faculty regular quota shortage: students require at least {min_rooms_needed} active regular rooms, "
            f"but faculty quotas only cover {target_total_rooms} rooms (after {sick_duties_needed} sick-room duties)."
        ]
    if target_total_rooms > max_rooms_avail:
        return {}, [], [
            f"Excess faculty regular quota: faculty quotas require {target_total_rooms} regular room activations, "
            f"but only {max_rooms_avail} regular room-slots are available."
        ]

    # Activate additional rooms up to target_total_rooms so exact faculty quotas are met,
    # preferring slots with highest occupancy ratio (reducing room crowding) & enough students for >=2 depts
    while sum(len(v) for v in chosen_by_slot.values()) < target_total_rooms:
        best_choice = None
        best_priority = -1.0
        for sid in active_slots:
            cur = chosen_by_slot[sid]
            unpicked = [r for r in avail_by_slot[sid] if r not in cur]
            if not unpicked:
                continue
            n_stu = len(slot_students[sid])
            # Need at least min_depts students per active room
            if n_stu < (len(cur) + 1) * min_depts:
                continue
            cur_cap = sum(room_info[r]["capacity"] for r in cur)
            occ = n_stu / max(1, cur_cap)
            # Pick largest unpicked room in highest-occupancy slot
            cand_r = unpicked[0]
            if occ > best_priority:
                best_priority = occ
                best_choice = (sid, cand_r)
        if best_choice is None:
            return {}, [], [
                f"Cannot expand active rooms from {min_rooms_needed} to {target_total_rooms} "
                "while keeping >=2 departments per active room."
            ]
        chosen_by_slot[best_choice[0]].append(best_choice[1])

    # Now distribute students across chosen rooms in each slot and seat via chessboard
    seating_rows: List[dict] = []
    for sid in active_slots:
        rooms_s = chosen_by_slot[sid]
        st_list = slot_students[sid]

        room_bins: Dict[str, List[dict]] = {r: [] for r in rooms_s}
        room_dept_cnt: Dict[str, Counter] = {r: Counter() for r in rooms_s}

        def room_free(r: str) -> int:
            return room_info[r]["capacity"] - len(room_bins[r])

        def can_add_to_room(r: str, dept: str) -> bool:
            if room_free(r) <= 0:
                return False
            if room_dept_cnt[r][dept] >= room_info[r]["half_cap"]:
                return False
            return True

        # 1) Ground-floor students first into GF rooms
        gf_st = sorted([s for s in st_list if s["requires_ground_floor"] == 1], key=lambda x: x["department"])
        non_gf_st = [s for s in st_list if s["requires_ground_floor"] == 0]
        gf_rooms = [r for r in rooms_s if room_info[r]["is_gf"]]

        for st in gf_st:
            d = st["department"]
            cands = [r for r in gf_rooms if can_add_to_room(r, d)]
            if not cands:
                return {}, [], [f"Slot {sid}: could not place ground-floor student {st['student_id']} respecting checkerboard limits."]
            # Balance load & encourage mixing departments
            best_r = min(cands, key=lambda r: (room_dept_cnt[r][d], len(room_bins[r]) / room_info[r]["capacity"]))
            room_bins[best_r].append(st)
            room_dept_cnt[best_r][d] += 1

        # 2) Seed any room with < min_depts distinct departments using non_gf_st
        remaining = list(non_gf_st)
        # Sort departments largest first so big depts spread cleanly across rooms
        dept_counts = Counter(s["department"] for s in remaining)
        remaining.sort(key=lambda s: (-dept_counts[s["department"]], s["department"], s["student_id"]))

        for r in rooms_s:
            while len([d for d, c in room_dept_cnt[r].items() if c > 0]) < min_depts:
                existing_depts = {d for d, c in room_dept_cnt[r].items() if c > 0}
                idx_pick = next(
                    (i for i, st in enumerate(remaining)
                     if st["department"] not in existing_depts and can_add_to_room(r, st["department"])),
                    None,
                )
                if idx_pick is None:
                    break
                st = remaining.pop(idx_pick)
                room_bins[r].append(st)
                room_dept_cnt[r][st["department"]] += 1

        # 3) Place remaining students balancing occupancy and dept spread
        for st in remaining:
            d = st["department"]
            cands = [r for r in rooms_s if can_add_to_room(r, d)]
            if not cands:
                return {}, [], [
                    f"Slot {sid}: unable to distribute student {st['student_id']} ({d}) without exceeding "
                    "room capacity or half-room checkerboard limit."
                ]
            best_r = min(
                cands,
                key=lambda r: (
                    room_dept_cnt[r][d] / max(1, room_info[r]["half_cap"]),
                    len(room_bins[r]) / room_info[r]["capacity"],
                ),
            )
            room_bins[best_r].append(st)
            room_dept_cnt[best_r][d] += 1

        # Verify each active room has >= min_depts and chessboard-place seats
        for r in rooms_s:
            distinct_depts = len([d for d, c in room_dept_cnt[r].items() if c > 0])
            if distinct_depts < min_depts:
                return {}, [], [
                    f"Slot {sid}, Room {r}: only {distinct_depts} department(s) assigned, minimum is {min_depts}."
                ]
            seated = _seat_room_chessboard(room_bins[r], room_info[r]["rows"], room_info[r]["columns"])
            if seated is None:
                return {}, [], [
                    f"Slot {sid}, Room {r}: could not seat students without adjacent same-department neighbors."
                ]
            for item in seated:
                item["room_id"] = r
                seating_rows.append(item)

    return chosen_by_slot, seating_rows, []


# ---------------------------------------------------------------------------
# Stage 3 & 4: Faculty & TA Duty Allocation (Greedy Spread + BFS Swap Repair)
# ---------------------------------------------------------------------------

def _bfs_repair_assignment(
    positions: List[dict],
    people: List[dict],
    pos_assigned: List[int | None],
    person_slots: List[Set[str]],
    person_need: List[int],
    can_serve,
) -> bool:
    """
    Standard augmenting-path swap chain:
    Find an unassigned position p_start, and via BFS move already-assigned people
    to free compatible positions until reaching a person who still needs duties.
    """
    n_pos = len(positions)
    n_ppl = len(people)

    for p_start in range(n_pos):
        if pos_assigned[p_start] is not None:
            continue

        # BFS alternating between position -> eligible person -> (if full, person's assigned positions)
        parent_pos: Dict[int, int] = {}  # person_idx -> position they will move TO
        parent_per: Dict[int, int] = {}  # pos_idx -> person_idx that vacated it
        visited_per: Set[int] = set()
        visited_pos: Set[int] = {p_start}

        queue = deque([p_start])
        found_person = None

        while queue and found_person is None:
            cur_p = queue.popleft()
            cur_slot = positions[cur_p]["slot_id"]

            for u in range(n_ppl):
                if u in visited_per:
                    continue
                if not can_serve(u, cur_p):
                    continue
                # Person u can take cur_p if u isn't busy in cur_slot
                if cur_slot in person_slots[u]:
                    continue

                visited_per.add(u)
                parent_pos[u] = cur_p
                if person_need[u] > 0:
                    found_person = u
                    break

                # Otherwise try displacing one of u's current positions
                for q in range(n_pos):
                    if pos_assigned[q] == u and q not in visited_pos:
                        visited_pos.add(q)
                        parent_per[q] = u
                        queue.append(q)

        if found_person is None:
            return False

        # Apply augmenting swap path backward from found_person to p_start
        u = found_person
        person_need[u] -= 1
        while True:
            target_p = parent_pos[u]
            prev_u = pos_assigned[target_p]
            pos_assigned[target_p] = u
            person_slots[u].add(positions[target_p]["slot_id"])
            if prev_u is None:
                break
            person_slots[prev_u].remove(positions[target_p]["slot_id"])
            u = prev_u

    return True


def assign_faculty_duties(
    data: Dict[str, pd.DataFrame],
    policy: Dict[str, object],
    active_rooms_by_slot: Dict[str, List[str]],
) -> Tuple[List[dict], List[str]]:
    """Assign exact regular, sick-room, and reserve faculty duties."""
    rooms = data["rooms"]
    pers = data["personnel"]
    pers_av = data["personnel_availability"]
    slots = data["slots"]

    gf_floor = int(policy["ground_floor_number"])
    fac_per_reg = int(policy["faculty_per_regular_room"])
    fac_per_sick = int(policy["faculty_per_sick_room"])
    sick_counts = int(policy["sick_room_duty_counts_as_regular"])
    min_res = int(policy["min_reserve_faculty_per_active_slot"])
    max_res = int(policy["max_reserve_faculty_per_active_slot"])
    reserve_base = str(policy["reserve_base"])

    slot_ids = slots["slot_id"].astype(str).tolist()
    slot_idx_map = {s: i for i, s in enumerate(slot_ids)}
    slot_date_map = dict(zip(slots["slot_id"].astype(str), slots["date"].astype(str)))
    active_slots = [s for s in slot_ids if active_rooms_by_slot.get(s)]

    room_meta = {
        str(r["room_id"]): {
            "floor": int(r["floor"]),
            "is_gf": int(r["floor"]) == gf_floor and int(r["accessible"]) == 1,
        }
        for _, r in rooms.iterrows()
    }

    av_set = set(
        zip(
            pers_av[pers_av["available"] == 1]["person_id"].astype(str),
            pers_av[pers_av["available"] == 1]["slot_id"].astype(str),
        )
    )

    fac_df = pers[pers["designation"] != "Teaching Assistant"].copy()
    people = []
    for _, f in fac_df.iterrows():
        pid = str(f["person_id"])
        people.append(
            {
                "person_id": pid,
                "designation": str(f["designation"]),
                "department": str(f["department"]),
                "requires_ground_floor": int(f["requires_ground_floor"]),
                "regular_quota": int(f["regular_quota"]) if pd.notna(f["regular_quota"]) else 0,
                "reserve_quota": int(f["reserve_quota"]) if pd.notna(f["reserve_quota"]) else 0,
            }
        )

    # Check reserve distribution across active slots
    total_res_quota = sum(p["reserve_quota"] for p in people)
    if total_res_quota < len(active_slots) * min_res or total_res_quota > len(active_slots) * max_res:
        return [], [
            f"Reserve faculty quota total ({total_res_quota}) does not fit within "
            f"[{len(active_slots) * min_res}, {len(active_slots) * max_res}] for {len(active_slots)} active slots."
        ]

    # Distribute reserve counts evenly across active slots (favoring slots with more available reserve faculty)
    res_per_slot = {s: min_res for s in active_slots}
    extra_res = total_res_quota - len(active_slots) * min_res
    res_pool_pids = [p["person_id"] for p in people if p["reserve_quota"] > 0]
    slots_by_res_avail = sorted(
        active_slots,
        key=lambda s: sum(1 for pid in res_pool_pids if (pid, s) in av_set),
        reverse=True,
    )
    i = 0
    while extra_res > 0:
        s = slots_by_res_avail[i % len(slots_by_res_avail)]
        if res_per_slot[s] < max_res:
            res_per_slot[s] += 1
            extra_res -= 1
        i += 1

    # Build regular positions (regular rooms + sick room if sick_counts == 1) and reserve positions
    reg_positions = []
    res_positions = []
    for s in active_slots:
        for rid in active_rooms_by_slot[s]:
            for _ in range(fac_per_reg):
                reg_positions.append(
                    {
                        "slot_id": s,
                        "room_id": rid,
                        "floor": room_meta[rid]["floor"],
                        "is_gf": room_meta[rid]["is_gf"],
                        "duty_type": "regular",
                    }
                )
        sick_is_gf = room_meta.get(reserve_base, {"is_gf": True})["is_gf"]
        sick_floor = room_meta.get(reserve_base, {"floor": gf_floor})["floor"]
        for _ in range(fac_per_sick):
            target = reg_positions if sick_counts == 1 else res_positions
            target.append(
                {
                    "slot_id": s,
                    "room_id": reserve_base,
                    "floor": sick_floor,
                    "is_gf": sick_is_gf,
                    "duty_type": "sick_room",
                }
            )
        for _ in range(res_per_slot[s]):
            res_positions.append(
                {
                    "slot_id": s,
                    "room_id": reserve_base,
                    "floor": sick_floor,
                    "is_gf": sick_is_gf,
                    "duty_type": "reserve",
                }
            )

    # Track per-person busy slots globally (no person does regular + reserve in same slot)
    person_slots: List[Set[str]] = [set() for _ in people]
    person_dates: List[Counter] = [Counter() for _ in people]

    def can_serve_reg(u: int, pos_idx: int) -> bool:
        p = people[u]
        pos = reg_positions[pos_idx]
        if (p["person_id"], pos["slot_id"]) not in av_set:
            return False
        if p["requires_ground_floor"] == 1 and not pos["is_gf"]:
            return False
        return True

    def can_serve_res(u: int, pos_idx: int) -> bool:
        p = people[u]
        pos = res_positions[pos_idx]
        if (p["person_id"], pos["slot_id"]) not in av_set:
            return False
        if p["requires_ground_floor"] == 1 and not pos["is_gf"]:
            return False
        return True

    # Helper for greedy assignment minimizing consecutive / same-day duties
    def greedy_fill(positions: List[dict], need: List[int], can_fn) -> List[int | None]:
        assigned: List[int | None] = [None] * len(positions)
        # Fill most constrained positions first (ground-floor / fewest eligible people)
        pos_order = sorted(
            range(len(positions)),
            key=lambda i: (sum(1 for u in range(len(people)) if need[u] > 0 and can_fn(u, i)), not positions[i]["is_gf"]),
        )
        for i in pos_order:
            s = positions[i]["slot_id"]
            s_idx = slot_idx_map[s]
            s_date = slot_date_map[s]
            cands = [
                u for u in range(len(people))
                if need[u] > 0 and s not in person_slots[u] and can_fn(u, i)
            ]
            if not cands:
                continue

            def cand_score(u: int) -> Tuple[int, int, float, int]:
                # Penalize adjacent slot and same-day duty; prioritize ground-floor staff for GF slots
                adj = 0
                for prev_s in person_slots[u]:
                    if abs(slot_idx_map[prev_s] - s_idx) == 1:
                        adj += 1
                same_d = person_dates[u][s_date]
                gf_bonus = 1 if (people[u]["requires_ground_floor"] == 1 and positions[i]["is_gf"]) else 0
                rem_avail = sum(1 for sid in active_slots if (people[u]["person_id"], sid) in av_set and sid not in person_slots[u])
                urgency = need[u] / max(1, rem_avail)
                return (-same_d, -adj, gf_bonus, urgency)

            best_u = max(cands, key=cand_score)
            assigned[i] = best_u
            need[best_u] -= 1
            person_slots[best_u].add(s)
            person_dates[best_u][s_date] += 1
        return assigned

    # Phase A: Assign regular + sick room duties
    reg_need = [p["regular_quota"] for p in people]
    reg_assigned = greedy_fill(reg_positions, reg_need, can_serve_reg)
    if any(a is None for a in reg_assigned):
        if not _bfs_repair_assignment(reg_positions, people, reg_assigned, person_slots, reg_need, can_serve_reg):
            return [], [
                "Faculty regular duty assignment infeasible: cannot meet all individual regular quotas "
                "under current availability and ground-floor constraints."
            ]

    # Rebuild person_dates after potential swaps
    person_dates = [Counter(slot_date_map[s] for s in person_slots[u]) for u in range(len(people))]

    # Phase B: Assign reserve duties
    res_need = [p["reserve_quota"] for p in people]
    res_assigned = greedy_fill(res_positions, res_need, can_serve_res)
    if any(a is None for a in res_assigned):
        if not _bfs_repair_assignment(res_positions, people, res_assigned, person_slots, res_need, can_serve_res):
            return [], [
                "Faculty reserve duty assignment infeasible: cannot meet all reserve quotas "
                "without double-booking faculty in the same slot."
            ]

    roster_rows = []
    for pos, u in list(zip(reg_positions, reg_assigned)) + list(zip(res_positions, res_assigned)):
        p = people[u]
        roster_rows.append(
            {
                "slot_id": pos["slot_id"],
                "room_id": pos["room_id"],
                "floor": pos["floor"],
                "person_id": p["person_id"],
                "designation": p["designation"],
                "department": p["department"],
                "requires_ground_floor": p["requires_ground_floor"],
                "duty_type": pos["duty_type"],
            }
        )
    return roster_rows, []


def assign_ta_duties(
    data: Dict[str, pd.DataFrame],
    policy: Dict[str, object],
    active_rooms_by_slot: Dict[str, List[str]],
) -> Tuple[List[dict], List[str]]:
    """
    Assign Teaching Assistants to active regular rooms respecting capacity ratio,
    ground-floor needs, availability, and max workload difference <= policy limit.
    """
    rooms = data["rooms"]
    pers = data["personnel"]
    pers_av = data["personnel_availability"]
    slots = data["slots"]

    gf_floor = int(policy["ground_floor_number"])
    max_diff = int(policy["ta_max_workload_difference"])
    ratio = max(1, int(policy["ta_students_per_assistant"]))
    ta_per_sick = int(policy["ta_per_sick_room"])
    reserve_base = str(policy["reserve_base"])

    slot_ids = slots["slot_id"].astype(str).tolist()
    slot_idx_map = {s: i for i, s in enumerate(slot_ids)}
    active_slots = [s for s in slot_ids if active_rooms_by_slot.get(s)]

    room_meta = {}
    for _, r in rooms.iterrows():
        rid = str(r["room_id"])
        is_sick = str(r["room_type"]).strip().lower() == "sick"
        req_tas = ta_per_sick if is_sick else math.ceil(int(r["exam_capacity"]) / ratio)
        room_meta[rid] = {
            "floor": int(r["floor"]),
            "is_gf": int(r["floor"]) == gf_floor and int(r["accessible"]) == 1,
            "required_tas": req_tas,
        }

    ta_df = pers[pers["designation"] == "Teaching Assistant"].copy()
    tas = [
        {
            "person_id": str(r["person_id"]),
            "designation": "Teaching Assistant",
            "department": str(r["department"]),
            "requires_ground_floor": int(r["requires_ground_floor"]),
        }
        for _, r in ta_df.iterrows()
    ]

    av_set = set(
        zip(
            pers_av[pers_av["available"] == 1]["person_id"].astype(str),
            pers_av[pers_av["available"] == 1]["slot_id"].astype(str),
        )
    )

    positions = []
    for s in active_slots:
        for rid in active_rooms_by_slot[s]:
            for _ in range(room_meta[rid]["required_tas"]):
                positions.append(
                    {
                        "slot_id": s,
                        "room_id": rid,
                        "floor": room_meta[rid]["floor"],
                        "is_gf": room_meta[rid]["is_gf"],
                    }
                )
        if ta_per_sick > 0 and reserve_base in room_meta:
            for _ in range(ta_per_sick):
                positions.append(
                    {
                        "slot_id": s,
                        "room_id": reserve_base,
                        "floor": room_meta[reserve_base]["floor"],
                        "is_gf": room_meta[reserve_base]["is_gf"],
                    }
                )

    if not positions:
        return [], []
    if not tas:
        return [], ["TA duties are required, but no Teaching Assistants exist."]

    total_duties = len(positions)
    n_tas = len(tas)
    low = total_duties // n_tas
    high = low + (1 if total_duties % n_tas else 0)
    if high - low > max_diff:
        return [], [f"Mathematical impossibility: {total_duties} duties across {n_tas} TAs cannot stay within difference {max_diff}."]

    # Target cap per TA: start with exact fair targets (extra = total_duties % n_tas get 'high', rest get 'low')
    # First assign ground-floor / tight-availability TAs cleanly
    person_slots: List[Set[str]] = [set() for _ in tas]
    ta_loads = [0] * n_tas

    # Try filling with target caps = high, then rebalance so everyone is in [low, high]
    def can_serve_ta(u: int, pos_idx: int) -> bool:
        t = tas[u]
        pos = positions[pos_idx]
        if (t["person_id"], pos["slot_id"]) not in av_set:
            return False
        if t["requires_ground_floor"] == 1 and not pos["is_gf"]:
            return False
        return True

    # Assign in order of constrained positions (GF first, then slot fewest available TAs)
    pos_order = sorted(
        range(total_duties),
        key=lambda i: (not positions[i]["is_gf"], sum(1 for u in range(n_tas) if can_serve_ta(u, i))),
    )
    pos_assigned: List[int | None] = [None] * total_duties

    for i in pos_order:
        s = positions[i]["slot_id"]
        s_idx = slot_idx_map[s]
        cands = [
            u for u in range(n_tas)
            if ta_loads[u] < high and s not in person_slots[u] and can_serve_ta(u, i)
        ]
        if not cands:
            continue
        # Min-load first; tie-break by ground-floor match, fewer adjacent duties, tighter availability
        best_u = min(
            cands,
            key=lambda u: (
                ta_loads[u],
                -(1 if (tas[u]["requires_ground_floor"] == 1 and positions[i]["is_gf"]) else 0),
                sum(1 for ps in person_slots[u] if abs(slot_idx_map[ps] - s_idx) == 1),
                sum(1 for sid in active_slots if (tas[u]["person_id"], sid) in av_set),
            ),
        )
        pos_assigned[i] = best_u
        ta_loads[best_u] += 1
        person_slots[best_u].add(s)

    # Repair any unassigned positions using BFS swap chain with cap = high
    if any(a is None for a in pos_assigned):
        ta_need = [high - ta_loads[u] for u in range(n_tas)]
        if not _bfs_repair_assignment(positions, tas, pos_assigned, person_slots, ta_need, can_serve_ta):
            return [], [
                "TA duty allocation infeasible: insufficient available TAs (or ground-floor TAs) "
                "to staff all active rooms without exceeding max workload."
            ]
        ta_loads = [len(person_slots[u]) for u in range(n_tas)]

    # Balance loads so min(ta_loads) >= low (i.e. max - min <= max_diff)
    # Use BFS swap chain starting from duties held by TAs with load > low, moving to TAs with load < low
    while max(ta_loads) - min(ta_loads) > max_diff:
        under_tas = {u for u in range(n_tas) if ta_loads[u] < low}
        over_tas = {u for u in range(n_tas) if ta_loads[u] > low}
        if not under_tas or not over_tas:
            break

        # BFS from positions owned by over_tas to reach any TA in under_tas
        parent_pos: Dict[int, int] = {}
        parent_per: Dict[int, int] = {}
        visited_per: Set[int] = set()
        visited_pos: Set[int] = set()
        queue = deque()

        for q in range(total_duties):
            if pos_assigned[q] in over_tas:
                visited_pos.add(q)
                queue.append(q)

        found_under = None
        while queue and found_under is None:
            cur_p = queue.popleft()
            cur_slot = positions[cur_p]["slot_id"]
            for u in range(n_tas):
                if u in visited_per or not can_serve_ta(u, cur_p) or cur_slot in person_slots[u]:
                    continue
                visited_per.add(u)
                parent_pos[u] = cur_p
                if u in under_tas:
                    found_under = u
                    break
                for q in range(total_duties):
                    if pos_assigned[q] == u and q not in visited_pos:
                        visited_pos.add(q)
                        parent_per[q] = u
                        queue.append(q)

        if found_under is None:
            return [], [
                f"TA workload fairness infeasible: cannot keep workload difference <= {max_diff} "
                f"(current range {min(ta_loads)}..{max(ta_loads)}) due to TA availability constraints."
            ]

        u = found_under
        while True:
            target_p = parent_pos[u]
            prev_u = pos_assigned[target_p]
            pos_assigned[target_p] = u
            person_slots[u].add(positions[target_p]["slot_id"])
            person_slots[prev_u].remove(positions[target_p]["slot_id"])
            if prev_u in over_tas:
                break
            u = prev_u
        ta_loads = [len(person_slots[u]) for u in range(n_tas)]

    roster_rows = []
    for pos, u in zip(positions, pos_assigned):
        t = tas[u]
        roster_rows.append(
            {
                "slot_id": pos["slot_id"],
                "room_id": pos["room_id"],
                "floor": pos["floor"],
                "person_id": t["person_id"],
                "designation": "Teaching Assistant",
                "department": t["department"],
                "requires_ground_floor": t["requires_ground_floor"],
                "duty_type": "ta",
            }
        )
    return roster_rows, []


# ---------------------------------------------------------------------------
# Independent Validator & Report Builder
# ---------------------------------------------------------------------------

def validate_schedule(
    data: Dict[str, pd.DataFrame],
    policy: Dict[str, object],
    exam_slot: Dict[str, str],
    seating_df: pd.DataFrame,
    duty_df: pd.DataFrame,
) -> Dict[str, object]:
    """Independently audit every mandatory constraint and compute optimization metrics."""
    students = data["students"]
    subjects = data["subjects"]
    regs = data["registrations"]
    rooms = data["rooms"]
    room_av = data["room_availability"]
    pers = data["personnel"]
    pers_av = data["personnel_availability"]
    slots = data["slots"]

    gf_floor = int(policy["ground_floor_number"])
    min_depts = int(policy["min_departments_per_regular_room"])
    fac_per_reg = int(policy["faculty_per_regular_room"])
    fac_per_sick = int(policy["faculty_per_sick_room"])
    sick_counts = int(policy["sick_room_duty_counts_as_regular"])
    min_res = int(policy["min_reserve_faculty_per_active_slot"])
    max_res = int(policy["max_reserve_faculty_per_active_slot"])
    max_ta_diff = int(policy["ta_max_workload_difference"])
    ratio = max(1, int(policy["ta_students_per_assistant"]))

    checks = []
    violations = []

    # 1. All registrations scheduled exactly once & no student clashes
    reg_pairs = set(zip(regs["student_id"].astype(str), regs["exam_id"].astype(str)))
    seated_pairs = list(zip(seating_df["student_id"].astype(str), seating_df["exam_id"].astype(str)))
    missing_regs = len(reg_pairs - set(seated_pairs))
    dup_regs = len(seated_pairs) - len(set(seated_pairs))
    stu_slot_dups = int(seating_df.duplicated(subset=["student_id", "slot_id"]).sum())
    c1_ok = (missing_regs == 0 and dup_regs == 0 and stu_slot_dups == 0)
    checks.append({
        "rule": "All registrations scheduled once & zero student clashes",
        "status": "PASS" if c1_ok else "FAIL",
        "detail": f"missing={missing_regs}, duplicates={dup_regs}, slot_clashes={stu_slot_dups}",
    })
    if not c1_ok:
        violations.append(f"Registration/clash check failed: missing={missing_regs}, dup={dup_regs}, clashes={stu_slot_dups}")

    # 2. Unique seat per room-slot & capacity / room availability respected
    seat_dups = int(seating_df.duplicated(subset=["slot_id", "room_id", "seat_id"]).sum())
    room_av_set = set(zip(room_av[room_av["available"] == 1]["room_id"].astype(str), room_av[room_av["available"] == 1]["slot_id"].astype(str)))
    room_cap_map = dict(zip(rooms["room_id"].astype(str), rooms["exam_capacity"].astype(int)))
    room_type_map = dict(zip(rooms["room_id"].astype(str), rooms["room_type"].astype(str)))
    room_gf_map = {
        str(r["room_id"]): (int(r["floor"]) == gf_floor and int(r["accessible"]) == 1)
        for _, r in rooms.iterrows()
    }

    bad_room_avail = 0
    over_cap = 0
    sick_used = 0
    under_depts = 0
    for (sid, rid), grp in seating_df.groupby(["slot_id", "room_id"]):
        if (rid, sid) not in room_av_set:
            bad_room_avail += 1
        if room_type_map.get(rid, "").lower() == "sick":
            sick_used += 1
        if len(grp) > room_cap_map.get(rid, 0):
            over_cap += 1
        if grp["department"].nunique() < min_depts:
            under_depts += 1

    c2_ok = (seat_dups == 0 and bad_room_avail == 0 and over_cap == 0 and sick_used == 0 and under_depts == 0)
    checks.append({
        "rule": "Room capacity, availability, sick-room exclusion & >=2 depts/room",
        "status": "PASS" if c2_ok else "FAIL",
        "detail": f"seat_dups={seat_dups}, unavail={bad_room_avail}, over_cap={over_cap}, sick_seated={sick_used}, under_depts={under_depts}",
    })
    if not c2_ok:
        violations.append("Room capacity/availability/department-mixing check failed.")

    # 3. Horizontal & vertical same-department adjacency check
    adj_violations = 0
    for (sid, rid), grp in seating_df.groupby(["slot_id", "room_id"]):
        pos_dept = {(int(r["row"]), int(r["column"])): str(r["department"]) for _, r in grp.iterrows()}
        for (rw, cl), d in pos_dept.items():
            if pos_dept.get((rw + 1, cl)) == d:
                adj_violations += 1
            if pos_dept.get((rw, cl + 1)) == d:
                adj_violations += 1
    c3_ok = adj_violations == 0
    checks.append({
        "rule": "No horizontal/vertical adjacent same-department students",
        "status": "PASS" if c3_ok else "FAIL",
        "detail": f"adjacent_conflicts={adj_violations}",
    })
    if not c3_ok:
        violations.append(f"Found {adj_violations} adjacent same-department seating pairs.")

    # 4. Accessibility (ground floor) for students, faculty & TAs
    gf_stu_bad = int(
        seating_df[
            (seating_df["requires_ground_floor"] == 1)
            & (~seating_df["room_id"].isin([r for r, ok in room_gf_map.items() if ok]))
        ].shape[0]
    )
    gf_staff_bad = int(
        duty_df[
            (duty_df["requires_ground_floor"] == 1)
            & (~duty_df["room_id"].isin([r for r, ok in room_gf_map.items() if ok]))
        ].shape[0]
    )
    c4_ok = (gf_stu_bad == 0 and gf_staff_bad == 0)
    checks.append({
        "rule": "Ground-floor accessibility for PwD students and personnel",
        "status": "PASS" if c4_ok else "FAIL",
        "detail": f"student_violations={gf_stu_bad}, staff_violations={gf_staff_bad}",
    })
    if not c4_ok:
        violations.append("Ground-floor accessibility check failed.")

    # 5. Personnel availability & no simultaneous duties
    pav_set = set(zip(pers_av[pers_av["available"] == 1]["person_id"].astype(str), pers_av[pers_av["available"] == 1]["slot_id"].astype(str)))
    staff_unavail = sum(1 for _, r in duty_df.iterrows() if (str(r["person_id"]), str(r["slot_id"])) not in pav_set)
    staff_sim = int(duty_df.duplicated(subset=["person_id", "slot_id"]).sum())
    c5_ok = (staff_unavail == 0 and staff_sim == 0)
    checks.append({
        "rule": "Personnel availability & max 1 duty per person per slot",
        "status": "PASS" if c5_ok else "FAIL",
        "detail": f"unavailable_assignments={staff_unavail}, simultaneous={staff_sim}",
    })
    if not c5_ok:
        violations.append("Personnel availability or simultaneous-duty check failed.")

    # 6. Exact faculty quotas, room staffing, sick room & reserve coverage
    active_slots = sorted(seating_df["slot_id"].astype(str).unique().tolist())
    inactive_duties = int(duty_df[~duty_df["slot_id"].isin(active_slots)].shape[0])

    fac = pers[pers["designation"] != "Teaching Assistant"]
    reg_types = ["regular", "sick_room"] if sick_counts == 1 else ["regular"]
    fac_reg_cnt = duty_df[duty_df["duty_type"].isin(reg_types)].groupby("person_id").size().to_dict()
    fac_res_cnt = duty_df[duty_df["duty_type"] == "reserve"].groupby("person_id").size().to_dict()
    quota_mismatches = 0
    for _, f in fac.iterrows():
        pid = str(f["person_id"])
        exp_reg = int(f["regular_quota"]) if pd.notna(f["regular_quota"]) else 0
        exp_res = int(f["reserve_quota"]) if pd.notna(f["reserve_quota"]) else 0
        if fac_reg_cnt.get(pid, 0) != exp_reg or fac_res_cnt.get(pid, 0) != exp_res:
            quota_mismatches += 1

    room_staff_bad = 0
    for s in active_slots:
        active_r = seating_df[seating_df["slot_id"] == s]["room_id"].unique().tolist()
        for rid in active_r:
            f_cnt = len(duty_df[(duty_df["slot_id"] == s) & (duty_df["room_id"] == rid) & (duty_df["duty_type"] == "regular")])
            t_cnt = len(duty_df[(duty_df["slot_id"] == s) & (duty_df["room_id"] == rid) & (duty_df["duty_type"] == "ta")])
            exp_t = math.ceil(room_cap_map[rid] / ratio)
            if f_cnt != fac_per_reg or t_cnt != exp_t:
                room_staff_bad += 1
        sick_cnt = len(duty_df[(duty_df["slot_id"] == s) & (duty_df["duty_type"] == "sick_room")])
        res_cnt = len(duty_df[(duty_df["slot_id"] == s) & (duty_df["duty_type"] == "reserve")])
        if sick_cnt != fac_per_sick or not (min_res <= res_cnt <= max_res):
            room_staff_bad += 1

    c6_ok = (quota_mismatches == 0 and room_staff_bad == 0 and inactive_duties == 0)
    checks.append({
        "rule": "Exact faculty quotas, sick-room, reserve (1-3) & TA room staffing",
        "status": "PASS" if c6_ok else "FAIL",
        "detail": f"quota_mismatches={quota_mismatches}, slot_room_mismatches={room_staff_bad}, inactive_duties={inactive_duties}",
    })
    if not c6_ok:
        violations.append("Faculty quota or room/sick/reserve staffing check failed.")

    # 7. TA workload fairness
    tas = pers[pers["designation"] == "Teaching Assistant"]["person_id"].astype(str).tolist()
    ta_cnts = duty_df[duty_df["duty_type"] == "ta"].groupby("person_id").size().to_dict()
    ta_loads = [ta_cnts.get(t, 0) for t in tas]
    ta_min = min(ta_loads) if ta_loads else 0
    ta_max = max(ta_loads) if ta_loads else 0
    ta_diff = ta_max - ta_min
    c7_ok = ta_diff <= max_ta_diff
    checks.append({
        "rule": f"TA workload fairness (max - min <= {max_ta_diff})",
        "status": "PASS" if c7_ok else "FAIL",
        "detail": f"min={ta_min}, max={ta_max}, diff={ta_diff}",
    })
    if not c7_ok:
        violations.append(f"TA workload difference {ta_diff} exceeds {max_ta_diff}.")

    # Optimization metrics
    slot_ids = slots["slot_id"].astype(str).tolist()
    slot_idx_map = {s: i for i, s in enumerate(slot_ids)}
    slot_date_map = dict(zip(slots["slot_id"].astype(str), slots["date"].astype(str)))

    # Student preparation gaps
    stu_slots: Dict[str, List[int]] = defaultdict(list)
    stu_dates: Dict[str, List[str]] = defaultdict(list)
    for _, r in seating_df.iterrows():
        s = str(r["slot_id"])
        st = str(r["student_id"])
        stu_slots[st].append(slot_idx_map[s])
        stu_dates[st].append(slot_date_map[s])

    min_gaps = []
    avg_gaps = []
    same_day_pairs = 0
    for st, idxs in stu_slots.items():
        idxs_s = sorted(idxs)
        if len(idxs_s) >= 2:
            diffs = [idxs_s[i + 1] - idxs_s[i] for i in range(len(idxs_s) - 1)]
            min_gaps.append(min(diffs))
            avg_gaps.append(sum(diffs) / len(diffs))
        dc = Counter(stu_dates[st])
        same_day_pairs += sum(v - 1 for v in dc.values() if v > 1)

    # Room occupancy
    room_occs = []
    for (sid, rid), grp in seating_df.groupby(["slot_id", "room_id"]):
        room_occs.append(100.0 * len(grp) / max(1, room_cap_map[rid]))

    # Faculty consecutive / same-day duties
    fac_ids = set(fac["person_id"].astype(str))
    fac_consec = 0
    fac_same_day = 0
    for pid, grp in duty_df[duty_df["person_id"].isin(fac_ids)].groupby("person_id"):
        idxs = sorted(slot_idx_map[str(s)] for s in grp["slot_id"])
        fac_consec += sum(1 for i in range(len(idxs) - 1) if idxs[i + 1] - idxs[i] == 1)
        dc = Counter(slot_date_map[str(s)] for s in grp["slot_id"])
        fac_same_day += sum(v - 1 for v in dc.values() if v > 1)

    metrics = {
        "active_slots": len(active_slots),
        "total_slots": len(slot_ids),
        "active_regular_rooms": int(seating_df[["slot_id", "room_id"]].drop_duplicates().shape[0]),
        "avg_occupancy_pct": round(sum(room_occs) / max(1, len(room_occs)), 1),
        "min_prep_gap_slots": int(min(min_gaps)) if min_gaps else 0,
        "avg_prep_gap_slots": round(sum(avg_gaps) / max(1, len(avg_gaps)), 2),
        "same_day_student_exams": int(same_day_pairs),
        "faculty_consecutive_duties": int(fac_consec),
        "faculty_same_day_duties": int(fac_same_day),
        "ta_min_load": int(ta_min),
        "ta_max_load": int(ta_max),
        "ta_load_diff": int(ta_diff),
    }

    return {
        "feasible": len(violations) == 0,
        "violations": violations,
        "checks": checks,
        "metrics": metrics,
    }


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------

def solve_all(data: Dict[str, pd.DataFrame]) -> Dict[str, object]:
    """Run preflight diagnostics, 4-stage scheduling, and independent validation."""
    t0 = time.perf_counter()
    policy = parse_policy(data["policy"])

    pre_errors = preflight_diagnostics(data, policy)
    if pre_errors:
        return {
            "feasible": False,
            "errors": pre_errors,
            "checks": [],
            "metrics": {"solve_time_ms": round((time.perf_counter() - t0) * 1000, 1)},
        }

    exam_slot, errs1 = assign_exam_slots(data, policy)
    if errs1:
        return {
            "feasible": False,
            "errors": errs1,
            "checks": [],
            "metrics": {"solve_time_ms": round((time.perf_counter() - t0) * 1000, 1)},
        }

    active_rooms_by_slot, seating_rows, errs2 = assign_rooms_and_seats(data, policy, exam_slot)
    if errs2:
        return {
            "feasible": False,
            "errors": errs2,
            "checks": [],
            "metrics": {"solve_time_ms": round((time.perf_counter() - t0) * 1000, 1)},
        }

    fac_roster, errs3 = assign_faculty_duties(data, policy, active_rooms_by_slot)
    if errs3:
        return {
            "feasible": False,
            "errors": errs3,
            "checks": [],
            "metrics": {"solve_time_ms": round((time.perf_counter() - t0) * 1000, 1)},
        }

    ta_roster, errs4 = assign_ta_duties(data, policy, active_rooms_by_slot)
    if errs4:
        return {
            "feasible": False,
            "errors": errs4,
            "checks": [],
            "metrics": {"solve_time_ms": round((time.perf_counter() - t0) * 1000, 1)},
        }

    slots_df = data["slots"].copy()
    slots_meta = slots_df.set_index("slot_id").to_dict("index")
    subjects_df = data["subjects"].copy()
    rooms_df = data["rooms"].copy()
    room_meta = rooms_df.set_index("room_id").to_dict("index")

    seating_df = pd.DataFrame(seating_rows)
    seating_df["date"] = seating_df["slot_id"].map(lambda s: slots_meta[s]["date"])
    seating_df["start_time"] = seating_df["slot_id"].map(lambda s: slots_meta[s]["start_time"])
    seating_df["end_time"] = seating_df["slot_id"].map(lambda s: slots_meta[s]["end_time"])
    seating_df = seating_df[
        [
            "slot_id", "date", "start_time", "end_time",
            "room_id", "seat_id", "row", "column",
            "student_id", "department", "semester", "requires_ground_floor",
            "exam_id", "subject_name",
        ]
    ].sort_values(["slot_id", "room_id", "row", "column"]).reset_index(drop=True)

    duty_df = pd.DataFrame(fac_roster + ta_roster)
    duty_df["date"] = duty_df["slot_id"].map(lambda s: slots_meta[s]["date"])
    duty_df["start_time"] = duty_df["slot_id"].map(lambda s: slots_meta[s]["start_time"])
    duty_df["end_time"] = duty_df["slot_id"].map(lambda s: slots_meta[s]["end_time"])
    duty_df = duty_df[
        [
            "slot_id", "date", "start_time", "end_time",
            "room_id", "floor", "person_id", "designation", "department",
            "requires_ground_floor", "duty_type",
        ]
    ].sort_values(["slot_id", "duty_type", "room_id", "person_id"]).reset_index(drop=True)

    # Build Exam Timetable DataFrame
    exam_rooms = (
        seating_df.groupby("exam_id")["room_id"]
        .apply(lambda x: ", ".join(sorted(x.unique())))
        .to_dict()
    )
    exam_cnt = seating_df.groupby("exam_id")["student_id"].count().to_dict()
    exam_gf_cnt = seating_df.groupby("exam_id")["requires_ground_floor"].sum().to_dict()

    timetable_rows = []
    for _, sb in subjects_df.iterrows():
        eid = str(sb["exam_id"])
        sid = exam_slot[eid]
        sm = slots_meta[sid]
        timetable_rows.append(
            {
                "slot_id": sid,
                "date": sm["date"],
                "start_time": sm["start_time"],
                "end_time": sm["end_time"],
                "exam_id": eid,
                "subject_name": sb["subject_name"],
                "department": sb["department"],
                "semester": int(sb["semester"]),
                "duration_minutes": int(sb["duration_minutes"]),
                "student_count": int(exam_cnt.get(eid, 0)),
                "ground_floor_students": int(exam_gf_cnt.get(eid, 0)),
                "rooms": exam_rooms.get(eid, ""),
            }
        )
    timetable_df = pd.DataFrame(timetable_rows).sort_values(
        ["slot_id", "department", "semester", "exam_id"]
    ).reset_index(drop=True)

    # Build Classroom Allocation DataFrame
    alloc_rows = []
    for (sid, rid), grp in seating_df.groupby(["slot_id", "room_id"]):
        sm = slots_meta[sid]
        rm = room_meta[rid]
        cap = int(rm["exam_capacity"])
        cnt = len(grp)
        alloc_rows.append(
            {
                "slot_id": sid,
                "date": sm["date"],
                "start_time": sm["start_time"],
                "end_time": sm["end_time"],
                "room_id": rid,
                "floor": int(rm["floor"]),
                "accessible": int(rm["accessible"]),
                "capacity": cap,
                "assigned_students": cnt,
                "occupancy_pct": round(100.0 * cnt / max(1, cap), 1),
                "dept_count": int(grp["department"].nunique()),
                "departments_present": ", ".join(sorted(grp["department"].unique())),
                "courses": ", ".join(sorted(grp["exam_id"].unique())),
            }
        )
    allocation_df = pd.DataFrame(alloc_rows).sort_values(["slot_id", "room_id"]).reset_index(drop=True)

    val = validate_schedule(data, policy, exam_slot, seating_df, duty_df)
    val["metrics"]["solve_time_ms"] = round((time.perf_counter() - t0) * 1000, 1)

    return {
        "feasible": val["feasible"],
        "errors": val["violations"],
        "checks": val["checks"],
        "metrics": val["metrics"],
        "timetable": timetable_df,
        "classroom_allocation": allocation_df,
        "seating_plan": seating_df,
        "duty_roster": duty_df,
    }
