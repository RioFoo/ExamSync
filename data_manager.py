"""
Simple data loader and calendar/availability rebuilder for ExamSync.
Reads CSV files into plain pandas DataFrames and rebuilds slots/availability
when institutional policies, exam dates, or unavailability records change.
"""

from __future__ import annotations

import datetime as dt
import math
import os
from typing import Dict, List, Tuple

import pandas as pd

DATASET_FILES = [
    "departments",
    "cohorts",
    "students",
    "subjects",
    "registrations",
    "rooms",
    "seats",
    "exam_days",
    "slots",
    "room_availability",
    "personnel",
    "personnel_unavailability",
    "personnel_availability",
    "policy",
]

DEFAULT_POLICY = {
    "exam_start_date": "2027-01-11",
    "exam_calendar_days": 14,
    "allowed_weekdays": "Monday-Friday",
    "slots_per_day": 2,
    "faculty_per_regular_room": 1,
    "ta_students_per_assistant": 20,
    "min_departments_per_regular_room": 2,
    "adjacency": "horizontal_and_vertical",
    "ta_max_workload_difference": 1,
    "min_reserve_faculty_per_active_slot": 1,
    "max_reserve_faculty_per_active_slot": 3,
    "faculty_per_sick_room": 1,
    "ta_per_sick_room": 0,
    "sick_room_duty_counts_as_regular": 1,
    "reserve_base": "SICK",
    "ground_floor_number": 0,
}

WEEKDAY_NAMES = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]


def parse_policy(policy_df: pd.DataFrame) -> Dict[str, object]:
    """Convert parameter/value policy DataFrame into a typed dictionary."""
    policy = dict(DEFAULT_POLICY)
    for _, row in policy_df.iterrows():
        key = str(row["parameter"]).strip()
        val = row["value"]
        if key in policy and isinstance(policy[key], int):
            policy[key] = int(float(val))
        else:
            policy[key] = str(val).strip()
    return policy


def policy_to_df(policy: Dict[str, object]) -> pd.DataFrame:
    """Convert typed policy dictionary back into a parameter/value DataFrame."""
    return pd.DataFrame(
        [{"parameter": k, "value": v} for k, v in policy.items()]
    )


def load_dataset(folder_path: str) -> Dict[str, pd.DataFrame]:
    """Load all dataset CSVs from a folder into a dict of DataFrames."""
    data: Dict[str, pd.DataFrame] = {}
    for name in DATASET_FILES:
        path = os.path.join(folder_path, f"{name}.csv")
        if os.path.exists(path):
            data[name] = pd.read_csv(path)
        else:
            data[name] = pd.DataFrame()
    return normalize_dataset(data)


def normalize_dataset(data: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """Ensure consistent types and derived columns across all DataFrames."""
    out = {k: v.copy() for k, v in data.items()}

    if not out["policy"].empty:
        policy = parse_policy(out["policy"])
    else:
        policy = dict(DEFAULT_POLICY)
        out["policy"] = policy_to_df(policy)

    if not out["students"].empty:
        out["students"]["semester"] = out["students"]["semester"].astype(int)
        out["students"]["requires_ground_floor"] = (
            out["students"]["requires_ground_floor"].fillna(0).astype(int)
        )

    if not out["subjects"].empty:
        out["subjects"]["semester"] = out["subjects"]["semester"].astype(int)
        out["subjects"]["duration_minutes"] = (
            out["subjects"]["duration_minutes"].fillna(180).astype(int)
        )

    if not out["rooms"].empty:
        ratio = max(1, int(policy["ta_students_per_assistant"]))
        sick_tas = int(policy["ta_per_sick_room"])
        out["rooms"]["floor"] = out["rooms"]["floor"].astype(int)
        out["rooms"]["exam_capacity"] = out["rooms"]["exam_capacity"].astype(int)
        out["rooms"]["rows"] = out["rooms"]["rows"].astype(int)
        out["rooms"]["columns"] = out["rooms"]["columns"].astype(int)
        out["rooms"]["accessible"] = out["rooms"]["accessible"].astype(int)
        out["rooms"]["required_tas"] = out["rooms"].apply(
            lambda r: sick_tas
            if str(r["room_type"]).strip().lower() == "sick"
            else math.ceil(int(r["exam_capacity"]) / ratio),
            axis=1,
        )

    if not out["personnel"].empty:
        out["personnel"]["requires_ground_floor"] = (
            out["personnel"]["requires_ground_floor"].fillna(0).astype(int)
        )
        out["personnel"]["reserve_quota"] = (
            out["personnel"]["reserve_quota"].fillna(0).astype(int)
        )

    return out


def parse_allowed_weekdays(spec: str) -> set[int]:
    """Parse specs like 'Monday-Friday' or 'Monday,Wednesday,Friday' into weekday ints (0=Mon)."""
    spec = spec.strip()
    if "-" in spec and "," not in spec:
        parts = [p.strip() for p in spec.split("-", 1)]
        if parts[0] in WEEKDAY_NAMES and parts[1] in WEEKDAY_NAMES:
            s_idx = WEEKDAY_NAMES.index(parts[0])
            e_idx = WEEKDAY_NAMES.index(parts[1])
            if s_idx <= e_idx:
                return set(range(s_idx, e_idx + 1))
            return set(range(s_idx, 7)) | set(range(0, e_idx + 1))
    tokens = [t.strip() for t in spec.split(",") if t.strip() in WEEKDAY_NAMES]
    if tokens:
        return {WEEKDAY_NAMES.index(t) for t in tokens}
    return {0, 1, 2, 3, 4}


def rebuild_seats_for_rooms(rooms_df: pd.DataFrame, existing_seats: pd.DataFrame) -> pd.DataFrame:
    """Ensure every room has row x column seats matching its rows/columns counts."""
    rows_out = []
    for _, room in rooms_df.iterrows():
        rid = str(room["room_id"])
        n_rows = int(room["rows"])
        n_cols = int(room["columns"])
        for r in range(1, n_rows + 1):
            for c in range(1, n_cols + 1):
                rows_out.append(
                    {"room_id": rid, "seat_id": f"{r}-{c}", "row": r, "column": c}
                )
    if not rows_out and not existing_seats.empty:
        return existing_seats
    return pd.DataFrame(rows_out)


def rebuild_window_and_availability(
    data: Dict[str, pd.DataFrame],
    holidays: List[str] | None = None,
    preserve_room_unavailability: bool = True,
) -> Dict[str, pd.DataFrame]:
    """
    Rebuild exam_days, slots, personnel_availability, and room_availability
    after changes to exam window policy, holidays, rooms, or personnel unavailability.
    """
    out = {k: v.copy() for k, v in data.items()}
    policy = parse_policy(out["policy"])

    start_date = dt.date.fromisoformat(str(policy["exam_start_date"]))
    total_days = max(1, int(policy["exam_calendar_days"]))
    allowed_wd = parse_allowed_weekdays(str(policy["allowed_weekdays"]))
    slots_per_day = max(1, int(policy["slots_per_day"]))
    holiday_set = set(holidays or [])

    # Preserve existing non-working overrides if holidays not explicitly passed
    if holidays is None and not out["exam_days"].empty:
        existing_off = out["exam_days"][out["exam_days"]["is_exam_day"] == 0]
        for d_str in existing_off["date"].astype(str):
            d_obj = dt.date.fromisoformat(d_str)
            if d_obj.weekday() in allowed_wd:
                holiday_set.add(d_str)

    exam_day_rows = []
    slot_rows = []
    default_times = [
        ("09:00", "12:00", "morning"),
        ("14:00", "17:00", "afternoon"),
        ("18:00", "21:00", "evening"),
    ]

    slot_counter = 1
    for offset in range(total_days):
        cur_date = start_date + dt.timedelta(days=offset)
        d_str = cur_date.isoformat()
        is_exam = 1 if (cur_date.weekday() in allowed_wd and d_str not in holiday_set) else 0
        exam_day_rows.append({"date": d_str, "is_exam_day": is_exam})
        if is_exam == 1:
            for s_idx in range(slots_per_day):
                if s_idx < len(default_times):
                    st_t, en_t, _ = default_times[s_idx]
                else:
                    st_h = 9 + s_idx * 4
                    st_t, en_t = f"{st_h:02d}:00", f"{st_h + 3:02d}:00"
                slot_rows.append(
                    {
                        "slot_id": f"T{slot_counter:02d}",
                        "date": d_str,
                        "start_time": st_t,
                        "end_time": en_t,
                    }
                )
                slot_counter += 1

    out["exam_days"] = pd.DataFrame(exam_day_rows)
    out["slots"] = pd.DataFrame(slot_rows)

    # Rebuild room availability (preserving known unavailable room-slots if requested)
    old_room_unavail = set()
    if preserve_room_unavailability and not out["room_availability"].empty:
        unav = out["room_availability"][out["room_availability"]["available"] == 0]
        old_room_unavail = set(zip(unav["room_id"].astype(str), unav["slot_id"].astype(str)))

    room_ids = out["rooms"]["room_id"].astype(str).tolist()
    slot_ids = out["slots"]["slot_id"].astype(str).tolist()
    room_av_rows = []
    for rid in room_ids:
        for sid in slot_ids:
            avail = 0 if (rid, sid) in old_room_unavail else 1
            room_av_rows.append({"room_id": rid, "slot_id": sid, "available": avail})
    out["room_availability"] = pd.DataFrame(room_av_rows)

    # Rebuild personnel availability from personnel_unavailability periods
    unav_df = out["personnel_unavailability"]
    unav_by_person: Dict[str, List[Tuple[str, str, str]]] = {}
    if not unav_df.empty:
        for _, r in unav_df.iterrows():
            pid = str(r["person_id"]).strip()
            unav_by_person.setdefault(pid, []).append(
                (str(r["start_date"]).strip(), str(r["end_date"]).strip(), str(r["scope"]).strip().lower())
            )

    pers_av_rows = []
    slot_meta = out["slots"].to_dict("records")
    for pid in out["personnel"]["person_id"].astype(str):
        periods = unav_by_person.get(pid, [])
        for s in slot_meta:
            sid = s["slot_id"]
            s_date = s["date"]
            # Determine slot scope (morning < 12:00 start, afternoon >= 12:00)
            hour = int(str(s["start_time"]).split(":")[0])
            slot_scope = "morning" if hour < 12 else "afternoon"
            avail = 1
            for st_d, en_d, sc in periods:
                if st_d <= s_date <= en_d:
                    if sc == "full_day" or sc == slot_scope:
                        avail = 0
                        break
            pers_av_rows.append({"person_id": pid, "slot_id": sid, "available": avail})
    out["personnel_availability"] = pd.DataFrame(pers_av_rows)

    # Also keep cohorts & departments summary synced if students changed
    if not out["students"].empty:
        out["departments"] = (
            out["students"].groupby("department", as_index=False)
            .agg(student_count=("student_id", "count"))
        )
        out["cohorts"] = (
            out["students"].groupby(["department", "semester"], as_index=False)
            .agg(student_count=("student_id", "count"))
        )

    return normalize_dataset(out)
