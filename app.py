"""
ExamSync — Simple, Interactive Examination Scheduling App
Run with: streamlit run app.py
"""

from __future__ import annotations

import io
import json
import os
import zipfile

import pandas as pd
import streamlit as st

from data_manager import (
    DATASET_FILES,
    load_dataset,
    normalize_dataset,
    parse_policy,
    policy_to_df,
    rebuild_seats_for_rooms,
    rebuild_window_and_availability,
)
from scheduler import solve_all

st.set_page_config(page_title="ExamSync", page_icon="📅", layout="wide")

DEFAULT_DIR = os.path.join(os.path.dirname(__file__), "Exam_Hackathon_Dataset_V4")
COLORS = ["#dbeafe", "#dcfce7", "#fef3c7", "#fce7f3", "#ede9fe", "#ffedd5", "#cffafe", "#fae8ff"]


def build_excel(res: dict) -> bytes:
    """Package all schedule outputs into a single multi-sheet Excel workbook."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="xlsxwriter") as writer:
        pd.DataFrame(res["checks"]).to_excel(writer, sheet_name="Validation_Report", index=False)
        pd.DataFrame([res["metrics"]]).to_excel(writer, sheet_name="Metrics", index=False)
        res["timetable"].to_excel(writer, sheet_name="Exam_Timetable", index=False)
        res["classroom_allocation"].to_excel(writer, sheet_name="Classroom_Allocation", index=False)
        res["seating_plan"].to_excel(writer, sheet_name="Seating_Plan", index=False)
        duty = res["duty_roster"]
        duty[duty["duty_type"] != "ta"].to_excel(writer, sheet_name="Faculty_Roster", index=False)
        duty[duty["duty_type"] == "ta"].to_excel(writer, sheet_name="TA_Roster", index=False)
    return buf.getvalue()


def build_zip(res: dict) -> bytes:
    """Package all schedule outputs as CSVs and JSON inside a ZIP archive."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("exam_schedule.csv", res["timetable"].to_csv(index=False))
        zf.writestr("daywise_course_timetable.csv", res["timetable"].to_csv(index=False))
        zf.writestr("classroom_allocation.csv", res["classroom_allocation"].to_csv(index=False))
        zf.writestr("seating_plan.csv", res["seating_plan"].to_csv(index=False))
        zf.writestr("duty_roster.csv", res["duty_roster"].to_csv(index=False))
        report = {k: res[k] for k in ("feasible", "errors", "checks", "metrics")}
        zf.writestr("validation_report.json", json.dumps(report, indent=2))
    return buf.getvalue()


def seat_grid_html(room_df: pd.DataFrame, n_rows: int, n_cols: int) -> str:
    """Render a color-coded HTML seating map for one room and slot."""
    depts = sorted(room_df["department"].unique())
    cmap = {d: COLORS[i % len(COLORS)] for i, d in enumerate(depts)}
    seats = {(int(r["row"]), int(r["column"])): r for _, r in room_df.iterrows()}

    badges = " ".join(
        f"<span style='padding:3px 10px;margin:2px 6px 8px 0;border-radius:6px;display:inline-block;"
        f"background:{cmap[d]};border:1px solid #94a3b8;font-size:12px;font-weight:600;color:#0f172a'>{d}</span>"
        for d in depts
    )
    rows_html = ["<table style='border-collapse:separate;border-spacing:6px;width:100%'>"]
    for r in range(1, n_rows + 1):
        rows_html.append("<tr>")
        for c in range(1, n_cols + 1):
            st_row = seats.get((r, c))
            if st_row is None:
                rows_html.append(
                    f"<td style='border:1px dashed #cbd5e1;border-radius:6px;padding:6px;"
                    f"text-align:center;color:#94a3b8;font-size:11px'>{r}-{c}<br><i>Empty</i></td>"
                )
            else:
                pwd = " ♿" if int(st_row["requires_ground_floor"]) == 1 else ""
                rows_html.append(
                    f"<td style='background:{cmap[st_row['department']]};border:1px solid #64748b;"
                    f"border-radius:6px;padding:6px;text-align:center;color:#0f172a;font-size:11px'>"
                    f"<b>{st_row['student_id']}</b>{pwd}<br>{st_row['department']} S{st_row['semester']} · {st_row['exam_id']}"
                    f"<br><span style='color:#475569;font-size:10px'>Seat {r}-{c}</span></td>"
                )
        rows_html.append("</tr>")
    rows_html.append("</table>")
    return f"<div>{badges}{''.join(rows_html)}</div>"


def run_solver() -> None:
    """Solve with current session data and cache export files."""
    res = solve_all(st.session_state.data)
    if res["feasible"]:
        res["excel_bytes"] = build_excel(res)
        res["zip_bytes"] = build_zip(res)
    st.session_state.result = res


# ---------------------------------------------------------------------------
# 1. Load Initial Data & Auto-Solve
# ---------------------------------------------------------------------------

if "data" not in st.session_state:
    st.session_state.data = (
        load_dataset(DEFAULT_DIR)
        if os.path.isdir(DEFAULT_DIR)
        else normalize_dataset({k: pd.DataFrame() for k in DATASET_FILES})
    )
if "result" not in st.session_state:
    run_solver()

data = st.session_state.data
res = st.session_state.result

# ---------------------------------------------------------------------------
# 2. Simple Sidebar: Give Data -> Generate -> Download
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("📅 ExamSync")
    st.caption("Upload or edit data -> Get full schedule & exports")

    st.subheader("1. Give Data")
    if st.button("🔄 Use Sample Dataset (V4)", width="stretch"):
        st.session_state.data = load_dataset(DEFAULT_DIR)
        run_solver()
        st.rerun()

    files = st.file_uploader("Or upload CSV files", type=["csv"], accept_multiple_files=True)
    if files and st.button("📥 Load Uploaded CSVs & Solve", width="stretch"):
        updated = dict(data)
        loaded = []
        for f in files:
            key = os.path.splitext(f.name)[0].lower()
            if key in DATASET_FILES:
                updated[key] = pd.read_csv(f)
                loaded.append(key)
        if loaded:
            st.session_state.data = normalize_dataset(updated)
            run_solver()
            st.success(f"Loaded: {', '.join(loaded)}")
            st.rerun()
        st.warning("Filenames must match dataset names (e.g. rooms.csv, students.csv).")

    st.divider()
    st.subheader("2. Generate & Export")
    if st.button("⚡ Generate / Regenerate", type="primary", width="stretch"):
        run_solver()
        st.rerun()

    if res and res["feasible"]:
        st.download_button(
            "📊 Download Excel (.xlsx)",
            data=res["excel_bytes"],
            file_name="ExamSync_Schedule_Report.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
        )
        st.download_button(
            "📦 Download CSVs + JSON (.zip)",
            data=res["zip_bytes"],
            file_name="ExamSync_Outputs.zip",
            mime="application/zip",
            width="stretch",
        )

# ---------------------------------------------------------------------------
# 3. Main Output Tabs
# ---------------------------------------------------------------------------

st.header("ExamSync — Examination Schedule, Seating & Duty Roster")

tab_home, tab_tt, tab_rooms, tab_staff, tab_edit = st.tabs([
    "📊 Overview & Checks",
    "🗓️ Exam Timetable",
    "🏫 Rooms & Seating Map",
    "👩‍🏫 Faculty & TA Roster",
    "✏️ Edit Data & Rules",
])

# --- Tab 1: Overview & Checks ---
with tab_home:
    if not res["feasible"]:
        st.error("❌ Cannot create a valid schedule with the current inputs:")
        for err in res["errors"]:
            st.warning(f"• {err}")
        st.info("Open **Edit Data & Rules** to adjust dates, rooms, or staff quotas, then click Save & Regenerate.")
    else:
        m = res["metrics"]
        st.success(f"✅ Valid, Conflict-Free Schedule Ready ({m['solve_time_ms']} ms)")

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Active Slots", f"{m['active_slots']} / {m['total_slots']}")
        c2.metric("Active Rooms", m["active_regular_rooms"])
        c3.metric("Avg Occupancy", f"{m['avg_occupancy_pct']}%")
        c4.metric("Prep Gap (Min / Avg)", f"{m['min_prep_gap_slots']} / {m['avg_prep_gap_slots']}")
        c5.metric("TA Load", f"{m['ta_min_load']}–{m['ta_max_load']} (diff {m['ta_load_diff']})")

        st.subheader("All 7 Mandatory Rule Checks")
        st.dataframe(pd.DataFrame(res["checks"]), width="stretch", hide_index=True)

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Students per Slot")
            st.bar_chart(res["seating_plan"].groupby("slot_id")["student_id"].count())
        with col2:
            st.subheader("TA Duties per Person")
            ta_df = res["duty_roster"][res["duty_roster"]["duty_type"] == "ta"]
            st.bar_chart(ta_df.groupby("person_id").size())

# --- Tab 2: Exam Timetable ---
with tab_tt:
    if res["feasible"]:
        tt = res["timetable"]
        f1, f2, f3, f4 = st.columns(4)
        d_f = f1.selectbox("Date", ["All"] + sorted(tt["date"].unique()))
        s_f = f2.selectbox("Slot", ["All"] + sorted(tt["slot_id"].unique()))
        dept_f = f3.selectbox("Department", ["All"] + sorted(tt["department"].unique()))
        q_f = f4.text_input("Search Course")

        view = tt.copy()
        if d_f != "All":
            view = view[view["date"] == d_f]
        if s_f != "All":
            view = view[view["slot_id"] == s_f]
        if dept_f != "All":
            view = view[view["department"] == dept_f]
        if q_f:
            view = view[view["exam_id"].str.contains(q_f, case=False, na=False)]
        st.dataframe(view, width="stretch", hide_index=True)
    else:
        st.warning("Fix the resource shortage in Overview first.")

# --- Tab 3: Rooms & Visual Seating ---
with tab_rooms:
    if res["feasible"]:
        alloc, seat_df = res["classroom_allocation"], res["seating_plan"]
        st.subheader("Room Allocation")
        r_slot = st.selectbox("Filter Slot", ["All"] + sorted(alloc["slot_id"].unique()), key="r_slot")
        st.dataframe(alloc if r_slot == "All" else alloc[alloc["slot_id"] == r_slot], width="stretch", hide_index=True)

        st.divider()
        st.subheader("Visual Chessboard Seating Grid (No Same-Dept Neighbors)")
        g1, g2 = st.columns(2)
        v_slot = g1.selectbox("Pick Slot", sorted(seat_df["slot_id"].unique()), key="v_slot")
        v_room = g2.selectbox("Pick Room", sorted(seat_df[seat_df["slot_id"] == v_slot]["room_id"].unique()), key="v_room")

        rm = data["rooms"][data["rooms"]["room_id"] == v_room].iloc[0]
        r_seats = seat_df[(seat_df["slot_id"] == v_slot) & (seat_df["room_id"] == v_room)]
        st.caption(f"Room {v_room} (Floor {int(rm['floor'])}) · {len(r_seats)}/{int(rm['exam_capacity'])} seated · Depts: {', '.join(sorted(r_seats['department'].unique()))}")
        st.markdown(seat_grid_html(r_seats, int(rm["rows"]), int(rm["columns"])), unsafe_allow_html=True)

        st.divider()
        sq = st.text_input("Find Student or Course Seat (e.g., ME1-007 or CSE101)")
        s_view = seat_df if not sq else seat_df[seat_df["student_id"].str.contains(sq, case=False) | seat_df["exam_id"].str.contains(sq, case=False)]
        st.dataframe(s_view.head(300), width="stretch", hide_index=True)
    else:
        st.warning("Fix the resource shortage in Overview first.")

# --- Tab 4: Faculty & TA Roster ---
with tab_staff:
    if res["feasible"]:
        duty = res["duty_roster"]
        d1, d2, d3 = st.columns(3)
        ds = d1.selectbox("Slot", ["All"] + sorted(duty["slot_id"].unique()), key="d_slot")
        dt_f = d2.selectbox("Duty Type", ["All", "regular", "sick_room", "reserve", "ta"])
        dp = d3.text_input("Search Person ID (e.g., F015 or TA01)")

        dv = duty.copy()
        if ds != "All":
            dv = dv[dv["slot_id"] == ds]
        if dt_f != "All":
            dv = dv[dv["duty_type"] == dt_f]
        if dp:
            dv = dv[dv["person_id"].str.contains(dp, case=False)]
        st.dataframe(dv, width="stretch", hide_index=True)

        c_left, c_right = st.columns(2)
        with c_left:
            st.subheader("Faculty Quotas (Assigned vs Required)")
            reg_types = ["regular", "sick_room"] if int(parse_policy(data["policy"])["sick_room_duty_counts_as_regular"]) == 1 else ["regular"]
            fac = data["personnel"][data["personnel"]["designation"] != "Teaching Assistant"][
                ["person_id", "designation", "requires_ground_floor", "regular_quota", "reserve_quota"]
            ].copy()
            reg_cnt = duty[duty["duty_type"].isin(reg_types)].groupby("person_id").size().to_dict()
            res_cnt = duty[duty["duty_type"] == "reserve"].groupby("person_id").size().to_dict()
            fac["assigned_regular"] = fac["person_id"].map(lambda p: reg_cnt.get(p, 0))
            fac["assigned_reserve"] = fac["person_id"].map(lambda p: res_cnt.get(p, 0))
            st.dataframe(fac, width="stretch", hide_index=True)
        with c_right:
            st.subheader("TA Workload Summary")
            tas = data["personnel"][data["personnel"]["designation"] == "Teaching Assistant"][
                ["person_id", "department", "requires_ground_floor"]
            ].copy()
            ta_cnt = duty[duty["duty_type"] == "ta"].groupby("person_id").size().to_dict()
            tas["assigned_duties"] = tas["person_id"].map(lambda p: ta_cnt.get(p, 0))
            st.dataframe(tas, width="stretch", hide_index=True)
    else:
        st.warning("Fix the resource shortage in Overview first.")

# --- Tab 5: Easy Data & Policy Editor ---
with tab_edit:
    st.info("Change any setting or table below and click **Save & Regenerate** to update all outputs instantly.")
    col_pol, col_tbl = st.columns([1, 2])

    with col_pol:
        st.subheader("Exam Window & Policies")
        pol = parse_policy(data["policy"])
        with st.form("pol_form"):
            pol["exam_start_date"] = st.text_input("Start Date (YYYY-MM-DD)", value=str(pol["exam_start_date"]))
            pol["exam_calendar_days"] = st.number_input("Calendar Days", 1, 60, int(pol["exam_calendar_days"]))
            pol["slots_per_day"] = st.number_input("Slots / Day", 1, 4, int(pol["slots_per_day"]))
            pol["allowed_weekdays"] = st.text_input("Weekdays", value=str(pol["allowed_weekdays"]))
            pol["ta_students_per_assistant"] = st.number_input("Seats per TA", 1, 100, int(pol["ta_students_per_assistant"]))
            pol["ta_max_workload_difference"] = st.number_input("Max TA Load Diff", 0, 10, int(pol["ta_max_workload_difference"]))
            pol["min_departments_per_regular_room"] = st.number_input("Min Depts / Room", 1, 8, int(pol["min_departments_per_regular_room"]))
            hol_str = st.text_input("Holidays (comma-separated)", placeholder="2027-01-13")
            if st.form_submit_button("💾 Save Policy & Regenerate", width="stretch"):
                upd = dict(data)
                upd["policy"] = policy_to_df(pol)
                hols = [h.strip() for h in hol_str.split(",") if h.strip()] if hol_str.strip() else None
                st.session_state.data = rebuild_window_and_availability(upd, holidays=hols)
                run_solver()
                st.rerun()

    with col_tbl:
        st.subheader("Edit Input Data")
        editable = {
            "Classrooms (rooms)": "rooms",
            "Room Availability": "room_availability",
            "Faculty & TAs (personnel)": "personnel",
            "Staff Unavailability": "personnel_unavailability",
            "Courses (subjects)": "subjects",
            "Students": "students",
            "Registrations": "registrations",
        }
        pick = st.selectbox("Select table to edit", list(editable.keys()))
        key = editable[pick]
        edited = st.data_editor(data[key], num_rows="dynamic", width="stretch", height=380, key=f"ed_{key}")
        if st.button("💾 Save Table & Regenerate", type="primary"):
            upd = dict(data)
            upd[key] = edited
            if key == "rooms":
                upd["seats"] = rebuild_seats_for_rooms(edited, data["seats"])
            if key in ("rooms", "personnel", "personnel_unavailability", "students", "subjects", "registrations"):
                st.session_state.data = rebuild_window_and_availability(upd)
            else:
                st.session_state.data = normalize_dataset(upd)
            run_solver()
            st.rerun()
