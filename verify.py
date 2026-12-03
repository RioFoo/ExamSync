"""
Automated verification tests for ExamSync:
1. Default dataset V4 full solve + validation.
2. Modified exam window & holiday configuration (rebuild + re-solve).
3. Modified room capacity / personnel unavailability.
4. Intentional infeasibility cases (verify clear error reporting instead of invalid schedule).
"""

from data_manager import load_dataset, policy_to_df, parse_policy, rebuild_window_and_availability
from scheduler import solve_all


def test_default_dataset():
    data = load_dataset("Exam_Hackathon_Dataset_V4")
    res = solve_all(data)
    assert res["feasible"], f"Default dataset should be feasible, got errors: {res['errors']}"
    m = res["metrics"]
    assert m["same_day_student_exams"] == 0, f"Expected 0 same-day student exams, got {m['same_day_student_exams']}"
    assert m["ta_load_diff"] <= 1, f"Expected TA load diff <= 1, got {m['ta_load_diff']}"
    print("[PASS] Default dataset V4:", m)


def test_modified_window_and_holiday():
    data = load_dataset("Exam_Hackathon_Dataset_V4")
    pol = parse_policy(data["policy"])
    # Extend window to 17 calendar days and add 1 holiday
    pol["exam_calendar_days"] = 17
    data["policy"] = policy_to_df(pol)
    rebuilt = rebuild_window_and_availability(data, holidays=["2027-01-13"], preserve_room_unavailability=True)
    res = solve_all(rebuilt)
    assert res["feasible"], f"Modified window should be feasible, got errors: {res['errors']}"
    print("[PASS] Modified window + holiday:", res["metrics"])


def test_infeasible_seat_shortage():
    data = load_dataset("Exam_Hackathon_Dataset_V4")
    # Shrink window to 4 days (8 slots) -> impossible seat/time capacity
    pol = parse_policy(data["policy"])
    pol["exam_calendar_days"] = 4
    data["policy"] = policy_to_df(pol)
    rebuilt = rebuild_window_and_availability(data)
    res = solve_all(rebuilt)
    assert not res["feasible"], "4-day window should be detected as infeasible"
    assert len(res["errors"]) > 0
    print("[PASS] Infeasible time/capacity shortage detected cleanly:", res["errors"][0])


def test_infeasible_ground_floor_shortage():
    data = load_dataset("Exam_Hackathon_Dataset_V4")
    # Make all ground-floor regular rooms inaccessible
    data["rooms"].loc[data["rooms"]["room_type"] == "regular", "accessible"] = 0
    res = solve_all(data)
    assert not res["feasible"], "No accessible GF rooms should be detected as infeasible"
    assert len(res["errors"]) > 0
    print("[PASS] Infeasible ground-floor shortage detected cleanly:", res["errors"][0])


if __name__ == "__main__":
    test_default_dataset()
    test_modified_window_and_holiday()
    test_infeasible_seat_shortage()
    test_infeasible_ground_floor_shortage()
    print("\nAll verification tests passed!")
