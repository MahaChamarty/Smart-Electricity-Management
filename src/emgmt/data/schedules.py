"""Working-hours, weekend, holiday, and academic/event schedule tables."""

from __future__ import annotations

import datetime as dt

import pandas as pd

# Thailand public holidays covering CU-BEMS (July 2018 - December 2019)
THAILAND_PUBLIC_HOLIDAYS: dict[dt.date, str] = {
    # 2018 (Jul - Dec)
    dt.date(2018, 7, 27): "Asanha Bucha Day",
    dt.date(2018, 7, 28): "HM King Maha Vajiralongkorn Birthday",
    dt.date(2018, 7, 30): "Substitution for King's Birthday",
    dt.date(2018, 8, 12): "HM Queen Mother's Birthday / Mother's Day",
    dt.date(2018, 8, 13): "Substitution for Mother's Day",
    dt.date(2018, 10, 13): "King Bhumibol Adulyadej Memorial Day",
    dt.date(2018, 10, 15): "Substitution for King Bhumibol Memorial Day",
    dt.date(2018, 10, 23): "Chulalongkorn Day",
    dt.date(2018, 12, 5): "King Bhumibol Birthday / National Day",
    dt.date(2018, 12, 10): "Constitution Day",
    dt.date(2018, 12, 31): "New Year's Eve",
    # 2019 (Jan - Dec)
    dt.date(2019, 1, 1): "New Year's Day",
    dt.date(2019, 2, 19): "Makha Bucha Day",
    dt.date(2019, 4, 6): "Chakri Memorial Day",
    dt.date(2019, 4, 8): "Substitution for Chakri Memorial Day",
    dt.date(2019, 4, 13): "Songkran Festival",
    dt.date(2019, 4, 14): "Songkran Festival",
    dt.date(2019, 4, 15): "Songkran Festival",
    dt.date(2019, 4, 16): "Substitution for Songkran Festival",
    dt.date(2019, 5, 1): "National Labour Day",
    dt.date(2019, 5, 4): "Coronation Day",
    dt.date(2019, 5, 6): "Substitution for Coronation Day",
    dt.date(2019, 5, 18): "Visakha Bucha Day",
    dt.date(2019, 5, 20): "Substitution for Visakha Bucha Day",
    dt.date(2019, 6, 3): "HM Queen Suthida Birthday",
    dt.date(2019, 7, 16): "Asanha Bucha Day",
    dt.date(2019, 7, 28): "HM King Maha Vajiralongkorn Birthday",
    dt.date(2019, 7, 29): "Substitution for King's Birthday",
    dt.date(2019, 8, 12): "HM Queen Mother's Birthday / Mother's Day",
    dt.date(2019, 10, 13): "King Bhumibol Adulyadej Memorial Day",
    dt.date(2019, 10, 14): "Substitution for King Bhumibol Memorial Day",
    dt.date(2019, 10, 23): "Chulalongkorn Day",
    dt.date(2019, 12, 5): "King Bhumibol Birthday / National Day",
    dt.date(2019, 12, 10): "Constitution Day",
    dt.date(2019, 12, 31): "New Year's Eve",
}


def build_cubems_schedule_table(
    start_date: dt.date,
    end_date: dt.date,
    zones: list[str],
    work_start_hour: int = 8,
    work_end_hour: int = 18,
) -> pd.DataFrame:
    """Build daily zone schedule table for CU-BEMS (Chamchuri 5 academic office)."""
    days = pd.date_range(start_date, end_date, freq="D")
    base_rows = []
    for ts in days:
        d = ts.date()
        is_weekend = ts.day_of_week >= 5
        holiday_name = THAILAND_PUBLIC_HOLIDAYS.get(d, "")
        is_holiday = bool(holiday_name)
        is_working_day = (not is_weekend) and (not is_holiday)
        period_type = "holiday" if is_holiday else ("weekend" if is_weekend else "regular_office")
        base_rows.append(
            {
                "date": d,
                "day_of_week": int(ts.day_of_week),
                "is_weekend": is_weekend,
                "is_holiday": is_holiday,
                "holiday_name": holiday_name,
                "is_working_day": is_working_day,
                "period_type": period_type,
                "expected_start_hour": work_start_hour if is_working_day else None,
                "expected_end_hour": work_end_hour if is_working_day else None,
                "expected_hours": (work_end_hour - work_start_hour) if is_working_day else 0,
            }
        )
    day_df = pd.DataFrame(base_rows)
    zone_df = pd.DataFrame({"zone": sorted(set(zones))})
    sched = zone_df.merge(day_df, how="cross")
    sched["building"] = "Chamchuri_5"
    return sched[
        [
            "building",
            "zone",
            "date",
            "day_of_week",
            "is_weekend",
            "is_holiday",
            "holiday_name",
            "is_working_day",
            "period_type",
            "expected_start_hour",
            "expected_end_hour",
            "expected_hours",
        ]
    ]


def build_iblend_schedule_table(calendar_df: pd.DataFrame) -> pd.DataFrame:
    """Build building-level schedule table from I-BLEND institute semester calendar."""
    building_hours = {
        "Academic": (8, 18, "academic_office"),
        "Lecture": (8, 18, "teaching_halls"),
        "Facilities": (8, 18, "campus_facilities"),
        "Library": (8, 23, "library_extended"),
        "Mess": (7, 22, "dining"),
        "Boys_hostel": (0, 24, "residential_24h"),
        "Girls_hostel": (0, 24, "residential_24h"),
    }
    cal = calendar_df.copy()
    cal["ts"] = pd.to_datetime(cal["date"])
    cal["day_of_week"] = cal["ts"].dt.day_of_week
    cal["is_weekend"] = cal["day_of_week"] >= 5
    cal["is_working_day"] = cal["working_day"] == 1
    cal["is_holiday"] = (~cal["is_weekend"]) & (~cal["is_working_day"])
    cal["period_type"] = cal["activity"].map({"H": "semester_active", "L": "break_or_nonworking"})

    rows = []
    for bld, (s_hr, e_hr, btype) in building_hours.items():
        part = cal[
            ["date", "day_of_week", "is_weekend", "is_holiday", "is_working_day", "period_type"]
        ].copy()
        part["building"] = bld
        part["zone"] = bld
        if btype in ("residential_24h", "dining", "library_extended"):
            part["expected_start_hour"] = s_hr
            part["expected_end_hour"] = e_hr
            part["expected_hours"] = e_hr - s_hr
        else:
            part["expected_start_hour"] = part["is_working_day"].map(
                lambda w: s_hr if w else None
            )
            part["expected_end_hour"] = part["is_working_day"].map(lambda w: e_hr if w else None)
            part["expected_hours"] = part["is_working_day"].map(
                lambda w: (e_hr - s_hr) if w else 0
            )
        rows.append(part)
    return pd.concat(rows, ignore_index=True)
