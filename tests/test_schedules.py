"""Tests for CU-BEMS and I-BLEND schedule tables."""

import datetime as dt

import pandas as pd

from emgmt.data.schedules import build_cubems_schedule_table, build_iblend_schedule_table


def test_cubems_schedule_weekdays_weekends_and_holidays() -> None:
    sched = build_cubems_schedule_table(
        start_date=dt.date(2019, 4, 12),
        end_date=dt.date(2019, 4, 16),
        zones=["Floor1_z1", "Floor2_z1"],
    )
    # 5 days * 2 zones = 10 rows
    assert len(sched) == 10

    f1 = sched[sched["zone"] == "Floor1_z1"].set_index("date")
    # 2019-04-12 is Friday (regular working day)
    assert bool(f1.loc[dt.date(2019, 4, 12), "is_working_day"]) is True
    assert f1.loc[dt.date(2019, 4, 12), "expected_hours"] == 10
    # 2019-04-13 is Saturday & Songkran
    assert bool(f1.loc[dt.date(2019, 4, 13), "is_weekend"]) is True
    assert bool(f1.loc[dt.date(2019, 4, 13), "is_holiday"]) is True
    assert f1.loc[dt.date(2019, 4, 13), "expected_hours"] == 0
    # 2019-04-15 is Monday (Songkran holiday)
    assert bool(f1.loc[dt.date(2019, 4, 15), "is_holiday"]) is True
    assert bool(f1.loc[dt.date(2019, 4, 15), "is_working_day"]) is False


def test_iblend_schedule_from_calendar() -> None:
    cal = pd.DataFrame(
        {
            "date": [dt.date(2017, 1, 2), dt.date(2017, 1, 7)],
            "working_day": [1, 0],
            "activity": ["H", "L"],
        }
    )
    sched = build_iblend_schedule_table(cal)
    acad = sched[sched["building"] == "Academic"].set_index("date")
    hostel = sched[sched["building"] == "Boys_hostel"].set_index("date")

    assert acad.loc[dt.date(2017, 1, 2), "expected_hours"] == 10
    assert acad.loc[dt.date(2017, 1, 7), "expected_hours"] == 0
    assert hostel.loc[dt.date(2017, 1, 7), "expected_hours"] == 24
