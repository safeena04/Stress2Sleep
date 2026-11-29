"""The loader is tested on a tiny mock folder written in PMData's documented
format (wellness.csv from PMSys, sleep.json from the Fitbit export)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from app.data.pmdata_loader import load_pmdata, read_sleep

ROOT_DIR = Path(__file__).resolve().parents[1]


def _write_participant(root, pid, stresses, nights):
    (root / pid / "pmsys").mkdir(parents=True)
    (root / pid / "fitbit").mkdir(parents=True)
    rows = [
        {"effective_time_frame": f"2019-11-{day:02d}T07:30:00.000Z", "fatigue": 3, "mood": 3,
         "readiness": 6, "sleep_duration_h": 7, "sleep_quality": 3, "soreness": 3,
         "soreness_area": "[]", "stress": s}
        for day, s in stresses
    ]
    pd.DataFrame(rows).to_csv(root / pid / "pmsys" / "wellness.csv", index=False)
    logs = [
        {"logId": i, "dateOfSleep": f"2019-11-{end:02d}", "startTime": f"2019-11-{end:02d}T00:30:00.000", "endTime": "",
         "duration": tib * 60000, "minutesToFallAsleep": 0, "minutesAsleep": asleep,
         "minutesAwake": tib - asleep, "minutesAfterWakeup": 0, "timeInBed": tib,
         "efficiency": 93, "type": "stages", "infoCode": 0, "levels": {}, "mainSleep": main}
        for i, (end, tib, asleep, main) in enumerate(nights)
    ]
    (root / pid / "fitbit" / "sleep.json").write_text(json.dumps(logs))


def test_alignment_and_stress_flip(tmp_path):
    # Raw PMSys stress 5 = very relaxed -> internal stress 1.
    _write_participant(tmp_path, "p01", [(1, 5), (2, 1), (3, 3)],
                       nights=[(1, 480, 432, True), (2, 500, 400, True), (3, 450, 441, True),
                               (3, 60, 50, False)])  # a nap on the 3rd is ignored
    _write_participant(tmp_path, "p02", [(1, 3), (2, 3)], nights=[(2, 400, 360, True)])
    df = load_pmdata(tmp_path, stress_higher_is_relaxed=True)
    p1 = df[df.participant_id == "p01"].set_index(df[df.participant_id == "p01"]["date"].dt.day)
    assert list(p1["stress"]) == [1.0, 5.0, 3.0]
    # Day 1's target is the night ending Nov 2: 400/500 = 80%
    assert np.isclose(p1.loc[1, "se_next"], 80.0)
    # Day 1's se_prev is the night ending Nov 1: 432/480 = 90%
    assert np.isclose(p1.loc[1, "se_prev"], 90.0)
    assert np.isnan(p1.loc[3, "se_next"])  # no night ending Nov 4


def test_short_logs_dropped(tmp_path):
    p = tmp_path / "sleep.json"
    p.write_text(json.dumps([{"dateOfSleep": "2019-11-01", "timeInBed": 90, "minutesAsleep": 80}]))
    assert read_sleep(p).empty


# ---------------------------------------------------------------- night filter (data definition: start 18:00-06:00)
import logging

import pytest

from app import config
from app.data.pmdata_loader import is_night_start, night_filter_report


def test_is_night_start_boundaries():
    assert is_night_start("2020-01-01T18:00:00.000") and is_night_start("2020-01-01 23:59:00")
    assert is_night_start("2020-01-02T00:00:00.000") and is_night_start("2020-01-02T05:59:59.000")
    assert not is_night_start("2020-01-01T17:59:59.000") and not is_night_start("2020-01-02T06:00:00.000")
    assert not is_night_start("2020-01-01T13:35:00.000")
    assert not is_night_start(None) and not is_night_start("") and not is_night_start("not a time")


def _log(date, start, tib, asleep, main=True):
    return {"dateOfSleep": date, "startTime": start, "endTime": date + "T08:00:00.000", "timeInBed": tib,
            "minutesAsleep": asleep, "minutesAwake": tib - asleep, "minutesToFallAsleep": 0, "mainSleep": main}


def _write_sleep(path, logs):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(logs))
    return path


def test_daytime_main_sleep_is_not_a_night_and_cannot_displace_the_real_night(tmp_path):
    logs = [_log("2019-11-10", "2019-11-09T23:00:00.000", 420, 380),          # the real night, SE 90.5
            _log("2019-11-10", "2019-11-10T13:35:00.000", 600, 590),          # a LONGER daytime nap, same dateOfSleep
            _log("2019-11-12", "2019-11-12T14:00:00.000", 300, 295)]          # only a daytime log on this date
    path = _write_sleep(tmp_path / "p01" / "fitbit" / "sleep.json", logs)
    new = read_sleep(path, night_filter=True)
    assert list(new["night_end"].dt.day) == [10] and new["se"].iloc[0] == pytest.approx(100 * 380 / 420)
    assert new.attrs["night_filter"] == {"logs_total": 3, "eligible": 3, "dropped_not_night": 2, "kept_logs": 1}
    old = read_sleep(path, night_filter=False)                                   # earlier behaviour: nap wins on the 10th
    assert sorted(old["night_end"].dt.day) == [10, 12] and old["se"].iloc[0] == pytest.approx(100 * 590 / 600)
    assert old.attrs["night_filter"]["dropped_not_night"] == 0


def test_filter_flag_is_read_from_config_and_the_environment(monkeypatch, tmp_path):
    assert config.PMDATA_NIGHT_FILTER is True                                    # default: filter on
    monkeypatch.setenv("S2S_PMDATA_NIGHT_FILTER", "false")
    assert config._env("PMDATA_NIGHT_FILTER", True) is False
    monkeypatch.setenv("S2S_PMDATA_NIGHT_FILTER", "true")
    assert config._env("PMDATA_NIGHT_FILTER", True) is True
    path = _write_sleep(tmp_path / "p01" / "fitbit" / "sleep.json", [_log("2019-11-10", "2019-11-10T13:35:00.000", 300, 280)])
    monkeypatch.setattr(config, "PMDATA_NIGHT_FILTER", False)
    assert len(read_sleep(path)) == 1                                            # flag off -> old behaviour
    monkeypatch.setattr(config, "PMDATA_NIGHT_FILTER", True)
    assert len(read_sleep(path)) == 0


def test_load_pmdata_drops_daytime_logs_logs_the_counts_per_participant_and_flag_restores_old_behaviour(
        tmp_path, caplog, monkeypatch):
    for pid, nights in [("p01", [(10, "2019-11-09T23:00:00.000", 420, 380)]),
                        ("p02", [(10, "2019-11-10T14:00:00.000", 400, 390), (11, "2019-11-10T22:30:00.000", 450, 400)])]:
        (tmp_path / pid / "pmsys").mkdir(parents=True)
        pd.DataFrame([{"effective_time_frame": f"2019-11-{d:02d}T07:30:00.000Z", "fatigue": 3, "mood": 3, "readiness": 5,
                       "soreness": 3, "stress": 3} for d in (9, 10)]).to_csv(tmp_path / pid / "pmsys" / "wellness.csv",
                                                                             index=False)
        _write_sleep(tmp_path / pid / "fitbit" / "sleep.json",
                     [_log(f"2019-11-{d:02d}", st, tib, asl) for d, st, tib, asl in nights])
    with caplog.at_level(logging.INFO, logger="app.data.pmdata_loader"):
        new = load_pmdata(tmp_path)
    msgs = " ".join(r.getMessage() for r in caplog.records)
    assert "p01: 1 sleep logs, 1 eligible, 0 dropped" in msgs and "p02: 2 sleep logs, 2 eligible, 1 dropped" in msgs
    assert new[new.participant_id == "p02"]["se_next"].notna().sum() == 1       # only the real night (ends the 11th)
    monkeypatch.setattr(config, "PMDATA_NIGHT_FILTER", False)
    old = load_pmdata(tmp_path)
    assert old[old.participant_id == "p02"]["se_next"].notna().sum() == 2
    rep = night_filter_report(tmp_path).set_index("participant_id")
    assert rep.loc["p01", "dropped_not_night"] == 0 and rep.loc["p02", "dropped_not_night"] == 1
    assert list(rep.columns) == ["logs_total", "eligible", "dropped_not_night", "kept_logs"]


def test_timing_check_uses_the_same_night_definition(tmp_path, monkeypatch):
    from app.followups import _read_sleep_ends
    path = _write_sleep(tmp_path / "s.json", [_log("2019-11-10", "2019-11-09T23:00:00.000", 420, 380),
                                              _log("2019-11-12", "2019-11-12T14:00:00.000", 300, 295)])
    assert len(_read_sleep_ends(path)) == 1
    monkeypatch.setattr(config, "PMDATA_NIGHT_FILTER", False)
    assert len(_read_sleep_ends(path)) == 2


def test_night_window_end_can_be_widened_with_the_environment_for_the_sensitivity_run():
    import subprocess
    import sys
    code = ("from app.data.pmdata_loader import is_night_start as f; "
            "print(f('2020-01-02T09:30:00'), f('2020-01-02T10:00:00'), f('2020-01-02T14:00:00'), f('2020-01-01T18:00:00'))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT_DIR,
                         env={**__import__("os").environ, "S2S_NIGHT_END_HOUR": "10"}).stdout.split()
    assert out == ["True", "False", "False", "True"]                              # 18:00-10:00: mornings count, afternoons not
    default = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT_DIR).stdout.split()
    assert default == ["False", "False", "False", "True"]                         # primary rule 18:00-06:00
