import base64
import json

import numpy as np
import pytest

from pdm.rig import FS, STATES, N, simulate_window
from pdm.rig_stream import (
    PREFIX,
    ReplayLink,
    decode,
    load_recordings,
    parse_line,
    ripples_per_revolution,
    split_recordings,
)


def _line(w: dict, state: str, t: int = 1, label: str | None = None) -> str:
    def b64(x, scale):
        return base64.b64encode(np.round(x * scale).astype("<i2").tobytes()).decode()

    payload = {"t": t, "state": STATES.index(state), "conf": 0.9, "health": 50.0, "speed": 60.0, "stopped": 0,
               "fs": FS, "vs": 8192, "cs": 1000, "vib": b64(w["vib"], 8192), "cur": b64(w["cur"], 1000)}
    if label:
        payload["label"] = label
    return PREFIX + json.dumps(payload)


def test_human_lines_are_ignored_and_cut_lines_do_not_crash():
    assert parse_line("[  12s] pred normal 77% | ...") is None
    assert parse_line('PDM {"t": 3, "vib": "AAA') is None


def test_decode_gives_the_window_back():
    w = simulate_window("misalignment", np.random.default_rng(0), severity=1.0, speed_factor=0.5)
    out = decode(parse_line(_line(w, "misalignment")))
    assert out["prediction"] == "misalignment" and out["level"] == "warning" and out["speed_cmd"] == 60
    assert np.abs(out["vib"] - w["vib"]).max() < 1e-4 and np.abs(out["cur"] - w["cur"]).max() < 1e-3
    assert out["features"]["speed_rpm"] == pytest.approx(w["rpm"], abs=15)


def test_replay_plays_one_window_per_poll_and_loops():
    rng = np.random.default_rng(1)
    text = "\n".join(["booting...", *(_line(simulate_window(s, rng), s) for s in ("normal", "imbalance"))])
    link = ReplayLink(text)
    got = [link.poll()[0]["prediction"] for _ in range(3)]
    assert got == ["normal", "imbalance", "normal"]
    with pytest.raises(ValueError):
        ReplayLink("no stream here")


def test_recordings_split_in_time_order_without_mixing(tmp_path):
    rng = np.random.default_rng(2)
    for state in ("normal", "looseness"):
        lines = [_line(simulate_window(state, rng), state, t, label=state) for t in range(10)]
        (tmp_path / f"{state}_1.jsonl").write_text("\n".join(lines), encoding="utf-8")
    df = load_recordings(str(tmp_path))
    assert len(df) == 20 and set(df["state"]) == {"normal", "looseness"}
    parts = split_recordings(df)
    assert [len(parts[k]) for k in ("train", "val", "test")] == [12, 4, 4]


def test_calibration_finds_the_ripples_per_revolution():
    t = np.arange(N) / FS
    vib = 0.1 * np.sin(2 * np.pi * 25 * t)          # 1,500 rpm
    cur = 1.0 + 0.05 * np.sin(2 * np.pi * 150 * t)  # 6 ripples per turn (a 3-segment motor)
    assert ripples_per_revolution(vib, cur) == pytest.approx(6, abs=0.1)


def test_tree_can_be_retrained_on_real_recordings(tmp_path):
    from pdm.rig_models import run

    rng = np.random.default_rng(3)
    rec = tmp_path / "real"
    rec.mkdir()
    for state in ("normal", "imbalance", "misalignment"):
        lines = [_line(simulate_window(state, rng, severity=0.9, speed_factor=1.0), state, t, label=state)
                 for t in range(15)]
        (rec / f"{state}_1.jsonl").write_text("\n".join(lines), encoding="utf-8")
    params = {"rig": {"tree_depths": [2, 3, 4], "model_path": str(tmp_path / "rig.joblib"),
                      "metrics_path": str(tmp_path / "rig.json")}}
    out = run(params, str(rec))
    assert out["metrics"]["data"].startswith("real recordings")
    assert out["metrics"]["tree"]["test"]["macro_f1"] > 0.8
    assert (tmp_path / "rig.joblib").exists()
    again = run(params, str(rec))  # a second run scores the tree it replaces: the "before" number
    assert again["metrics"]["previous_tree_on_real_test"]["macro_f1"] > 0.8


def test_serial_link_reads_whole_lines_and_keeps_board_messages():
    """pyserial's loop:// port: what is written comes back, like a board on a cable."""
    from pdm.rig_stream import RESET_COMMAND, SerialLink

    link = SerialLink("loop://")
    w = simulate_window("imbalance", np.random.default_rng(4), severity=1.0, speed_factor=1.0)
    line = (_line(w, "imbalance", t=5) + "\n").encode()
    link.port.write(b">>> RESET: maintenance done\n" + line[:3000])  # half a line has arrived
    assert link.poll() == []
    link.port.write(line[3000:])
    got = link.poll()
    assert [g["prediction"] for g in got] == ["imbalance"] and got[0]["t"] == 5
    assert link.messages == [">>> RESET: maintenance done"]
    link.send(RESET_COMMAND)
    assert link.port.read(10) == RESET_COMMAND
    link.close()


def test_session_records_each_state_in_its_own_file(tmp_path):
    """The guided session: one prompt and one labelled recording per state, set-up windows thrown away."""
    from pdm.rig_stream import session

    w = simulate_window("normal", np.random.default_rng(5), severity=0.0, speed_factor=1.0)
    payload = parse_line(_line(w, "normal"))

    class FakeLink:
        def __init__(self):
            self.calls = 0

        def payloads(self):
            self.calls += 1
            return [payload]

    prompts = []
    paths = session(FakeLink(), seconds=1, out_dir=str(tmp_path), states=["normal", "friction"],
                    ask=prompts.append)
    assert len(prompts) == 2 and "FRICTION" in prompts[1]
    assert [p.name.split("_")[0] for p in paths] == ["normal", "friction"]
    df = load_recordings(str(tmp_path))
    assert set(df["state"]) == {"normal", "friction"}
