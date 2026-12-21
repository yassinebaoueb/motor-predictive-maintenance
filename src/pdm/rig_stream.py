"""Link with the real ESP32: read its stream of 1 s windows, record labelled data, calibrate.

With `#define STREAM 1` the firmware prints, after each window, one line
    PDM {"t":12,"state":2,"conf":1.0,"health":50.0,"speed":50.0,"stopped":0,...,"vib":"<base64>",...}
holding its decision and the raw samples it used (int16, base64). On the PC this module:
- decodes the line and recomputes the 13 features from the raw samples (a live check of the board),
- feeds the dashboard's Rig tab (source "ESP32"),
- records labelled sessions on the real motor, used to retrain the tree on real data
  (`python -m pdm.rig_models --real data/rig/real`).

The port is anything pyserial opens: COM5 (Windows), /dev/ttyUSB0 (Linux, WSL with usbipd),
socket://host:port, or rfc2217://localhost:4000 (the Wokwi for VS Code serial port).

    python -m pdm.rig_stream monitor --port /dev/ttyUSB0
    python -m pdm.rig_stream record --port /dev/ttyUSB0 --label imbalance --seconds 300
    python -m pdm.rig_stream session --port /dev/ttyUSB0 --seconds 300   # all 6 states, guided
    python -m pdm.rig_stream calibrate --port /dev/ttyUSB0
"""

import base64
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from pdm.alerts import AlertSender, webhook_url
from pdm.rig import FS, RIG_FEATURES, RIG_LABEL, STATES, window_features
from pdm.rig_health import ACTIONS, level

PREFIX = "PDM "
BAUD = 921600
RESET_COMMAND = b"R\n"  # same as the RESET button
ACK_COMMAND = b"A\n"  # same as the ACK button: silence the alarm on site


def _samples(text: str, scale: float) -> np.ndarray:
    return np.frombuffer(base64.b64decode(text), dtype="<i2").astype(float) / scale


def decode(payload: dict) -> dict:
    """A stream payload -> the same window dict as RigController.step (plus the board's own fields)."""
    vib, cur = _samples(payload["vib"], payload["vs"]), _samples(payload["cur"], payload["cs"])
    stopped = bool(payload["stopped"])
    state = payload["state"]
    prediction = STATES[state] if 0 <= state < len(STATES) else None
    health = float(payload["health"])
    return {"t": int(payload["t"]), "prediction": prediction, "confidence": float(payload["conf"]),
            "health": health, "level": "critical" if stopped else level(health),
            "speed_cmd": float(payload["speed"]), "stopped": stopped, "ack": bool(payload.get("ack", 0)),
            "action": "press RESET" if prediction is None else ACTIONS[prediction],
            "vib": vib, "cur": cur, "features": window_features(vib, cur, int(payload.get("fs", FS))),
            "true_rpm": None, "source": "esp32"}


def parse_line(line: str) -> dict | None:
    """One line from the board -> its JSON payload, or None for a human-readable line."""
    line = line.strip()
    if not line.startswith(PREFIX):
        return None
    try:
        return json.loads(line[len(PREFIX):])
    except json.JSONDecodeError:  # a line cut by a reset or a lost byte
        return None


def find_boards() -> list[str]:
    """USB serial ports that look like a board (ESP32 dev kits use CP210x or CH340 chips)."""
    from serial.tools import list_ports

    return [p.device for p in list_ports.comports() if p.vid is not None]


class SerialLink:
    """Non-blocking reader of the board's serial port: poll() returns the windows received so far."""

    def __init__(self, url: str, baud: int = BAUD):
        import serial

        self.port = serial.serial_for_url(url, baudrate=baud, timeout=0)
        self.buffer = b""
        self.messages: list[str] = []  # the board's human-readable lines, newest last

    def payloads(self) -> list[dict]:
        """The raw stream payloads received since the last call (what a recording keeps)."""
        while chunk := self.port.read(65536):  # timeout=0: returns at once with what has arrived
            self.buffer += chunk
        *lines, self.buffer = self.buffer.split(b"\n")
        out = []
        for raw in lines:
            text = raw.decode("utf-8", errors="replace").strip()
            payload = parse_line(text)
            if payload is not None:
                out.append(payload)
            elif text:
                self.messages = (self.messages + [text])[-50:]
        return out

    def poll(self) -> list[dict]:
        return [decode(p) for p in self.payloads()]

    def send(self, command: bytes) -> None:
        self.port.write(command)

    def close(self) -> None:
        self.port.close()


class ReplayLink:
    """Plays back a recording (or a saved serial log, given as text) one window per poll, looping."""

    def __init__(self, text: str):
        self.payloads = [p for p in map(parse_line, text.splitlines()) if p is not None]
        if not self.payloads:
            raise ValueError("no PDM lines in this file: record it with the firmware's STREAM 1")
        self.i = 0
        self.messages: list[str] = []

    def poll(self) -> list[dict]:
        out = decode(self.payloads[self.i % len(self.payloads)])
        out["t"] = self.i + 1
        self.i += 1
        return [out]

    def send(self, command: bytes) -> None:  # nothing to reset in a recording
        pass

    def close(self) -> None:
        pass


# ---------- recordings for training on the real motor ----------

def record(link, label: str, seconds: int, out_dir: str = "data/rig/real") -> Path:
    """Save every window received during `seconds` as one JSON line labelled `label`."""
    if label not in STATES:
        raise ValueError(f"label must be one of {STATES}")
    path = Path(out_dir) / f"{label}_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    end, n = time.time() + seconds, 0
    with open(path, "w", encoding="utf-8") as f:
        while time.time() < end:
            for w in link.payloads():
                if not w["stopped"]:
                    f.write(PREFIX + json.dumps({**w, "label": label}) + "\n")
                    n += 1
            time.sleep(0.05)
    print(f"saved {n} windows to {path}")
    return path


FAULT_SETUP = {  # how to create each state on the real rig (docs/wiring.md)
    "normal": "healthy motor, propeller clean, all screws tight",
    "imbalance": "stick a coin or blu-tack on ONE blade of the propeller",
    "misalignment": "shift the motor a few mm off its axis (loosen, move, re-tighten)",
    "looseness": "loosen the motor clamp screws (or put the motor on foam)",
    "friction": "press a piece of felt lightly against the shaft or the hub",
    "overload": "hold the shaft lightly or add a heavier disc",
}


def session(link, seconds: int = 300, out_dir: str = "data/rig/real", states=STATES, ask=input) -> list[Path]:
    """Record every state one after the other: tells you how to set up the fault, waits for Enter,
    throws away what arrived while you were working on the motor, then records `seconds`."""
    paths = []
    for i, state in enumerate(states, 1):
        ask(f"\n[{i}/{len(states)}] {state.upper()}: {FAULT_SETUP[state]}.\n"
            f"Motor running and set up? Press Enter to record {seconds} s ... ")
        link.payloads()  # windows from while the fault was being set up: not this state
        paths.append(record(link, state, seconds, out_dir))
    print(f"\nAll {len(paths)} states recorded. Next:\n"
          f"  python -m pdm.rig_models --real {out_dir}   # retrain the tree on your motor\n"
          f"  python -m pdm.export_c                          # new model.h, then re-flash the ESP32")
    return paths


def load_recordings(folder: str) -> pd.DataFrame:
    """Every recorded window of every *.jsonl in `folder` -> features, state, file, order in the file."""
    rows = []
    for path in sorted(Path(folder).glob("*.jsonl")):
        lines = path.read_text(encoding="utf-8").splitlines()
        for i, payload in enumerate(filter(None, map(parse_line, lines))):
            w = decode(payload)
            rows.append({**w["features"], RIG_LABEL: payload["label"], "file": path.name, "order": i})
    if not rows:
        raise ValueError(f"no recordings (*.jsonl) in {folder}")
    return pd.DataFrame(rows)


def split_recordings(df: pd.DataFrame, val: float = 0.2, test: float = 0.2) -> dict[str, pd.DataFrame]:
    """Split each recording in time order (first 60 % train, then validation, then test): windows next
    to each other look alike, so a random split would leak."""
    parts = {"train": [], "val": [], "test": []}
    for _, rec in df.sort_values(["file", "order"]).groupby("file"):
        n = len(rec)
        a, b = int(n * (1 - val - test)), int(n * (1 - test))
        parts["train"].append(rec.iloc[:a])
        parts["val"].append(rec.iloc[a:b])
        parts["test"].append(rec.iloc[b:])
    return {k: pd.concat(v, ignore_index=True)[RIG_FEATURES + [RIG_LABEL]] for k, v in parts.items()}


def ripples_per_revolution(vib: np.ndarray, cur: np.ndarray, fs: int = FS) -> float:
    """Calibration on a healthy running motor: current ripple frequency / running speed (the 1x peak of
    the vibration, 5-60 Hz). Set COMMUTATOR_SEGMENTS (rig.py, pdm_core.h) to the rounded median."""
    w = np.hanning(len(vib))
    freqs = np.fft.rfftfreq(len(vib), 1 / fs)
    v = np.abs(np.fft.rfft((vib - vib.mean()) * w))
    c = np.abs(np.fft.rfft((cur - cur.mean()) * w))
    one_x = freqs[(freqs >= 5) & (freqs <= 60)][np.argmax(v[(freqs >= 5) & (freqs <= 60)])]
    ripple = freqs[(freqs >= 30) & (freqs <= 500)][np.argmax(c[(freqs >= 30) & (freqs <= 500)])]
    return float(ripple / one_x)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Read the ESP32 stream (firmware with STREAM 1).")
    parser.add_argument("command", choices=["monitor", "record", "session", "calibrate"])
    parser.add_argument("--port", required=True, help="COM5, /dev/ttyUSB0, rfc2217://localhost:4000 ...")
    parser.add_argument("--baud", type=int, default=BAUD)
    parser.add_argument("--label", choices=STATES, help="record: the motor's true state")
    parser.add_argument("--seconds", type=int, default=300, help="record: how long")
    parser.add_argument("--out", default="data/rig/real", help="record: folder")
    args = parser.parse_args()
    link = SerialLink(args.port, args.baud)
    alerts = AlertSender(webhook_url())  # the owner's Telegram, through n8n (only when configured)
    if args.command == "monitor":
        state = "on (n8n webhook)" if alerts.enabled else "off (set PDM_ALERT_WEBHOOK in .env)"
        print(f"owner alerts: {state}")

    if args.command == "record":
        if not args.label:
            parser.error("record needs --label")
        record(link, args.label, args.seconds, args.out)
        return
    if args.command == "session":
        session(link, args.seconds, args.out)
        return
    ratios = []
    try:
        while True:
            for w in link.poll():
                f = w["features"]
                if args.command == "monitor":
                    pred = w["prediction"] or "STOPPED"
                    print(f"[{w['t']:5d}s] board: {pred:<12} {w['confidence']:4.0%} | "
                          f"health {w['health']:3.0f}% {w['level']:<8} speed {w['speed_cmd']:3.0f}% | "
                          f"PC: vib {f['vib_rms']:.3f} g  I {f['cur_mean']:.2f} A  {f['speed_rpm']:4.0f} rpm")
                    if alert := alerts.update(w):
                        print(f"  -> owner alert ({alert['event']}): {alert['previous']} -> "
                              f"{alert['level']} ({alert['fault']})")
                elif not w["stopped"]:
                    ratios.append(ripples_per_revolution(w["vib"], w["cur"]))
                    print(f"window {len(ratios)}: ripple / 1x = {ratios[-1]:.2f}  "
                          f"(median so far {np.median(ratios):.2f})")
            time.sleep(0.05)
    except KeyboardInterrupt:
        if ratios:
            print(f"\nset COMMUTATOR_SEGMENTS = {round(float(np.median(ratios)))}")
    finally:
        link.close()


if __name__ == "__main__":
    main()
