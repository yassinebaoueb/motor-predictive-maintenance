"""Alerts for the machine owner, wherever they are: the PC posts each change of the motor's status to an
n8n workflow (automation/n8n_pdm_alerts.json), which sends it to the owner's Telegram.

Two audiences, two channels:
- the workers on site hear the ESP32's buzzer and see its LEDs (firmware, no network needed);
- the owner, off site, gets a Telegram message (this module -> n8n -> Telegram bot).

Only CHANGES are sent (healthy -> warning -> critical -> healthy after RESET), never one message per
second. A new warning or healthy level must last `confirm_windows` seconds before it is sent (a mild fault
makes the status flicker); critical is sent at once. The same level is not repeated within `cooldown_s`,
except a motor STOP, which is always sent.

Two more events close the loop between the floor and the owner:
- "ack": a worker pressed ACK on the board (or in the dashboard): the owner knows someone is on it;
- "escalation": still critical and nobody pressed ACK after `escalate_s` (2 min): the owner must call.
Sending runs in a background thread so a slow network never freezes the dashboard or the monitor.

Setup: put the n8n webhook URL in the environment or in .env (never committed):
    PDM_ALERT_WEBHOOK=http://localhost:5678/webhook/pdm-alert
"""

import json
import os
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path

ENV_VAR = "PDM_ALERT_WEBHOOK"
LEVELS = ("healthy", "warning", "critical")


def webhook_url(env_file: str | Path = ".env") -> str | None:
    """The webhook URL from the environment, else from a KEY=value line in .env."""
    if os.environ.get(ENV_VAR):
        return os.environ[ENV_VAR]
    path = Path(env_file)
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            key, _, value = line.partition("=")
            if key.strip() == ENV_VAR and value.strip():
                return value.strip().strip('"').strip("'")
    return None


def post_json(url: str, payload: dict, timeout: float = 5.0) -> int:
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - URL set by the owner
        return resp.status


class AlertSender:
    """Watches the stream of windows and posts one alert per status change."""

    def __init__(self, url: str | None, machine: str = "Fan 101 (motor rig)", source: str = "real",
                 cooldown_s: float = 300.0, confirm_windows: int = 3, escalate_s: float = 120.0,
                 post=post_json, background: bool = True):
        self.url, self.machine, self.source = url, machine, source
        self.cooldown_s, self.post, self.background = cooldown_s, post, background
        self.confirm_windows, self.escalate_s = confirm_windows, escalate_s
        self.alarm_since: float | None = None  # when the current warning / critical level started
        self.acked = False  # a worker pressed ACK for the current level
        self.escalated = False
        self.level: str | None = None
        self.stopped = False  # critical then STOP is a change too: the owner learns the motor was stopped
        self.pending: str | None = None  # a new level waiting for confirmation
        self.pending_n = 0
        self.last_fault = "fault"
        self.last_sent: dict[str, float] = {}
        self.sent: list[dict] = []  # what was sent (shown in the dashboard)
        self.errors: list[str] = []

    @property
    def enabled(self) -> bool:
        return bool(self.url)

    def update(self, w: dict, now: float | None = None) -> dict | None:
        """Feed one window (from the board, a recording or the simulator). Returns the alert if one
        was sent. The first window only sets the starting level: no message for "it is healthy"."""
        now = time.time() if now is None else now
        level = "critical" if w["stopped"] else w["level"]
        if w.get("prediction") and w["prediction"] != "normal":
            self.last_fault = w["prediction"]
        if self.level is None or (level == self.level and w["stopped"] == self.stopped):
            if self.level is None:
                self.level, self.stopped = level, bool(w["stopped"])
            self.pending = None
            return self._ack_or_escalate(w, now)
        if level != "critical":
            self.pending_n = self.pending_n + 1 if self.pending == level else 1
            self.pending = level
            if self.pending_n < self.confirm_windows:
                return None
        previous, self.level, self.pending, self.stopped = self.level, level, None, bool(w["stopped"])
        self.alarm_since = None if level == "healthy" else now
        self.acked, self.escalated = bool(w.get("ack")), False
        if not w["stopped"] and now - self.last_sent.get(level, -1e18) < self.cooldown_s:
            return None  # flapping between two levels: do not flood the owner's phone (a STOP always goes)
        self.last_sent[level] = now
        return self._emit(self.payload(w, level, previous))

    def _ack_or_escalate(self, w: dict, now: float) -> dict | None:
        if self.alarm_since is None:  # healthy: nothing to acknowledge
            return None
        if w.get("ack") and not self.acked:
            self.acked = True
            return self._emit(self.payload(w, self.level, self.level, event="ack"))
        if (self.level == "critical" and not self.acked and not self.escalated
                and now - self.alarm_since >= self.escalate_s):
            self.escalated = True
            return self._emit(self.payload(w, self.level, self.level, event="escalation"))
        return None

    def _emit(self, alert: dict) -> dict:
        self.sent.insert(0, alert)
        if self.enabled:
            if self.background:
                threading.Thread(target=self._send, args=(alert,), daemon=True).start()
            else:
                self._send(alert)
        return alert

    def payload(self, w: dict, level: str, previous: str, event: str = "status") -> dict:
        return {
            "event": event,  # status (a level change), ack, escalation, or test
            "machine": self.machine,
            "source": self.source,
            "level": level,
            "previous": previous,
            "stopped": bool(w["stopped"]),
            "fault": w.get("prediction") or self.last_fault,  # stopped: the fault that stopped it
            "confidence": round(float(w.get("confidence") or 0.0), 3),
            "health": None if w.get("health") is None else round(float(w["health"]), 1),
            "speed": round(float(w.get("speed_cmd") or 0.0), 1),
            "action": w.get("action") or "",
            "acked": bool(self.acked or w.get("ack")),
            "minutes": round(self.escalate_s / 60, 1),
            "time": datetime.now().isoformat(timespec="seconds"),
        }

    def _send(self, alert: dict) -> None:
        try:
            self.post(self.url, alert)
        except Exception as e:  # noqa: BLE001 - no network must never stop the monitoring
            self.errors.append(f"{alert['time']}: {e}")
