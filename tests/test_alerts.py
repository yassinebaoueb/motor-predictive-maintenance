import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from pdm.alerts import ENV_VAR, AlertSender, webhook_url

ROOT = Path(__file__).resolve().parents[1]


def _w(level="healthy", stopped=False, prediction="normal", health=90.0, ack=False):
    return {"level": level, "stopped": stopped, "ack": ack, "prediction": None if stopped else prediction,
            "confidence": 0.9, "health": None if stopped else health, "speed_cmd": 0.0 if stopped else 80.0,
            "action": "press RESET" if stopped else "reduce speed"}


def test_one_alert_per_status_change_and_none_at_start():
    sent = []
    a = AlertSender("http://x", post=lambda url, p: sent.append(p), background=False, confirm_windows=1)
    assert a.update(_w(), now=0) is None  # first window: just the starting level
    assert a.update(_w(), now=1) is None
    assert a.update(_w("warning", prediction="imbalance", health=55), now=2)["level"] == "warning"
    assert a.update(_w("warning", prediction="imbalance", health=50), now=3) is None  # same level
    stop = a.update(_w("critical", stopped=True), now=4)
    assert stop["level"] == "critical" and stop["stopped"] and stop["fault"] == "imbalance"
    assert stop["previous"] == "warning" and stop["health"] is None
    assert a.update(_w(), now=600)["level"] == "healthy"  # back to normal after RESET
    assert [p["level"] for p in sent] == ["warning", "critical", "healthy"]


def test_flapping_does_not_flood_the_phone():
    a = AlertSender("http://x", post=lambda url, p: None, background=False, cooldown_s=300,
                    confirm_windows=1)
    a.update(_w(), now=0)
    levels = ["warning", "healthy"] * 5
    out = [a.update(_w(lv, prediction="looseness" if lv == "warning" else "normal"), now=10 + i)
           for i, lv in enumerate(levels)]
    assert sum(x is not None for x in out) == 2  # one warning, one healthy, then quiet for 5 min


def test_a_flickering_status_must_last_before_the_owner_is_told_but_critical_is_instant():
    a = AlertSender("http://x", post=lambda url, p: None, background=False, confirm_windows=3)
    a.update(_w(), now=0)
    flicker = ["warning", "healthy", "warning", "healthy", "warning", "warning", "warning"]
    out = [a.update(_w(lv, prediction="imbalance" if lv == "warning" else "normal"), now=1 + i)
           for i, lv in enumerate(flicker)]
    assert [x is not None for x in out] == [False] * 6 + [True]  # 3 warnings in a row
    assert a.update(_w("critical", stopped=True), now=20)["level"] == "critical"  # no waiting


def test_a_stop_is_always_sent_even_soon_after_another_critical():
    a = AlertSender("http://x", post=lambda url, p: None, background=False, confirm_windows=1)
    a.update(_w(), now=0)
    assert a.update(_w("critical", prediction="overload", health=15), now=1)  # critical, still running
    assert a.update(_w(), now=2)  # RESET
    assert a.update(_w("critical", stopped=True), now=3)["stopped"]  # a STOP 2 s later still goes out


def test_critical_then_stop_tells_the_owner_the_motor_was_stopped():
    a = AlertSender("http://x", post=lambda url, p: None, background=False, confirm_windows=1)
    a.update(_w(), now=0)
    assert not a.update(_w("critical", prediction="overload", health=15), now=1)["stopped"]
    assert a.update(_w("critical", stopped=True), now=2)["stopped"]  # same level, but now STOPPED
    assert a.update(_w("critical", stopped=True), now=3) is None


def test_ack_on_site_and_escalation_when_nobody_answers():
    a = AlertSender("http://x", post=lambda url, p: None, background=False, confirm_windows=1, escalate_s=120)
    a.update(_w(), now=0)
    a.update(_w("critical", stopped=True), now=10)
    assert a.update(_w("critical", stopped=True), now=129) is None  # 119 s: still waiting for a worker
    esc = a.update(_w("critical", stopped=True), now=130)
    assert esc["event"] == "escalation" and not esc["acked"] and esc["minutes"] == 2
    assert a.update(_w("critical", stopped=True), now=200) is None  # escalated once only
    ack = a.update(_w("critical", stopped=True, ack=True), now=210)
    assert ack["event"] == "ack" and ack["acked"]
    assert a.update(_w("critical", stopped=True, ack=True), now=211) is None  # told once
    back = a.update(_w(), now=400)
    assert back["event"] == "status" and back["level"] == "healthy"
    assert a.update(_w(ack=True), now=401) is None  # nothing to acknowledge when healthy


def test_no_escalation_when_a_worker_acknowledged_in_time():
    a = AlertSender("http://x", post=lambda url, p: None, background=False, confirm_windows=1, escalate_s=120)
    a.update(_w(), now=0)
    a.update(_w("critical", stopped=True), now=10)
    assert a.update(_w("critical", stopped=True, ack=True), now=40)["event"] == "ack"
    assert all(a.update(_w("critical", stopped=True, ack=True), now=t) is None for t in range(41, 400, 20))
    assert [x["event"] for x in a.sent] == ["ack", "status"]


def test_without_webhook_nothing_is_posted_but_alerts_are_listed():
    a = AlertSender(None, post=lambda url, p: (_ for _ in ()).throw(AssertionError("posted")),
                    background=False)
    a.update(_w(), now=0)
    assert a.update(_w("critical", stopped=True), now=1) and len(a.sent) == 1 and not a.enabled


def test_network_errors_are_kept_not_raised():
    def fail(url, p):
        raise OSError("connection refused")
    a = AlertSender("http://x", post=fail, background=False)
    a.update(_w(), now=0)
    a.update(_w("critical", stopped=True), now=1)
    assert "connection refused" in a.errors[0]


def test_webhook_url_from_env_or_dotenv(tmp_path, monkeypatch):
    monkeypatch.delenv(ENV_VAR, raising=False)
    assert webhook_url(tmp_path / ".env") is None
    (tmp_path / ".env").write_text(f'OTHER=1\n{ENV_VAR}="http://localhost:5678/webhook/pdm-alert"\n')
    assert webhook_url(tmp_path / ".env") == "http://localhost:5678/webhook/pdm-alert"
    monkeypatch.setenv(ENV_VAR, "http://env")
    assert webhook_url(tmp_path / ".env") == "http://env"


def test_post_json_reaches_a_real_http_endpoint():
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802 - http.server API
            received.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.handle_request, daemon=True).start()
    a = AlertSender(f"http://127.0.0.1:{server.server_port}/webhook/pdm-alert", background=False,
                    confirm_windows=1)
    a.update(_w(), now=0)
    a.update(_w("warning", prediction="friction", health=48), now=1)
    server.server_close()
    assert received[0]["level"] == "warning" and received[0]["fault"] == "friction" and not a.errors


def test_n8n_workflow_matches_the_tested_message_code():
    wf = json.loads((ROOT / "automation" / "n8n_pdm_alerts.json").read_text(encoding="utf-8"))
    nodes = {n["name"]: n for n in wf["nodes"]}
    code = (ROOT / "automation" / "format_alert.js").read_text(encoding="utf-8").split("\n", 1)[1]
    assert nodes["Format the message"]["parameters"]["jsCode"] == code
    assert nodes["Alert from the PC"]["parameters"]["path"] == "pdm-alert"
    assert set(wf["connections"]) == {"Alert from the PC", "Format the message"}
