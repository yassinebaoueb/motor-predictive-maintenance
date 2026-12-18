// Code of the n8n "Format the message" node (kept here so it can be tested: tests/test_alerts.py).
const a = $json.body ?? $json;
const event = a.event ?? "status";
const icon = event === "ack" ? "👷" : event === "escalation" ? "🚨"
  : ({ critical: "⛔", warning: "⚠️", healthy: "✅" }[a.level] ?? "ℹ️");
let title;
if (a.test) title = "Test alert: PC → n8n → Telegram works";
else if (event === "ack") title = `${a.machine}: alarm acknowledged on site`;
else if (event === "escalation") title = `${a.machine} still ${a.stopped ? "STOPPED" : "CRITICAL"}: nobody acknowledged for ${a.minutes >= 1 ? `${a.minutes} min` : `${Math.round(a.minutes * 60)} s`}`;
else if (a.level === "critical") title = a.stopped ? `${a.machine} STOPPED by the AI` : `${a.machine} is CRITICAL`;
else if (a.level === "warning") title = `${a.machine}: warning, motor slowed down`;
else title = `${a.machine} is back to normal`;
const lines = [`${icon} ${title}`, ""];
if (event === "ack") {
  lines.push("A worker pressed ACK: the alarm is silenced and the team is on it.");
} else if (event === "escalation") {
  lines.push("The alarm is sounding but no worker pressed ACK.", "➡️ Call the on-site team or the maintenance technician now.");
}
if (a.level !== "healthy" || a.test) {
  lines.push(`Fault: ${a.fault} (${Math.round((a.confidence ?? 0) * 100)}% sure)`);
}
if (event === "status" || a.test) {
  lines.push(
    `Health: ${a.health ?? "—"} %`,
    `Motor speed: ${a.speed} %`,
    `Action: ${a.action}`,
    `Status: ${a.previous} → ${a.level}`,
  );
}
lines.push(`Data: ${a.source}`, `Time: ${a.time}`);
if (event === "status" && a.level === "critical") {
  lines.push("", `The workers on site hear the alarm. If nobody presses ACK within ${a.minutes ?? 2} min, you get a reminder.`);
}
return [{ json: { ...a, text: lines.join("\n") } }];
