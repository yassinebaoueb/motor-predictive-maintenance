# Alerts: workers on site, owner anywhere

Picture the rig as a machine in a factory. Two people must know when it goes wrong:

| Who | Where | How they are warned | Needs a network? |
| --- | --- | --- | --- |
| Workers | next to the machine | ESP32 **buzzer** + LEDs (green / yellow / red); they press **ACK** | no |
| Owner | anywhere | **Telegram** message on their phone | yes (free) |

```
ESP32 ──> buzzer + LEDs                          (workers on site, works even without the PC)
  │ USB
  ▼
PC: dashboard or `python -m pdm.rig_stream monitor`
  │ one HTTP POST per event (src/pdm/alerts.py): status change, ACK, or no ACK after 2 min
  ▼
n8n on the PC (free, self-hosted)
  Webhook ──> Format the message ──> Telegram bot ──> owner's phone
```

**Buzzer patterns** (`pdm_alarm` in firmware/esp32_pdm/pdm_core.c):
- warning: one short beep every 2 s for 30 s, then silent (the yellow LED stays on);
- critical / motor stopped: fast alarm for 60 s, then a short reminder every 10 s until RESET;
- **ACK button** (GPIO 4, or the dashboard's 🔕 ACK): silences the buzzer at once, the LEDs stay on. A new
  level (for example warning → critical) sounds again and needs a new ACK.

**Owner messages** (only on a change, never twice the same level within 5 min; a STOP always goes):

| Event | Message | When |
| --- | --- | --- |
| status | `⚠️ warning, motor slowed down` | the warning lasted 3 s (no message for a flicker) |
| status | `⛔ Fan 101 STOPPED by the AI` / `is CRITICAL` | at once |
| ack | `👷 alarm acknowledged on site` | a worker pressed ACK: the owner knows someone is on it |
| escalation | `🚨 still STOPPED: nobody acknowledged for 2 min` + "call the on-site team" | critical, no ACK after 2 min |
| status | `✅ back to normal` | after the repair and RESET |

Each message has the fault, the tree's confidence, health, speed, the action and the time. The 2 min and
5 min are in `params.yaml` (`alerts:`).

Everything is free: the Telegram Bot API costs nothing and n8n's self-hosted Community Edition is free
(n8n Cloud is not, so it is not used).

## Setup (about 15 minutes, once)

### 1. Create the Telegram bot
1. In Telegram, open **@BotFather**, send `/newbot`, choose a name. It answers with a **token**.
   Keep it secret: it only goes into n8n, never into the repository.
2. Open your new bot and press **Start** (a bot may only write to people who wrote to it first).
3. Get your **chat id**: open `https://api.telegram.org/bot<TOKEN>/getUpdates` in your browser
   (your token in place of `<TOKEN>`) and copy the number after `"chat":{"id":`.

### 2. Run n8n (Docker Desktop)
Start Docker Desktop, then in PowerShell (or WSL):

```bash
docker volume create n8n_data
docker run -d --name n8n --restart unless-stopped -p 5678:5678 -v n8n_data:/home/node/.n8n \
  -e GENERIC_TIMEZONE=Africa/Tunis -e TZ=Africa/Tunis docker.n8n.io/n8nio/n8n
```

`--restart unless-stopped`: n8n starts again by itself whenever Docker Desktop starts.
Open http://localhost:5678 and create the local owner account (it stays on your PC).

### 3. Import the workflow
1. Import it, from the n8n editor (**Create workflow** → `...` → **Import from file** →
   `automation/n8n_pdm_alerts.json`) or from the command line:
   `docker cp automation/n8n_pdm_alerts.json n8n:/tmp/wf.json` then
   `docker exec n8n n8n import:workflow --input=/tmp/wf.json`.
2. Open **PdM motor alerts → owner's Telegram**, then the node **Send to the owner's Telegram** →
   Credential → **Create new** → paste the bot token.
3. In the same node, replace `PASTE_YOUR_CHAT_ID` with your chat id.
4. **Save**, then **Publish** the workflow (n8n 3; called **Active** in n8n 1.x). Until then the webhook
   answers 404 "not registered".

### 4. Tell the PC where n8n is
Create a file `.env` at the repository root (it is in .gitignore):

```
PDM_ALERT_WEBHOOK=http://localhost:5678/webhook/pdm-alert
```

Check from WSL: `curl -s -X POST -H "Content-Type: application/json" -d '{"event":"status","machine":"test","level":"warning","previous":"healthy","fault":"test","confidence":1,"health":50,"speed":50,"action":"test","source":"curl","time":"now"}' http://localhost:5678/webhook/pdm-alert`
should make your phone buzz. If WSL cannot reach `localhost:5678`, use the Windows host address
instead: `ip route show default | awk '{print $3}'` gives it (e.g. `http://172.x.x.1:5678/...`).

### 5. Use it
- Dashboard → **⚡ Motor rig** tab: the **Alerts** panel shows `on` and the buzzer state, **🔕 ACK** plays the
  worker's button, and **📱 Send a test alert** checks the whole chain. Every status change is then sent (real motor, recording or simulator: the message says which).
- Without the dashboard: `python -m pdm.rig_stream monitor --port /dev/ttyUSB0` sends the same alerts.

## Demo in front of the jury
1. Motor running, healthy, phone on the table.
2. Tape a coin on the propeller: dashboard → imbalance, the motor slows down, the buzzer beeps,
   the phone gets `⚠️ warning`.
3. More weight: the AI stops the motor, the buzzer sounds the alarm, the phone gets `⛔ STOPPED`.
4. A "worker" presses ACK: the buzzer stops, the phone gets `👷 acknowledged on site`.
   (Or wait 2 min without ACK: the phone gets `🚨 nobody acknowledged`.)
5. Remove the coin, press RESET: the motor restarts, the phone gets `✅ back to normal`.
