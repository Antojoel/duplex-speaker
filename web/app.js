// The browser is the speaker device: echo-cancelled mic up, sentence audio down,
// instant stop on barge-in, automatic reconnect that resumes the same session.
const $ = (id) => document.getElementById(id);
const store = {
  get(k) { try { return localStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch {} },
  del(k) { try { localStorage.removeItem(k); } catch {} },
};
const deviceId = store.get("deviceId") || (() => { const id = "web-" + crypto.randomUUID().slice(0, 8); store.set("deviceId", id); return id; })();
let sessionId = store.get("sessionId");

let ws = null, ctx = null, analyser = null, outRate = 24000;
let state = "idle", online = false, started = false, blockUntil = 0, backoff = 250;
let playing = [], nextTime = 0, currentTurn = -1;
const pendingText = new Map();
let micRms = 0, outLevel = 0;

// ------------------------------------------------------------------ LED ring
const LEDS = 16;
const ring = $("ring");
for (let i = 0; i < LEDS; i++) {
  const a = (i / LEDS) * Math.PI * 2 - Math.PI / 2;
  const c = document.createElementNS("http://www.w3.org/2000/svg", "circle");
  c.setAttribute("cx", 120 + 108 * Math.cos(a)); c.setAttribute("cy", 120 + 108 * Math.sin(a));
  c.setAttribute("r", 7); c.setAttribute("fill", "#222");
  ring.appendChild(c);
}
const COLORS = { idle: [60, 70, 90], listening: [80, 170, 255], thinking: [170, 120, 255], tool: [255, 190, 60],
  speaking: [90, 220, 150], interrupted: [255, 140, 40], offline: [255, 70, 70] };
function drawRing(t) {
  const s = online ? state : "offline";
  const [r, g, b] = COLORS[s] || COLORS.idle;
  [...ring.children].forEach((led, i) => {
    let k = 0.25;
    if (s === "listening") k = 0.35 + Math.min(1, micRms * 12);
    else if (s === "thinking" || s === "tool") k = 0.2 + 0.8 * Math.max(0, Math.cos(i / LEDS * 2 * Math.PI - t / (s === "tool" ? 180 : 120)));
    else if (s === "speaking") k = 0.3 + Math.min(0.7, outLevel * 5);
    else if (s === "offline") k = 0.25 + 0.5 * (Math.sin(t / 250) > 0);
    else if (s === "idle" && started) k = 0.12 + Math.min(0.6, micRms * 8);
    led.setAttribute("fill", `rgb(${r * k | 0},${g * k | 0},${b * k | 0})`);
  });
  $("stateLabel").textContent = started ? s : "tap to start";
  $("micMeter").value = Math.min(1, micRms * 8);
  $("outMeter").value = Math.min(1, outLevel * 5);
  if (analyser) {
    const buf = new Float32Array(analyser.fftSize); analyser.getFloatTimeDomainData(buf);
    let sum = 0; for (const v of buf) sum += v * v; outLevel = Math.sqrt(sum / buf.length);
  }
  requestAnimationFrame(drawRing);
}
requestAnimationFrame(drawRing);

// ------------------------------------------------------------------ log UI
function addLog(role, text) {
  const li = document.createElement("li"); li.className = role; li.textContent = text;
  $("log").appendChild(li); li.scrollIntoView({ block: "end" });
  return li;
}
let assistantLi = null, assistantTurn = -1;
function assistantSays(turn, text) {
  if (turn !== assistantTurn || !assistantLi) { assistantLi = addLog("assistant", ""); assistantTurn = turn; }
  assistantLi.textContent = (assistantLi.textContent + " " + text).trim();
}
function setNet(text, cls) { const n = $("net"); n.textContent = text; n.className = "status " + (cls || ""); }

// ------------------------------------------------------------------ audio out
function stopAll() {
  for (const p of playing) { try { p.src.onended = null; p.src.stop(); } catch {} clearTimeout(p.startTimer); }
  playing = []; nextTime = 0;
}
function playSentence(turn, seq, pcm) {
  if (!ctx) return;
  const f = new Float32Array(pcm.length);
  for (let i = 0; i < pcm.length; i++) f[i] = pcm[i] / 32768;
  const buf = ctx.createBuffer(1, f.length, outRate); buf.copyToChannel(f, 0);
  const src = ctx.createBufferSource(); src.buffer = buf; src.connect(analyser);
  const at = Math.max(ctx.currentTime + 0.02, nextTime);
  nextTime = at + buf.duration;
  const entry = { src, turn, seq };
  const key = `${turn}:${seq}`;
  entry.startTimer = setTimeout(() => {
    send({ type: "playing", turn, seq });
    const text = pendingText.get(key);  // show text only when it is actually being heard
    if (text) { assistantSays(turn, text); pendingText.delete(key); }
  }, (at - ctx.currentTime) * 1000);
  src.onended = () => { playing = playing.filter((p) => p !== entry); send({ type: "played", turn, seq }); };
  src.start(at);
  playing.push(entry);
}

// ------------------------------------------------------------------ socket
function send(obj) { if (ws && ws.readyState === 1) ws.send(JSON.stringify(obj)); }
function connect() {
  if (Date.now() < blockUntil) { setTimeout(connect, blockUntil - Date.now()); return; }
  const url = `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/device`;
  const sock = new WebSocket(url); sock.binaryType = "arraybuffer"; ws = sock;
  setNet("connecting…");
  sock.onopen = () => sock.send(JSON.stringify({ type: "hello", device_id: deviceId, session_id: sessionId }));
  sock.onmessage = (ev) => {
    if (typeof ev.data !== "string") {
      const dv = new DataView(ev.data);
      const turn = dv.getUint32(0, true), seq = dv.getUint32(4, true);
      if (turn < currentTurn) return; // late audio from an interrupted turn
      currentTurn = turn;
      playSentence(turn, seq, new Int16Array(ev.data, 8));
      return;
    }
    const m = JSON.parse(ev.data);
    if (m.type === "restored") {
      // A new session (or a restarted server) numbers its turns from 1 again. Unless this is a reconnect to the same
      // live session, forget the old turn number, or every reply would be dropped as "late audio" (line above).
      if (!(m.reconnect && m.session_id === sessionId)) {
        stopAll(); currentTurn = -1; assistantTurn = -1; assistantLi = null; pendingText.clear();
      }
      online = true; backoff = 250; outRate = m.out_rate || 24000;
      sessionId = m.session_id; store.set("sessionId", sessionId);
      $("consent").checked = !!m.memory_consent; $("dropBtn").disabled = false;
      if (!m.reconnect || !$("log").children.length) {
        $("log").innerHTML = ""; assistantLi = null;
        for (const h of m.history) addLog(h.role, h.text);
      }
      addLog("sys", m.reconnect ? "reconnected · conversation restored" : `session ${sessionId}`);
      setNet(`online · ${sessionId}`, "ok");
      state = m.state;
    } else if (m.type === "state") {
      state = m.state;
    } else if (m.type === "stop_audio") {
      stopAll(); currentTurn = m.turn + 1; addLog("sys", "interrupted");
    } else if (m.type === "sentence") {
      pendingText.set(`${m.turn}:${m.seq}`, m.text);
    } else if (m.type === "transcript") {
      addLog("user", m.text); assistantLi = null;
    } else if (m.type === "job") {
      addLog("sys", `background ${m.tool} ${m.status}`);
    } else if (m.type === "consent") {
      $("consent").checked = m.allowed;
    } else if (m.type === "forgot") {
      addLog("sys", `deleted ${m.count} stored facts`);
    } else if (m.type === "error") {
      addLog("sys", "error: " + m.message);
    }
  };
  sock.onclose = () => {
    if (ws !== sock) return;
    online = false; stopAll(); $("dropBtn").disabled = true;
    const wait = Math.max(backoff, blockUntil - Date.now());
    setNet(`offline · retrying in ${(wait / 1000).toFixed(1)} s`, "bad");
    backoff = Math.min(backoff * 2, 4000);
    setTimeout(connect, wait);
  };
}

// ------------------------------------------------------------------ mic
async function start() {
  if (started) return;
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 } });
  ctx = new AudioContext({ latencyHint: "interactive" });
  await ctx.audioWorklet.addModule("/static/mic-worklet.js");
  const src = ctx.createMediaStreamSource(stream);
  const node = new AudioWorkletNode(ctx, "mic-framer");
  node.port.onmessage = (e) => {
    micRms = e.data.rms;
    if (online && ws.readyState === 1) ws.send(e.data.pcm);
  };
  src.connect(node);
  analyser = ctx.createAnalyser(); analyser.fftSize = 512; analyser.connect(ctx.destination);
  started = true;
  $("startBtn").textContent = "Listening"; $("startBtn").disabled = true;
  connect();
}

$("startBtn").onclick = () => start().catch((e) => addLog("sys", "mic error: " + e.message));
$("speaker").onclick = () => start().catch(() => {});
$("dropBtn").onclick = () => { blockUntil = Date.now() + 5000; addLog("sys", "network drop (5 s)"); ws && ws.close(); };
$("newBtn").onclick = () => { store.del("sessionId"); sessionId = null; $("log").innerHTML = ""; if (ws) ws.close(); };
$("consent").onchange = (e) => send({ type: "consent", allowed: e.target.checked });
$("forgetBtn").onclick = () => send({ type: "forget" });
$("textForm").onsubmit = (e) => {
  e.preventDefault(); const t = $("textIn").value.trim(); if (!t) return;
  if (!started) { start().then(() => setTimeout(() => send({ type: "text_input", text: t }), 600)); }
  else send({ type: "text_input", text: t });
  $("textIn").value = "";
};

// ------------------------------------------------------------------ metrics
async function refreshMetrics() {
  try {
    const m = await (await fetch("/api/metrics")).json();
    const v = m.latency_ms.voice_to_voice, i = m.interruptions, r = m.reconnects;
    const rows = [
      ["voice-to-voice p50 / p95", v.n ? `${v.p50} / ${v.p95} ms (n=${v.n})` : "–"],
      ["speech-to-text p50", m.latency_ms.stt.p50 != null ? `${m.latency_ms.stt.p50} ms` : "–"],
      ["LLM first token p50", m.latency_ms.llm_first_token.p50 != null ? `${m.latency_ms.llm_first_token.p50} ms` : "–"],
      ["barge-ins (in tool call)", `${i.barge_ins} (${i.during_tool_call})`],
      ["false barge-ins / noise ignored", `${i.false_barge_ins} / ${i.noise_ignored}`],
      ["barge-in → cancelled p50", i.cancel_complete_ms.p50 != null ? `${i.cancel_complete_ms.p50} ms` : "–"],
      ["reconnects / replayed", `${r.count} / ${r.resumed_sentences} sentences`],
      ["last session cost", `$${m.cost.last_session_cost_usd}`],
      ["devices / returning", `${m.repeat_usage.devices} / ${m.repeat_usage.returning_devices}`],
    ];
    $("metrics").innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");
  } catch {}
}
setInterval(refreshMetrics, 3000); refreshMetrics();
