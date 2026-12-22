// Browser side of the demo: mic up, agent audio down, and the latency timeline.
"use strict";

const $ = (id) => document.getElementById(id);
const RATE = 16000;
const FRAME = 320; // 20 ms at 16 kHz
const STAGE_NAMES = {
  endpoint: "end of turn detected", llm_ttft: "LLM first token", first_chunk: "first chunk ready",
  tts_ttfb: "TTS first audio", e2e: "caller quiet to answer audio", first_sound: "caller quiet to any agent sound",
  react: "sound to agent pause/duck", quiet: "interruption to agent silent", bargein: "first word to audio stopped",
};
const COUNT_NAMES = {
  bargein: "barge-ins", resumed_after_backchannel: "resumed after backchannel",
  false_interruption_recovered: "resumed after noise", filler_used: "fillers", hedge_fired: "hedged LLM calls",
  hedge_after_error: "main LLM failed, backup used",
  hedge_won_by_backup: "backup LLM won", spec_hit: "speculation hits", spec_miss: "speculation misses",
  premature_commit: "premature turn ends", provider_error: "provider errors",
};

let ws, micCtx, micStream, playCtx, playGain, recog, statsTimer;
let browserTTS = false, ttsLang = "en", playHead = 0, sources = [];
let lastCaller = "", scaleMs = 2000;

// ------------------------------------------------------------------ connection
$("start").onclick = start;
$("stop").onclick = stop;

async function start() {
  $("start").disabled = true;
  const q = new URLSearchParams({ preset: $("preset").value, stt: $("stt").value,
                                  headphones: $("headphones").checked ? "1" : "0" });
  ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws?${q}`);
  ws.binaryType = "arraybuffer";
  ws.onmessage = (m) => (typeof m.data === "string" ? onEvent(JSON.parse(m.data)) : playPCM(m.data));
  ws.onclose = () => { setStatus("not connected"); cleanup(); };
  await new Promise((ok, fail) => { ws.onopen = ok; ws.onerror = fail; });
  setStatus("live", true);
  $("stop").disabled = false;
  $("timeline").innerHTML = "";
  $("log").innerHTML = "";
  try {
    await startMic();
  } catch (e) {
    if (ws.readyState === 1) addLog("error", `Microphone unavailable: ${e.message}`);
    ws.close();
  }
  if (ws.readyState !== 1) { cleanup(); return; } // hung up meanwhile, e.g. a missing API key
  if ($("stt").value === "browser") startRecogniser();
  statsTimer = setInterval(() => ws.readyState === 1 && ws.send(JSON.stringify({ type: "stats" })), 1500);
}

function stop() { ws && ws.close(); }

function cleanup() {
  clearInterval(statsTimer);
  if (recog) { recog.onend = null; recog.stop(); recog = null; }
  micStream && micStream.getTracks().forEach((t) => t.stop());
  micCtx && micCtx.close();
  playCtx && playCtx.close();
  speechSynthesis.cancel();
  micCtx = playCtx = null;
  $("start").disabled = false;
  $("stop").disabled = true;
}

function setStatus(text, live) { $("status").textContent = text; $("status").className = "pill" + (live ? " live" : ""); }

// ------------------------------------------------------------------ microphone
const WORKLET = `
class Tap extends AudioWorkletProcessor {
  process(inputs) { if (inputs[0][0]) this.port.postMessage(inputs[0][0].slice()); return true; }
}
registerProcessor("tap", Tap);`;

async function startMic() {
  micStream = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
  });
  micCtx = new AudioContext({ sampleRate: RATE }); // the browser resamples the mic for us
  await micCtx.audioWorklet.addModule(URL.createObjectURL(new Blob([WORKLET], { type: "text/javascript" })));
  const node = new AudioWorkletNode(micCtx, "tap");
  micCtx.createMediaStreamSource(micStream).connect(node);
  let pending = new Float32Array(0);
  node.port.onmessage = ({ data }) => {
    const joined = new Float32Array(pending.length + data.length);
    joined.set(pending); joined.set(data, pending.length);
    let i = 0;
    for (; i + FRAME <= joined.length; i += FRAME) {
      const pcm = new Int16Array(FRAME);
      let peak = 0;
      for (let j = 0; j < FRAME; j++) {
        const s = Math.max(-1, Math.min(1, joined[i + j]));
        pcm[j] = s * 32767;
        peak = Math.max(peak, Math.abs(s));
      }
      if (ws.readyState === 1) ws.send(pcm.buffer);
      $("micbar").style.width = Math.min(100, peak * 140) + "%";
    }
    pending = joined.slice(i);
  };
}

// ------------------------------------------------------------------ Chrome speech recognition (no key needed)
function startRecogniser() {
  const R = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!R) { addLog("error", "This browser has no speech recognition. Use Chrome, or pick Deepgram."); return; }
  recog = new R();
  recog.lang = $("lang").value;
  recog.continuous = true;
  recog.interimResults = true;
  recog.onresult = (e) => {
    const r = e.results[e.results.length - 1];
    const text = r[0].transcript.trim();
    if (!text) return;
    $("interim").textContent = r.isFinal ? "" : text;
    ws.send(JSON.stringify({ type: "stt", text, final: r.isFinal }));
  };
  recog.onend = () => recog && recog.start(); // Chrome stops after a while; keep listening
  recog.start();
}

// ------------------------------------------------------------------ agent audio
function ensurePlayCtx() {
  if (!playCtx) {
    playCtx = new AudioContext({ sampleRate: RATE });
    playGain = playCtx.createGain();
    playGain.connect(playCtx.destination);
  }
}

function playPCM(buf) {
  ensurePlayCtx();
  const i16 = new Int16Array(buf);
  const ab = playCtx.createBuffer(1, i16.length, RATE);
  const ch = ab.getChannelData(0);
  for (let i = 0; i < i16.length; i++) ch[i] = i16[i] / 32768;
  const src = playCtx.createBufferSource();
  src.buffer = ab;
  src.connect(playGain);
  playHead = Math.max(playHead, playCtx.currentTime + 0.03);
  src.start(playHead);
  playHead += ab.duration;
  sources.push(src);
  src.onended = () => (sources = sources.filter((s) => s !== src));
}

const VOICES = { en: "en-IN", hi: "hi-IN", te: "te-IN" };

function speak(text) { // used when the server runs the mock TTS (no audio bytes)
  const u = new SpeechSynthesisUtterance(text);
  u.lang = VOICES[ttsLang] || "en-IN";
  u.rate = 1.05;
  speechSynthesis.speak(u);
}

function audioControl(action) {
  if (browserTTS) {
    if (action === "pause") speechSynthesis.pause();
    if (action === "resume") speechSynthesis.resume();
    if (action === "stop") speechSynthesis.cancel();
    return;
  }
  if (!playCtx) return;
  if (action === "pause") playCtx.suspend();
  if (action === "resume") playCtx.resume();
  if (action === "duck") playGain.gain.value = 0.3;
  if (action === "unduck") playGain.gain.value = 1;
  if (action === "stop") {
    sources.forEach((s) => { try { s.stop(); } catch (_) {} });
    sources = [];
    playHead = 0;
    playGain.gain.value = 1;
    playCtx.resume();
  }
}

// ------------------------------------------------------------------ events from the agent
function onEvent(ev) {
  switch (ev.type) {
    case "config":
      browserTTS = ev.browser_tts;
      document.body.dataset.fillerMs = ev.filler_ms || "";
      $("meta").textContent = `LLM ${ev.llm} · TTS ${ev.tts}${ev.browser_tts ? " (spoken by the browser)" : ""} · ` +
        `STT ${ev.stt} · VAD ${ev.vad} · end of turn ${ev.smart_turn ? "Smart Turn + words" : "words"} · preset ${ev.preset}`;
      break;
    case "log": addLog(ev.who, ev.msg); break;
    case "audio": audioControl(ev.action); break;
    case "action": ttsLang = ev.lang; break;
    case "agent_chunk": if (browserTTS) speak(ev.text); break;
    case "filler": if (browserTTS) speak(ev.text); break;
    case "caller_turn": lastCaller = ev.text; $("interim").textContent = ""; break;
    case "caller_words": if (!ev.final) $("interim").textContent = ev.text; break;
    case "vad": $("vad").textContent = ev.speaking ? "speaking" : "quiet"; $("vad").className = ev.speaking ? "on" : ""; break;
    case "turn_score": if (ev.unfinished) addMarker("backchannel", `sounded unfinished (score ${ev.finished}), waiting for more`); break;
    case "turn_timing": addTurn(ev); break;
    case "bargein": addMarker("bargein", `barge-in: agent stopped after "${ev.heard || "..."}"`); break;
    case "turn_undone": addMarker("resume", `caller went on after "${ev.text}": unheard answer dropped, sentence rejoined`); break;
    case "backchannel": addMarker("backchannel", `"${ev.text}" heard as a backchannel, agent kept talking`); break;
    case "resume": if (ev.reason === "false_interruption_recovered") addMarker("resume", "noise, not words: agent resumed"); break;
    case "stats": renderStats(ev); break;
  }
}

function addLog(who, msg) {
  const d = document.createElement("div");
  d.className = "line " + who;
  d.innerHTML = `<span class="who"></span><span class="msg"></span>`;
  d.querySelector(".who").textContent = who;
  d.querySelector(".msg").textContent = msg;
  $("log").appendChild(d);
  $("log").scrollTop = $("log").scrollHeight;
}

// ------------------------------------------------------------------ timeline
function addTurn(ev) {
  const ms = (a, b) => (a != null && b != null ? Math.max(0, (b - a) * 1000) : null);
  const total = ms(ev.speech_end, ev.first_audio);
  const commit = ev.commit;
  const token = ev.first_token != null ? Math.max(ev.first_token, commit) : commit;
  const chunk = ev.first_chunk != null ? Math.max(ev.first_chunk, token) : token;
  const segs = [
    ["wait", ev.speech_end, commit], ["llm", commit, token], ["chunk", token, chunk], ["tts", chunk, ev.first_audio],
  ];
  if (total > scaleMs) { scaleMs = Math.ceil(total / 500) * 500; rescale(); }
  const row = document.createElement("div");
  row.className = "turn";
  row.dataset.segs = JSON.stringify(segs.map(([k, a, b]) => [k, ms(ev.speech_end, a), ms(ev.speech_end, b)]));
  row.dataset.filler = ev.filler ? "1" : "";
  row.innerHTML = `<div class="label"></div><div class="track"></div><div class="ms"></div>`;
  row.querySelector(".label").textContent = lastCaller || "(turn)";
  row.querySelector(".label").title = lastCaller;
  row.querySelector(".ms").textContent = Math.round(total) + " ms";
  if (total > 1000) row.querySelector(".ms").classList.add("slow");
  $("timeline").appendChild(row);
  drawRow(row);
  drawAxis();
}

function drawRow(row) {
  const track = row.querySelector(".track");
  track.innerHTML = "";
  for (const [k, a, b] of JSON.parse(row.dataset.segs)) {
    if (b - a < 1) continue;
    const s = document.createElement("div");
    s.className = "seg " + k;
    s.style.left = (a / scaleMs) * 100 + "%";
    s.style.width = ((b - a) / scaleMs) * 100 + "%";
    s.title = `${k}: ${Math.round(b - a)} ms`;
    track.appendChild(s);
  }
  if (row.dataset.filler) {
    const fillerAt = Number(document.body.dataset.fillerMs || 1200);
    const m = document.createElement("div");
    m.className = "mark";
    m.style.left = (fillerAt / scaleMs) * 100 + "%";
    m.title = "filler played here";
    track.appendChild(m);
  }
}

function rescale() { document.querySelectorAll(".turn").forEach(drawRow); }

function drawAxis() {
  let axis = $("timeline").querySelector(".axis");
  if (!axis) {
    axis = document.createElement("div");
    axis.className = "axis";
    axis.innerHTML = "<span></span><div></div><span></span>";
    $("timeline").prepend(axis);
  }
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((f) => `<span>${Math.round(f * scaleMs)}</span>`).join("");
  axis.querySelector("div").innerHTML = ticks;
}

function addMarker(kind, text) {
  const d = document.createElement("div");
  d.className = "event " + kind;
  d.textContent = text;
  $("timeline").appendChild(d);
}

function renderStats({ stages, counts }) {
  const rows = Object.entries(stages).map(([k, v]) =>
    `<tr><td>${STAGE_NAMES[k] || k}</td><td>n=${v.n}</td><td>${Math.round(v.p50)}</td><td>${Math.round(v.p95)}</td></tr>`);
  const c = Object.entries(counts).filter(([k]) => COUNT_NAMES[k])
    .map(([k, v]) => `${COUNT_NAMES[k]}: ${v}`).join(" · ");
  if (c) rows.push(`<tr><td colspan="4">${c}</td></tr>`);
  $("stats").querySelector("tbody").innerHTML =
    rows.length ? `<tr><td></td><td></td><td>p50</td><td>p95</td></tr>` + rows.join("") : "";
}
