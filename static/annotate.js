// Transcription page: one waveform lane per device, speech segments on the lanes, and for every
// segment four lines (as written / yomigana / pitch accent / romaji) and an emotion. Everything is
// saved as you type.
import { EMOTIONS } from "/static/emotions.js";
import { wrapTag, bareTag } from "/static/tags.js";

const $ = (id) => document.getElementById(id);
const EMO = Object.fromEntries(EMOTIONS.map((e) => [e.id, e]));
const COLORS = ["#3b82f6", "#ec4899", "#10b981", "#f59e0b", "#8b5cf6", "#06b6d4", "#ef4444", "#84cc16"];
const FIELDS = [
  { key: "text", tag: "漢字", ph: "What was said, as written (漢字かな交じり)", lang: "ja" },
  { key: "kana", tag: "よみ", ph: "よみがな (ひらがな, a space between words)", lang: "ja" },
  { key: "romaji", tag: "Romaji", ph: "romaji", lang: "ja-Latn" },
];
// What does not belong in a reading line: kanji, digits or Latin letters left in the yomigana;
// anything that is not plain Latin in the romaji. Shown as a warning, never blocked.
const SUSPECT = { kana: /[㐀-鿿々〆A-Za-z0-9０-９]/, romaji: /[^\x00-\x7fāīūēōâîûêô]/ };
const RULER = 24, MAX_PPS = 600, MIN_SEG = 0.05, EDGE_PX = 6;
const EMO_H = 18;                   // the emotion band along the top of every lane, above the waveform
const DEFAULT_EMOTION = "neutral";  // a segment nobody tapped an emotion for

// ---- morae and pitch ----
// The pitch line has one mark per mora of the yomigana: L low, H high, D devoiced (and low), _ not set.
// Devoicing is one fact written three ways, kept in step: ＊ after the mora in the yomigana, D in the
// pitch line, a capital vowel in the romaji (し＊ / D / shI).
const SMALL_KANA = "ゃゅょぁぃぅぇぉゎャュョァィゥェォヮ", ALONE = "んっーンッ";
const isKana = (c) => (c >= "ぁ" && c <= "ゖ") || (c >= "ァ" && c <= "ヺ") || c === "ー";
const PITCH_NAME = { L: "low", H: "high", D: "devoiced, low", _: "not set" };

// [{ k: "きょ", end: index just after the mora (and its ＊), dev: has ＊, word: which space-separated word }]
function morae(kana) {
  const out = [];
  let word = 0, gap = false;
  for (let i = 0; i < kana.length; i++) {
    const c = kana[i], last = out[out.length - 1], touching = last && last.end === i;
    if (/\s/.test(c)) { gap = true; continue; }
    if (gap && out.length) word++;
    gap = false;
    if (c === "＊" || c === "*") {
      if (touching && !last.dev) { last.dev = true; last.end = i + 1; }
    } else if (!isKana(c)) {
      continue;  // punctuation, or something that should not be in a reading
    } else if (SMALL_KANA.includes(c) && touching && !last.dev && !ALONE.includes(last.k)) {
      last.k += c;  // きょ, てぃ: one mora
      last.end = i + 1;
    } else {
      out.push({ k: c, end: i + 1, dev: false, word });
    }
  }
  return out;
}
function pitchOf(s, M = morae(s.kana)) {
  const p = [...s.pitch.replace(/\s/g, "")];
  return M.map((m, i) => ("LHD".includes(p[i] || "?") ? p[i] : "_"));
}
function formatPitch(M, p) {  // grouped like the words of the yomigana
  let out = "";
  M.forEach((m, i) => { out += (i && m.word !== M[i - 1].word ? " " : "") + p[i]; });
  return out;
}
// New yomigana: morae that did not change (from the front and from the back) keep their pitch mark.
function setKana(s, kana) {
  const oldM = morae(s.kana), oldP = pitchOf(s, oldM), M = morae(kana);
  let a = 0, b = 0;
  while (a < oldM.length && a < M.length && oldM[a].k === M[a].k) a++;
  while (b < oldM.length - a && b < M.length - a && oldM[oldM.length - 1 - b].k === M[M.length - 1 - b].k) b++;
  const p = M.map((m, i) => (i < a ? oldP[i] : i >= M.length - b ? oldP[oldM.length - (M.length - i)] : "_"));
  M.forEach((m, i) => { if (m.dev) p[i] = "D"; else if (p[i] === "D") p[i] = "L"; });
  s.kana = kana;
  s.pitch = formatPitch(M, p);
}
const FONT = '-apple-system, "Hiragino Sans", system-ui, sans-serif';

const sid = new URLSearchParams(location.search).get("s");
const api = (p = "") => `/api/annotate/s/${encodeURIComponent(sid)}${p}`;
const JSON_HEADERS = { "content-type": "application/json" };

let info, tracks = [], segs = [], duration = 0.1, rev = 0;
const WRITER = (globalThis.crypto?.randomUUID?.() ?? Math.random().toString(16).slice(2)).replaceAll("-", "").slice(0, 32);  // this page load: the server tells its own retry from another window
let pps = 50, laneH = 96, t = 0;       // zoom (px per second), lane height (px), playhead (s)
let sel = null, active = null, listen = "track", filter = null, showTapped = false;
let drag = null, undo = [], textUndoFor = null;
// Pilot mode (info.pilot): three tasks, one text line, no emotions. Segments carry `flag` (a VAD
// crosstalk_suspect inside the turn) and `reviewed`; the lanes are coloured by that instead of by emotion.
let PILOT = null, queueOnly = false;
const PKIND = {
  flagged: { id: "flagged", en: "check", ja: "", emoji: "⚠", color: "#b45309" },
  reviewed: { id: "reviewed", en: "reviewed", ja: "", emoji: "✓", color: "#047857" },
  plain: { id: "plain", en: "", ja: "", emoji: "", color: "#475569" },
};
const kindOf = (s) => (s.flag ? (s.reviewed ? "reviewed" : "flagged") : "plain");
const needsReview = (s) => !!s.flag && !s.reviewed;

const cv = $("cv"), ctx = cv.getContext("2d"), scroller = $("scroller"), spacer = $("spacer"), list = $("list");
let W = 0, H = 0, css = {};

// ---------------- small helpers ----------------
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const newId = () => crypto.getRandomValues  // 16 hex digits: ids must stay unique among thousands of segments
  ? [...crypto.getRandomValues(new Uint8Array(8))].map((b) => b.toString(16).padStart(2, "0")).join("")
  : (Math.random().toString(16).slice(2) + "0".repeat(16)).slice(0, 16);
const segById = (id) => segs.find((s) => s.id === id);
const trackOf = (dev) => tracks.find((x) => x.device === dev);
const newSeg = (device, start, end, emotion = tappedEmotion(device, start, end)) =>
  ({ id: newId(), device, start, end, emotion, text: "", kana: "", pitch: "", romaji: "", flag: "", reviewed: false, asr: false,
     ...noRatings() });
// ---- ratings of a segment, in three dimensions (the side panel; transcript.tsv columns in tools/annotate.py) ----
// Affective: valence and arousal, set together on the Affect Grid. Cognitive and social: 1-9 scales and yes/no flags.
// A scale is null until rated, a flag false until marked.
const RATING_SCALES = [
  { k: "engagement", dim: "cognitive", en: "Engagement", ja: "関与", lo: "disengaged 無関心", hi: "engaged 熱中", code: "E",
    tip: "How involved the speaker is in the conversation (includes attention)" },
  { k: "cognitive_load", dim: "cognitive", en: "Cognitive load", ja: "認知負荷", lo: "effortless 楽", hi: "high effort 高負荷", code: "L",
    tip: "How much mental effort speaking takes: searching for words, thinking hard, hesitating" },
  { k: "certainty", dim: "cognitive", en: "Certainty", ja: "確信度", lo: "uncertain 不確か", hi: "confident 確信", code: "C",
    tip: "How sure the speaker sounds of what they are saying" },
  { k: "confused", dim: "cognitive", flag: true, en: "Confused", ja: "混乱", tip: "The speaker seems confused or lost" },
  { k: "drowsy", dim: "cognitive", flag: true, en: "Drowsy", ja: "眠気", tip: "The speaker seems sleepy or tired" },
  { k: "dominance", dim: "social", en: "Dominance", ja: "支配性", lo: "submissive 従属", hi: "dominant 支配", code: "D",
    tip: "How the speaker acts toward the others: leading, interrupting, deciding (dominant) or deferring, following (submissive)" },
  { k: "rapport", dim: "social", en: "Rapport", ja: "親密さ", lo: "cold, distant 疎遠", hi: "warm, connected 親密", code: "R",
    tip: "How warm and connected the speaker is with the others" },
  { k: "politeness", dim: "social", en: "Politeness", ja: "丁寧さ", lo: "blunt, rude 無礼", hi: "very polite 丁寧", code: "P",
    tip: "How polite the speaker is toward the others" },
];
const FLAGS = RATING_SCALES.filter((r) => r.flag).map((r) => r.k);
const RATINGS = ["valence", "arousal", ...RATING_SCALES.map((r) => r.k)];
const DIMS = { affect: ["valence", "arousal"], cognitive: [], social: [] };
for (const r of RATING_SCALES) DIMS[r.dim].push(r.k);
const rating = (v) => (Number.isInteger(+v) && +v >= 1 && +v <= 9 && v !== "" && v != null ? +v : null);
const isFlag = (k) => FLAGS.includes(k);
function noRatings() { return Object.fromEntries(RATINGS.map((k) => [k, isFlag(k) ? false : null])); }
const readRatings = (s) => Object.fromEntries(RATINGS.map((k) => [k, isFlag(k) ? s[k] === true : rating(s[k])]));
const unrated = (s, keys) => keys.every((k) => (isFlag(k) ? !s[k] : s[k] == null));

// ---- emotion ----
// Every segment has one. It starts as what the speaker had tapped during most of the segment while
// recording (neutral when nothing was tapped) and from then on it is the annotator's to change.
// "Most" is the longest TOTAL time per emotion (two 2 s stretches beat one 3 s stretch); a tie goes to the emotion
// tapped first in the segment, then to the lower id. Same rule as _emotion_for in tools/annotate.py.
function tappedEmotion(device, start, end) {
  const total = {}, first = {};
  for (const [a, b, emo] of trackOf(device)?.emotions ?? []) {
    const ov = Math.min(end, b) - Math.max(start, a);
    if (ov > 1e-9) { total[emo] = (total[emo] ?? 0) + ov; first[emo] = Math.min(first[emo] ?? Infinity, Math.max(start, a)); }
  }
  const key = (k) => Math.round(total[k] * 1e6);
  const emos = Object.keys(total).sort((x, y) => key(y) - key(x) || first[x] - first[y] || (x < y ? -1 : x > y ? 1 : 0));
  return emos[0] ?? DEFAULT_EMOTION;
}
// An id that is no longer in emotions.js is kept as it is and shown by its id.
const emoOf = (id) => PKIND[id] || EMO[id] || { id, en: id, ja: "", emoji: "", color: css.muted };
const emoLabel = (e) => `${e.emoji} ${e.en}`.trim();
// The emotion colours are dark (white text sits on them). As the see-through fill of a segment they
// would vanish on a dark page, so there the fill uses the colour mixed half-way to white.
const lightened = {};
function emoTint(e) {
  if (!css.dark || !/^#[0-9a-f]{6}$/i.test(e.color)) return e.color;
  return lightened[e.color] ??= "#" + [1, 3, 5].map((i) =>
    Math.round((parseInt(e.color.slice(i, i + 2), 16) + 255) / 2).toString(16).padStart(2, "0")).join("");
}
const sortSegs = () => segs.sort((a, b) => a.start - b.start || a.device.localeCompare(b.device));
const shownSegs = () => segs.filter((s) => (!filter || s.device === filter) && (!queueOnly || needsReview(s)));
const rows = new Map();   // segment id -> its row, also while a filter keeps it out of the list
const rowOf = (id) => { const r = rows.get(id); return r?.isConnected ? r : null; };
const fieldEl = (id, f) => rowOf(id)?.els[f];

function fmt(x, digits = 1) {
  const u = Math.round(Math.max(0, x) * 10 ** digits), per = 60 * 10 ** digits;
  const m = Math.floor(u / per), s = ((u % per) / 10 ** digits).toFixed(digits).padStart(digits ? digits + 3 : 2, "0");
  return m >= 60 ? `${Math.floor(m / 60)}:${String(m % 60).padStart(2, "0")}:${s}` : `${m}:${s}`;
}

function toast(text, kind = "info", ms = 4000) {
  const d = document.createElement("div");
  d.className = `msg ${kind}`;
  d.textContent = text;
  $("msgs").append(d);
  setTimeout(() => d.remove(), ms);
}

function readTheme() {
  const s = getComputedStyle(document.documentElement);
  for (const k of ["card", "fg", "muted", "line", "soft", "warn"]) css[k] = s.getPropertyValue(`--${k}`).trim();
  css.dark = matchMedia("(prefers-color-scheme: dark)").matches;
}

// ---------------- shared server: who is signed in, what is scheduled and assigned (absent on a local run) ----------------
const schedText = (sc) => sc ? [sc.team, sc.session_number != null ? `#${sc.session_number}` : ""].filter(Boolean).join(" ") : "";
const assignText = (a) => a ? [a.role, a.pilot_id, a.due ? `due ${a.due}` : ""].filter(Boolean).join(" ") : "";

async function showWho() {
  const r = await fetch("/auth/me").catch(() => null);
  if (r?.status !== 200) return;   // a local run has no login (204)
  const u = await r.json();
  const bar = $("who");
  bar.replaceChildren();
  if (u.dev) {
    const d = document.createElement("span");
    d.className = "dev";
    d.textContent = "DEV LOGIN";
    d.title = "No real authentication: every request is this user. Only for trying the tool by hand.";
    bar.append(d);
  }
  const t = document.createElement("span");
  t.textContent = `${u.name}${u.name !== u.code ? ` (${u.code})` : ""} · ${u.role}`;   // the code names their files
  bar.append(t);
  if (u.role === "admin") {
    const l = document.createElement("a");
    l.href = "/annotate/report";
    l.textContent = "Progress";
    bar.append(l);
  }
  if (u.logout) {   // a real login (not the dev bypass): the way out
    const b = document.createElement("button");
    b.className = "ghost small";
    b.textContent = "Sign out";
    b.onclick = async () => {
      if (info && !(await flushSave()) && !confirm("Not everything on this page is saved. Sign out anyway? What is not saved is lost.")) return;
      const r = await fetch("/auth/logout", { method: "POST", headers: JSON_HEADERS, body: "{}" }).catch(() => null);
      if (!r?.ok) return toast("You are still signed in: the server cannot be reached.", "err", 8000);
      dirty = false;   // decided above: no second question on leaving
      location.href = "/auth/login";
    };
    bar.append(b);
  }
  bar.hidden = false;
}

// "Mark done": the annotator's own statement that this assignment is finished (shared server, when it is assigned to them)
let isDone = false;
function doneInit() {
  const b = $("doneBtn");
  b.hidden = !info.assignment;
  isDone = info.assignment?.status === "done";
  b.textContent = isDone ? "Done ✓ (reopen)" : "Mark done";
  b.onclick = async () => {
    const empty = segs.filter((s) => !s.text.trim()).length, asr = segs.filter((s) => s.asr && s.text.trim()).length, flagged = PILOT ? segs.filter(needsReview).length : 0;
    const left = [empty && `${empty} without text`, asr && `${asr} with speech recognizer text nobody checked`, flagged && `${flagged} flagged and not reviewed`].filter(Boolean);
    if (!isDone && (left.length || !segs.length) &&
        !confirm(`${segs.length ? `Of the ${segs.length} segments, ${left.join(", ")}` : "There are no segments yet"}. Mark this recording as done anyway?`)) return;
    b.disabled = true;
    try {
      if (!isDone && !(await flushSave())) return toast("Not marked as done: not everything is saved yet. Try again once it says Saved.", "err", 8000);
      const r = await fetch(api("/done"), { method: "POST", headers: JSON_HEADERS, body: JSON.stringify({ done: !isDone, as: info.as }) }).catch(() => null);
      const j = await r?.json().catch(() => null);
      if (!r?.ok || !j) return toast(`The server did not take this: ${reason(j) || (r ? `HTTP ${r.status}` : "it cannot be reached")}`, "err", 8000);
      isDone = j.done;
      b.textContent = isDone ? "Done ✓ (reopen)" : "Mark done";
    } finally {
      b.disabled = false;
    }
  };
}

// ---------------- session list ----------------
async function showPicker(error) {
  $("picker").hidden = false;
  if (error) toast(error, "err", 12000);
  const r = await fetch("/api/annotate/sessions").catch(() => null), all = await r?.json().catch(() => null);
  if (r?.status === 401) return signInHere();
  if (!r?.ok || !Array.isArray(all)) {
    $("noSessions").hidden = false;
    $("noSessions").textContent = `The recordings could not be listed: ${reason(all) || (r ? `HTTP ${r.status}` : "the server cannot be reached")}. Reload the page to try again.`;
    return;
  }
  $("noSessions").hidden = all.length > 0;
  $("sessions").replaceChildren(...all.map((s) => {
    const a = document.createElement("a");
    a.className = "card an-sess";
    a.href = `/annotate?s=${encodeURIComponent(s.id)}`;
    a.innerHTML = '<div class="grow"><b></b><div class="muted"></div></div><span class="flag"></span>';
    a.querySelector("b").textContent = s.name;
    const when = s.started_at_ms ? new Date(s.started_at_ms).toLocaleString([], { dateStyle: "medium", timeStyle: "short" }) : "";
    a.querySelector(".muted").textContent = [when, s.duration != null ? fmt(s.duration, 0) : "", s.tracks.join(", "),
      s.timeline === "aligned" ? "aligned" : "", schedText(s.schedule), assignText(s.assignment)].filter(Boolean).join(" · ");
    const flag = a.querySelector(".flag");
    const done = s.assignment?.status === "done";
    flag.textContent = s.broken ? "session.json unreadable" : s.unavailable ? "not available here" : s.unreadable ? "transcript unreadable" : (s.segments ? `${s.done} / ${s.segments}` : "not started") + (done ? " · done ✓" : "");
    flag.classList.toggle("ok", !s.unreadable && (done || (s.segments > 0 && s.done === s.segments)));
    return a;
  }));
}

// ---------------- open a session ----------------
async function openSession() {
  const r = await fetch(api()).catch(() => null), j = await r?.json().catch(() => null);
  if (r?.status === 401) return signInHere();
  if (!r?.ok || !j) {  // 404: no such session; anything else carries the reason (pilot mode refuses a recording it cannot use)
    return showPicker(!r ? "The server cannot be reached. Reload the page to try again." : r.status === 404 ? `Session "${sid}" was not found.`
      : reason(j) || `Session "${sid}" could not be opened (HTTP ${r.status}).`);
  }
  info = j;
  document.title = `${info.name} · Transcribe`;
  $("title").textContent = info.name;
  $("sched").textContent = [schedText(info.schedule), assignText(info.assignment)].filter(Boolean).join(" · ");
  doneInit();
  $("editor").hidden = false;
  readTheme();

  tracks = info.tracks.map((x, i) => ({ ...x, color: COLORS[i % COLORS.length], mips: null }));
  segs = info.transcript.segments.filter((s) => trackOf(s.device)).map((s) => ({
    id: s.id || newId(), device: s.device, start: +s.start, end: +s.end,
    emotion: s.emotion || tappedEmotion(s.device, +s.start, +s.end),  // transcripts from before emotions were editable
    text: s.text || "", kana: s.kana || "", pitch: s.pitch || "", romaji: s.romaji || "",
    flag: s.flag || "", reviewed: !!s.reviewed, asr: !!s.asr,
    ...readRatings(s) }));
  PILOT = info.pilot || null;
  sortSegs();
  rev = info.transcript.rev;
  duration = Math.max(0.1, ...tracks.map((x) => x.duration));
  active = tracks[0]?.device ?? null;
  showTapped = tracks.some((x) => x.emotions.some((e) => e[2] !== DEFAULT_EMOTION));
  laneH = EMO_H + (tracks.length <= 2 ? 120 : tracks.length <= 4 ? 92 : 72);

  if (info.damaged?.length) {
    notice("damaged", `The audio of ${info.damaged.join(", ")} cannot be read: the file is damaged or empty. Tell whoever keeps the recordings.`);
  }
  if (info.damaged_files?.length) {
    const lost = { "emotions.tsv": "the emotions that were tapped", "markers.tsv": "the markers", "alignment.json": "the sync chirps", "video.json": "the face videos" };
    notice("hints", `Damaged in this recording's folder: ${info.damaged_files.join(", ")}. The page works without ${info.damaged_files.map((f) => lost[f]).join(", ")}. Tell whoever keeps the recordings.`);
  }
  if (info.unaligned_transcript) {
    notice("unaligned", "There is a transcript of this recording from before its tracks were aligned. Its times do not fit any more, so it is not shown here; the file is still in the recording's folder.");
  }
  const hidden = Object.entries(info.hidden || {});
  if (hidden.length) {  // the server keeps these on every save; the page just cannot show a segment without its track
    banner("No audio for " + hidden.map(([d, n]) => `${d} (${n} segment${n === 1 ? "" : "s"})`).join(", ") +
      ": their transcript is kept as it is and comes back when the audio does.");
  } else if (!tracks.length) banner("No audio was found in this session.");
  else if (info.timeline === "raw" && tracks.length > 1) {
    banner("These tracks are not aligned yet, so each one starts at its own zero. Run tools.align first: " +
      "a transcript made now stays on the unaligned tracks.");
  }
  if (!info.readings && !PILOT) {
    $("hint").hidden = false;
    $("hint").textContent = "よみがな is not drafted automatically on this machine (romaji still is). " +
      "To turn it on: pip install fugashi unidic-lite, then restart.";
  }
  $("listen").hidden = !info.mix;
  if (PILOT) pilotInit();
  sideInit();

  $("gutter").replaceChildren(...tracks.map((tr) => {
    const b = document.createElement("button");
    b.className = "an-track";
    b.dataset.device = tr.device;
    b.title = "Listen to this track";
    b.style.height = `${laneH}px`;
    b.style.setProperty("--c", tr.color);
    b.innerHTML = "<i></i><span><b></b><small></small></span>";
    b.querySelector("b").textContent = tr.speaker;
    b.querySelector("small").textContent = tr.speaker !== tr.device ? tr.device : "";
    b.onclick = () => setActive(tr.device);
    return b;
  }));
  if (tracks.length > 1) {
    $("filter").hidden = false;
    $("filter").replaceChildren(...[null, ...tracks].map((tr) => {
      const b = document.createElement("button");
      b.className = "chip";
      b.textContent = tr ? tr.speaker : "All speakers";
      b.onclick = () => { filter = tr ? tr.device : null; dropHiddenSel(); renderList(); };
      b.dataset.device = tr ? tr.device : "";
      return b;
    }));
  }

  layout();
  setZoom(Math.max(W / duration, 50));
  setActive(active);
  renderList();
  tracks.forEach(loadPeaks);
  new ResizeObserver(() => { layout(); setZoom(pps); }).observe(scroller);
  if (!FIELD_SIZING) {
    let width = 0;
    new ResizeObserver(() => { if (list.clientWidth !== width) { width = list.clientWidth; look(); } }).observe(list);
  }
  requestAnimationFrame(tick);
}

// The banner has one line per subject, so what was said when the page opened is still there after a problem with saving came
// and went. `content`: texts and elements; none: that line goes.
const notices = new Map();
function notice(key, ...content) {
  if (content.length) notices.set(key, content); else if (!notices.delete(key)) return;
  $("banner").replaceChildren(...[...notices.values()].map((c) => {
    const p = document.createElement("p");
    p.append(...c);
    return p;
  }));
  $("banner").hidden = !notices.size;
}
const banner = (text) => notice("open", text);
function link(text, href) {   // in a new tab: this page may hold what is not saved yet
  const a = document.createElement("a");
  return Object.assign(a, { textContent: text, href, target: "_blank" });
}

// The server sends (min, max) per ~5 ms. Halve it repeatedly so any zoom level reads ~1 value per pixel.
async function loadPeaks(tr) {
  const r = await fetch(tr.peaks).catch(() => null), raw = r?.ok ? await r.arrayBuffer().catch(() => null) : null;
  if (!raw) return toast(`The waveform of ${tr.speaker} could not be loaded. Reload the page to try again.`, "err", 8000);
  const buf = new Int8Array(raw);
  let n = buf.length >> 1, lo = new Int8Array(n), hi = new Int8Array(n);
  for (let i = 0; i < n; i++) { lo[i] = buf[2 * i]; hi[i] = buf[2 * i + 1]; }
  const mips = [{ lo, hi, n }];
  while (n > 2048) {
    const m = Math.ceil(n / 2), a = new Int8Array(m), b = new Int8Array(m);
    for (let i = 0; i < m; i++) {
      const j = 2 * i, k = Math.min(j + 1, n - 1);
      a[i] = Math.min(lo[j], lo[k]);
      b[i] = Math.max(hi[j], hi[k]);
    }
    lo = a; hi = b; n = m;
    mips.push({ lo, hi, n });
  }
  tr.mips = mips;
  draw();
}

// ---------------- timeline: layout, zoom, painting ----------------
function layout() {
  W = scroller.clientWidth;
  H = RULER + tracks.length * laneH;
  const dpr = window.devicePixelRatio || 1;
  cv.width = Math.round(W * dpr);
  cv.height = Math.round(H * dpr);
  cv.style.width = `${W}px`;
  cv.style.height = `${H}px`;
  spacer.style.height = `${H}px`;
}

function setZoom(next, anchorX = W / 2) {
  const fit = W / duration;  // never zoom out further than the whole recording
  next = fit >= MAX_PPS ? fit : clamp(next, fit, MAX_PPS);
  const at = (scroller.scrollLeft + anchorX) / pps;
  pps = next;
  spacer.style.width = `${Math.max(W, Math.ceil(duration * pps))}px`;
  scroller.scrollLeft = at * pps - anchorX;
  placePlayhead(true);
  draw();
}

let drawQueued = false;
function draw() {
  if (drawQueued) return;
  drawQueued = true;
  requestAnimationFrame(() => { drawQueued = false; paint(); });
}

function paint() {
  if (!info) return;
  const dpr = window.devicePixelRatio || 1, x0 = scroller.scrollLeft;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);
  ctx.textBaseline = "middle";

  // ruler
  ctx.fillStyle = css.soft;
  ctx.fillRect(0, 0, W, RULER);
  const step = [0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1800].find((s) => s * pps >= 72) || 3600;
  ctx.font = `11px ${FONT}`;
  ctx.fillStyle = css.muted;
  for (let k = Math.floor(x0 / pps / step); k * step <= (x0 + W) / pps; k++) {
    const x = Math.round(k * step * pps - x0);
    ctx.fillRect(x, RULER - 8, 1, 8);
    ctx.fillText(fmt(k * step, step < 1 ? 1 : 0), x + 4, RULER / 2 - 1);
  }

  tracks.forEach((tr, i) => paintLane(tr, RULER + i * laneH, x0));

  // admin markers and sync chirps
  for (const m of info.marks) {
    const x = Math.round(m.t * pps - x0);
    if (x < -80 || x > W) continue;
    ctx.fillStyle = m.kind === "chirp" ? css.muted : css.warn;
    ctx.globalAlpha = 0.6;
    ctx.fillRect(x, RULER, 1, H - RULER);
    ctx.globalAlpha = 1;
    ctx.fillText(m.kind === "chirp" ? "♪ chirp" : `⚑ ${m.label}`, x + 4, H - 8);
  }
}

// A lane, top to bottom: the emotion band (one coloured span with its name per segment), then the
// waveform with the segments over it, then a thin strip of what the speaker had tapped while recording.
function paintLane(tr, y, x0) {
  const mid = y + EMO_H + (laneH - EMO_H) / 2, amp = (laneH - EMO_H) / 2 - 8;
  ctx.save();
  ctx.beginPath();
  ctx.rect(0, y, W, laneH);
  ctx.clip();
  ctx.fillStyle = css.soft;
  ctx.fillRect(0, y, W, EMO_H);
  ctx.fillStyle = css.line;
  ctx.fillRect(0, y, W, 1);

  if (tr.mips) {
    const bins0 = tr.peaks_rate / pps;  // finest-level values per pixel
    let k = 0;
    while (k + 1 < tr.mips.length && bins0 / 2 ** (k + 1) >= 1) k++;
    const m = tr.mips[k], bpp = bins0 / 2 ** k;
    ctx.fillStyle = tr.color;
    ctx.globalAlpha = tr.device === active ? 1 : 0.55;
    for (let x = 0; x < W; x++) {
      const a = Math.floor((x0 + x) * bpp);
      if (a >= m.n) break;
      const b = Math.min(m.n, Math.max(a + 1, Math.floor((x0 + x + 1) * bpp)));
      let lo = 127, hi = -128;
      for (let j = a; j < b; j++) { if (m.lo[j] < lo) lo = m.lo[j]; if (m.hi[j] > hi) hi = m.hi[j]; }
      const y1 = mid - (hi / 127) * amp, y2 = mid - (lo / 127) * amp;
      ctx.fillRect(x, y1, 1, Math.max(1, y2 - y1));
    }
    ctx.globalAlpha = 1;
  }

  if (showTapped && !PILOT) {  // what the participant had tapped, as a strip along the bottom of the lane
    for (const [a, b, emo] of tr.emotions) {
      const xa = a * pps - x0, xb = b * pps - x0;
      if (xb < 0 || xa > W) continue;
      ctx.fillStyle = EMO[emo]?.color || css.muted;
      ctx.fillRect(xa, y + laneH - 4, xb - xa, 4);
    }
  }

  for (const s of segs) {
    if (s.device === tr.device) paintSeg(y, s.start * pps - x0, s.end * pps - x0, s.id === sel, s.text, PILOT ? kindOf(s) : s.emotion);
  }
  if (drag?.kind === "new" && drag.ghost && drag.tr === tr) {
    const [a, b] = drag.ghost;
    paintSeg(y, a * pps - x0, b * pps - x0, true, "", PILOT ? "plain" : tappedEmotion(tr.device, a, b));
  }
  ctx.restore();
}

// One segment, in the colour of its emotion from its start to its end: a solid span with the emotion's
// name in the band on top, and a see-through fill over the waveform below it.
function paintSeg(y, xa, xb, on, text, emotion) {
  if (xb < 0 || xa > W) return;
  const empty = !text.trim(), e = emoOf(emotion), left = Math.max(xa, 0), top = y + EMO_H;
  ctx.fillStyle = emoTint(e);
  ctx.globalAlpha = on ? 0.38 : empty ? 0.14 : 0.24;
  ctx.fillRect(xa, top, xb - xa, laneH - EMO_H);
  ctx.globalAlpha = 1;
  ctx.fillStyle = e.color;
  ctx.fillRect(xa, y + 1, xb - xa, EMO_H - 1);
  ctx.strokeStyle = on ? css.fg : emoTint(e);
  ctx.lineWidth = on ? 2 : 1;
  ctx.setLineDash(empty && !on ? [4, 3] : []);  // dashed = nothing typed yet
  ctx.strokeRect(xa + 0.5, y + 1.5, Math.max(1, xb - xa - 1), laneH - 2);
  ctx.setLineDash([]);
  if (xb - left > 16) {  // the emotion's name, kept in view while its span scrolls off to the left
    ctx.save();
    ctx.beginPath();
    ctx.rect(left + 1, y + 1, xb - left - 2, EMO_H - 1);
    ctx.clip();
    ctx.fillStyle = "#fff";
    ctx.font = `600 11px ${FONT}`;
    ctx.fillText(emoLabel(e), left + 5, y + EMO_H / 2 + 1);
    ctx.restore();
  }
  if (!empty && xb - left > 28) {
    ctx.save();
    ctx.beginPath();
    ctx.rect(left + 2, top + 3, xb - left - 4, 18);
    ctx.clip();
    ctx.fillStyle = css.card;
    ctx.globalAlpha = 0.82;
    ctx.fillRect(left + 2, top + 3, xb - left - 4, 18);
    ctx.globalAlpha = 1;
    ctx.fillStyle = css.fg;
    ctx.font = `12px ${FONT}`;
    ctx.fillText(text, left + 6, top + 12.5);
    ctx.restore();
  }
}

let lastPh = -1, lastClock = "";
function placePlayhead(force) {
  const x = Math.round(t * pps * 2) / 2;
  if (force || x !== lastPh) {
    lastPh = x;
    $("ph").style.transform = `translateX(${x}px)`;
  }
  const c = `${fmt(t)} / ${fmt(duration)}`;
  if (c !== lastClock) $("clock").textContent = lastClock = c;
}

// ---------------- audio ----------------
const audio = new Audio();
audio.preload = "auto";
let srcUrl = "", pendingSeek = null, stopAt = null, loopFrom = 0;

function setSource() {
  const url = listen === "mix" && info.mix ? info.mix : trackOf(active)?.audio;
  if (!url || url === srcUrl) return;
  const wasPlaying = !audio.paused;
  srcUrl = url;
  audio.src = url;
  audio.defaultPlaybackRate = audio.playbackRate = +$("speed").value;
  pendingSeek = t;  // every track shares the timeline: carry on from the same moment
  if (wasPlaying) audio.play().catch(() => {});
}
audio.addEventListener("loadedmetadata", () => {
  if (pendingSeek != null) audio.currentTime = pendingSeek;
  pendingSeek = null;
});
audio.addEventListener("play", () => { $("play").textContent = "❚❚"; });
audio.addEventListener("pause", () => { $("play").textContent = "▶"; });
// Why the browser could not load a track or a face video: what the server says about it, or "" if the file is there and
// this browser cannot play it. A media element itself never tells.
async function whyNot(url) {
  try {
    const r = await fetch(url, { headers: { Range: "bytes=0-0" } });
    if (r.status === 401) signedOut();
    return r.ok ? "" : r.status === 401 ? "you are signed out" : reason(await r.json().catch(() => null)) || `HTTP ${r.status}`;
  } catch {
    return "the server cannot be reached";
  }
}
audio.addEventListener("error", async () => {
  if (!srcUrl) return;
  const url = srcUrl;
  srcUrl = "";   // the next Play asks for it again (a failed element never does): the server may be back, or somebody signed in
  audio.pause();
  const why = await whyNot(url);
  toast(`This track could not be played${why && `: ${why}`}.`, "err");
});

function seek(x) {
  t = clamp(x, 0, duration);
  if (audio.readyState >= 1) audio.currentTime = t; else pendingSeek = t;
  placePlayhead();
}
function play() {
  setSource();   // both do nothing unless loading failed
  setFace();
  audio.play().catch(() => {});
}
function toggle() {
  if (!audio.paused) return audio.pause();
  stopAt = null;
  if (t >= duration - 0.05) seek(0);
  play();
}
function playSeg(s, from = s.start) {
  setActive(s.device);
  stopAt = s.end;
  loopFrom = s.start;
  seek(from);
  play();
}
function toggleSeg(s) {  // pause, or hear it again: back up a little so the last words repeat
  if (!audio.paused) return audio.pause();
  const inside = active === s.device && t > s.start && t < s.end - 0.1;
  playSeg(s, inside ? Math.max(s.start, t - 1.5) : s.start);
}

function setActive(dev) {
  active = dev;
  for (const b of $("gutter").children) b.classList.toggle("on", b.dataset.device === dev);
  setSource();
  setFace();
  draw();
}

let nowId = null;
function tick() {
  if (!audio.paused && audio.readyState >= 1 && pendingSeek == null && !audio.seeking) {
    t = audio.currentTime;
    if (stopAt != null && t >= stopAt) {
      if ($("loop").checked) { audio.currentTime = t = loopFrom; } else { audio.pause(); t = stopAt; stopAt = null; }
    }
    const x = t * pps - scroller.scrollLeft;  // keep the playhead in view
    if (!drag && (x > W - 30 || x < 0)) scroller.scrollLeft = t * pps - W * 0.12;
  }
  placePlayhead();
  syncFace();
  const cur = segs.find((s) => t >= s.start && t < s.end && (listen === "mix" || s.device === active))?.id ?? null;
  if (cur !== nowId) {
    rowOf(nowId)?.classList.remove("now");
    rowOf(nowId = cur)?.classList.add("now");
  }
  requestAnimationFrame(tick);
}

// ---------------- side panel: face video + ratings ----------------
// The face is the selected speaker's own video (aligned/video.json from tools.align), muted and kept on the
// playhead: video_time = (t - offset) / rate. The Affect Grid rates the selected segment: one click sets
// valence (across: unpleasant 1 .. pleasant 9) and arousal (up: sleepy 1 .. aroused 9). Under it, the cognitive
// and social cards hold the RATING_SCALES: rows of 9 numbers and yes/no chips.
const face = $("face");
let faceDev = null, faceText = null, faceFailed = false;
const NS = "http://www.w3.org/2000/svg", CELL = 11;   // 9 cells of 11 units: the grid spans 0..99

function sideInit() {
  const on = localStorage.getItem("anSide") !== "0";
  $("sideOn").checked = on;
  $("sideOn").onchange = () => { localStorage.setItem("anSide", $("sideOn").checked ? "1" : "0"); showSide(); };
  $("faceCard").hidden = !tracks.some((tr) => tr.video);
  buildGrid();
  buildScales();
  for (const b of document.querySelectorAll(".an-clear")) {
    b.onclick = () => { const s = segById(sel); if (s) setAffect(s, Object.fromEntries(DIMS[b.dataset.dim].map((k) => [k, isFlag(k) ? false : null]))); };
  }
  face.addEventListener("error", async () => {
    const url = face.getAttribute("src"), dev = faceDev;
    if (!url) return;
    const why = await whyNot(url);
    if (faceDev !== dev) return;   // on another speaker by now
    faceFailed = !!why;
    faceMsg(`This face video could not be played${why && `: ${why}`}.`);
  });
  showSide();
}

function showSide() {
  $("side").hidden = !!PILOT || !$("sideOn").checked;
  if ($("side").hidden && !face.paused) face.pause();
  renderAffect();
}

function buildGrid() {
  const g = $("agrid");
  const el = (tag, attrs, text) => {
    const n = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    if (text) n.textContent = text;
    return n;
  };
  const kids = [];
  for (let r = 0; r < 9; r++) for (let c = 0; c < 9; c++) {
    const cell = el("rect", { class: "cell", x: c * CELL, y: r * CELL, width: CELL, height: CELL });
    cell.append(el("title", {}, `valence ${c + 1}, arousal ${9 - r}`));
    kids.push(cell);
  }
  const mid = 4.5 * CELL;   // through the middle cell: 5 = neutral on both scales
  kids.push(el("line", { class: "axis", x1: mid, y1: 0, x2: mid, y2: 9 * CELL }),
            el("line", { class: "axis", x1: 0, y1: mid, x2: 9 * CELL, y2: mid }));
  // Russell's four quadrants, in the corners
  for (const [x, y, anchor, en, ja] of [[2, 5, "start", "Tense · Angry", "緊張・怒り"], [97, 5, "end", "Excited · Happy", "興奮・喜び"],
                                        [2, 92, "start", "Sad · Bored", "悲しみ・退屈"], [97, 92, "end", "Calm · Relaxed", "穏やか・リラックス"]]) {
    kids.push(el("text", { class: "q", x, y, "text-anchor": anchor }, en), el("text", { class: "q", x, y: y + 4.4, "text-anchor": anchor }, ja));
  }
  kids.push(el("text", { x: mid, y: -3, "text-anchor": "middle" }, "aroused 覚醒"),
            el("text", { x: mid, y: 9 * CELL + 6, "text-anchor": "middle" }, "sleepy 眠気"),
            el("text", { x: -3, y: mid, "text-anchor": "middle", transform: `rotate(-90 -3 ${mid})` }, "unpleasant 不快"),
            el("text", { x: 9 * CELL + 5, y: mid, "text-anchor": "middle", transform: `rotate(90 ${9 * CELL + 5} ${mid})` }, "pleasant 快"),
            el("circle", { class: "dot", r: 3.2, id: "adot", visibility: "hidden" }));
  g.replaceChildren(...kids);
  g.addEventListener("pointerdown", (e) => {
    const s = segById(sel);
    if (!s || e.button > 0) return;
    const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(g.getScreenCTM().inverse());
    if (p.x < 0 || p.y < 0 || p.x >= 9 * CELL || p.y >= 9 * CELL) return;
    e.preventDefault();
    setAffect(s, { valence: Math.floor(p.x / CELL) + 1, arousal: 9 - Math.floor(p.y / CELL) });
  });
}

function buildScales() {
  const mk = (tag, cls, text) => { const n = document.createElement(tag); if (cls) n.className = cls; if (text) n.textContent = text; return n; };
  for (const box of document.querySelectorAll(".an-scales")) {
    const kids = [], flags = mk("div", "an-flags");
    for (const r of RATING_SCALES.filter((r) => r.dim === box.dataset.dim)) {
      if (r.flag) {
        const b = mk("button", "", `${r.en} ${r.ja}`);
        Object.assign(b, { title: r.tip, tabIndex: -1 });
        b.dataset.k = r.k;
        b.setAttribute("aria-pressed", "false");
        b.onclick = () => { const s = segById(sel); if (s) setAffect(s, { [r.k]: !s[r.k] }); };
        flags.append(b);
        continue;
      }
      const row = mk("div", "an-sc");
      const h = mk("div", "an-sc-h", r.en + " ");
      h.title = r.tip;
      h.append(mk("span", "", r.ja));
      const sc = mk("div", "an-scale");
      sc.dataset.k = r.k;
      sc.setAttribute("role", "group");
      sc.setAttribute("aria-label", `${r.en} 1 to 9`);
      sc.append(...Array.from({ length: 9 }, (_, i) => {
        const b = mk("button", "", String(i + 1));
        b.dataset.v = i + 1;
        b.tabIndex = -1;
        b.onclick = () => { const s = segById(sel); if (s) setAffect(s, { [r.k]: s[r.k] === i + 1 ? null : i + 1 }); };
        return b;
      }));
      const ends = mk("div", "an-sc-ends");
      ends.append(mk("span", "", `1 ${r.lo}`), mk("span", "", `${r.hi} 9`));
      row.append(h, sc, ends);
      kids.push(row);
    }
    if (flags.children.length) kids.push(flags);
    box.replaceChildren(...kids);
  }
}

function renderAffect() {
  if ($("side").hidden) return;
  const s = segById(sel);
  $("agrid").classList.toggle("off", !s);
  for (const b of document.querySelectorAll(".an-clear")) b.disabled = !s || unrated(s, DIMS[b.dataset.dim]);
  $("affWho").textContent = s ? `${trackOf(s.device)?.speaker ?? s.device} · ${fmt(s.start)}` : "";
  const dot = $("adot");
  if (s && s.valence != null && s.arousal != null) {
    dot.setAttribute("cx", (s.valence - 0.5) * CELL);
    dot.setAttribute("cy", (9.5 - s.arousal) * CELL);
    dot.setAttribute("visibility", "visible");
  } else dot.setAttribute("visibility", "hidden");
  for (const sc of document.querySelectorAll(".an-scale[data-k]")) {
    for (const b of sc.children) { b.classList.toggle("on", !!s && s[sc.dataset.k] === +b.dataset.v); b.disabled = !s; }
  }
  for (const b of document.querySelectorAll(".an-flags button")) {
    const on = !!s && s[b.dataset.k] === true;
    b.classList.toggle("on", on);
    b.setAttribute("aria-pressed", String(on));
    b.disabled = !s;
  }
  $("affVal").textContent = !s ? "Select a segment, then click where it falls on the grid."
    : s.valence == null ? "Not rated yet: click the grid." : `Valence ${s.valence} · arousal ${s.arousal}`;
}

// e.g. "V7 A3 · E6 L4 confused · D5 R6": affective · cognitive · social, only what is rated
const RATING_CODE = { valence: "V", arousal: "A", ...Object.fromEntries(RATING_SCALES.map((r) => [r.k, r.code])) };
const affectText = (s) => Object.values(DIMS).map((keys) => keys.map((k) =>
  (isFlag(k) ? (s[k] ? k : "") : s[k] == null ? "" : `${RATING_CODE[k]}${s[k]}`)).filter(Boolean).join(" ")).filter(Boolean).join(" · ");

function showAffect(row, s) {
  if (!row) return;
  const text = row.shown.affect = affectText(s);
  row.els.affect.hidden = !text;
  row.els.affect.textContent = text;
}

function setAffect(s, patch) {
  if (PILOT || !s || Object.entries(patch).every(([k, v]) => s[k] === v)) return;
  pushUndo();
  Object.assign(s, patch);
  showAffect(rowOf(s.id), s);
  renderAffect();
  markDirty();
}

function faceMsg(text) {
  if (text === faceText) return;
  faceText = text;
  $("faceNone").textContent = text;
  $("faceNone").hidden = !text;
  face.style.visibility = text ? "hidden" : "";
}

function setFace() {
  if (PILOT) return;
  const tr = trackOf(active), v = tr?.video;
  $("faceWho").textContent = tr ? tr.speaker : "";
  if (!v) {
    faceDev = null;
    if (face.getAttribute("src")) { face.removeAttribute("src"); face.load(); }
    faceMsg(tr ? "No face video for this speaker." : "");
    return;
  }
  if (faceDev === active && !faceFailed) return;
  faceDev = active;
  faceFailed = false;
  faceMsg("Loading…");   // the first load of a video can take a few seconds (the server prepares it once)
  face.src = v.url;
}

// Called every frame: follow the playhead, at the audio's speed (corrected for the video's clock drift).
function syncFace() {
  if (!faceDev || faceFailed || $("side").hidden || $("faceCard").hidden || face.readyState < 1) return;
  const v = trackOf(faceDev).video;
  const vt = (t - v.offset) / v.rate;
  const end = Number.isFinite(face.duration) ? face.duration : v.duration;
  if (vt < 0 || vt > end) {
    faceMsg(vt < 0 ? "The video starts later." : "The video has ended.");
    if (!face.paused) face.pause();
    return;
  }
  faceMsg("");
  const want = audio.playbackRate / v.rate;
  if (Math.abs(face.playbackRate - want) > 1e-6) face.playbackRate = want;   // even 100 ppm adds up over an hour
  if (face.seeking) return;
  if (!audio.paused && !audio.seeking && pendingSeek == null) {
    if (face.paused) face.play().catch(() => {});
    if (Math.abs(face.currentTime - vt) > 0.12) face.currentTime = vt;   // drifted: jump back in step
  } else {
    if (!face.paused) face.pause();
    if (Math.abs(face.currentTime - vt) > 0.03) face.currentTime = vt;   // paused: show the frame at the playhead
  }
}

// ---------------- waveform interaction ----------------
function timeAt(e) {
  return clamp((scroller.scrollLeft + e.clientX - cv.getBoundingClientRect().left) / pps, 0, duration);
}

function hit(e) {
  const r = cv.getBoundingClientRect(), y = e.clientY - r.top, tt = timeAt(e);
  if (y < RULER) return { zone: "ruler", t: tt };
  const tr = tracks[Math.floor((y - RULER) / laneH)];
  if (!tr) return null;
  const tol = EDGE_PX / pps;
  let edge = null, inside = null;
  for (const s of segs) {
    if (s.device !== tr.device) continue;
    const within = tt >= s.start && tt <= s.end;
    if (within) inside = s;
    for (const which of ["start", "end"]) {
      const d = Math.abs(tt - s[which]);
      // where two segments touch, the one under the cursor wins
      if (d <= tol && (!edge || (within && !edge.within) || (within === edge.within && d < edge.d))) {
        edge = { seg: s, which, d, within };
      }
    }
  }
  if (edge) return { zone: "edge", seg: edge.seg, edge: edge.which, t: tt, tr };
  if (inside) return { zone: "seg", seg: inside, t: tt, tr };
  return { zone: "lane", t: tt, tr };
}

// Free room on a track around [a, b]: a speaker's segments never overlap each other.
function room(dev, a, b, skip) {
  let lo = 0, hi = trackOf(dev).duration;
  for (const s of segs) {
    if (s.device !== dev || s === skip) continue;
    if (s.end <= a + 1e-6) lo = Math.max(lo, s.end);
    else if (s.start >= b - 1e-6) hi = Math.min(hi, s.start);
  }
  return [lo, hi];
}

cv.addEventListener("pointerdown", (e) => {
  if (e.button !== 0) return;
  const h = hit(e);
  if (!h) return;
  cv.setPointerCapture(e.pointerId);
  if (h.zone === "ruler") {
    drag = { kind: "scrub" };
    stopAt = null;
    seek(h.t);
  } else if (h.zone === "edge") {
    pushUndo();
    select(h.seg.id, { reveal: false });
    const [lo, hi] = room(h.seg.device, h.seg.start, h.seg.end, h.seg);
    drag = { kind: "edge", seg: h.seg, edge: h.edge, lo, hi, moved: false };
  } else if (h.zone === "seg") {
    select(h.seg.id, { reveal: false });
    stopAt = null;
    seek(h.t);
  } else {
    const [lo, hi] = room(h.tr.device, h.t, h.t);
    drag = { kind: "new", tr: h.tr, t0: h.t, x: e.clientX, lo, hi, ghost: null };
  }
});

cv.addEventListener("pointermove", (e) => {
  if (!drag) {
    const z = hit(e)?.zone;
    cv.style.cursor = z === "edge" ? "ew-resize" : z === "seg" ? "pointer" : z === "lane" ? "crosshair" : "default";
    return;
  }
  const tt = timeAt(e);
  if (drag.kind === "scrub") {
    seek(tt);
  } else if (drag.kind === "edge") {
    const s = drag.seg;
    if (drag.edge === "start") s.start = clamp(tt, drag.lo, s.end - MIN_SEG);
    else s.end = clamp(tt, s.start + MIN_SEG, drag.hi);
    drag.moved = true;
    const row = rowOf(s.id);
    if (row) setTime(row, s);
    draw();
  } else if (Math.abs(e.clientX - drag.x) > 4 || drag.ghost) {
    drag.ghost = [clamp(Math.min(drag.t0, tt), drag.lo, drag.hi), clamp(Math.max(drag.t0, tt), drag.lo, drag.hi)];
    draw();
  }
});

function endDrag() {
  const d = drag;
  drag = null;
  if (!d) return;
  if (d.kind === "edge") {
    if (!d.moved) { undo.pop(); $("undoBtn").disabled = !undo.length; return; }
    d.seg.start = +d.seg.start.toFixed(3);
    d.seg.end = +d.seg.end.toFixed(3);
    changed();
  } else if (d.kind === "new") {
    if (d.ghost && d.ghost[1] - d.ghost[0] >= 0.1) {
      pushUndo();
      const s = newSeg(d.tr.device, +d.ghost[0].toFixed(3), +d.ghost[1].toFixed(3));
      segs.push(s);
      if (filter && filter !== s.device) filter = null;
      changed();
      select(s.id);
      fieldEl(s.id, "text")?.focus();
    } else {  // a plain click on empty space: go there
      setActive(d.tr.device);
      stopAt = null;
      seek(d.t0);
      select(null);
    }
  }
  draw();
}
cv.addEventListener("pointerup", endDrag);
cv.addEventListener("pointercancel", endDrag);

cv.addEventListener("dblclick", (e) => {
  const h = hit(e);
  if (h?.zone !== "seg" && h?.zone !== "edge") return;
  select(h.seg.id);
  fieldEl(h.seg.id, "text")?.focus();
  playSeg(h.seg);
});

// The track names and the lanes scroll together. `syncedTo` marks a position set from here: its scroll event arrives late,
// and answering it would pull the other side back in the middle of a smooth scroll.
const syncedTo = new Map();
function syncScroll(from, to) {
  if (syncedTo.get(from) === from.scrollTop) return;
  syncedTo.delete(from);
  to.scrollTop = from.scrollTop;
  syncedTo.set(to, to.scrollTop);
  if (from.scrollTop - to.scrollTop > 1) from.scrollTop = to.scrollTop;  // no further than the other side can go
}
scroller.addEventListener("scroll", () => { syncScroll(scroller, $("gutter")); draw(); }, { passive: true });
$("gutter").addEventListener("scroll", () => syncScroll($("gutter"), scroller), { passive: true });
scroller.addEventListener("wheel", (e) => {
  if (e.ctrlKey || e.metaKey) {  // pinch, or Ctrl/⌘ + wheel: zoom around the cursor
    e.preventDefault();
    setZoom(pps * Math.exp(-e.deltaY * 0.01), e.clientX - cv.getBoundingClientRect().left);
  } else if (Math.abs(e.deltaY) > Math.abs(e.deltaX)) {  // a plain mouse wheel scrolls along the recording
    if (scroller.scrollHeight <= scroller.clientHeight) {
      e.preventDefault();
      scroller.scrollLeft += e.deltaY;
    }
  }
}, { passive: false });

// ---------------- segment list ----------------
const FIELD_SIZING = CSS.supports("field-sizing", "content");
function grow(...tas) {   // measured together, then set together: one by one, every box would lay out the whole list again
  if (FIELD_SIZING) return;
  tas = tas.filter((ta) => ta.offsetParent);
  for (const ta of tas) ta.style.height = "auto";
  const h = tas.map((ta) => ta.scrollHeight);
  tas.forEach((ta, i) => { ta.style.height = `${h[i] + 2}px`; });
}

// A recording has a thousand rows and more, so a row is built once and kept. Whoever writes a part of a row (these functions)
// notes in `row.shown` what it shows now; renderList builds a row again only when that is not what the segment says (`shows`).
const timeKey = (s) => `${s.start} ${s.end}`;
const flagKey = (s) => [s.flag, !!s.reviewed, !!s.asr && task !== "segmentation_review"].join(" ");
const pitchKey = (s) => `${s.kana}\n${s.pitch}`;
function shows(row, s) {
  const has = row.shown;
  return has.time === timeKey(s) && has.emotion === s.emotion && has.flag === flagKey(s) && has.affect === affectText(s)
    && (has.pitch == null || has.pitch === pitchKey(s)) && FIELDS.every((f) => row.els[f.key].value === s[f.key]);
}

function setTime(row, s) {
  row.shown.time = timeKey(s);
  row.els.time.innerHTML = `${fmt(s.start)} – ${fmt(s.end)} <small>${(s.end - s.start).toFixed(1)} s</small>`;
}

// The emotion picker of a row: every emotion of emotions.js (they are in the row's template), in the colour of the one chosen.
function showEmotion(row, s) {
  if (!row) return;
  const pick = row.els.emotion;
  row.shown.emotion = s.emotion;
  if (!EMO[s.emotion] && ![...pick.options].some((o) => o.value === s.emotion)) pick.append(new Option(emoLabel(emoOf(s.emotion)), s.emotion));
  pick.value = s.emotion;
  pick.style.setProperty("--e", emoOf(s.emotion).color);
}

function showFlag(row, s) {
  if (!row) return;
  const b = row.els.flag;
  row.shown.flag = flagKey(s);
  if (!PILOT) {  // the default page: text drafted by tools.asr_draft, not checked yet
    b.hidden = !s.asr;
    b.textContent = "⚠ ASR text: check";
    b.classList.remove("done");
    b.title = "This text was written by the speech recognizer. Listen, correct it, then mark it checked (R).";
    return;
  }
  row.els.asr.hidden = !s.asr || task === "segmentation_review";   // that task is about the edges
  b.hidden = !s.flag;
  b.textContent = s.reviewed ? "✓ reviewed" : "⚠ check: crosstalk";
  b.classList.toggle("done", !!s.reviewed);
  b.title = s.reviewed ? "Reviewed. Click to put it back in the queue." : "VAD flagged crosstalk here. Fix the edges, delete or add speech, then mark it reviewed (R).";
}

function setAsrChecked(s) {  // the annotator has listened to the drafted text and corrected it where needed
  if (!s || !s.asr) return;
  pushUndo();
  s.asr = false;
  showFlag(rowOf(s.id), s);
  progress();
  markDirty();
}

function setReviewed(s, on = true) {
  if (!PILOT || !s || !s.flag || s.reviewed === on) return;
  pushUndo();
  s.reviewed = on;
  showFlag(rowOf(s.id), s);
  draw();
  progress();
  markDirty();
}

function setEmotion(s, id) {
  if (PILOT || !s || !id || s.emotion === id) return;
  pushUndo();
  s.emotion = id;
  showEmotion(rowOf(s.id), s);
  draw();
  markDirty();
}

function check(label, key, value) {
  const bad = SUSPECT[key]?.test(value);
  label.classList.toggle("warn", !!bad);
  label.title = !bad ? "" : key === "kana" ? "There are kanji, digits or Latin letters left in the reading"
    : "There are non-Latin characters left in the romaji";
}

const ROW = document.createElement("template");
ROW.innerHTML = `<div class="an-row">
    <div class="an-meta">
      <button class="an-rowplay" data-act="play" tabindex="-1" title="Play this segment">▶</button>
      <span class="an-time"></span><span class="an-who"></span><button class="an-flag" data-act="rev" tabindex="-1" hidden></button>
      <button class="an-flag" data-act="asr" tabindex="-1" hidden title="This text is still the ASR draft. Listen and correct it, or click if it is right.">⚠ ASR text: check</button>
      <select class="an-emo" tabindex="-1" aria-label="Emotion"></select>
      <span class="an-aff" hidden title="Ratings set in the side panel (1–9). Affective: V valence, A arousal · Cognitive: E engagement, L cognitive load, C certainty · Social: D dominance, R rapport, P politeness"></span>
    </div>
    <div class="an-fields"></div>
    <div class="an-acts">
      <button data-act="read" tabindex="-1" title="Write the yomigana and romaji again from the text">↻ よみ</button>
      <button data-act="split" tabindex="-1" title="Cut at the playhead (S). With the cursor in the text, the text is cut there too.">Split</button>
      <button data-act="merge" tabindex="-1" title="Join with this speaker's next segment (M)">Merge ↓</button>
      <button data-act="del" class="del" tabindex="-1" title="Delete this segment (Delete)">Delete</button>
    </div></div>`;
{
  const row = ROW.content.firstElementChild, pick = row.querySelector(".an-emo"), fields = row.querySelector(".an-fields");
  pick.title = `The emotion of this segment (number keys 1–${Math.min(9, EMOTIONS.length)} when it is selected)`;
  pick.append(...EMOTIONS.map((e) => new Option(emoLabel(e), e.id)));
  for (const f of FIELDS) {
    const label = document.createElement("label");
    label.className = "an-field";
    label.dataset.f = f.key;
    const tag = document.createElement("span");
    tag.textContent = f.tag;
    const ta = document.createElement("textarea");
    Object.assign(ta, { rows: 1, placeholder: f.ph, lang: f.lang, spellcheck: false, autocapitalize: "off" });
    ta.dataset.f = f.key;
    label.append(tag, ta);
    fields.append(label);
    if (f.key === "kana") {  // the pitch line sits right under the yomigana it belongs to
      const line = document.createElement("div");
      line.className = "an-field";
      line.dataset.f = "pitch";
      line.innerHTML = '<span>高低</span><div class="an-pitch" role="group" aria-label="Pitch accent, one mark per mora"></div>';
      fields.append(line);
    }
  }
}

function rowEl(s) {
  const tr = trackOf(s.device), row = ROW.content.firstElementChild.cloneNode(true), one = (q) => row.querySelector(q);
  row.dataset.id = s.id;
  row.style.setProperty("--c", tr.color);
  row.shown = { pitch: null };   // the pitch line is not built yet: see `near`
  row.els = { time: one(".an-time"), flag: one('[data-act="rev"]'), asr: one('[data-act="asr"]'), emotion: one(".an-emo"), affect: one(".an-aff"), pitch: one(".an-pitch"),
               ...Object.fromEntries(FIELDS.map((f) => [f.key, one(`textarea[data-f="${f.key}"]`)])) };
  if (tracks.length > 1) one(".an-who").textContent = tr.speaker;
  setTime(row, s);
  showEmotion(row, s);
  showFlag(row, s);
  showAffect(row, s);
  for (const f of FIELDS) {
    row.els[f.key].value = s[f.key];
    check(row.els[f.key].parentElement, f.key, s[f.key]);
  }
  near.observe(row);
  return row;
}

// Two things wait until a row comes near the view: its pitch line (a box per mora, tens of thousands in a long recording) and,
// in a browser without `field-sizing`, the height of its text boxes, which has to be measured.
const near = new IntersectionObserver((seen) => {
  const come = seen.filter((e) => e.isIntersecting).map((e) => e.target);
  for (const row of come) {
    near.unobserve(row);
    if (!list.classList.contains("one")) buildPitch(row);   // "one": the reading lines are switched off
  }
  grow(...come.flatMap((row) => FIELDS.map((f) => row.els[f.key])));
}, { root: list, rootMargin: "800px 0px" });
function look() {   // again, which rows are near: the reading lines were switched on, or the text wraps differently now
  for (const row of rows.values()) { near.unobserve(row); near.observe(row); }
}
function buildPitch(row) {
  const s = row.shown.pitch == null && segById(row.dataset.id);
  if (s) renderPitch(row, s);
}
const refreshPitch = (row, s) => { if (row && row.shown.pitch != null) renderPitch(row, s); };   // not built yet: it will be from what `s` says then

// One box per mora, grouped by word. H sits high and L / D sit low, so the row reads as the pitch contour.
function renderPitch(row, s) {
  const box = row.els.pitch, M = morae(s.kana), p = pitchOf(s, M);
  const had = box.contains(document.activeElement) ? +document.activeElement.dataset.i : -1;
  row.shown.pitch = pitchKey(s);
  if (!M.length) {
    const hint = document.createElement("span");
    hint.className = "muted";
    hint.textContent = "One box per mora appears here once the よみ is filled in.";
    box.replaceChildren(hint);
    return;
  }
  const words = [];
  M.forEach((m, i) => {
    if (!i || m.word !== M[i - 1].word) {
      words.push(document.createElement("span"));
      words[words.length - 1].className = "an-word";
    }
    const b = document.createElement("button");
    b.className = "an-mora";
    b.dataset.i = i;
    b.dataset.p = p[i];
    b.tabIndex = i ? -1 : 0;  // Tab reaches the line once; the arrow keys move inside it
    b.title = "Click to change, or type L (low), H (high) or D (devoiced)";
    b.setAttribute("aria-label", `${m.k}: ${PITCH_NAME[p[i]]}`);
    b.innerHTML = "<small></small><b></b>";
    b.firstChild.textContent = m.k;
    b.lastChild.textContent = p[i] === "_" ? "·" : p[i];
    words[words.length - 1].append(b);
  });
  box.replaceChildren(...words);
  if (had >= 0) box.querySelector(`[data-i="${Math.min(had, M.length - 1)}"]`)?.focus();
}

function setPitch(s, i, mark) {
  const M = morae(s.kana), p = pitchOf(s, M), row = rowOf(s.id);
  if (!M[i] || p[i] === mark) return;
  if (textUndoFor !== s.id + "pitch") { pushUndo(); textUndoFor = s.id + "pitch"; }
  const before = s.kana;
  let kana = before;
  if (mark === "D" && !M[i].dev) kana = kana.slice(0, M[i].end) + "＊" + kana.slice(M[i].end);
  else if (mark !== "D" && M[i].dev) kana = kana.slice(0, M[i].end - 1) + kana.slice(M[i].end);
  p[i] = mark;
  s.kana = kana;
  s.pitch = formatPitch(morae(kana), p);
  if (kana !== before) {  // devoicing changed: the ＊ in the yomigana and the romaji follow
    const ta = fieldEl(s.id, "kana");
    if (ta) { ta.value = kana; ta._prev = kana; grow(ta); }
    draftReading(s.id, "kana", before);
  }
  refreshPitch(row, s);
  markDirty();
}

function focusLine(id, f) {
  const row = rowOf(id);
  if (f !== "pitch") return row?.els[f].focus();
  if (row) buildPitch(row);
  row?.querySelector(".an-mora")?.focus();
}

// Have exactly these rows in the list, moving as few as possible: a row that stays where it is keeps the cursor and its place on the screen.
function place(want) {
  const keep = new Set(want);
  for (const el of [...list.children]) if (!keep.has(el)) el.remove();
  let at = list.firstChild;
  for (const row of want) {
    if (row === at) at = at.nextSibling; else list.insertBefore(row, at);
  }
}

function renderList() {
  const el = document.activeElement, focusRow = el?.closest?.(".an-row");
  const focus = focusRow && el.dataset.f ? { id: focusRow.dataset.id, f: el.dataset.f, pos: el.selectionStart } : null;
  const shown = shownSegs();
  if (shown.length) {
    place(shown.map((s) => {
      let row = rows.get(s.id);
      if (!row || !shows(row, s)) {
        if (row) near.unobserve(row);
        rows.set(s.id, row = rowEl(s));
      }
      return row;
    }));
  } else {
    const d = document.createElement("div");
    d.className = "an-empty";
    d.innerHTML = queueOnly ? `<p><b>Nothing left to review${filter ? " for this speaker" : ""}.</b><br>Every flagged turn is reviewed. “Flagged queue only” shows all turns again.</p>`
      : segs.length ? "<p>No segments for this speaker yet.</p>" : `
      <p><b>No segments yet.</b><br>Auto-segment marks the speech in each track for you. You can also drag on a
      waveform to mark a segment by hand. Then type what was said.</p>
      <button data-act="draft">Auto-segment</button>`;
    list.replaceChildren(d);
  }
  if (rows.size > segs.length) {   // rows of deleted segments (an Undo builds them again)
    const ids = new Set(segs.map((s) => s.id));
    for (const [id, row] of rows) if (!ids.has(id)) { near.unobserve(row); rows.delete(id); }
  }
  for (const row of list.querySelectorAll(".an-row.sel, .an-row.now")) row.classList.remove("sel", "now");
  rowOf(sel)?.classList.add("sel");
  nowId = null;
  for (const b of $("filter").children) b.classList.toggle("on", b.dataset.device === (filter || ""));
  if (focus) {
    const ta = fieldEl(focus.id, focus.f);
    if (ta && ta !== document.activeElement) { ta.focus(); ta.setSelectionRange(focus.pos, focus.pos); }
  }
  progress();
}

function progress() {
  const asrLeft = segs.filter((s) => s.asr && s.text.trim()).length;   // drafted text nobody has checked is not "transcribed" yet
  const done = segs.filter((s) => s.text.trim()).length - asrLeft;
  const left = PILOT ? segs.filter(needsReview).length : 0;
  $("progress").textContent = segs.length ? `${done} / ${segs.length} transcribed` + (asrLeft ? ` · ${asrLeft} ASR text to check` : "") + (PILOT ? ` · ${left} flagged to review` : "") : "";
  if (PILOT) pilotRefresh();
}

function revealSeg(s) {  // pilot: a selected turn needs a row, so lift the speaker filter / flagged queue that hides it
  if (!s || shownSegs().includes(s)) return;
  if (filter && filter !== s.device) filter = null;
  if (queueOnly && !needsReview(s)) { queueOnly = false; syncQueueBtn(); }
  renderList();
}
function dropHiddenSel() {  // pilot: no selection on a turn the list does not show (R / tag buttons would act on it unseen)
  if (PILOT && sel && !shownSegs().some((s) => s.id === sel)) select(null);
}

function select(id, { reveal = true } = {}) {
  if (PILOT) revealSeg(segById(id));
  if (sel !== id) rowOf(sel)?.classList.remove("sel");
  sel = id;
  const s = segById(id), row = rowOf(id);
  if (s) {
    row?.classList.add("sel");
    row?.scrollIntoView({ block: "nearest" });
    setActive(s.device);
    if (reveal) {
      const a = s.start * pps - scroller.scrollLeft, b = s.end * pps - scroller.scrollLeft;
      if (a < 0 || b > W) scroller.scrollLeft = s.start * pps - Math.min(120, W * 0.2);
      showLane(s.device);
    }
  }
  renderAffect();
  draw();
}

function showLane(dev) {  // when the lanes do not all fit, bring this one into view
  const i = tracks.findIndex((tr) => tr.device === dev), top = RULER + i * laneH, view = scroller.clientHeight;
  if (i < 0) return;
  if (laneH > view) scroller.scrollTop = top;  // taller than the view: always the same place, or it would jump at every selection
  else if (top < scroller.scrollTop) scroller.scrollTop = Math.max(top - RULER, top + laneH - view);  // with the ruler, if it fits
  else if (top + laneH > scroller.scrollTop + view) scroller.scrollTop = top + laneH - view;
}

function step(dir, field, andPlay) {
  const shown = shownSegs(), i = shown.findIndex((s) => s.id === sel);
  const next = i < 0 ? shown[dir > 0 ? 0 : shown.length - 1] : shown[i + dir];
  if (!next) {  // past the last one: leave the text box so the line is committed
    if (field) document.activeElement?.blur();
    return;
  }
  select(next.id);
  if (field) focusLine(next.id, field);
  if (andPlay) playSeg(next); else { stopAt = null; seek(next.start); }
}

// ---- readings: text -> yomigana -> romaji, drafted by the server (tools/reading.py) ----
// A reading line is only replaced while it is empty or still the untouched draft of the old text,
// so corrections made by hand survive. `force` (the ↻ button) rewrites both lines.
// One request at a time per line: if the line changes again while the server is answering, the loop
// goes round once more from what it just handled, so the chain of "still an untouched draft" never breaks.
const drafting = new Set();
async function draftReading(id, from, prev, force = false) {
  if (PILOT || (from !== "text" && from !== "kana")) return;
  const lock = id + from;
  if (drafting.has(lock)) return;
  drafting.add(lock);
  try {
    for (;;) {
      const sent = segById(id)?.[from];
      if (sent == null || (!force && sent === prev)) break;
      const body = from === "text" ? { text: sent, prev_text: prev } : { kana: sent, prev_kana: prev };
      const r = await (await fetch("/api/annotate/reading", { method: "POST", headers: JSON_HEADERS, body: JSON.stringify(body) })).json();
      const s = segById(id);  // may be a new object after an undo
      if (!s) break;
      let any = false;
      const put = (key, value, was) => {
        if (value == null || s[key] === value || !(force || !s[key].trim() || s[key] === was)) return;
        if (key === "kana") setKana(s, value); else s[key] = value;
        any = true;
        const ta = fieldEl(id, key), row = rowOf(id);
        // the cursor may already be in this line (Tab from the text arrives before the draft does):
        // the draft is then what later edits are compared with
        if (ta) { ta.value = value; ta._prev = value; grow(ta); check(ta.parentElement, key, value); }
        if (key === "kana") refreshPitch(row, s);
      };
      if (from === "text") put("kana", r.kana, r.prev_kana);
      put("romaji", r.romaji, r.prev_romaji);
      if (force && from === "text" && r.kana == null) toast("No dictionary on this machine: type the よみがな, the romaji follows.", "err");
      if (any) markDirty();
      prev = sent;
      force = false;
    }
  } catch { /* offline: the lines stay as they are */ } finally {
    drafting.delete(lock);
  }
}

// ---- edits that change the set of segments ----
function pushUndo() {
  undo.push(JSON.stringify(segs));
  if (undo.length > 100) undo.shift();
  textUndoFor = null;
  $("undoBtn").disabled = false;
}
function doUndo() {
  const snap = undo.pop();
  $("undoBtn").disabled = !undo.length;
  if (!snap) return;
  const had = new Set(segs.map((s) => s.id));
  segs = JSON.parse(snap);
  textUndoFor = null;
  if (!segById(sel)) sel = null;
  document.activeElement?.blur?.();
  changed();
  const back = sel ? [] : segs.filter((s) => !had.has(s.id));
  if (back.length === 1) select(back[0].id);   // the deleted one: show where it is
}
function changed() {  // after any structural edit
  sortSegs();
  renderList();
  renderAffect();
  draw();
  markDirty();
}

const CJK = /[　-鿿＀-￯]/;
const join = (a, b, sep) => (!a ? b : !b ? a : a + sep + b);

function split(s) {
  if (!(t > s.start + MIN_SEG && t < s.end - MIN_SEG)) {
    return toast("Put the playhead inside the segment, where it should be cut, then split.", "err");
  }
  const el = document.activeElement;
  const caret = el?.dataset?.f === "text" && el.closest(".an-row")?.dataset.id === s.id ? el.selectionStart : null;
  pushUndo();
  const whole = s.text;
  const b = newSeg(s.device, +t.toFixed(3), s.end, s.emotion);
  for (const k of RATINGS) b[k] = s[k];   // both halves keep the ratings, like the emotion; change either one after
  b.flag = s.flag;
  // pilot mode: the new half inherits the speech intervals of what it was cut from, not the whole span. The whole chain
  // goes along (nearest first), so cutting a half again before the first cut is saved, or deleting the middle one, still
  // leads back to a saved turn.
  b.from = [s.id, ...[].concat(s.from || [])].slice(0, 8);
  s.reviewed = b.reviewed = false;  // the boundaries changed: both halves still have to be reviewed
  s.end = b.start;
  if (caret != null) {  // the text is cut at the cursor; the readings are drafted again for both halves
    s.text = whole.slice(0, caret).trimEnd();
    b.text = whole.slice(caret).trimStart();
  }
  // drafted text cut in two: each half that still holds some of it is unchecked; a half with no text has nothing to check
  const unchecked = s.asr;
  s.asr = unchecked && !!s.text.trim();
  b.asr = unchecked && !!b.text.trim();
  segs.push(b);
  changed();
  if (caret != null) {
    draftReading(s.id, "text", whole);
    draftReading(b.id, "text", "");
  }
  select(b.id);
}

function merge(s) {
  const next = segs.find((x) => x.device === s.device && x.start >= s.end - 1e-6);
  if (!next) return toast("There is no later segment of this speaker to merge with.", "err");
  pushUndo();
  s.end = next.end;
  s.text = join(s.text, next.text, CJK.test(s.text.slice(-1)) || CJK.test(next.text[0] || "") ? "" : " ");
  const marks = [...pitchOf(s), ...pitchOf(next)];
  s.kana = join(s.kana, next.kana, " ");
  s.pitch = formatPitch(morae(s.kana), marks);
  s.romaji = join(s.romaji, next.romaji, " ");
  s.reviewed = (!s.flag || s.reviewed) && (!next.flag || next.reviewed);  // reviewed only if every flagged part was (judged before the flags merge)
  s.flag = s.flag || next.flag;
  s.asr = s.asr || next.asr;
  segs = segs.filter((x) => x !== next);
  changed();
  select(s.id);
}

function remove(s) {
  pushUndo();
  segs = segs.filter((x) => x !== s);
  sel = null;
  changed();
  if (s.text.trim()) toast("Segment deleted. Undo brings it back.");
}

async function autoSegment() {
  if (PILOT) return;  // the pilot's segmentation is vad.json, not the page's own draft
  // A room mic hears everybody, so next to speakers it gets no draft of its own: that it has no segments does not mean there is something left to do.
  const speakers = tracks.some((tr) => !tr.room) ? tracks.filter((tr) => !tr.room) : tracks;
  const free = tracks.filter((tr) => !segs.some((s) => s.device === tr.device)), left = speakers.filter((tr) => free.includes(tr));
  const replace = !left.length;
  if (replace && !confirm(`Replace all ${segs.length} segments with a new draft? What you typed goes too (Undo brings it back).`)) return;
  const devices = (replace ? tracks : free).map((tr) => tr.device);
  $("draftBtn").disabled = true;
  try {
    const a = await fetch(api(`/draft?devices=${encodeURIComponent(devices.join(","))}`)), r = await a.json();
    if (!a.ok) return toast(`Auto-segment failed: ${reason(r) || `HTTP ${a.status}`}`, "err", 12000);
    if (!r.segments.length) {
      const some = !replace && left.length < speakers.length;
      return toast(`No speech was found${some ? ` for ${left.map((tr) => tr.speaker).join(", ")}` : ""}${r.source === "silence" ? "" : ` in ${r.source}`}. ` +
        `Drag on a waveform to mark segments by hand.${some ? " The other speakers have segments already." : ""} ${r.warning || ""}`, "err", 12000);
    }
    pushUndo();
    if (replace) segs = [];
    const drafted = [];
    for (const g of r.segments) {
      const s = newSeg(g.device, g.start, g.end, g.emotion || undefined);
      if (g.text) { s.text = g.text; s.asr = true; drafted.push(s.id); }
      segs.push(s);
    }
    changed();
    if (r.warning) toast(r.warning, "err", 12000);
    if (r.asr_warning) toast(r.asr_warning, "err", 12000);   // the ASR file was there but could not be used: not the same as "the recognizer heard nothing"
    toast(`${r.segments.length} segments drafted from ${r.source === "silence" ? "the pauses in the audio" : r.source}` +
      (drafted.length ? `, ${drafted.length} with text from the speech recognizer: listen and correct it, then press R to mark it checked. ` : ". ") +
      "Check the edges as you go.");
    (async () => { for (const id of drafted) await draftReading(id, "text", ""); })();   // yomigana and romaji of the drafted text, one at a time
  } catch {
    toast("Auto-segment failed.", "err");
  } finally {
    $("draftBtn").disabled = false;
  }
}

// ---- list events ----
list.addEventListener("mousedown", (e) => {  // row buttons must not take the cursor out of the text
  if (e.target.closest("[data-act]")) e.preventDefault();
});
list.addEventListener("click", (e) => {
  const act = e.target.closest("[data-act]")?.dataset.act;
  if (act === "draft") return autoSegment();
  const row = e.target.closest(".an-row"), s = row && segById(row.dataset.id);
  if (!s) return;
  const cell = e.target.closest(".an-mora");
  if (cell) {  // each click moves on: not set -> L -> H -> D -> L
    cell.focus();
    return setPitch(s, +cell.dataset.i, { _: "L", L: "H", H: "D", D: "L" }[cell.dataset.p]);
  }
  if (!act) { if (sel !== s.id) select(s.id); return; }
  if (act !== "del") select(s.id);
  if (act === "asr" || (act === "rev" && !PILOT)) return setAsrChecked(s);
  if (act === "rev") { setReviewed(s, !s.reviewed); if (s.reviewed && queueOnly) afterReview(); return; }
  if (act === "play") toggleSeg(s);
  else if (act === "read") { pushUndo(); draftReading(s.id, "text", "", true); }
  else if (act === "split") split(s);
  else if (act === "merge") merge(s);
  else if (act === "del") remove(s);
});
list.addEventListener("focusin", (e) => {
  const ta = e.target.closest("textarea"), row = e.target.closest(".an-row");
  if (ta) ta._prev = ta.value;  // to tell later whether the reading lines are still untouched drafts
  if (row && (ta || e.target.closest(".an-mora")) && sel !== row.dataset.id) select(row.dataset.id);
});
list.addEventListener("input", (e) => {
  const ta = e.target.closest("textarea");
  if (!ta) return;
  const row = ta.closest(".an-row"), s = segById(row.dataset.id), f = ta.dataset.f;
  if (textUndoFor !== s.id + f) { pushUndo(); textUndoFor = s.id + f; }  // one undo step per visit to a line
  if (f === "kana") { setKana(s, ta.value); buildPitch(row); renderPitch(row, s); } else s[f] = ta.value;
  grow(ta);
  check(ta.parentElement, f, ta.value);
  if (PILOT && f === "text" && s.asr) { s.asr = false; showFlag(row, s); }  // corrected by hand: no longer the ASR draft
  if (f === "text") { progress(); draw(); }
  markDirty();
});
list.addEventListener("change", (e) => {  // an emotion picked, or leaving a line that was edited
  const pick = e.target.closest(".an-emo");
  if (pick) {
    setEmotion(segById(pick.closest(".an-row").dataset.id), pick.value);
    return pick.blur();  // or Space would open the list again instead of playing
  }
  const ta = e.target.closest("textarea");
  if (!ta) return;
  draftReading(ta.closest(".an-row").dataset.id, ta.dataset.f, ta._prev ?? "");
  ta._prev = ta.value;
});
list.addEventListener("keydown", (e) => {
  const ta = e.target.closest("textarea"), cell = e.target.closest(".an-mora");
  if (!(ta || cell) || e.isComposing || e.keyCode === 229) return;  // Enter / Esc belong to the IME while it is converting
  const s = segById(e.target.closest(".an-row").dataset.id);
  if (cell && !e.metaKey && !e.ctrlKey && !e.altKey) {  // pitch line: type the marks one after another
    const i = +cell.dataset.i, k = e.key.length === 1 ? e.key.toUpperCase() : e.key;
    const box = cell.closest(".an-pitch");  // the boxes are rebuilt on every change; the line itself stays
    const go = (j) => box.querySelector(`[data-i="${j}"]`)?.focus();
    const mark = { L: "L", H: "H", D: "D", ArrowUp: "H", ArrowDown: "L", Backspace: "_", Delete: "_" }[k];
    if (mark) {
      e.preventDefault();
      setPitch(s, i, mark);
      if (k.length === 1) go(i + 1); else if (k === "Backspace") go(i - 1);
      return;
    }
    if (k === "ArrowLeft" || k === "ArrowRight") { e.preventDefault(); return go(i + (k === "ArrowLeft" ? -1 : 1)); }
  }
  if (e.key === "Enter" && !e.altKey && !e.metaKey && !e.ctrlKey) {
    e.preventDefault();
    step(e.shiftKey ? -1 : 1, ta ? ta.dataset.f : "pitch", true);
  } else if (e.key === "Escape") {
    e.preventDefault();
    if (e.shiftKey) playSeg(s); else toggleSeg(s);
  }
});

// ---------------- saving ----------------
// What was typed stays on the page until the server has it. Only a transcript changed in another window ends that; after
// everything else (signed out, no connection, a damaged file on the server) the page says what is wrong, keeps trying, and
// saves by itself once it is put right.
let dirty = false, saving = false, conflict = false, saveTimer = 0, fails = 0;
const RETRY = 3000, RETRY_SLOW = 15000;   // ms; the second when somebody has to do something first
const reason = (j) => (typeof j?.detail === "string" ? j.detail : j?.detail?.message || "");   // the server's own words
function saveState(text, bad = false) {
  $("saveState").textContent = text;
  $("saveState").classList.toggle("bad", bad);
}
function signInHere() { location.href = `/auth/login?next=${encodeURIComponent(location.pathname + location.search)}`; }   // nothing on the page to lose
function signedOut() {
  notice("save", "You are signed out, so nothing is saved right now. What you typed is still on this page: leave it open, ",
    link("sign in again in a new tab", "/auth/login?next=%2Fannotate"), " and come back here. It is then saved by itself.");
}
function cannotSave(r, j) {   // what the banner says about a save the server refused; how long until the next try
  const what = j?.detail?.reason;
  saveState("Not saved", true);
  if (r.status === 409 && what === "changed") {
    conflict = true;
    const keep = document.createElement("button");
    Object.assign(keep, { className: "small", textContent: "Download what is on this page", onclick: downloadPage });
    notice("save", "This transcript was changed in another window. Reload this page to continue; what you changed here since the last save is not saved. ", keep);
  } else if (r.status === 401) signedOut();
  else if (j?.must_change) notice("save", "Nothing is saved until you have chosen your own password: ", link("choose it in a new tab", "/auth/login"), ", then come back here.");
  else if (what === "other_user") {
    notice("save", `This page was opened by ${info.as}, and now somebody else is signed in in this browser, so nothing is saved. To keep what you typed here, `,
      link("sign in as yourself in a new tab", "/auth/login?next=%2Fannotate"), " and come back. Otherwise reload the page.");
  } else {
    const why = r.status === 413 ? "it is too large for the server (its proxy limits the size of a request)" : r.status === 404 ? (info.as ? "this recording is not yours to open any more" : "the recording's folder is not there any more")
      : reason(j) || `HTTP ${r.status}`;   // (info.as: only on a shared server)
    notice("save", `The server does not save this transcript: ${why.replace(/\.$/, "")}. What you typed is still on this page: leave it open${info.as ? " and tell the admin" : ""}. ` +
      "It is saved by itself once that is put right.");
  }
  return RETRY_SLOW;
}
function downloadPage() {   // a table to copy from after the reload, with the columns of transcript.tsv
  const cell = (v) => String(v ?? "").replace(/[\t\r\n]+/g, " ");
  const lines = segs.map((s) => [trackOf(s.device).speaker, s.device, s.start.toFixed(3), s.end.toFixed(3), (s.end - s.start).toFixed(3),
    s.emotion, s.text, s.kana, s.pitch, s.romaji].map(cell).join("\t"));
  const url = URL.createObjectURL(new Blob([["speaker\tdevice\tstart_s\tend_s\tdur_s\temotion\ttext\tkana\tpitch\tromaji", ...lines, ""].join("\n")], { type: "text/tab-separated-values" }));
  Object.assign(document.createElement("a"), { href: url, download: `${sid}_not_saved.tsv` }).click();
  setTimeout(() => URL.revokeObjectURL(url), 60000);
}
function markDirty() {
  dirty = true;
  if (conflict) return;
  if (!$("saveState").classList.contains("bad")) saveState("Saving…");   // else it stays "Not saved" until something is
  clearTimeout(saveTimer);
  saveTimer = setTimeout(save, 700);
}
async function save() {
  if (saving || conflict || !dirty) return;
  clearTimeout(saveTimer);
  saving = true;
  dirty = false;
  let wait = 300;
  try {
    const r = await fetch(api("/transcript"), { method: "PUT", headers: JSON_HEADERS, signal: AbortSignal.timeout?.(60000),   // a connection that died must not block the next try
      body: JSON.stringify({ rev, writer: WRITER, segments: segs, marks: true, as: info.as }) });
    const j = await r.json().catch(() => null);
    if (r.ok && Number.isInteger(j?.rev)) {
      rev = j.rev;
      fails = 0;
      notice("save");
      if (!dirty) saveState("Saved");
    } else if (r.status >= 400 && r.status < 500 && r.status !== 408 && r.status !== 429) {
      dirty = true;
      wait = cannotSave(r, j);
    } else throw new Error(reason(j) || `HTTP ${r.status}`);
  } catch (e) {   // no connection, the server restarting, an error in it
    dirty = true;
    wait = RETRY;
    saveState("Not saved, retrying…", true);
    if (++fails >= 4) {
      notice("save", `Nothing could be saved for a while (${e instanceof TypeError || e?.name === "TimeoutError" ? "the server cannot be reached" : e.message}). ` +
        "What you typed is still on this page: leave it open. It is saved by itself as soon as the server answers.");
    }
  }
  saving = false;
  if (dirty && !conflict) saveTimer = setTimeout(save, wait);
}
addEventListener("beforeunload", (e) => { if (dirty || saving) { e.preventDefault(); e.returnValue = ""; } });
async function comeBack() {   // to this page, perhaps from signing in in another tab: no need to wait for the next try
  if (!notices.has("save")) return;
  if (dirty) save();
  else if ((await fetch("/auth/me").catch(() => null))?.ok) notice("save");
}
document.addEventListener("visibilitychange", () => (document.hidden ? save() : comeBack()));
addEventListener("focus", comeBack);
addEventListener("online", () => save());

// ---------------- toolbar + keyboard ----------------
$("play").onclick = toggle;
$("speed").onchange = () => { audio.defaultPlaybackRate = audio.playbackRate = +$("speed").value; };
$("listen").onclick = (e) => {
  const b = e.target.closest("[data-listen]");
  if (!b) return;
  listen = b.dataset.listen;
  for (const x of $("listen").children) x.classList.toggle("on", x === b);
  setSource();
};
$("zoomIn").onclick = () => setZoom(pps * 1.5);
$("zoomOut").onclick = () => setZoom(pps / 1.5);
$("zoomFit").onclick = () => setZoom(0);
$("undoBtn").onclick = doUndo;
$("draftBtn").onclick = autoSegment;
$("keysBtn").onclick = () => $("keys").showModal();

let three = true;
try { three = localStorage.getItem("an.scripts3") !== "0"; } catch { /* private window */ }
$("scripts3").checked = three;
list.classList.toggle("one", !three);
$("scripts3").onchange = () => {
  list.classList.toggle("one", !$("scripts3").checked);
  look();
  try { localStorage.setItem("an.scripts3", $("scripts3").checked ? "1" : "0"); } catch { /* ignore */ }
};

// A button clicked with the mouse should not keep the focus, or Space would press it again.
// (The pitch boxes keep it: after a click you carry on with the keyboard.)
document.addEventListener("click", (e) => { if (e.detail > 0) e.target.closest?.("button:not(.an-mora)")?.blur(); });

document.addEventListener("keydown", (e) => {
  if (info && (e.metaKey || e.ctrlKey) && !e.altKey && !e.shiftKey && e.key.toLowerCase() === "s") {   // out of habit: the browser would save the web page
    e.preventDefault();
    return save();
  }
  if (!info || e.target.closest("textarea, input, select, button, a, dialog")) return;
  const s = segById(sel), mod = e.metaKey || e.ctrlKey;
  const k = e.key.length === 1 ? e.key.toLowerCase() : e.key;
  if (mod && k === "z") doUndo();
  else if (mod || e.altKey) return;
  else if (k === " ") toggle();
  else if (k === "ArrowLeft" || k === "ArrowRight") { stopAt = null; seek(t + (k === "ArrowLeft" ? -1 : 1) * (e.shiftKey ? 0.5 : 2)); }
  else if (k === "ArrowUp" || k === "ArrowDown") step(k === "ArrowUp" ? -1 : 1, null, false);
  else if (k === "Enter" && s) fieldEl(s.id, "text")?.focus();
  else if (k === "s" && s) split(s);
  else if (k === "m" && s) merge(s);
  else if (k === "r" && s && PILOT && task === "transcription") textChecked();
  else if (k === "r" && s && PILOT) { setReviewed(s); if (queueOnly) afterReview(); }
  else if (k === "r" && s && !PILOT) setAsrChecked(s);
  else if (/^[1-9]$/.test(k) && s && EMOTIONS[k - 1]) setEmotion(s, EMOTIONS[k - 1].id);
  else if ((k === "Delete" || k === "Backspace") && s) remove(s);
  else if (k === "+" || k === "=") setZoom(pps * 1.5);
  else if (k === "-") setZoom(pps / 1.5);
  else if (k === "?") $("keys").showModal();
  else return;
  e.preventDefault();
});

matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { readTheme(); draw(); });


// ---------------- pilot mode: the three tasks, a timer that writes PILOT/timelog.csv, QA ----------------
// Task names are the ones `corpus pilot-report` reads. Exactly one task is timed at a time, with a pause
// for breaks; "Training" blocks are not logged (the protocol leaves the first 30 min out).
const TASK_LABEL = { segmentation_review: "Segmentation review", transcription: "Transcription", qa: "QA" };
const TAGS = [
  { id: "F", label: "(F …)", title: "Filler: wraps the selection, or opens (F ) here; again takes it off. Alt+F", wrap: "F" },
  { id: "B", label: "(B …)", title: "Backchannel: wraps the selection, or opens (B ) here; again takes it off. Alt+B", wrap: "B" },
  { id: "LAUGH", label: "(LAUGH)", title: "Laughter" },
  { id: "NOISE", label: "(NOISE)", title: "Non-speech noise" },
  { id: "?", label: "(?)", title: "Unintelligible" },
];
let task = null, tmr = { acc: 0, since: null, last: 0 }, tmrKey = "", tmrTick = 0, qaRun = 0, queueBtn = null;
// The workspace id used to be the folder alone; it now includes annotator and role. A timer or unsent blocks kept
// under the old id belong to the primary annotation: move them over once.
function migrateTimer(legacy) {
  if (!legacy || PILOT.role !== "primary") return;
  const old = `an.pilot.${legacy}.${PILOT.annotator}`;
  try {
    for (const suffix of ["", ".pending"]) {
      const v = localStorage.getItem(old + suffix);
      if (v != null && localStorage.getItem(tmrKey + suffix) == null) localStorage.setItem(tmrKey + suffix, v);
      if (v != null) localStorage.removeItem(old + suffix);
    }
  } catch { /* ignore */ }
}
let blocks = [], sending = false;  // stopped blocks not yet in timelog.csv; they live in localStorage until the server has them

function pilotInit() {
  document.body.classList.add("pilot");
  list.classList.add("one");           // text line only: no yomigana, pitch or romaji
  $("pilotBar").hidden = false;
  tmrKey = `an.pilot.${PILOT.workspace}.${PILOT.annotator}`;
  migrateTimer(PILOT.legacy_workspace);  // per workspace: another pilot folder on this port is not this timer
  $("title").textContent += ` · ${PILOT.id} · ${PILOT.annotator}${PILOT.second ? " (second annotator)" : ""}`;
  if (PILOT.warnings?.length) banner(PILOT.warnings.join(" "));
  $("sched").textContent = [$("sched").textContent, `vad.json: ${PILOT.vad_flagged} of ${PILOT.vad_segments} flagged crosstalk_suspect`, `saved as ${PILOT.final}`].filter(Boolean).join(" · ");
  $("pTasks").replaceChildren(...PILOT.tasks.map((k, i) => {
    const b = document.createElement("button");
    b.dataset.task = k;
    b.textContent = `${i + 1} ${TASK_LABEL[k]}`;
    b.onclick = () => switchTask(k);
    return b;
  }));
  try {  // a block that was running when the page closed: count only until the last tick, and come back paused
    const o = JSON.parse(localStorage.getItem(tmrKey) || "null");
    if (o && PILOT.tasks.includes(o.task)) {
      tmr = { acc: (o.acc || 0) + (o.since ? Math.max(0, (o.last || o.since) - o.since) : 0), since: null, last: 0 };
      task = o.task;
      $("pTrain").checked = !!o.train;
    }
    blocks = JSON.parse(localStorage.getItem(tmrKey + ".pending") || "[]");
  } catch { /* no storage */ }
  $("pTrain").onchange = timerSave;
  switchTask(task || PILOT.tasks[0], { keepTimer: true });
  tmrTick = setInterval(timerPaint, 500);
  sendBlocks();
}

const ASLEEP = 180000;   // ms without a tick: the computer slept (a tab in the background still ticks once a minute)
function elapsedMs() {
  const now = Date.now();
  if (tmr.since && now - tmr.last > ASLEEP) {   // a closed laptop is not working time either
    toast(`The timer did not run for ${Math.round((now - tmr.last) / 60000)} min (the computer was asleep): that is not counted.`, "", 20000);
    tmr = { acc: tmr.acc + Math.max(0, tmr.last - tmr.since), since: now, last: now };
  }
  tmr.last = now;
  return tmr.acc + (tmr.since ? Math.max(0, now - tmr.since) : 0);
}
function timerSave() {
  try { localStorage.setItem(tmrKey, JSON.stringify({ task, ...tmr, train: $("pTrain").checked })); } catch { /* ignore */ }
}
function timerPaint() {
  const ms = elapsedMs();
  if (tmr.since) timerSave();  // keeps `last` fresh: a closed page must not count as working time
  const sec = Math.floor(ms / 1000);
  $("pClock").textContent = `${Math.floor(sec / 60)}:${String(sec % 60).padStart(2, "0")}`;
  $("pStart").textContent = tmr.since ? "Pause" : sec ? "Resume" : "Start";
  $("pStop").disabled = !sec;
  $("pTasks").classList.toggle("timing", !!tmr.since);
}
function timerToggle() {
  const ms = elapsedMs(), now = Date.now();
  tmr = { acc: ms, since: tmr.since ? null : now, last: now };
  timerSave();
  timerPaint();
}
function timerStop() {  // close the block now (nothing waits for the server); logging it goes on in the background
  const minutes = elapsedMs() / 60000, train = $("pTrain").checked;
  tmr = { acc: 0, since: null, last: Date.now() };
  $("pTrain").checked = false;  // training is per block, however short: the next block is logged again
  timerSave();
  timerPaint();
  if (minutes < 0.05) return;
  if (train) { $("pLogged").textContent = `Training, not logged (${minutes.toFixed(1)} min).`; return; }
  blocks.push({ key: newId() + newId(), task, minutes: +minutes.toFixed(2), note: $("pNote").value });  // `key`: a resend is not logged twice
  $("pNote").value = "";
  saveBlocks();
  sendBlocks();
}
function saveBlocks() {
  try { localStorage.setItem(tmrKey + ".pending", JSON.stringify(blocks)); } catch { /* ignore */ }
}
async function sendBlocks() {
  if (sending) return;
  sending = true;
  let why = "";   // the server's reason for not taking a block
  try {
    while (blocks.length) {
      const b = blocks[0], ctl = new AbortController(), t = setTimeout(() => ctl.abort(), 8000);
      let status = 0;
      why = "";
      try {
        const r = await fetch(`/api/pilot/s/${encodeURIComponent(sid)}/timelog`, { method: "POST", headers: JSON_HEADERS, body: JSON.stringify({ ...b, as: info.as }), signal: ctl.signal });
        status = r.status;
        if (!r.ok) { const d = (await r.json().catch(() => ({}))).detail; why = typeof d === "string" ? d : d?.message || ""; }
      } catch { /* offline or slow: kept, tried again at the next stop or page load */ }
      clearTimeout(t);
      if (status === 400) toast(`The ${b.minutes} min ${TASK_LABEL[b.task] || b.task} block was refused by the server and is dropped. Note it by hand in timelog.csv.`, "err", 12000);
      else if (status < 200 || status >= 300) break;
      else $("pLogged").textContent = `Logged ${b.minutes} min of ${TASK_LABEL[b.task]}.`;
      blocks.shift();
      saveBlocks();
    }
  } finally {
    sending = false;
  }
  if (blocks.length) $("pLogged").textContent = `${blocks.length} timed block(s) not in timelog.csv yet: kept here, sent again at the next stop or reload.${why ? ` Reason: ${why}` : ""}`;
}
$("pStart").onclick = timerToggle;
$("pStop").onclick = timerStop;
addEventListener("beforeunload", (e) => { if (PILOT && tmr.since) { e.preventDefault(); e.returnValue = ""; } });

function syncQueueBtn() { queueBtn?.classList.toggle("ghost", !queueOnly); }
function afterReview() {  // the selected turn was just marked reviewed in the queue: on to the next, or nothing selected
  step(1, null, false);
  dropHiddenSel();
  renderList();
}

function textChecked() {  // the selected turn's text is right: on to the next one, still typing if we were
  const inText = !!document.activeElement?.closest?.("#list textarea");
  setAsrChecked(segById(sel));
  step(1, inText ? "text" : null, inText);
}

function switchTask(next, { keepTimer = false } = {}) {
  if (next !== task && !keepTimer) timerStop();  // one task per timed block; no await, so switches cannot overlap
  task = next;
  timerSave();
  timerPaint();
  for (const b of $("pTasks").children) b.classList.toggle("on", b.dataset.task === task);
  queueOnly = task === "segmentation_review";
  $("qaPanel").hidden = task !== "qa";
  $("editor").classList.toggle("qa", task === "qa");
  const tools = $("pTools"), btn = (txt, title, fn, cls = "") => {
    const b = document.createElement("button");
    Object.assign(b, { textContent: txt, title, className: `small ${cls}`.trim(), onclick: fn });
    b.addEventListener("mousedown", (e) => e.preventDefault());  // keep the cursor in the text
    return b;
  };
  queueBtn = null;
  if (task === "segmentation_review") {
    queueBtn = btn("Flagged queue only", "Show only the flagged turns that are not reviewed yet", () => { queueOnly = !queueOnly; syncQueueBtn(); dropHiddenSel(); renderList(); });
    tools.replaceChildren(
      queueBtn,
      btn("✓ Reviewed, next (R)", "Mark the selected turn reviewed and go to the next flagged one", () => { const s = segById(sel); if (s) { setReviewed(s); afterReview(); } }),
      Object.assign(document.createElement("small"), { className: "muted", textContent: "Drag edges, Split (S), Merge (M), Delete; drag on empty space to add missed speech." }));
    const first = shownSegs().find(needsReview);  // of the speaker filter's turns, not a hidden speaker's
    if (first) select(first.id);
    else dropHiddenSel();
  } else if (task === "transcription") {
    tools.replaceChildren(
      btn("✓ Text checked, next (R)", "The selected turn's ASR text is right as it is: count it as transcribed and go to the next. Text you correct counts by itself.", textChecked),
      ...TAGS.map((tg) => btn(tg.label, tg.title, () => insertTag(tg))),
      Object.assign(document.createElement("small"), { className: "muted", textContent: "Check the draft against the audio. Delete words that belong to a neighbour (bleed)." }));
  } else {
    tools.replaceChildren(btn("Run checks", "corpus validate on what is saved", runQa));
    runQa();
  }
  renderList();
}

// Wrap the selection in (F …) / (B …), or insert a bare tag. Goes through the textarea's own input event,
// so the segment, the undo step, the progress count and the autosave all follow.
function insertTag(tg) {
  const s = segById(sel);
  if (!s) return toast("Select a segment first.", "err");
  let ta = fieldEl(s.id, "text");
  if (!ta) { revealSeg(s); ta = fieldEl(s.id, "text"); }  // the filter or queue hid the row
  if (!ta) return toast("That turn is not in the list: clear the filter and try again.", "err");
  ta.focus();
  const old = ta.value, to = (tg.wrap ? wrapTag : bareTag)(old, ta.selectionStart, ta.selectionEnd, tg.id);
  // Typed in place of what differs, so that the browser's own Undo in the box (Ctrl+Z) takes the tag back too.
  let i = 0, j = 0;
  while (i < old.length && old[i] === to.text[i]) i++;
  while (j < Math.min(old.length, to.text.length) - i && old.at(-1 - j) === to.text.at(-1 - j)) j++;
  ta.setSelectionRange(i, old.length - j);
  const put = to.text.slice(i, to.text.length - j);
  if (!document.execCommand(put ? "insertText" : "delete", false, put) || ta.value !== to.text) {
    ta.value = to.text;
    ta.dispatchEvent(new Event("input", { bubbles: true }));
  }
  ta.setSelectionRange(to.a, to.b);
}
document.addEventListener("keydown", (e) => {
  if (!PILOT || !e.altKey || e.metaKey || e.ctrlKey || !["KeyF", "KeyB"].includes(e.code)) return;
  e.preventDefault();
  insertTag(TAGS[e.code === "KeyF" ? 0 : 1]);
});

// Save now and wait until it is on disk (QA must look at what is saved). True only if everything is saved.
async function flushSave() {
  for (let i = 0; i < 100 && (dirty || saving) && !conflict; i++) {
    if (!saving) {
      const before = fails;
      await save();
      if (fails > before || notices.has("save")) break;   // it said why, and goes on trying by itself
    }
    await new Promise((r) => setTimeout(r, 50));
  }
  return !dirty && !saving && !conflict;
}
function pilotRefresh() {
  if (!PILOT) return;
  const n = segs.filter(needsReview).length;
  for (const b of $("pTasks").children) if (b.dataset.task === "segmentation_review") b.dataset.n = n ? String(n) : "";
}
async function runQa() {
  const mine = ++qaRun, panel = $("qaPanel");
  panel.hidden = false;
  panel.textContent = "Checking…";
  markDirty();  // an untouched draft has never been exported: save what the page shows, then check that
  const saved = await flushSave();
  if (mine !== qaRun) return;
  if (!saved) { panel.textContent = "Not saved yet, so nothing was checked (see the save state above). Run the checks again once it says Saved."; return; }
  let issues;
  try {
    const r = await fetch(`/api/pilot/s/${encodeURIComponent(sid)}/qa`), j = await r.json().catch(() => ({}));
    if (!r.ok || !Array.isArray(j.issues)) throw new Error(typeof j.detail === "string" ? j.detail : `HTTP ${r.status}`);
    issues = j.issues;
  } catch (e) {
    if (mine === qaRun) panel.textContent = `The checks could not run: ${e.message}`;
    return;
  }
  if (mine !== qaRun) return;
  const err = issues.filter((i) => i.level === "error").length, warn = issues.length - err;
  const head = document.createElement("p");
  head.className = issues.length ? "" : "ok";
  head.textContent = issues.length ? `${err} error(s), ${warn} warning(s). Fix the errors; look at the warnings.` : "No issues: corpus validate is clean.";
  panel.replaceChildren(head, ...issues.map((i) => {
    const b = document.createElement("button");
    b.className = `qa-item ${i.level}`;
    b.innerHTML = "<b></b> <i></i> <span></span>";
    b.querySelector("b").textContent = i.level;
    b.querySelector("i").textContent = i.code;
    const seg = segById(i.segment);
    b.querySelector("span").textContent = (seg ? `${fmt(seg.start)} ${trackOf(seg.device).speaker}: ` : "") + i.message;
    b.disabled = !seg;
    b.onclick = () => { filter = null; queueOnly = false; renderList(); select(seg.id); stopAt = null; seek(seg.start); fieldEl(seg.id, "text")?.focus(); };
    return b;
  }));
}

showWho();
if (sid) openSession(); else showPicker();
