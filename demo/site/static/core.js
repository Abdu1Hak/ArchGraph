// Core: DOM helpers, shared state, chunk-highlight bus, config/examples, multi-turn composer & submission.
// Every value rendered by the workbench comes from the API response of the question just asked.
"use strict";

const App = {
  last: null,
  lastQuestion: null,
  highlighted: null,
  listeners: [],
  config: null,
  turns: [],
  activeTurnId: null,
  citationsById: new Map(),
  modeOverride: null,
};

function el(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = v;
    else if (k.startsWith("on") && typeof v === "function") e.addEventListener(k.slice(2), v);
    else if (v !== undefined && v !== null && v !== false) e.setAttribute(k, v);
  }
  for (const kid of kids.flat(Infinity)) if (kid !== null && kid !== undefined && kid !== false) e.append(kid.nodeType ? kid : String(kid));
  return e;
}
const $ = (id) => document.getElementById(id);
const short = (id) => (String(id || "").includes("::") ? String(id).split("::").slice(1).join("::") : String(id || ""));
const fmt = (n) => Number(n || 0).toLocaleString("en-US");

const MODEL_LABELS = { "gemini-3.5-flash-lite": "Gemini 3.5 Flash Lite", "gemini-3.1-flash-lite": "Gemini 3.1 Flash Lite" };
const MODE_LABELS = { live: "Live (Neo4j + pgvector + Gemini)", gemini: "Gemini + In-Memory", offline: "Offline Instant" };
const modelLabel = (m) => MODEL_LABELS[m] || m.replace(/-/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());

// Highlight bus: one chunk_id is highlighted across the answer, the graph and the retrieval flow.
App.onHighlight = (fn) => App.listeners.push(fn);
App.highlight = (chunkId, { toggle = true, source = "", container = null } = {}) => {
  App.highlighted = toggle && App.highlighted === chunkId ? null : chunkId;
  App.listeners.forEach((fn) => fn(App.highlighted, source, container));
};

function toast(msg, { error = false, actions = [] } = {}) {
  const box = $("status");
  if (!box) return;
  box.innerHTML = "";
  if (!msg) return;
  box.append(el("div", { class: "toast" + (error ? " error" : "") }, msg,
    actions.length ? el("div", {}, actions.map(([label, fn]) => el("button", { class: "btn", type: "button", onclick: fn }, label))) : null));
}

const currentMode = () => App.modeOverride || (App.config && App.config.default_mode) || "live";

async function loadConfig() {
  const [cfg, examples] = await Promise.all([fetch("/ui-config").then((r) => r.json()), fetch("/examples").then((r) => r.json())]);
  App.config = cfg;
  const model = $("model");
  if (model) {
    model.innerHTML = "";
    for (const m of cfg.generation_models || []) model.append(el("option", { value: m }, modelLabel(m)));
    if (cfg.default_generation_model) model.value = cfg.default_generation_model;
  }
  const cards = $("cards");
  if (cards) {
    cards.innerHTML = "";
    for (const ex of examples) {
      cards.append(el("button", { class: "card-q", type: "button", onclick: () => { const qEl = $("question"); if (qEl) qEl.value = ex.question; ask(); } },
        el("span", { class: "tag" }, ex.tag || "Example"), el("div", { class: "txt" }, ex.question)));
    }
  }
}

function autosize() {
  const t = $("question");
  if (!t) return;
  t.style.height = "auto";
  t.style.height = Math.min(t.scrollHeight, 180) + "px";
}

function archivePreviousTurn() {
  if (!App.last || !App.lastQuestion) return;
  const turn = { id: App.activeTurnId || `t-${Date.now()}`, question: App.lastQuestion, response: App.last };
  if (!App.turns.some((t) => t.id === turn.id)) App.turns.push(turn);
  const hist = $("history");
  if (!hist) return;

  const u = turn.response.usage_telemetry || {};
  const pop = el("div", { class: "cite-pop", hidden: true });
  const ansHtml = window.buildAnswerNodes ? window.buildAnswerNodes(turn.response, { source: "history", container: pop }) : [];
  const card = el("article", { class: "turn archived", "data-turn-id": turn.id },
    el("div", { class: "q-row" }, el("div", { class: "q-bubble" }, turn.question)),
    el("div", { class: "answer-card" },
      el("div", { class: "answer-head" },
        el("span", { class: "logo-dot" }),
        el("span", {}, "ArchGraph"),
        el("span", { class: "meta" }, `${MODE_LABELS[turn.response.mode] || turn.response.backend} · ${modelLabel(u.generator_model || "")}`)),
      el("div", { class: "answer" }, ansHtml),
      pop)
  );
  hist.append(card);
}

const COREF_DUMMY_IT_RE = /\bit\s+(?:is|was|becomes?|seems?|appears?|remains?|would\s+be|can\s+be|may\s+be|might\s+be)\s+(?:not\s+)?(?:so\s+|very\s+|quite\s+|too\s+)?(?:hard|difficult|important|necessary|essential|possible|impossible|easier|easy|faster|slower|better|worse|common|useful|critical|crucial|infeasible|expensive|cheap|clear|true)\b|\b(?:is|was|becomes?|seems?|appears?|remains?)\s+it\s+(?:not\s+)?(?:so\s+|very\s+|quite\s+|too\s+)?(?:hard|difficult|important|necessary|essential|possible|impossible|easier|easy|faster|slower|better|worse|common|useful|critical|crucial|infeasible|expensive|cheap|clear|true)\b|\bit\s+(?:takes|requires|helps|depends|seems|appears|means)\b/gi;
const COREF_ELLIPTICAL_RE = /^\s*(?:(?:what|how)\s+about\b|(?:and\s+)?(?:what|how|why|when|where)\s+(?:does|do|did|is|are|was|were|can|could|would|should)\s+(?:it|its|they|them|their|this|that|these|those)\b|(?:and\s+)?(?:why\s+so|tell\s+me\s+more|explain\s+more|go\s+deeper|elaborate|more\s+details?)\b|(?:compare|contrast)\s+(?:it|them|this|that|these|those)\b)/i;
const COREF_DEMONSTRATIVE_RE = /\b(?:the\s+previous|the\s+earlier|the\s+above|mentioned\s+(?:above|earlier|before)|in\s+the\s+previous|from\s+above|(?:that|this)\s+(?:method|model|paper|architecture|technique|mechanism|approach|equation|formula|attention|layer|bottleneck|system|framework|algorithm|variant|design)|(?:those|these)\s+(?:methods|models|papers|techniques|mechanisms|approaches|variants))\b/i;
const COREF_CMP_PRON_RE = /\b(?:compare|compared|comparing|contrast|contrasted|versus|vs\.?|improve(?:s|d|ing)?\s+(?:on|upon|over)|build(?:s|ing)?\s+(?:on|upon)|built\s+(?:on|upon)|differ(?:s|ed|ing)?\s+from|extend(?:s|ed|ing)?|replace(?:s|d|ing)?|outperform(?:s|ed|ing)?|faster\s+than|better\s+than|similar\s+to|different\s+from)\s+(?:it|its|them|that|those|this|these)\b/i;
const COREF_PRON_RE = /\b(it|its|they|them|their|the\s+former|the\s+latter)\b/gi;
const COREF_TECH_RE = /(?<![A-Za-z0-9_])(?:FlashAttention(?:[-\s]?\d+)?|DeepSeek(?:-[A-Za-z0-9.]+)+|Llama(?:[-\s]?\d+)?|GPT-\S+|Gemma\s*\d+|RMSNorm|LayerNorm|Pre-LN|Post-LN|Pre-RMSNorm|SwiGLU|GeGLU|ReGLU|MLA|GQA|MQA|MHA|NSA|DSA|RoPE|YaRN|ProLong|ALiBi|RLHF|RLAIF|DPO|PPO|GRPO|DAPO|GSPO|OAPL|AWQ|PagedAttention|RadixAttention|vLLM|SGLang|EAGLE-?\d*|Chinchilla|InstructGPT|Transformer|mHC|AttnRes|Engram)(?![A-Za-z0-9_])/g;
const COREF_WH_WORDS = new Set(["what", "how", "why", "which", "where", "when", "who", "does", "do", "did", "is", "are", "was", "were", "can", "could", "would", "should", "compare", "contrast", "explain", "describe", "list", "trace", "connect", "give", "show", "tell", "in", "on", "for", "with", "under", "across", "during", "while", "since", "although", "if"]);
const COREF_CAP_RE = /\b[A-Z][A-Za-z0-9\-]{1,24}(?:\s+[A-Z0-9][A-Za-z0-9\-]{1,18})*\b/g;

function extractQuestionEntitySpans(q) {
  const raw = [];
  for (const m of q.matchAll(COREF_TECH_RE)) raw.push([m.index, m.index + m[0].length, m[0].toLowerCase().replace(/[-_]/g, " ")]);
  for (const m of q.matchAll(COREF_CAP_RE)) {
    const first = m[0].split(/\s+/)[0].toLowerCase();
    if (!COREF_WH_WORDS.has(first)) raw.push([m.index, m.index + m[0].length, m[0].toLowerCase().replace(/[-_]/g, " ")]);
  }
  raw.sort((a, b) => a[0] - b[0] || (b[1] - b[0]) - (a[1] - a[0]));
  const merged = [];
  for (const [s, e, lbl] of raw) {
    if (merged.length && s < merged[merged.length - 1][1]) continue;
    merged.push([s, e, lbl]);
  }
  return merged;
}

// Client-side gate: history is ONLY attached when the new question contains an unresolved follow-up reference.
function looksLikeFollowUp(question) {
  const q = String(question || "").trim();
  if (!q) return false;
  const dummy = [];
  for (const dm of q.matchAll(COREF_DUMMY_IT_RE)) {
    const mIt = dm[0].match(/\bit\b/i);
    if (mIt) dummy.push([dm.index + mIt.index, dm.index + mIt.index + 2]);
  }
  const mLead = q.match(COREF_ELLIPTICAL_RE);
  if (mLead) {
    const mIt = mLead[0].match(/\bit\b/i);
    if (!(mIt && dummy.some(([s, e]) => mLead.index + mIt.index >= s && mLead.index + mIt.index < e))) return true;
  }
  if (COREF_DEMONSTRATIVE_RE.test(q)) return true;
  const spans = extractQuestionEntitySpans(q);
  const distinct = new Set(spans.map((s) => s[2]));
  if (COREF_CMP_PRON_RE.test(q) && distinct.size < 2) return true;
  for (const m of q.matchAll(COREF_PRON_RE)) {
    if (m[1].toLowerCase() === "it" && dummy.some(([s, e]) => m.index >= s && m.index < e)) continue;
    if (!spans.some(([s]) => s < m.index)) return true;
    return false;
  }
  return false;
}

function recentFollowUpHistory() {
  return App.turns
    .filter((t) => t && t.question && t.response && !t.response.refused)
    .slice(-3)
    .map((t) => {
      const r = t.response || {};
      const ents = (r.resolved_entities || [])
        .filter((e) => e && e.entity_type !== "Paper" && e.canonical_name)
        .map((e) => e.canonical_name);
      return {
        question: t.question,
        answer_summary: String(r.answer || "").slice(0, 320),
        resolved_entities: [...new Set(ents)].slice(0, 6),
        refused: false,
      };
    });
}

async function ask(evt) {
  if (evt) evt.preventDefault();
  const qEl = $("question");
  const question = qEl ? qEl.value.trim() : "";
  if (question.length < 3) return;
  const mode = currentMode();
  const body = { question, mode };
  const modelEl = $("model");
  if (mode !== "offline" && modelEl && modelEl.value) body.generation_model = modelEl.value;

  const btn = $("send");
  if (btn) { btn.disabled = true; btn.classList.add("busy"); }

  if (App.setPage) App.setPage("ask");
  archivePreviousTurn();
  const followUpHist = looksLikeFollowUp(question) ? recentFollowUpHistory() : [];
  if (followUpHist.length) body.history = followUpHist;
  App.last = null; App.highlighted = null;
  document.body.classList.remove("is-landing", "is-refused");
  document.body.classList.add("is-active", "is-loading");

  const qText = $("q-text");
  if (qText) qText.textContent = question;
  const ansMeta = $("ans-meta");
  if (ansMeta) ansMeta.textContent = `${modelLabel((modelEl && modelEl.value) || "")}`;
  const ansBox = $("answer");
  if (ansBox) {
    ansBox.innerHTML = "";
    ansBox.append(el("div", { class: "answer-loading" }, el("span", { class: "dot-pulse" }), "Traversing knowledge graph & verifying citations..."));
  }
  const citePop = $("cite-pop");
  if (citePop) citePop.hidden = true;
  const meterEl = $("meter");
  if (meterEl) meterEl.innerHTML = "";
  if (qEl) { qEl.value = ""; autosize(); }
  const activeTurnEl = $("active-turn");
  if (activeTurnEl) activeTurnEl.scrollIntoView({ behavior: "smooth", block: "nearest" });
  toast("");

  const t0 = performance.now();
  // Slow-response notice: free-tier Gemini calls can stall under high demand (503 retries) or after the daily quota.
  const slowTimer = setTimeout(() => {
    toast("The AI model is experiencing high demand, so this answer is taking longer than usual. Still working...");
    const loading = ansBox && ansBox.querySelector(".answer-loading");
    if (loading) loading.lastChild.textContent = "High demand on the AI model. Still traversing and verifying citations...";
  }, 9000);
  try {
    const r = await fetch("/query", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const j = await r.json();
    if (!r.ok) {
      const detail = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail, null, 2);
      const err = new Error(detail); err.status = r.status; throw err;
    }
    const turnId = `t-${App.turns.length + 1}-${Date.now()}`;
    App.last = j; App.lastQuestion = question; App.activeTurnId = turnId;
    App.highlighted = null; App.roundTripMs = performance.now() - t0;
    App.turns.push({ id: turnId, question, response: j });
    document.body.classList.remove("is-loading");
    const framesEl = $("frames");
    if (framesEl) framesEl.hidden = false;
    if (window.renderAnswer) window.renderAnswer(j, question);
    if (window.renderFlow) window.renderFlow(j);
    requestAnimationFrame(() => { if (window.showGraph) window.showGraph({ force: true }); });
    toast("");
  } catch (e) {
    document.body.classList.remove("is-loading");
    if (ansBox) {
      ansBox.innerHTML = "";
      ansBox.append(el("p", { class: "refused" }, `Request failed${e.status ? ` (HTTP ${e.status})` : ""}: ${e.message}`));
    }
    if (window.ARCHGRAPH_DEMO && e.status === 404) {   // static demo: question was not recorded
      if (ansBox) { ansBox.innerHTML = ""; ansBox.append(el("p", { class: "muted" }, e.message)); }
      toast(e.message);
      return;
    }
    toast(`Request failed${e.status ? ` (HTTP ${e.status})` : ""}:\n${e.message}`, { error: true });
  } finally {
    clearTimeout(slowTimer);
    if (btn) { btn.disabled = false; btn.classList.remove("busy"); }
  }
}
