"use strict";
// Shared state, constants and helpers for the MGuard UI.

const state = {
  people: [],
  actor: null, // {name, raw_role, role}
  status: null, // GET /status
  samples: [],
  queue: [],
  selectedId: null,
  matters: null, // GET /matters for the actor, plus byId
  page: "queue",
  chat: { history: [], busy: false, controller: null },
  running: null, // sample batch in progress
};

const VERDICT = {
  REAL_HIT: { label: "Real Hit", cls: "hit" },
  NEEDS_CHECK: { label: "Needs Check", cls: "check" },
  CLEAR: { label: "Clear", cls: "clear" },
};
const PRACTICES = ["Corporate", "Disputes", "Employment", "Property"];
const RBAC_LABEL = { managing_partner: "RBAC: Full Access", conflicts_lead: "RBAC: No Descriptions", lawyer: "RBAC: Own Matters" };
const SUGGESTIONS = {
  managing_partner: [
    "Which open matters involve Zenith?",
    "Do we act for anyone in the Maravel Foods group?",
    "What is M-101 about?",
    "Which client has the most matters?",
  ],
  conflicts_lead: [
    "Have we acted against Halden Foods?",
    "Is Zenith Cold Chain connected to any of our clients?",
    "What is M-101 about?",
  ],
  lawyer: ["List my open matters", "Which of my matters are disputes?", "Who do I work with most?", "Tell me about M-101"],
};
const AVATAR_COLORS = ["#475569", "#7c3aed", "#0f766e", "#b45309", "#be123c", "#1d4ed8", "#4d7c0f", "#0369a1", "#9333ea", "#a16207"];

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const esc = (s) =>
  String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const icon = (name, cls = "") => `<svg class="${cls}"><use href="#i-${name}"/></svg>`;

async function api(path, { method = "GET", body, actor = true, signal } = {}) {
  const headers = { Accept: "application/json" };
  if (body !== undefined) headers["Content-Type"] = "application/json";
  if (actor && state.actor) headers["X-Actor-Name"] = state.actor.name;
  const res = await fetch(path, { method, headers, body: body === undefined ? undefined : JSON.stringify(body), signal });
  if (!res.ok) throw await httpError(res);
  return res.json();
}

async function httpError(res) {
  let detail = res.statusText;
  try {
    const j = await res.json();
    detail = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail);
  } catch { /* not JSON */ }
  const err = new Error(detail || `HTTP ${res.status}`);
  err.status = res.status;
  return err;
}

// ---------------------------------------------------------------------------- formatting
const SUFFIX = /\s+(?:pvt\.?\s+(?:ltd\.?|limited)|\(p\)\s+(?:ltd\.?|limited)|private\s+limited|private\s+ltd\.?|ltd\.?|limited|llp|llc|inc\.?|plc|corp\.?|corporation)$/i;

function titleCase(s) {
  return String(s).toLowerCase().replace(/(^|[\s,(&-])([a-z])/g, (m, a, b) => a + b.toUpperCase());
}
// Display name without legal suffixes ("Maravel Foods Pvt Ltd" -> "Maravel Foods"); ALL-CAPS names title-cased.
function shortName(name) {
  let n = String(name || "").replace(/\s+/g, " ").trim();
  let prev;
  do {
    prev = n;
    n = n.replace(SUFFIX, "").trim();
  } while (n !== prev);
  if (n && n === n.toUpperCase() && /[A-Z]{3}/.test(n)) n = titleCase(n);
  return n || String(name || "");
}
function roleTitle(p) {
  if (p.role === "managing_partner") return "Managing Partner";
  if (p.role === "conflicts_lead") return "Conflicts Lead";
  return titleCase(p.raw_role);
}
function initials(name) {
  return name.split(/\s+/).filter(Boolean).slice(0, 2).map((w) => w[0].toUpperCase()).join("");
}
function avatarColor(name) {
  let h = 0;
  for (const ch of name) h = (h * 31 + ch.charCodeAt(0)) >>> 0;
  return AVATAR_COLORS[h % AVATAR_COLORS.length];
}
function avatarHtml(person, cls = "") {
  return `<span class="avatar ${cls}" style="background:${avatarColor(person.name)}">${esc(initials(person.name))}</span>`;
}
function timeAgo(iso) {
  const s = Math.max(0, (Date.now() - new Date(iso).getTime()) / 1000);
  if (s < 45) return "just now";
  if (s < 3600) return `${Math.round(s / 60)}m ago`;
  if (s < 86400) return `${Math.round(s / 3600)}h ago`;
  return `${Math.round(s / 86400)}d ago`;
}
function formatDeadline(text) {
  if (!text) return "—";
  const short = text.replace(
    /\b(January|February|March|April|May|June|July|August|September|October|November|December)\b/g,
    (m) => m.slice(0, 3),
  );
  return short.charAt(0).toUpperCase() + short.slice(1);
}
function verdictBadge(verdict, cls = "") {
  const v = VERDICT[verdict] || { label: verdict, cls: "neutral" };
  return `<span class="badge ${v.cls} ${cls}">${v.label}</span>`;
}
function scopeSentence() {
  if (!state.actor) return "";
  const n = state.matters ? state.matters.count : "…";
  if (state.actor.role === "managing_partner") return `You can see all ${n} matters, including descriptions.`;
  if (state.actor.role === "conflicts_lead") return `You can see the parties and status of all ${n} matters; descriptions are hidden.`;
  return `You can see the ${n} matters you're on the team for.`;
}
function mref(id) {
  return `<button class="mref" type="button" data-matter="${esc(id)}">${esc(id)}</button>`;
}
// Matter IDs become clickable only when the matter is in this user's scope.
function linkMatters(html) {
  return html.replace(/\[?\b(M-\d+)\b\]?/g, (whole, id) => (state.matters && state.matters.byId[id] ? mref(id) : id));
}

// Minimal, safe markdown: escapes everything, then paragraphs, lists, **bold**, *italic*, `code`.
function renderMarkdown(text) {
  const inline = (s) =>
    linkMatters(
      s.replace(/\*\*(.+?)\*\*/g, "<b>$1</b>").replace(/\*([^*\n]+)\*/g, "<i>$1</i>").replace(/`([^`]+)`/g, "<code>$1</code>"),
    );
  let html = "";
  let list = null;
  let para = [];
  const flushPara = () => {
    if (para.length) html += `<p>${inline(para.join("<br>"))}</p>`;
    para = [];
  };
  const flushList = () => {
    if (list) html += `<${list.type}>${list.items.map((i) => `<li>${inline(i)}</li>`).join("")}</${list.type}>`;
    list = null;
  };
  for (const raw of esc(text).split("\n")) {
    const line = raw.trimEnd();
    const ul = line.match(/^\s*[-*•]\s+(.*)$/);
    const ol = line.match(/^\s*\d+[.)]\s+(.*)$/);
    if (ul || ol) {
      flushPara();
      const type = ul ? "ul" : "ol";
      if (!list || list.type !== type) {
        flushList();
        list = { type, items: [] };
      }
      list.items.push((ul || ol)[1]);
    } else if (!line.trim()) {
      flushPara();
      flushList();
    } else {
      flushList();
      para.push(line.trim());
    }
  }
  flushPara();
  flushList();
  return html;
}

// ---------------------------------------------------------------------------- feedback
let toastTimer;
function toast(msg) {
  const t = $("#toast");
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (t.hidden = true), 3800);
}
function showBanner(html) {
  const b = $("#banner");
  b.innerHTML = html;
  b.hidden = false;
}
function hideBanner() {
  $("#banner").hidden = true;
}

// ---------------------------------------------------------------------------- modal
function openModal(html, onMount) {
  $("#modalCard").innerHTML = html;
  $("#modal").hidden = false;
  if (onMount) onMount($("#modalCard"));
}
function closeModal(force = false) {
  if (state.modalBusy && !force) return;
  state.modalBusy = false;
  $("#modal").hidden = true;
  $("#modalCard").innerHTML = "";
}
