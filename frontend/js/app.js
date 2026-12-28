"use strict";
// Boot, navigation, user switching, model status, Matters / Audit pages, matter drawer, and Ask Matters (Q&A).

async function init() {
  bindGlobalEvents();
  try {
    const [people, samples] = await Promise.all([api("/people", { actor: false }), api("/samples", { actor: false })]);
    state.people = people;
    state.samples = samples;
  } catch (e) {
    showBanner(`Could not reach the MatterGuard server: ${esc(e.message)}`);
    return;
  }
  const fromHash = decodeURIComponent(location.hash.slice(1));
  if (fromHash) state.selectedId = fromHash;
  const saved = localStorage.getItem("matterguard.actor");
  setActor(state.people.find((p) => p.name === saved) || state.people.find((p) => p.role === "managing_partner") || state.people[0]);
  refreshStatus();
  setInterval(() => {
    refreshStatus();
    if (!state.running && $("#modal").hidden) loadQueue();
  }, 20000);
}

// ---------------------------------------------------------------------------- actor
function setActor(person) {
  if (!person) return;
  state.actor = person;
  localStorage.setItem("matterguard.actor", person.name);
  state.matters = null;
  state.queue = [];
  const avatar = $("#userAvatar");
  avatar.style.background = avatarColor(person.name);
  avatar.innerHTML = `${esc(initials(person.name))}<i class="presence"></i>`;
  $("#userLabel").textContent = `${person.name} · ${roleTitle(person)}`;
  $("#rbacPill").textContent = RBAC_LABEL[person.role];
  $("#navAudit").hidden = person.role !== "managing_partner";
  if (state.page === "audit" && person.role !== "managing_partner") showPage("queue");
  resetChat();
  loadMatters();
  loadQueue();
  if (state.page === "audit") loadAudit();
}

function renderUserMenu() {
  const groups = [
    ["managing_partner", "Managing partner"],
    ["conflicts_lead", "Conflicts lead"],
    ["lawyer", "Lawyers"],
  ];
  $("#userMenu").innerHTML =
    groups
      .map(([role, label]) => {
        const people = state.people.filter((p) => p.role === role);
        if (!people.length) return "";
        return `<div class="menu-title">${label}</div>${people
          .map(
            (p) => `<button class="menu-item" type="button" data-user="${esc(p.name)}">${avatarHtml(p)}
              <span class="who"><b>${esc(p.name)}</b><span>${esc(roleTitle(p))}</span></span>
              ${p.name === state.actor.name ? icon("check", "tick") : ""}</button>`,
          )
          .join("")}`;
      })
      .join("") + `<div class="menu-note">Demo identity switcher (no sign-in). Each user sees only what their role allows.</div>`;
}

function renderBellMenu() {
  const pending = state.queue.filter((r) => r.status === "PENDING_REVIEW");
  $("#bellMenu").innerHTML =
    `<div class="menu-title">Awaiting partner sign-off</div>` +
    (pending.length
      ? pending
          .map(
            (r) => `<button class="menu-item" type="button" data-open-intake="${esc(r.intake_id)}">
              <span class="who"><b>${esc(intakeTitle(r))}</b><span>${esc(r.intake_id)} · ${timeAgo(r.created_at)}</span></span>
              ${verdictBadge(r.conflict_result.verdict)}</button>`,
          )
          .join("")
      : `<div class="menu-empty">Nothing is waiting for sign-off.</div>`);
}

function toggleMenu(id, render) {
  const menu = $(id);
  const open = menu.hidden;
  closeMenus();
  if (open) {
    render();
    menu.hidden = false;
  }
}
function closeMenus() {
  $("#userMenu").hidden = true;
  $("#bellMenu").hidden = true;
}

// ---------------------------------------------------------------------------- pages
function showPage(page) {
  state.page = page;
  $$(".nav-link").forEach((b) => b.classList.toggle("active", b.dataset.page === page));
  $$(".page").forEach((p) => (p.hidden = p.id !== `page-${page}`));
  if (page === "matters") loadMatters();
  if (page === "audit") loadAudit();
}

async function refreshStatus() {
  try {
    state.status = await api("/status", { actor: false });
  } catch {
    state.status = null;
  }
  const foot = $("#qaModel");
  const s = state.status;
  if (!s) {
    foot.innerHTML = `<span class="dot bad"></span>Server unreachable`;
    return;
  }
  if (s.mode === "offline") {
    foot.innerHTML = `<span class="dot"></span>Offline mode · template answers`;
    hideBanner();
    return;
  }
  const o = s.ollama;
  const ok = o.reachable && o.model_available;
  foot.innerHTML = `<span class="dot ${ok ? "ok" : "bad"}"></span>${esc(o.model)} · local via Ollama`;
  if (ok) return hideBanner();
  showBanner(
    o.reachable
      ? `The model <code>${esc(o.model)}</code> isn't pulled. Run <code>ollama pull ${esc(o.model)}</code>, or restart with <code>OLLAMA_MODEL</code> set to one of: ${
          o.installed_models.map((m) => `<code>${esc(m)}</code>`).join(", ") || "none installed"
        }.`
      : `Ollama isn't reachable at <code>${esc(o.host)}</code>. Start it with <code>ollama serve</code> (or open the Ollama app). New intakes and Ask Matters need it.`,
  );
}

// ---------------------------------------------------------------------------- matters
async function loadMatters() {
  if (!state.actor) return;
  if (!state.matters) {
    const who = state.actor.name;
    try {
      const data = await api("/matters");
      if (!state.actor || state.actor.name !== who) return;
      data.byId = Object.fromEntries(data.matters.map((m) => [m.id, m]));
      state.matters = data;
    } catch (e) {
      toast(e.message);
      return;
    }
  }
  renderMatters();
  if ($(".qa-empty")) renderChatEmpty();
}

function renderMatters() {
  const d = state.matters;
  if (!d) return;
  const q = $("#matterSearch").value.trim().toLowerCase();
  const status = $("#matterStatus").value;
  const practice = $("#matterPractice").value;
  const rows = d.matters.filter(
    (m) =>
      (!status || m.status === status) &&
      (!practice || m.practice === practice) &&
      (!q || [m.id, m.client, m.other_side, m.team.join(" "), m.description || ""].join(" ").toLowerCase().includes(q)),
  );
  $("#mattersScope").textContent = `${scopeSentence()} Showing ${rows.length} of ${d.count}.`;
  $("#mattersTable").innerHTML = `<thead><tr><th>ID</th><th>Client</th><th>Other side</th><th>Practice</th><th>Status</th><th>Years</th><th>Team</th><th>Description</th></tr></thead>
    <tbody>${rows
      .map(
        (m) => `<tr><td>${mref(m.id)}</td><td>${esc(m.client)}</td><td>${esc(m.other_side || "—")}</td><td>${esc(m.practice)}</td>
          <td><span class="badge ${m.status === "Open" ? "clear" : "neutral"}">${esc(m.status)}</span></td>
          <td class="nowrap mono">${esc(m.opened)}${m.closed ? "–" + esc(m.closed) : ""}</td><td>${esc(m.team.join(", "))}</td>
          <td>${d.descriptions_redacted ? '<span class="redacted">Restricted</span>' : esc(m.description || "")}</td></tr>`,
      )
      .join("")}</tbody>`;
}

// ---------------------------------------------------------------------------- audit
const ACTION_CLASS = { APPROVAL_DENIED: "hit", MATTER_OPENED: "clear", INTAKE_REJECTED: "check" };
let auditRows = [];

async function loadAudit() {
  if (!state.actor || state.actor.role !== "managing_partner") return;
  try {
    auditRows = (await api("/audit")).reverse();
  } catch (e) {
    toast(e.message);
    return;
  }
  renderAudit();
}

function renderAudit() {
  const q = $("#auditSearch").value.trim().toLowerCase();
  const rows = auditRows.filter((r) => !q || [r.actor, r.action, r.target_id, JSON.stringify(r.details)].join(" ").toLowerCase().includes(q));
  $("#auditTable").innerHTML = `<thead><tr><th>Time</th><th>Actor</th><th>Action</th><th>Target</th><th>Details</th></tr></thead>
    <tbody>${rows
      .map(
        (r) => `<tr><td class="nowrap mono">${esc(new Date(r.timestamp).toLocaleTimeString())}</td><td class="nowrap">${esc(r.actor)}</td>
          <td><span class="badge ${ACTION_CLASS[r.action] || "neutral"}">${esc(r.action)}</span></td>
          <td class="nowrap mono">${esc(r.target_id)}</td><td class="details">${esc(JSON.stringify(r.details))}</td></tr>`,
      )
      .join("")}</tbody>`;
}

// ---------------------------------------------------------------------------- drawer
async function openMatter(id) {
  if (!state.matters) await loadMatters();
  const d = state.matters;
  const m = d && d.byId[id];
  $("#drawerBody").innerHTML = m
    ? `<h2>${esc(m.id)}</h2>
       <p class="muted"><span class="badge ${m.status === "Open" ? "clear" : "neutral"}">${esc(m.status)}</span> ${esc(m.practice)} · opened ${esc(m.opened)}${m.closed ? `, closed ${esc(m.closed)}` : ""}</p>
       <dl class="kv">
         <div><dt>Client</dt><dd>${esc(m.client)}</dd></div>
         <div><dt>Other side</dt><dd>${esc(m.other_side || "—")}</dd></div>
         <div><dt>Team</dt><dd>${esc(m.team.join(", ") || "—")}</dd></div>
         <div><dt>Description</dt><dd>${d.descriptions_redacted ? '<span class="redacted">Restricted for your role</span>' : esc(m.description || "—")}</dd></div>
       </dl>`
    : `<h2>${esc(id)}</h2><p class="muted">This matter isn't among the matters you can access.</p>`;
  $("#drawer").hidden = false;
}

// ---------------------------------------------------------------------------- Ask Matters
function resetChat() {
  if (state.chat.controller) state.chat.controller.abort();
  state.chat = { history: [], busy: false, controller: null };
  setChatBusy(false);
  renderChatEmpty();
}

function renderChatEmpty() {
  const list = (state.actor && SUGGESTIONS[state.actor.role]) || [];
  $("#qaLog").innerHTML = `<div class="qa-empty">${icon("sparkle")}
      <p>Ask about the matters you can access. ${esc(scopeSentence())}</p>
      <div class="qa-suggest">${list.map((q) => `<button type="button" data-suggest="${esc(q)}">${esc(q)}</button>`).join("")}</div>
    </div>`;
}

function setChatBusy(busy) {
  const btn = $("#qaSend");
  btn.innerHTML = icon(busy ? "stop" : "send");
  btn.setAttribute("aria-label", busy ? "Stop" : "Send");
  btn.type = busy ? "button" : "submit";
}

function citingHeader(cited, ctx) {
  const matters = cited.map((id) => state.matters && state.matters.byId[id]).filter(Boolean);
  const statuses = new Set(matters.map((m) => m.status.toLowerCase()));
  const word = statuses.size === 1 ? ` ${[...statuses][0]}` : "";
  const filters = (ctx && ctx.search_filters) || [];
  const party = filters.find((f) => f.startsWith("Party: "));
  const keywords = filters.find((f) => f.startsWith("Keywords: "));
  const member = filters.find((f) => f.startsWith("Team member: "));
  let about = "";
  if (party) about = ` involving ${shortName(party.slice(7).replace(/ \(and their.*$/, "").split(", ")[0])}`;
  else if (keywords) {
    const words = keywords.slice(10).split(", ");
    about = words.length === 1 ? ` involving ${words[0].charAt(0).toUpperCase()}${words[0].slice(1)}` : ` matching “${words.join(" ")}”`;
  } else if (member) about = ` for ${member.slice(13)}`;
  const n = cited.length;
  return `Citing ${n}${word} matter${n === 1 ? "" : "s"}${about}:`;
}

function citationsHtml(cited) {
  const line = (id) => {
    const m = state.matters && state.matters.byId[id];
    if (!m) return "";
    const parties = m.other_side ? `${shortName(m.client)} vs ${shortName(m.other_side)}` : shortName(m.client);
    return `<button class="qa-cite" type="button" data-matter="${esc(id)}">[${esc(id)}] ${esc(parties)} (${esc(m.status)})</button>`;
  };
  const first = cited.slice(0, 4).map(line).join("");
  const rest = cited.slice(4);
  const more = rest.length
    ? `<details class="qa-more"><summary class="link">+${rest.length} more</summary><div class="qa-cites" style="margin-left:0">${rest.map(line).join("")}</div></details>`
    : "";
  return first + more;
}

async function sendQuestion(text) {
  const question = text.trim();
  if (!question || state.chat.busy || !state.actor) return;
  const log = $("#qaLog");
  const intro = $(".qa-empty", log);
  if (intro) intro.remove();
  $("#qaInput").value = "";
  log.insertAdjacentHTML("beforeend", `<div class="qa-user">${esc(question)}</div>`);
  const bot = document.createElement("div");
  bot.className = "qa-bot";
  bot.innerHTML = `<div class="qa-bot-head">${icon("sparkle")}<span class="status">Searching your matters<span class="typing"><i></i><i></i><i></i></span></span></div>
    <div class="qa-cites" hidden></div><div class="qa-text" hidden></div><div class="qa-meta" hidden></div>`;
  log.appendChild(bot);
  log.scrollTop = log.scrollHeight;
  const head = $(".qa-bot-head span", bot);
  const textBox = $(".qa-text", bot);

  const controller = new AbortController();
  state.chat.busy = true;
  state.chat.controller = controller;
  setChatBusy(true);
  const started = performance.now();
  let answer = "";
  let context = null;
  let done = null;
  let failure = null;
  let painting = false;
  const paint = () => {
    painting = false;
    textBox.hidden = false;
    textBox.innerHTML = renderMarkdown(answer);
    log.scrollTop = log.scrollHeight;
  };
  try {
    const res = await fetch("/qa/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Actor-Name": state.actor.name },
      body: JSON.stringify({ question, history: state.chat.history.slice(-8) }),
      signal: controller.signal,
    });
    if (!res.ok) throw await httpError(res);
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const chunk = await reader.read();
      if (chunk.done) break;
      buffer += decoder.decode(chunk.value, { stream: true });
      let nl;
      while ((nl = buffer.indexOf("\n")) >= 0) {
        const line = buffer.slice(0, nl).trim();
        buffer = buffer.slice(nl + 1);
        if (!line) continue;
        const ev = JSON.parse(line);
        if (ev.type === "status") head.innerHTML = `${esc(ev.message)}<span class="typing"><i></i><i></i><i></i></span>`;
        else if (ev.type === "context") {
          context = ev;
          head.innerHTML = `Found ${ev.matched_count} matching matter${ev.matched_count === 1 ? "" : "s"}<span class="typing"><i></i><i></i><i></i></span>`;
        } else if (ev.type === "token") {
          answer += ev.text;
          if (!painting) {
            painting = true;
            requestAnimationFrame(paint);
          }
        } else if (ev.type === "done") done = ev;
        else if (ev.type === "error") failure = ev;
      }
    }
  } catch (e) {
    failure = e.name === "AbortError" ? { message: "Stopped.", stopped: true } : { message: e.message, unavailable: e.status === 503 };
  } finally {
    state.chat.busy = false;
    state.chat.controller = null;
    setChatBusy(false);
  }

  const secs = ((performance.now() - started) / 1000).toFixed(1);
  if (failure && !answer) {
    bot.classList.add("error");
    head.textContent = failure.message;
    if (failure.unavailable) refreshStatus();
    return;
  }
  if (failure && failure.stopped) answer += "\n\n*(stopped)*";
  paint();
  const cited = (done && done.cited_matter_ids) || [];
  head.className = "";
  head.textContent = cited.length
    ? citingHeader(cited, context)
    : context
      ? `Searched ${context.matched_count} matching matter${context.matched_count === 1 ? "" : "s"}`
      : "Answer";
  if (cited.length) {
    const box = $(".qa-cites", bot);
    box.innerHTML = citationsHtml(cited);
    box.hidden = false;
  }
  if (context) {
    const meta = $(".qa-meta", bot);
    const filters = context.search_filters.length ? context.search_filters.join(" · ") : "all matters you can access";
    meta.textContent = `${context.answered_by} · ${secs}s · searched: ${filters}`;
    meta.hidden = false;
  }
  state.chat.history.push({ role: "user", content: question }, { role: "assistant", content: answer });
  log.scrollTop = log.scrollHeight;
}

// ---------------------------------------------------------------------------- events
function bindGlobalEvents() {
  $$(".nav-link").forEach((b) => b.addEventListener("click", () => showPage(b.dataset.page)));
  $("#userChip").addEventListener("click", (e) => {
    e.stopPropagation();
    toggleMenu("#userMenu", renderUserMenu);
  });
  $("#bellBtn").addEventListener("click", (e) => {
    e.stopPropagation();
    toggleMenu("#bellMenu", renderBellMenu);
  });
  $("#searchBtn").addEventListener("click", () => {
    const target = { queue: "#queueSearch", matters: "#matterSearch", audit: "#auditSearch" }[state.page];
    if (target) $(target).focus();
  });
  $("#qaToggle").addEventListener("click", () => $("#qaCol").classList.toggle("open"));
  $("#newIntakeBtn").addEventListener("click", openNewIntake);
  $("#syncBtn").addEventListener("click", syncInbox);
  $("#queueSearch").addEventListener("input", renderQueue);
  ["#matterSearch", "#matterStatus", "#matterPractice"].forEach((s) => $(s).addEventListener("input", renderMatters));
  $("#auditSearch").addEventListener("input", renderAudit);
  $("#auditRefresh").addEventListener("click", loadAudit);
  $("#qaForm").addEventListener("submit", (e) => {
    e.preventDefault();
    sendQuestion($("#qaInput").value);
  });
  $("#qaSend").addEventListener("click", (e) => {
    if (state.chat.busy) {
      e.preventDefault();
      if (state.chat.controller) state.chat.controller.abort();
    }
  });
  $("#qaReset").addEventListener("click", resetChat);
  $("#drawerClose").addEventListener("click", () => ($("#drawer").hidden = true));
  $("#drawer").addEventListener("click", (e) => {
    if (e.target.id === "drawer") $("#drawer").hidden = true;
  });
  $("#modal").addEventListener("click", (e) => {
    if (e.target.id === "modal") closeModal();
  });

  document.addEventListener("click", (e) => {
    const t = e.target;
    if (!t.closest(".menu") && !t.closest("#userChip") && !t.closest("#bellBtn")) closeMenus();
    const el = (sel) => t.closest(sel);
    let x;
    if ((x = el("[data-close]"))) return closeModal();
    if ((x = el("[data-matter]"))) return openMatter(x.dataset.matter);
    if ((x = el("[data-intake]"))) return selectIntake(x.dataset.intake);
    if ((x = el("[data-open-intake]"))) {
      closeMenus();
      showPage("queue");
      return selectIntake(x.dataset.openIntake);
    }
    if ((x = el("[data-user]"))) {
      closeMenus();
      return setActor(state.people.find((p) => p.name === x.dataset.user));
    }
    if ((x = el("[data-suggest]"))) return sendQuestion(x.dataset.suggest);
    if ((x = el("[data-action]"))) {
      const action = x.dataset.action;
      if (action === "new-intake") return openNewIntake();
      if (action === "run-samples") return runSamples();
      if (action === "cancel-run" && state.running) state.running.cancelled = true;
      if (action === "approve") return openDecision(true);
      if (action === "decline") return openDecision(false);
    }
  });
  document.addEventListener("keydown", (e) => {
    if (e.key !== "Escape") return;
    closeMenus();
    closeModal();
    $("#drawer").hidden = true;
  });
}

init();
