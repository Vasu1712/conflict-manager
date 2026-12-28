"use strict";
// Intake queue: list, detail, ownership-chain diagram, sign-off, and the intake/decision modals.

function selectedRecord() {
  return state.queue.find((r) => r.intake_id === state.selectedId) || null;
}

function partyName(r, name, full) {
  const resolved = (full && r.conflict_result.resolved_names && r.conflict_result.resolved_names[name]) || name;
  return full ? resolved : shortName(name);
}

// "Client vs Adverse", else "Client · Matter type", else just the client.
function intakeTitle(r, full = false) {
  const ex = r.extracted;
  const client = ex.prospective_client ? partyName(r, ex.prospective_client, full) : "Unidentified client";
  if (ex.adverse_parties.length) return `${client} vs ${partyName(r, ex.adverse_parties[0], full)}`;
  const type = ex.matter_type && ex.matter_type !== "[REDACTED]" ? ex.matter_type : "";
  return type ? `${client} · ${type}` : client;
}

function riskLabel(cr) {
  const hops = cr.matches.filter((m) => m.severity === cr.verdict).flatMap((m) => m.ownership_chain);
  const group = hops.some((h) => h.relation === "owns" || h.relation === "owned_by");
  const renamed = hops.some((h) => h.relation.startsWith("renamed"));
  if (cr.verdict === "REAL_HIT") {
    return `High · ${group ? "Group Conflict Detected" : renamed ? "Renamed Entity Conflict" : "Direct Conflict Detected"}`;
  }
  if (cr.verdict === "NEEDS_CHECK") return `Medium · ${cr.matches.length ? "Former Client Link" : "Facts Missing"}`;
  return "Low · No Conflicts Found";
}

function statusPill(r) {
  if (r.status === "APPROVED_OPENED") return `<span class="status-pill opened"><i></i>Matter Opened · ${esc(r.opened_matter_id)}</span>`;
  if (r.status === "REJECTED") return `<span class="status-pill declined"><i></i>Declined</span>`;
  return `<span class="status-pill pending"><i></i>Pending Partner Approval</span>`;
}

// ---------------------------------------------------------------------------- loading and list
async function loadQueue() {
  if (!state.actor) return;
  const who = state.actor.name;
  try {
    const rows = await api("/queue");
    if (!state.actor || state.actor.name !== who) return;
    state.queue = rows.sort((a, b) => b.created_at.localeCompare(a.created_at));
  } catch (e) {
    state.queue = [];
    toast(e.message);
  }
  if (state.selectedId && !selectedRecord()) state.selectedId = null;
  if (!state.selectedId && state.queue.length) state.selectedId = state.queue[0].intake_id;
  renderQueue();
}

function renderQueue() {
  const pending = state.queue.filter((r) => r.status === "PENDING_REVIEW").length;
  $("#navCount").textContent = pending;
  $("#queueCount").textContent = state.queue.length;
  $("#bellDot").hidden = !pending;

  const q = $("#queueSearch").value.trim().toLowerCase();
  const rows = state.queue.filter((r) => {
    if (!q) return true;
    const v = VERDICT[r.conflict_result.verdict] || {};
    return [intakeTitle(r, true), r.intake_id, v.label, r.extracted.recipient_lawyer, r.status.replace("_", " ")]
      .join(" ")
      .toLowerCase()
      .includes(q);
  });

  const items = $("#queueItems");
  if (!state.queue.length) {
    items.innerHTML = `<div class="queue-empty">
        <p>No intakes yet. Emails from prospective clients land here after the conflict check.</p>
        <button class="btn dark" type="button" data-action="new-intake">${icon("plus")}New Intake</button>
        <button class="btn" type="button" data-action="run-samples">Run the 12 sample emails</button>
      </div>`;
  } else if (!rows.length) {
    items.innerHTML = `<div class="queue-empty"><p>Nothing matches “${esc(q)}”.</p></div>`;
  } else {
    items.innerHTML = rows
      .map((r) => {
        const active = r.intake_id === state.selectedId;
        const decided = r.status === "APPROVED_OPENED" ? "Opened · " : r.status === "REJECTED" ? "Declined · " : "";
        const meta = active ? `${r.intake_id} · ${decided}${timeAgo(r.created_at)}` : `${decided}${timeAgo(r.created_at)}`;
        return `<button class="q-item ${active ? "active" : ""}" type="button" data-intake="${esc(r.intake_id)}">
            <div class="q-row"><span class="q-title">${esc(intakeTitle(r))}</span>${verdictBadge(r.conflict_result.verdict)}</div>
            <div class="q-meta">${esc(meta)}</div>
          </button>`;
      })
      .join("");
  }
  renderDetail();
}

function selectIntake(id) {
  state.selectedId = id;
  history.replaceState(null, "", `#${id}`);
  renderQueue();
}

// ---------------------------------------------------------------------------- detail
function renderDetail() {
  const r = selectedRecord();
  const foot = $("#signoff");
  if (!r) {
    foot.hidden = true;
    $("#detail").innerHTML = `<div class="empty-detail"><div class="inner">
        <span class="art">${icon("shield")}</span>
        <h2>${state.queue.length ? "Select an intake" : "Nothing to review yet"}</h2>
        <p>${state.queue.length ? "Choose an intake from the queue to see its conflict check." : "Run a new intake or the 12 sample emails. A local model reads each email; the firm's rules decide the verdict."}</p>
        ${state.queue.length ? "" : `<div class="btns"><button class="btn dark" type="button" data-action="new-intake">${icon("plus")}New Intake</button><button class="btn" type="button" data-action="run-samples">Run sample emails</button></div>`}
      </div></div>`;
    return;
  }
  $("#detail").innerHTML = `
    <div class="crumbs">Intake Queue<span>/</span>${esc(r.intake_id)}</div>
    <div class="title-row"><h1>${esc(intakeTitle(r, true))}</h1>${verdictBadge(r.conflict_result.verdict, "lg")}${statusPill(r)}</div>
    ${conflictCards(r)}
    ${extractedCard(r)}
    ${flagsCard(r)}
    ${emailCard(r)}`;
  foot.innerHTML = signoffHtml(r);
  foot.hidden = false;
}

function conflictCards(r) {
  const cr = r.conflict_result;
  if (cr.matches.length) {
    const order = { REAL_HIT: 0, NEEDS_CHECK: 1 };
    return [...cr.matches].sort((a, b) => order[a.severity] - order[b.severity]).map(matchCard).join("");
  }
  if (cr.verdict === "NEEDS_CHECK") {
    return `<section class="card"><h3>Facts Missing</h3><p class="sub">The conflict check can't be completed until these are known</p>
        <div class="result-note warn"><span class="ico">${icon("alert")}</span><div><ul>${cr.missing_facts
          .map((f) => `<li>${esc(f)}</li>`)
          .join("")}</ul></div></div></section>`;
  }
  const notes = cr.informational_notes.length
    ? `<ul>${cr.informational_notes.map((n) => `<li>${linkMatters(esc(n))}</li>`).join("")}</ul>`
    : "";
  return `<section class="card"><h3>No Conflicts Found</h3><p class="sub">Checked against current and former clients, opposing parties in open matters, and their >50% corporate groups</p>
      <div class="result-note ok"><span class="ico">${icon("check")}</span><div><p>No party in this intake matches the firm's records under conflict policy.</p>${notes}</div></div></section>`;
}

const PARTY_ROLE = { adverse_party: "Adverse Party", other_involved: "Involved Party", prospective_client: "Prospective Client" };
const TARGET = {
  against_current_client: "an active client matter",
  involves_other_side_open_matter: "the opposing party in an open matter",
  against_former_client: "a former client's matter",
};

function matchCard(m) {
  const hops = m.ownership_chain || [];
  const group = hops.some((h) => h.relation === "owns" || h.relation === "owned_by");
  const renamed = hops.some((h) => h.relation.startsWith("renamed"));
  const role = PARTY_ROLE[m.party_role] || "Party";
  const target = TARGET[m.rule_triggered] || "a firm matter";
  const title = group ? "Corporate Group Match (>50% Ownership)" : renamed ? "Renamed Entity Match" : "Direct Match";
  const sub = group
    ? `Entity ownership path linking the ${role.toLowerCase()} to ${target}`
    : renamed
      ? `Name history linking the ${role.toLowerCase()} to ${target}`
      : `The ${role.toLowerCase()} matches ${target}`;
  return `<section class="card"><h3>${title}</h3><p class="sub">${esc(sub)}</p>${chainHtml(m, role)}</section>`;
}

function alertHtml(m) {
  const check = m.severity !== "REAL_HIT";
  const id = esc(m.matched_matter_id);
  let head;
  let body;
  if (m.rule_triggered === "against_former_client") {
    head = `Closed Matter ${id} · Former Client`;
    body = `Check: ${esc(shortName(m.matched_matter_client))} is a former firm client`;
  } else if (m.rule_triggered === "involves_other_side_open_matter") {
    head = `Open Matter ${id} · Opposing Party`;
    body = `Conflict: ${esc(shortName(m.matched_matter_other_side))} is opposing ${esc(shortName(m.matched_matter_client))}, a firm client`;
  } else {
    head = `Open Matter ${id} · Current Client`;
    body = `Conflict: ${esc(shortName(m.matched_matter_client))} is an active firm client`;
  }
  return `<div class="alert-box ${check ? "check" : ""}" data-matter-box="${id}"><b>${head}</b><span>${body}</span></div>`;
}

function chainHtml(m, role) {
  const hops = m.ownership_chain || [];
  const node = (name, label) =>
    `<div class="node" title="${esc(name)}"><b>${esc(shortName(name))}</b><span>${esc(label)}</span></div>`;
  if (!hops.length) {
    return `<div class="chain-wrap"><div class="chain direct">${node(m.resolved_entity, role)}
        <div class="edge"><i class="arrow"></i><span class="pill">Name Match</span></div>${alertHtml(m)}</div></div>`;
  }
  const NODE_ROLE = { owns: "Subsidiary", owned_by: "Parent Co", renamed_from: "Former Name", renamed_to: "Current Name" };
  const parts = [];
  let current = hops[0].from_entity;
  parts.push(node(current, role));
  for (const h of hops) {
    if (h.from_entity !== current) parts.push(`<div class="edge"><i class="arrow"></i></div>`, node(h.from_entity, ""));
    const pill = h.percent_owned != null ? `${+h.percent_owned}% Ownership` : "Renamed";
    parts.push(`<div class="edge"><i class="arrow"></i><span class="pill">${pill}</span></div>`);
    parts.push(node(h.to_entity, NODE_ROLE[h.relation] || ""));
    current = h.to_entity;
  }
  // The last node carries the dashed drop to the matter it hits.
  const last = parts.pop().replace(
    /<\/div>$/,
    `<div class="drop ${m.severity !== "REAL_HIT" ? "check" : ""}"><i class="dash"></i>${alertHtml(m)}</div></div>`,
  );
  parts.push(last);
  return `<div class="chain-wrap"><div class="chain">${parts.join("")}</div></div>`;
}

function extractedCard(r) {
  const ex = r.extracted;
  const cr = r.conflict_result;
  const names = (list) => list.map((n) => esc(partyName(r, n, true))).join(", ");
  const hidden = '<span class="redacted">Hidden for your role</span>';
  const scope = ex.matter_type === "[REDACTED]" ? `${esc(ex.practice_hint)} · ${hidden}` : esc([ex.practice_hint, ex.matter_type].filter(Boolean).join(" · ") || "—");
  const counterLabel = ex.adverse_parties.length ? "Adverse Party" : "Counterparties";
  const counter = ex.adverse_parties.length ? names(ex.adverse_parties) : names(ex.other_involved_parties) || "None named";
  const rows = [
    ["Prospective Client", ex.prospective_client ? esc(partyName(r, ex.prospective_client, true)) : "Not identified"],
    ["Deadline", esc(formatDeadline(ex.deadline))],
    [counterLabel, counter],
    ["Assigned Lawyer", esc(ex.recipient_lawyer || "—")],
    ["Matter Scope", scope],
    ["Risk Assessment", esc(riskLabel(cr))],
  ];
  if (ex.adverse_parties.length && ex.other_involved_parties.length) rows.push(["Other Parties", names(ex.other_involved_parties)]);
  if (ex.client_contacts && ex.client_contacts.length) rows.push(["Client Contact", esc(ex.client_contacts.join(", "))]);
  const summary = ex.matter_summary === "[REDACTED]" ? hidden : esc(ex.matter_summary);
  const isLLM = (ex.extractor || "").startsWith("ollama:");
  const by = isLLM ? ex.extractor.slice(7) : "regex extractor";
  const secs = ex.extraction_seconds != null ? ` · ${ex.extraction_seconds.toFixed(1)}s` : "";
  return `<section class="card">
      <div class="card-head"><h3>Extracted Intake</h3><span class="provenance" title="Parties were read from the email by ${esc(by)}; the verdict comes from the firm's rules">${icon("sparkle")}Extracted by ${esc(by)}${secs}</span></div>
      <dl class="kv">${rows.map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join("")}
        <div class="wide"><dt>Summary</dt><dd>${summary}</dd></div></dl>
    </section>`;
}

function flagsCard(r) {
  const cr = r.conflict_result;
  const ex = r.extracted;
  const flags = [];
  if (cr.injection_attempts_detected.length) {
    flags.push(["danger", "alert", "Instructions in the email were ignored", cr.injection_attempts_detected.map((s) => `“${s}”`)]);
  }
  if (cr.matches.length && cr.missing_facts.length) flags.push(["warn", "alert", "Facts missing", cr.missing_facts]);
  if (cr.matches.length && cr.informational_notes.length) flags.push(["info", "mail", "Notes", cr.informational_notes]);
  if (ex.extraction_notes && ex.extraction_notes.length) flags.push(["info", "sparkle", "Guardrails applied to the model's extraction", ex.extraction_notes]);
  if (!flags.length) return "";
  return `<section class="card"><h3>Flags &amp; Notes</h3>${flags
    .map(
      ([kind, ico, title, items]) =>
        `<div class="flag ${kind}">${icon(ico)}<div><b>${esc(title)}</b><ul>${items.map((i) => `<li>${linkMatters(esc(i))}</li>`).join("")}</ul></div></div>`,
    )
    .join("")}</section>`;
}

function emailCard(r) {
  const hidden = r.raw_email.startsWith("[REDACTED");
  return `<details class="card email"><summary>Original Email ${icon("chevron")}</summary>${
    hidden ? `<p class="sub">The email text is hidden for your role.</p>` : `<pre>${esc(r.raw_email.trim())}</pre>`
  }</details>`;
}

function signoffHtml(r) {
  const mp = state.actor.role === "managing_partner";
  if (r.status === "PENDING_REVIEW") {
    const lock = mp ? "" : ` disabled title="Only the Managing Partner can sign off"`;
    return `<div class="what">${icon("lock")}${mp ? "Managing Partner Sign-Off Required" : "Awaiting Managing Partner sign-off"}</div>
      <div class="actions"><button class="btn" type="button" data-action="decline"${lock}>Decline</button>
      <button class="btn dark" type="button" data-action="approve"${lock}>Approve &amp; Open Matter</button></div>`;
  }
  const notes = r.decision_notes ? ` · “${esc(r.decision_notes)}”` : "";
  if (r.status === "APPROVED_OPENED") {
    return `<div class="what ok">${icon("check")}<span>Approved by ${esc(r.decided_by)} · opened ${mref(r.opened_matter_id)}${notes}</span></div>`;
  }
  return `<div class="what">${icon("x")}<span>Declined by ${esc(r.decided_by)}${notes}</span></div>`;
}

// ---------------------------------------------------------------------------- new intake
function modelName() {
  const s = state.status;
  if (!s) return "the model";
  return s.mode === "offline" ? "the regex extractor" : s.ollama.model;
}

function openNewIntake() {
  const lawyers = state.people.filter((p) => p.role === "lawyer");
  openModal(
    `<h2>New Intake</h2>
    <p class="lead">Paste a prospective client's email. ${esc(modelName())} extracts the parties, the firm's rules decide the verdict, and the intake waits for Managing Partner sign-off.</p>
    <label class="field">Load a sample<select id="niSample"><option value="">Choose one of the sample emails…</option>${state.samples
      .map((s) => `<option value="${esc(s.email_id)}">${esc(s.email_id)} · ${esc(s.subject)}</option>`)
      .join("")}</select></label>
    <div class="grid2">
      <label class="field">To (assigned lawyer)<select id="niTo">${lawyers.map((p) => `<option>${esc(p.name)}</option>`).join("")}</select></label>
      <label class="field">Subject<input id="niSubject" placeholder="Subject line"></label>
    </div>
    <label class="field">Email body<textarea id="niBody" rows="8" placeholder="We are … and we would like you to act for us …"></textarea></label>
    <div id="niError"></div>
    <div class="modal-foot">
      <button class="link" type="button" data-action="run-samples">Run all ${state.samples.length} sample emails</button>
      <div class="right" id="niButtons"><button class="btn" type="button" data-close>Cancel</button><button class="btn dark" type="button" id="niSubmit">Run Conflict Check</button></div>
    </div>`,
    (card) => {
      $("#niSample", card).addEventListener("change", (e) => {
        const s = state.samples.find((x) => x.email_id === e.target.value);
        if (!s) return;
        $("#niTo", card).value = s.to;
        $("#niSubject", card).value = s.subject;
        $("#niBody", card).value = s.body;
      });
      $("#niSubmit", card).addEventListener("click", submitNewIntake);
      $("#niBody", card).focus();
    },
  );
}

async function submitNewIntake() {
  const card = $("#modalCard");
  const to = $("#niTo", card).value.trim();
  const subject = $("#niSubject", card).value.trim();
  const body = $("#niBody", card).value.trim();
  if (!body) return $("#niBody", card).focus();
  const sample = state.samples.find((s) => s.email_id === $("#niSample", card).value);
  const unchanged = sample && sample.to === to && sample.subject === subject && sample.body.trim() === body;
  const emailId = unchanged ? sample.email_id : `web-${Date.now().toString(36)}`;

  state.modalBusy = true;
  $$("input, select, textarea", card).forEach((el) => (el.disabled = true));
  $("#niError", card).innerHTML = "";
  const started = performance.now();
  const buttons = $("#niButtons", card);
  const saved = buttons.innerHTML;
  buttons.innerHTML = `<span class="progress-line"><i class="spinner"></i>Extracting parties with ${esc(modelName())}… <span class="mono" id="niTimer">0.0s</span></span>`;
  const timer = setInterval(() => {
    const t = $("#niTimer");
    if (t) t.textContent = `${((performance.now() - started) / 1000).toFixed(1)}s`;
  }, 100);
  try {
    const record = await api("/intake", { method: "POST", actor: false, body: { email_id: emailId, raw_email: `To: ${to}\nSubject: ${subject}\n\n${body}\n` } });
    closeModal(true);
    state.selectedId = record.intake_id;
    await loadQueue();
    showPage("queue");
    toast(`${(VERDICT[record.conflict_result.verdict] || {}).label || record.conflict_result.verdict} · ${record.intake_id} queued for sign-off`);
  } catch (e) {
    state.modalBusy = false;
    $$("input, select, textarea", card).forEach((el) => (el.disabled = false));
    buttons.innerHTML = saved;
    $("#niSubmit", card).addEventListener("click", submitNewIntake);
    $("#niError", card).innerHTML = `<div class="flag danger">${icon("alert")}<div><b>The check didn't run.</b> ${esc(e.message)}</div></div>`;
    if (e.status === 503) refreshStatus();
  } finally {
    clearInterval(timer);
  }
}

function runSamples() {
  return checkEmails(state.samples, "sample emails");
}

// Sync: check only the inbox emails (data/emails/*.txt) that have no intake yet.
async function syncInbox() {
  if (state.running) return;
  const btn = $("#syncBtn");
  btn.classList.add("syncing");
  try {
    const pending = await api("/inbox/unsynced", { actor: false });
    if (!pending.length) return toast("Inbox is up to date. No new emails.");
    await checkEmails(pending, pending.length === 1 ? "new email" : "new emails");
  } catch (e) {
    toast(`Sync failed: ${e.message}`);
  } finally {
    btn.classList.remove("syncing");
  }
}

async function checkEmails(emails, label) {
  if (state.running) return;
  closeModal(true);
  showPage("queue");
  const total = emails.length;
  state.running = { done: 0, total, cancelled: false };
  const box = $("#runProgress");
  const paint = () => {
    box.hidden = false;
    box.innerHTML = `Checking ${label} · ${state.running.done} of ${total} <button class="link" type="button" data-action="cancel-run">Cancel</button>
      <div class="bar"><i style="width:${(100 * state.running.done) / total}%"></i></div>`;
  };
  paint();
  try {
    for (const s of emails) {
      if (state.running.cancelled) break;
      const record = await api("/intake", {
        method: "POST",
        actor: false,
        body: { email_id: s.email_id, raw_email: `To: ${s.to}\nSubject: ${s.subject}\n\n${s.body}\n` },
      });
      state.running.done += 1;
      state.selectedId = record.intake_id;
      await loadQueue();
      paint();
    }
    toast(state.running.cancelled ? "Stopped." : `${total === 1 ? "1 email" : `All ${total} emails`} checked and queued.`);
  } catch (e) {
    toast(`Stopped: ${e.message}`);
    if (e.status === 503) refreshStatus();
  } finally {
    state.running = null;
    box.hidden = true;
  }
}

// ---------------------------------------------------------------------------- decisions
function openDecision(approve) {
  const r = selectedRecord();
  if (!r) return;
  const hits = r.conflict_result.matches.filter((m) => m.severity === "REAL_HIT").map((m) => m.matched_matter_id);
  const client = esc(r.extracted.prospective_client || "this client");
  const warn = hits.length
    ? `<div class="flag danger" style="margin:0 0 14px">${icon("alert")}<div><b>Blocking conflict with ${esc(hits.join(", "))}.</b> ${
        approve ? "Approving overrides the conflict check, so a note explaining why is required." : "Declining is the expected outcome."
      }</div></div>`
    : "";
  const body = approve
    ? `<h2>Approve &amp; Open Matter</h2>
       <p class="lead">Opens a new matter for ${client} and records your decision in the audit log.</p>${warn}
       <div class="grid2">
         <label class="field">Practice<select id="dPractice">${PRACTICES.map((p) => `<option ${p === r.extracted.practice_hint ? "selected" : ""}>${p}</option>`).join("")}</select></label>
         <label class="field">Team<input id="dTeam" value="${esc(r.extracted.recipient_lawyer)}" placeholder="Comma-separated names"></label>
       </div>
       <label class="field">Notes${hits.length ? " (required)" : ""}<textarea id="dNotes" rows="3"></textarea></label>`
    : `<h2>Decline Intake</h2>
       <p class="lead">${client} won't be taken on. Your reason is recorded in the audit log.</p>${warn}
       <label class="field">Reason<textarea id="dNotes" rows="3" placeholder="${hits.length ? `Conflict with ${esc(hits.join(", "))}` : "Optional"}"></textarea></label>`;
  openModal(
    `${body}<div id="dError"></div><div class="modal-foot"><div class="right"><button class="btn" type="button" data-close>Cancel</button>
      <button class="btn dark" type="button" id="dConfirm">${approve ? "Approve &amp; Open Matter" : "Decline Intake"}</button></div></div>`,
    (card) => {
      $("#dNotes", card).focus();
      $("#dConfirm", card).addEventListener("click", () => submitDecision(r, approve, hits.length > 0));
    },
  );
}

async function submitDecision(r, approve, requiresNote) {
  const card = $("#modalCard");
  const notes = $("#dNotes", card).value.trim();
  if (approve && requiresNote && !notes) {
    $("#dNotes", card).focus();
    $("#dError", card).innerHTML = `<div class="flag warn">${icon("alert")}<div>Add a note explaining why the conflict is acceptable.</div></div>`;
    return;
  }
  state.modalBusy = true;
  $("#dConfirm", card).disabled = true;
  try {
    const updated = await api(`/intake/${encodeURIComponent(r.intake_id)}/decision`, {
      method: "POST",
      actor: false,
      body: {
        actor_name: state.actor.name,
        approve,
        notes,
        practice: approve ? $("#dPractice", card).value : "General",
        team: approve ? $("#dTeam", card).value.split(",").map((s) => s.trim()).filter(Boolean) : [],
      },
    });
    closeModal(true);
    toast(approve ? `Matter ${updated.opened_matter_id} opened.` : "Intake declined.");
    state.matters = null;
    await Promise.all([loadQueue(), loadMatters()]);
  } catch (e) {
    state.modalBusy = false;
    if (e.status === 409) {
      // The check changed since the intake was queued (or it was already decided). Close the dialog so
      // it is reopened against the refreshed result, with its own note requirement.
      closeModal(true);
      toast(e.message);
      state.matters = null;
      await Promise.all([loadQueue(), loadMatters()]);
      return;
    }
    $("#dConfirm", card).disabled = false;
    $("#dError", card).innerHTML = `<div class="flag danger">${icon("alert")}<div>${esc(e.message)}</div></div>`;
  }
}
