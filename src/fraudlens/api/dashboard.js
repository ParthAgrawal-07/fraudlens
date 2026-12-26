"use strict";
const el = id => document.getElementById(id);
const fmtPct = p => p == null ? "n/a" : (100 * p).toFixed(1) + "%";
const fmtTime = s => s ? new Date(s).toLocaleString([], {dateStyle:"short", timeStyle:"short"}) : "";
let current = null;

function text(tag, value, cls) {
  const node = document.createElement(tag);
  node.textContent = value == null ? "" : String(value);
  if (cls) node.className = cls;
  return node;
}

function pill(decision) { return text("span", decision || "n/a", "pill " + (decision || "")); }

function headers() {
  const h = {"content-type": "application/json"};
  const key = el("api-key").value.trim();
  if (key) { h.authorization = "Bearer " + key; sessionStorage.setItem("fraudlens-key", key); }
  return h;
}

function fail(message) {
  el("error").textContent = message;
  el("error").hidden = false;
  throw new Error(message);
}

async function api(path, options = {}) {
  el("error").hidden = true;
  let response;
  try {
    response = await fetch(path, {
      ...options, headers: headers(), cache: "no-store", signal: AbortSignal.timeout(20000)
    });
  } catch (error) {
    fail(error.name === "TimeoutError"
      ? "The API did not answer in 20 seconds. Try again."
      : "The API cannot be reached. Check your connection and try again.");
  }
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    fail("HTTP " + response.status + ": " + ((data && (data.detail || data.title)) || "Request failed"));
  }
  return data;
}

async function loadTrends() {
  const data = await api("/v1/trends?hours=" + el("hours").value + "&bucket_minutes=" + (el("hours").value > 24 ? 360 : 60));
  const buckets = data.buckets;
  const sum = key => buckets.reduce((n, b) => n + b[key], 0);
  const totals = el("totals");
  totals.replaceChildren();
  for (const [label, value] of [["Scored", sum("total")], ["Reviews", sum("review")], ["Blocks", sum("block")]]) {
    const box = document.createElement("div");
    box.append(text("strong", value.toLocaleString()), text("span", label, "small"));
    totals.append(box);
  }
  const svg = el("chart");
  svg.replaceChildren();
  const max = Math.max(1, ...buckets.map(b => b.review + b.block));
  const width = 720 / Math.max(1, buckets.length);
  buckets.forEach((b, i) => {
    let y = 160;
    for (const [key, color] of [["review", "#e0a12b"], ["block", "#d84f46"]]) {
      const h = 150 * b[key] / max;
      if (!h) continue;
      y -= h;
      const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
      rect.setAttribute("x", (i * width + 1).toFixed(1));
      rect.setAttribute("y", y.toFixed(1));
      rect.setAttribute("width", Math.max(1, width - 2).toFixed(1));
      rect.setAttribute("height", h.toFixed(1));
      rect.setAttribute("fill", color);
      const title = document.createElementNS("http://www.w3.org/2000/svg", "title");
      title.textContent = fmtTime(b.start) + ": " + b[key] + " " + key + (b[key] === 1 ? "" : "s");
      rect.append(title);
      svg.append(rect);
    }
  });
}

async function runSearch() {
  const params = new URLSearchParams();
  const add = (name, value) => { if (value !== "" && value != null) params.set(name, value); };
  add("transaction_id", el("f-txn").value);
  add("user_key", el("f-user").value.trim());
  add("device_key", el("f-device").value.trim());
  add("decision", el("f-decision").value);
  add("min_probability", el("f-min").value || "0");
  const data = await api("/v1/transactions?" + params);
  const body = el("results");
  body.replaceChildren();
  if (!data.entries.length) {
    const row = document.createElement("tr");
    const cell = text("td", "No match in the " + data.scanned.toLocaleString() + " newest scores.", "small");
    cell.colSpan = 8;
    row.append(cell);
    body.append(row);
  }
  for (const e of data.entries) {
    const row = document.createElement("tr");
    const decision = document.createElement("td");
    decision.append(pill(e.decision));
    const action = document.createElement("td");
    const open = text("button", "Open case", "link");
    open.type = "button";
    open.addEventListener("click", () => openCase(e.transaction_id));
    action.append(open);
    row.append(text("td", fmtTime(e.event_time)), text("td", e.transaction_id), text("td", e.user_key || ""),
      text("td", e.amount == null ? "" : "$" + Number(e.amount).toFixed(2)), text("td", fmtPct(e.fraud_probability)),
      decision, text("td", e.top_reasons || ""), action);
    body.append(row);
  }
  el("status").textContent = data.entries.length + " transactions found";
}

async function openCase(transactionId) {
  try {
    const created = await api("/v1/cases", {method: "POST", body: JSON.stringify({transaction_id: transactionId})});
    el("status").textContent = "Case " + created.case_id + " opened";
    el("case-status").value = "open";
    await loadCases();
    showCase(created);
  } catch { /* the error banner explains it */ }
}

async function loadCases() {
  const status = el("case-status").value;
  const data = await api("/v1/cases" + (status ? "?status=" + status : ""));
  const body = el("cases");
  body.replaceChildren();
  if (!data.cases.length) {
    const row = document.createElement("tr");
    const cell = text("td", "No cases.", "small");
    cell.colSpan = 7;
    row.append(cell);
    body.append(row);
  }
  for (const c of data.cases) {
    const row = document.createElement("tr");
    const action = document.createElement("td");
    const view = text("button", "View", "link");
    view.type = "button";
    view.addEventListener("click", () => showCase(c));
    action.append(view);
    row.append(text("td", c.case_id), text("td", c.transaction_id), text("td", fmtPct(c.fraud_probability)),
      text("td", c.status + (c.resolution ? " (" + c.resolution + ")" : "")), text("td", c.assignee || ""),
      text("td", fmtTime(c.opened_at)), action);
    body.append(row);
  }
}

function showCase(c) {
  current = c;
  el("detail").hidden = false;
  el("detail-title").textContent = "Case " + c.case_id + " · transaction " + c.transaction_id + " · " + c.status;
  const notes = el("notes");
  notes.replaceChildren(...c.notes.map(n => text("li", fmtTime(n.at) + " · " + n.by + ": " + n.text)));
  if (!c.notes.length) notes.append(text("li", "No notes yet.", "small"));
  el("c-assignee").value = c.assignee || "";
  const closed = c.status === "closed";
  for (const button of el("case-form").querySelectorAll("button")) button.disabled = closed;
}

async function changeCase(extra) {
  if (!current) return;
  const body = {...extra};
  const note = el("c-note").value.trim();
  const assignee = el("c-assignee").value.trim();
  if (note) body.note = note;
  if (assignee && assignee !== current.assignee) body.assignee = assignee;
  try {
    const updated = await api("/v1/cases/" + current.case_id, {method: "PATCH", body: JSON.stringify(body)});
    el("c-note").value = "";
    el("status").textContent = "Case " + updated.case_id + " " + updated.status;
    showCase(updated);
    await loadCases();
  } catch { /* the error banner explains it */ }
}

el("search").addEventListener("submit", e => { e.preventDefault(); runSearch().catch(() => {}); });
el("hours").addEventListener("change", () => loadTrends().catch(() => {}));
el("case-status").addEventListener("change", () => loadCases().catch(() => {}));
el("case-form").addEventListener("submit", e => { e.preventDefault(); changeCase({}); });
for (const button of document.querySelectorAll("[data-resolve]")) {
  button.addEventListener("click", () => changeCase({resolution: button.dataset.resolve}));
}
el("api-key").value = sessionStorage.getItem("fraudlens-key") || "";
el("api-key").addEventListener("change", () => refresh());

function refresh() {
  loadTrends().catch(() => {});
  loadCases().catch(() => {});
}
refresh();
