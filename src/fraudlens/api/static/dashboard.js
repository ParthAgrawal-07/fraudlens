"use strict";
const el = id => document.getElementById(id);
const plainStatus = words => { el("status").textContent = words; };
const fmtPct = p => p == null ? "n/a" : share(p);
const fmtTime = s => s ? new Date(s).toLocaleString([], {dateStyle:"short", timeStyle:"short"}) : "";
const plural = (n, word) => n.toLocaleString() + " " + word + (n === 1 ? "" : "s");
let current = null;       // the open case, as the server last told it
const unsaved = [];       // changes shown before the server has answered (FL-89)
let saves = Promise.resolve();
const resolving = new Set();  // the cases whose resolution is on its way

function text(tag, value, cls) {
  const node = document.createElement(tag);
  node.textContent = value == null ? "" : String(value);
  if (cls) node.className = cls;
  return node;
}

function pill(decision) { return text("span", decision || "n/a", "pill " + (decision || "")); }

/** `name` says more than `label` to who cannot see the row the button is in. */
function button(label, action, cls = "link", name = "") {
  const node = text("button", label, cls);
  if (name) node.setAttribute("aria-label", name);
  node.type = "button";
  node.addEventListener("click", action);
  return node;
}

/** What a list says when it has nothing to show, and the way on from there. */
function message(title, detail, ...actions) {
  const node = document.createElement("div");
  node.className = "empty";
  node.append(text("strong", title), detail, " ", ...actions);
  return node;
}

function scoreLink() {
  const link = text("a", "Score a payment");
  link.href = "/";
  return link;
}

// ---------------------------------------------------------------- signing in

const KEY = "fraudlens-key";
const SESSION = "fraudlens-session";
/** A session opened with a key and a code (FL-94); the key itself is then not kept. */
const session = () => JSON.parse(sessionStorage.getItem(SESSION) || "null");

function headers() {
  const h = {"content-type": "application/json"};
  const key = el("api-key").value.trim();
  const token = session()?.token || key;
  if (key) sessionStorage.setItem(KEY, key);
  if (token) h.authorization = "Bearer " + token;
  return h;
}

/** Nothing is asked before there is a key, and its code if it needs one. */
const needsKey = () => !el("key-field").hidden && !session() &&
  (!el("api-key").value.trim() || !el("code-field").hidden);

/** Who the key or session is, as the API last said (FL-104); null until it has. */
let me = null;

/** The admin panels show to who may use them; the API checks every request all the same. */
function drawMe() {
  for (const [id, load] of Object.entries(PANELS)) {
    el(id).hidden = !admin();
    if (admin() && el(id).open) load();  // opened by a link or a reload
  }
}

async function whoAmI() {
  if (needsKey()) { me = null; drawMe(); return false; }
  try {
    me = await api("/v1/me", {}, newest("me"));
  } catch { me = null; }
  drawMe();
  return Boolean(me);
}

async function loadDevices() {
  const list = el("device-list");
  let data;
  try {
    data = await api("/v1/sessions");
  } catch (error) {
    list.replaceChildren(message("This did not load", error.message + " ", button("Try again", loadDevices)));
    return;
  }
  list.replaceChildren(...data.sessions.map(device));
  if (data.sessions.length > 1) {
    list.append(button("Sign out all other devices", async () => {
      try {
        const {ended} = await api("/v1/sessions/end-others", {method: "POST"});
        toast(plural(ended, "device") + " signed out");
        loadDevices();
      } catch { /* the toast explains it */ }
    }, "quiet"));
  }
}

function device(s) {
  const node = document.createElement("div");
  node.className = "fault";
  const head = document.createElement("div");
  head.className = "line";
  head.append(text("strong", s.device));
  if (s.current) head.append(text("span", "This device", "pill"));
  else head.append(button("Sign out", async () => {
    try {
      await api("/v1/sessions/" + s.id, {method: "DELETE"});
      toast(s.device + " signed out");
      loadDevices();
    } catch { /* the toast explains it */ }
  }, "link", "Sign out " + s.device + " from " + s.client));
  node.append(head, text("span", s.client + " · signed in " + fmtTime(s.opened_at) + " · last used "
    + fmtTime(s.last_seen_at) + " · ends " + fmtTime(s.ends_at), "small"));
  return node;
}

function drawSignIn() {
  const open = session();
  el("sign-in").hidden = Boolean(open);
  el("signed-in").hidden = !open;
  if (open) el("signed-in-as").textContent = "Signed in with the key " + open.key_id + " (" + open.role + ").";
}

/** The key is right but needs a code, or the session it opened is over. */
function askForCode(over) {
  if (over) {
    sessionStorage.removeItem(SESSION);
    toast("Your session is over. Sign in again.", {id: "session"});
  }
  sessionStorage.removeItem(KEY);
  drawSignIn();
  el("code-field").hidden = over;
  for (const list of [results, cases]) list.load();
  loadTrends();
  (over ? el("api-key") : el("code")).focus();
}

async function signIn() {
  if (el("code-field").hidden) { tryKey(); return; }
  fieldError(el("code"), /^[0-9]{6}$/.test(el("code").value) ? "" : el("code").dataset.format);
  if (el("code").hasAttribute("aria-invalid")) { el("code").focus(); return; }
  const button = el("sign-in").querySelector("button");
  button.disabled = true;
  try {
    const open = await api("/v1/sessions", {method: "POST", body: JSON.stringify({code: el("code").value})});
    sessionStorage.setItem(SESSION, JSON.stringify(open));
    sessionStorage.removeItem(KEY);
    el("api-key").value = "";
    el("code-field").hidden = true;
    fieldError(el("api-key"), "");
    drawSignIn();
    refresh();
  } catch { /* said at the field or in a toast */ } finally {
    el("code").value = "";
    button.disabled = false;
  }
}

async function signOut() {
  await api("/v1/sessions", {method: "DELETE"}).catch(() => null);
  sessionStorage.removeItem(SESSION);
  sessionStorage.removeItem(PLACE);
  sessionStorage.removeItem(DRAFTS);
  keepPlace = false;
  history.replaceState(null, "", location.pathname);
  location.reload();  // nothing of what was loaded stays on the page
}

function fail(reason) {
  toast(reason, {id: "error", error: true});
  throw new Error(reason);
}

async function api(path, options = {}, newer = null) {
  dismiss("error");
  let response;
  try {
    response = await ask(path, {...options, headers: {...headers(), ...options.headers}, cache: "no-store"},
      {signal: newer});
  } catch (error) {
    if (newer?.aborted) throw error;  // a newer request took over: nothing to report
    fail(error.name === "TimeoutError"
      ? "The API did not answer in 20 seconds. Try again."
      : "The API cannot be reached. Check your connection and try again.");
  }
  const data = await response.json().catch(() => null);
  if (newer?.aborted) throw newer.reason;
  if (response.status === 401 || response.status === 403) {
    const slug = (data?.type || "").split("/").pop();
    if (slug === "key-or-code" || slug === "session-over") {
      if (!needsKey()) {
        askForCode(slug === "session-over");
        // One answer for both, so a copied key does not learn that it is right (FL-104).
        if (slug === "key-or-code") fieldError(el("api-key"), "This key is not valid, or it also needs the code below.");
      }
      throw new Error(slug);
    }
    if (slug === "sign-in-failed") {
      fieldError(el("code"), data.detail);
      throw new Error(slug);
    }
    if (slug.startsWith("admin-")) fail(data.detail);
    const right = response.status === 401 ? "This key is not valid." : "This key may not do that. Use an analyst or admin key.";
    if (!el("key-field").hidden) fieldError(el("api-key"), right);
    fail(right);
  }
  if (!response.ok) {
    fail("HTTP " + response.status + ": " + ((data && (data.detail || data.title)) || "Request failed"));
  }
  return data;
}

/** A change, with a key that makes sending it again safe (FL-83). */
function change(method, path, body) {
  const key = "ui-" + Date.now() + "-" + Math.random().toString(36).slice(2);
  // keepalive: it still arrives when the page is left right after.
  return api(path, {method, body: JSON.stringify(body), headers: {"idempotency-key": key}, keepalive: true});
}

/** Only the newest request of each kind counts; asking again cancels the one before. */
const running = {};
function newest(name) {
  running[name]?.abort();
  running[name] = new AbortController();
  return running[name].signal;
}

function busy(node, on) { node.setAttribute("aria-busy", String(on)); }

/** Draw a change as a short cross-fade where the browser can and motion is welcome. */
function transition(draw) {
  if (!document.startViewTransition || matchMedia("(prefers-reduced-motion: reduce)").matches) {
    draw();
    return;
  }
  const view = document.startViewTransition(draw);
  view.ready.catch(() => {});  // skipped, e.g. in a background tab: the change is still drawn
}

// ---------------------------------------------------------------- lists

/** A table that loads a page at a time. `path` and `row` say what; `none` what to say if empty. */
class List {
  constructor(id, columns, {path, rows, row, none}) {
    Object.assign(this, {id, columns, path, rows, row, none});
    this.items = [];
    this.cursor = null;
    this.scanned = 0;
    this.body = el(id);
    this.more = el(id + "-more");
    this.more.addEventListener("click", () => this.load(true));
  }

  /** Placeholder rows of the real height the first time; later the old rows stay until the new. */
  wait() {
    busy(this.body, true);
    if (this.body.hasAttribute("data-ready")) return;
    this.body.replaceChildren(...Array.from({length: 5}, () => {
      const row = document.createElement("tr");
      row.setAttribute("aria-hidden", "true");
      for (let i = 0; i < this.columns; i += 1) row.insertCell().append(text("span", "", "bar"));
      return row;
    }));
  }

  say(node) {
    const row = document.createElement("tr");
    const cell = row.insertCell();
    cell.colSpan = this.columns;
    cell.className = "empty";
    node.className = "";
    cell.append(node);
    this.body.replaceChildren(row);
  }

  draw(from = 0) {
    if (!this.body.hasAttribute("data-ready")) return;
    if (from === 0) this.body.replaceChildren();
    for (const item of this.items.slice(from)) this.body.append(this.row(item));
    if (!this.items.length) this.say(this.none(this));
    this.more.hidden = !this.cursor;
    if (this.id === "cases") drawPicked();
  }

  /** `count` rows, or the next page after those shown. */
  async load(older = false, count = 50) {
    const signal = newest(this.id);
    if (needsKey()) {
      this.reset();
      this.say(el("code-field").hidden
        ? message("Enter your API key", "The analyst or admin key goes in the field at the top.")
        : message("Enter your code", "This key also needs the code from your authenticator app."));
      return;
    }
    this.wait();
    this.more.disabled = true;
    try {
      const data = await api(this.path({cursor: older ? this.cursor : null, limit: Math.min(count, 200)}), {}, signal);
      const rows = this.rows(data);
      const from = older ? this.items.length : 0;
      this.items = older ? [...this.items, ...rows] : rows;
      this.scanned = (older ? this.scanned : 0) + (data.scanned || 0);
      this.cursor = data.next_cursor;
      this.body.setAttribute("data-ready", "");
      this.draw(from);
      for (const row of [...this.body.rows].slice(from)) row.classList.add("new");
      plainStatus(plural(this.items.length, this.id === "cases" ? "case" : "transaction") + " listed");
    } catch (error) {
      if (signal.aborted) return;
      if (!this.body.hasAttribute("data-ready")) {
        this.say(message("This did not load", "", button("Try again", () => this.load())));
      }
    } finally {
      if (!signal.aborted) {
        busy(this.body, false);
        this.more.disabled = false;
      }
    }
  }

  reset() {
    this.items = [];
    if (this.id === "cases") { el("bulk").hidden = true; el("pick-all").disabled = true; }
    this.cursor = null;
    this.body.removeAttribute("data-ready");
    busy(this.body, false);
    this.more.hidden = true;
  }
}

const query = values => new URLSearchParams(
  Object.entries(values).filter(([, value]) => value !== "" && value != null)).toString();

const filters = () => ({
  transaction_id: el("f-txn").value,
  user_key: el("f-user").value.trim(),
  device_key: el("f-device").value.trim(),
  decision: el("f-decision").value,
  min_probability: Number(el("f-min").value) ? el("f-min").value : "",
  since: el("f-since").value ? new Date(el("f-since").value).toISOString() : ""
});

/** Say how many of the folded filters are in use, so a short list is no surprise. */
function countMore() {
  const {device_key, min_probability, since} = filters();
  const used = [device_key, min_probability, since].filter(Boolean).length;
  el("more-count").textContent = used;
  el("more-count").hidden = !used;
}

const results = new List("results", 8, {
  path: page => { countMore(); saveLink(); return "/v1/transactions?" + query({...filters(), ...page}); },
  rows: data => data.entries,
  row: e => {
    const row = document.createElement("tr");
    const decision = document.createElement("td");
    decision.append(pill(e.decision));
    const action = document.createElement("td");
    action.append(button("Open case", event => openCase(e.transaction_id, event.currentTarget), "link",
      "Open case for transaction " + e.transaction_id));
    row.append(text("td", fmtTime(e.event_time)), text("td", e.transaction_id), text("td", e.user_key || ""),
      text("td", e.amount == null ? "" : usd.format(e.amount)), text("td", fmtPct(e.fraud_probability)),
      decision, text("td", e.top_reasons || ""), action);
    return row;
  },
  none: list => {
    if (!Object.values(filters()).some(Boolean)) {
      return message("No payments scored yet", "Each scored payment is listed here.", scoreLink());
    }
    const clear = button("Clear the filters", clearFilters);
    return list.cursor
      ? message("No match so far", "Looked at the " + plural(list.scanned, "newest score") + ". Show older looks further back.", clear)
      : message("No match", "Looked through every score kept.", clear);
  }
});

function clearFilters() {
  const fields = [...el("search").elements].filter(input => input.id);
  const before = fields.map(input => input.value);
  el("search").reset();
  results.load();
  toast("Filters cleared", {id: "cleared", undo: () => {
    fields.forEach((input, i) => { input.value = before[i]; });
    results.load();
  }});
}

const cases = new List("cases", 8, {
  path: page => { saveLink(); return "/v1/cases?" + query({status: el("case-status").value, ...page}); },
  rows: data => data.cases,
  row: saved => {
    const c = withUnsaved(saved);
    const row = document.createElement("tr");
    const pick = document.createElement("input");
    pick.type = "checkbox";
    pick.value = c.case_id;
    pick.checked = picked.has(c.case_id);
    pick.disabled = c.status === "closed" || resolving.has(c.case_id);
    pick.setAttribute("aria-label", "Select case " + c.case_id);
    row.insertCell().append(pick);
    const action = document.createElement("td");
    action.append(button("View", () => goToCase(saved), "link", "View case " + c.case_id));
    row.append(text("td", c.case_id), text("td", c.transaction_id), text("td", fmtPct(c.fraud_probability)),
      text("td", c.status + (c.resolution ? " (" + c.resolution + ")" : "")), text("td", c.assignee || ""),
      text("td", fmtTime(c.opened_at)), action);
    return row;
  },
  none: () => {
    const status = el("case-status").value;
    return message(status ? "No " + (status === "investigating" ? "cases under investigation" : status + " cases") : "No cases yet",
      status === "closed" ? "A case closes when you confirm fraud, mark it legitimate or close it as inconclusive."
        : "Open one from a transaction above.");
  }
});

// ---------------------------------------------------------------- many cases at once (FL-108)

const picked = new Set();
const MOST = 50;  // what one request changes

/** Show how many are picked. A case that is no longer listed or open is not picked either. */
function drawPicked() {
  const boxes = [...el("cases").querySelectorAll("input")];
  const can = new Set(boxes.filter(box => !box.disabled).map(box => box.value));
  for (const id of picked) if (!can.has(id)) picked.delete(id);
  el("bulk").hidden = !picked.size;
  el("picked").textContent = picked.size ? picked.size + " selected" : "";
  const all = el("pick-all");
  all.disabled = !can.size;
  all.checked = can.size > 0 && picked.size >= Math.min(can.size, MOST);
  all.indeterminate = picked.size > 0 && !all.checked;
}

function pick(boxes, on) {
  for (const box of boxes) {
    if (box.disabled) continue;
    if (on && picked.size >= MOST && !picked.has(box.value)) {
      toast("At most " + MOST + " cases at a time.", {id: "most"});
      box.checked = false;
      break;
    }
    picked[on ? "add" : "delete"](box.value);
    box.checked = on;
  }
  drawPicked();
}

async function changePicked(body, done) {
  const ids = [...picked];
  const resolution = body.resolution;
  if (resolution) {
    for (const id of ids) resolving.add(id);
    redrawCases();
    if (!await undoable(plural(ids.length, "case") + (ids.length === 1 ? " closes as " : " close as ") + resolution)) {
      for (const id of ids) { resolving.delete(id); picked.add(id); }
      redrawCases();
      plainStatus("Undone. The cases stay open");
      return;
    }
  }
  await saves;
  try {
    const {results: answers, changed} = await change("POST", "/v1/cases/bulk", {...body, case_ids: ids});
    const refused = answers.filter(answer => answer.problem);
    if (changed) toast(plural(changed, "case") + " " + done);
    if (refused.length) {
      toast(plural(refused.length, "case") + " not changed: " + refused[0].problem, {id: "error", error: true});
    }
    for (const {case: c} of answers) {
      if (!c) continue;
      if (resolution) keepDraft(c.case_id, null);
      if (current?.case_id === c.case_id) showCase(c);
      place(c);
    }
    picked.clear();
  } catch { /* the error banner explains it */ } finally {
    for (const id of ids) resolving.delete(id);
    redrawCases();
  }
}

function redrawCases() {
  cases.draw();
  if (current) drawCase();
}

// ---------------------------------------------------------------- risk trend

async function loadTrends() {
  const signal = newest("trends");
  const totals = el("totals");
  const svg = el("chart");
  const note = el("chart-empty");
  const say = node => { note.replaceChildren(node); note.hidden = false; };
  if (needsKey()) {
    busy(totals, false);
    say(message("Enter your API key", "The trend shows once the key is in."));
    return;
  }
  busy(totals, true);
  busy(svg, true);
  saveLink();
  const hours = Number(el("hours").value);
  let data;
  try {
    data = await api("/v1/trends?hours=" + hours + "&bucket_minutes=" + (hours > 24 ? 360 : 60), {}, signal);
  } catch {
    if (signal.aborted) return;
    busy(totals, false);
    busy(svg, false);
    if (!totals.hasAttribute("data-ready")) say(message("This did not load", "", button("Try again", loadTrends)));
    return;
  }
  busy(totals, false);
  busy(svg, false);
  for (const node of [totals, svg]) node.setAttribute("data-ready", "");
  const sum = key => data.buckets.reduce((n, b) => n + b[key], 0);
  for (const node of totals.querySelectorAll("[data-total]")) {
    node.textContent = sum(node.dataset.total).toLocaleString();
  }
  const span = "the last " + (hours > 24 ? hours / 24 + " days" : hours + " hours");
  note.hidden = true;
  if (!sum("total")) say(message("No payments scored in " + span, "", scoreLink()));
  else if (!sum("review") && !sum("block")) say(message("Nothing to review", "Every payment in " + span + " was approved."));
  drawTrend(svg, data.buckets);
}

function drawTrend(svg, buckets) {
  svg.replaceChildren();
  const max = Math.max(1, ...buckets.map(b => b.review + b.block));
  const width = 720 / Math.max(1, buckets.length);
  buckets.forEach((b, i) => {
    let y = 160;
    for (const key of ["review", "block"]) {
      const h = 150 * b[key] / max;
      if (!h) continue;
      y -= h;
      const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
      rect.setAttribute("x", (i * width + 1).toFixed(1));
      rect.setAttribute("y", y.toFixed(1));
      rect.setAttribute("width", Math.max(1, width - 2).toFixed(1));
      rect.setAttribute("height", h.toFixed(1));
      rect.style.fill = "var(--chart-" + key + ")";
      const title = document.createElementNS("http://www.w3.org/2000/svg", "title");
      title.textContent = fmtTime(b.start) + ": " + b[key] + " " + key + (b[key] === 1 ? "" : "s");
      rect.append(title);
      svg.append(rect);
    }
  });
}

// ---------------------------------------------------------------- one case

async function openCase(transactionId, trigger) {
  trigger.disabled = true;
  try {
    const created = await change("POST", "/v1/cases", {transaction_id: transactionId});
    toast("Case " + created.case_id + " opened");
    el("case-status").value = "open";
    await cases.load();
    goToCase(created);
  } catch { /* the error banner explains it */ } finally {
    trigger.disabled = false;
  }
}

/** The case with the notes and assignee that are still on their way to the server. */
function withUnsaved(c) {
  const mine = unsaved.filter(change => change.case_id === c.case_id);
  return {
    ...c,
    assignee: mine.reduce((name, change) => change.assignee ?? name, c.assignee),
    notes: [...c.notes, ...mine.filter(change => change.note)
      .map(change => ({at: change.at, by: "you", text: change.note, saving: true}))]
  };
}

/** Show a case and go there: the focus too, so the keyboard and a screen reader follow. */
function goToCase(c) {
  transition(() => {
    showCase(c);
    el("detail-title").focus({preventScroll: true});
    el("detail").scrollIntoView({block: "nearest"});
  });
}

function showCase(c) {
  fieldError(el("c-note"), "");
  current = c;
  el("detail").hidden = false;
  const draft = c.status === "closed" ? null : drafts()[c.case_id];
  el("c-note").value = draft?.note || "";
  el("c-assignee").value = draft?.assignee || withUnsaved(c).assignee || "";
  el("draft").hidden = !draft;
  saveLink();
  drawCase();
}

// ---------------------------------------------------------------- drafts (FL-107)

const DRAFTS = "fraudlens-drafts";
/** What was typed into cases and not saved yet. In this tab only: notes can name people. */
const drafts = () => JSON.parse(sessionStorage.getItem(DRAFTS) || "{}");

function keepDraft(case_id, draft) {
  const all = drafts();
  if (draft?.note || draft?.assignee) all[case_id] = draft;
  else delete all[case_id];
  sessionStorage.setItem(DRAFTS, JSON.stringify(all));
}

function drawCase() {
  const c = withUnsaved(current);
  el("detail-title").textContent = "Case " + c.case_id + " · transaction " + c.transaction_id + " · " + c.status;
  el("notes").replaceChildren(...c.notes.map(n =>
    text("li", (n.saving ? "Saving" : fmtTime(n.at)) + " · " + n.by + ": " + n.text, n.saving ? "saving" : "")));
  if (!c.notes.length) {
    el("notes").append(text("li", c.status === "closed" ? "Closed without a note." : "No notes yet. Write down what you checked.", "small"));
  }
  for (const node of el("case-form").querySelectorAll("button")) {
    node.disabled = c.status === "closed" || resolving.has(c.case_id);
  }
}

/** Put a case the server answered with in the list, without asking for the list again. */
function place(c) {
  const status = el("case-status").value;
  cases.items = cases.items.flatMap(item =>
    item.case_id !== c.case_id ? [item] : status && c.status !== status ? [] : [c]);
  cases.draw();
}

function typed() {
  const note = el("c-note").value.trim();
  const assignee = el("c-assignee").value.trim();
  return {...(note && {note}), ...(assignee && assignee !== withUnsaved(current).assignee && {assignee})};
}

/** Notes and assignees show at once and are taken back if the server refuses them. */
function save() {
  if (!current) return;
  const body = typed();
  if (!body.note && !body.assignee) {
    fieldError(el("c-note"), "Write a note or name someone to assign it to.");
    el("c-note").focus();
    return;
  }
  const case_id = current.case_id;
  const mine = {...body, case_id, at: new Date().toISOString()};
  unsaved.push(mine);
  keepDraft(case_id, null);
  el("draft").hidden = true;
  el("c-note").value = "";
  drawCase();
  cases.draw();
  // One after the other: each answer then holds every change before it.
  saves = saves.then(async () => {
    let saved = null;
    try {
      saved = await change("PATCH", "/v1/cases/" + case_id, body);
      toast("Case " + case_id + " saved");
    } catch { /* the error banner explains it */ }
    unsaved.splice(unsaved.indexOf(mine), 1);
    const open = current.case_id === case_id;
    if (saved && open) current = saved;
    if (!saved && body.note) {  // back in its box, or in the draft of a case left since
      const newer = open ? el("c-note").value : drafts()[case_id]?.note;
      const note = [body.note, newer].filter(Boolean).join("\n");
      if (open) el("c-note").value = note;
      keepDraft(case_id, {...drafts()[case_id], note});
    }
    if (open) drawCase();
    if (saved) place(saved);
    else cases.draw();
  });
}

const closing = {fraud: "closes as fraud", legitimate: "closes as legitimate", inconclusive: "closes as inconclusive"};

/**
 * A resolution records the payment's label, which cannot be taken back. So it waits a few
 * seconds for an undo first, and shows only once the server has it.
 */
async function resolve(resolution) {
  if (!current) return;
  const case_id = current.case_id;
  const along = typed();
  resolving.add(case_id);
  // Its buttons go off now, and a button that goes off drops the focus.
  if (el("case-form").contains(document.activeElement)) el("detail-title").focus({preventScroll: true});
  drawCase();
  if (!await undoable("Case " + case_id + " " + closing[resolution])) {
    resolving.delete(case_id);
    drawCase();
    plainStatus("Undone. Case " + case_id + " stays open");
    return;
  }
  await saves;  // a note that failed to save is back in its box by now, and goes along
  const body = {...(current.case_id === case_id ? typed() : along), resolution};
  try {
    const closed = await change("PATCH", "/v1/cases/" + case_id, body);
    keepDraft(case_id, null);
    toast("Case " + case_id + " closed" + (closed.label_recorded ? " and its label recorded" : ""));
    const open = current.case_id === case_id;
    if (open) current = closed;
    transition(() => {
      if (open) showCase(closed);
      place(closed);
    });
  } catch { /* the error banner explains it */ } finally {
    resolving.delete(case_id);
    drawCase();
  }
}

// ---------------------------------------------------------------- errors, for admins (FL-96)

async function loadErrors() {
  const list = el("error-list");
  if (needsKey()) { list.replaceChildren(message("Enter your API key", "Errors need the admin role.")); return; }
  let data;
  try {
    data = await api("/v1/errors");
  } catch (error) {
    list.replaceChildren(message("This did not load", error.message + " ", button("Try again", loadErrors)));
    return;
  }
  list.replaceChildren(...data.errors.map(fault));
  if (!data.errors.length) list.append(message("No errors", "Nothing unexpected in the last 30 days."));
}

function fault(e) {
  const node = document.createElement("div");
  node.className = "fault";
  const head = document.createElement("div");
  head.className = "line";
  const fixed = button("Mark as fixed", async () => {
    try {
      await api("/v1/errors/" + e.fingerprint, {method: "DELETE"});
      node.remove();
      toast("Marked as fixed");
      if (!el("error-list").children.length) loadErrors();
    } catch { /* the toast explains it */ }
  });
  head.append(text("strong", e.type + ": " + e.message), fixed);
  const build = e.last_build ? " · build " + e.last_build.slice(0, 7) : "";
  node.append(head, text("span", plural(e.count, "time") + " · last " + fmtTime(e.last_at) + " · first " + fmtTime(e.first_at)
    + build + (e.where ? " · " + e.where : "") + (e.path ? " · " + e.path : ""), "small"));
  if (e.trace) {
    const more = document.createElement("details");
    more.append(text("summary", "Traceback", "small"), text("pre", e.trace), text("span", "Request ID " + (e.request_id || "none"), "small"));
    node.append(more);
  }
  return node;
}

// ---------------------------------------------------------------- feature flags, for admins (FL-97)

async function loadFlags() {
  const list = el("flag-list");
  if (needsKey()) { list.replaceChildren(message("Enter your API key", "Flags need the admin role.")); return; }
  try {
    const data = await api("/v1/flags");
    list.replaceChildren(...data.flags.map(flagRow));
  } catch (error) {
    list.replaceChildren(message("This did not load", error.message + " ", button("Try again", loadFlags)));
  }
}

const STEPS = [0, 1, 5, 10, 25, 50, 75, 100];
const onFor = p => p === 0 ? "Off" : p === 100 ? "On" : "On for " + p + "% of cards";

function flagRow(flag) {
  const node = document.createElement("div");
  node.className = "fault";
  const head = document.createElement("div");
  head.className = "line";
  const label = text("label", flag.name);
  const choice = document.createElement("select");
  choice.id = label.htmlFor = "flag-" + flag.name;
  const steps = flag.gradual ? STEPS : [0, 100];
  for (const p of [...new Set([...steps, flag.percentage])].sort((a, b) => a - b)) {
    choice.add(new Option(onFor(p), p, false, p === flag.percentage));
  }
  /** Turn it and draw what the server answers, or put the choice back. */
  const turn = async (method, body, undo) => {
    choice.disabled = true;
    try {
      const next = await api("/v1/flags/" + flag.name, {method, body: body && JSON.stringify(body)});
      const row = flagRow(next);
      node.replaceWith(row);
      const back = flag.changed_by
        ? () => row.turn("PUT", {percentage: flag.percentage}) : () => row.turn("DELETE");
      toast(flag.name + ": " + onFor(next.percentage), {id: "flag", undo: undo ? back : null});
    } catch { /* the toast explains it */
      choice.value = flag.percentage;
      choice.disabled = false;
    }
  };
  node.turn = turn;
  choice.addEventListener("change", () => turn("PUT", {percentage: Number(choice.value)}, true));
  head.append(label, choice);
  const by = flag.changed_by
    ? " Changed by " + flag.changed_by + ", " + fmtTime(flag.changed_at) + ". Default: " + onFor(flag.default) + ". " : "";
  const about = text("span", flag.description + by, "small");
  if (by) about.append(button("Back to the default", () => turn("DELETE", null, true)));
  node.append(head, about);
  return node;
}

// ---------------------------------------------------------------- the place (FL-103)

const PLACE = "fraudlens-place";
const KEPT = ["hours", "f-txn", "f-user", "f-device", "f-decision", "f-min", "f-since", "case-status"];
let keepPlace = true;
const scroller = list => list.body.closest(".table");

/** What a reload or the back button should bring back. It stays in this tab. */
function savePlace() {
  if (!keepPlace) return;
  const lists = [results, cases].map(list => [list.id, {rows: list.items.length, top: scroller(list).scrollTop}]);
  sessionStorage.setItem(PLACE, JSON.stringify({
    fields: KEPT.map(id => [id, el(id).value]), lists: Object.fromEntries(lists),
    open: ["flags", "errors", "more-filters"].filter(id => el(id).open), case_id: current?.case_id, top: scrollY
  }));
}

/** The place as it was left, or null on a first visit, which starts clean. */
function lastPlace() {
  const how = performance.getEntriesByType("navigation")[0]?.type;
  return how === "reload" || how === "back_forward" ? JSON.parse(sessionStorage.getItem(PLACE) || "null") : null;
}

async function goBackTo(place) {
  keepPlace = false;  // until all of it is back, what was saved still counts
  let moved = false;
  for (const kind of ["wheel", "touchmove", "pointerdown", "keydown"]) {
    addEventListener(kind, () => { moved = true; }, {once: true, passive: true});
  }
  for (const [id, value] of place.fields) el(id).value = value;
  for (const id of place.open) el(id).open = true;
  await Promise.all([whoAmI(), loadTrends(), ...[results, cases].map(list => list.load(false, place.lists[list.id].rows || 50))]);
  if (cases.body.hasAttribute("data-ready")) {
    for (const list of [results, cases]) scroller(list).scrollTop = place.lists[list.id].top;
    countMore();
    if (place.case_id && !current) {
      const c = await api("/v1/cases/" + place.case_id).catch(() => null);
      if (c && !current) showCase(c);
    }
    if (!moved) scrollTo({top: place.top, behavior: "instant"});
  }
  keepPlace = true;
}
addEventListener("pagehide", savePlace);

// ---------------------------------------------------------------- links (FL-107)

/** The name in the link of each field that says what is on the screen. */
const LINKED = {hours: "hours", txn: "f-txn", user: "f-user", device: "f-device", decision: "f-decision",
  risk: "f-min", since: "f-since", status: "case-status"};
const PANELS = {flags: loadFlags, errors: loadErrors};
/** A moment as a datetime-local field wants it, in the reader's own time. */
const inField = date => new Date(date - date.getTimezoneOffset() * 60000).toISOString().slice(0, 16);
let linkedCase = null;  // from the link, until there is a key to ask for it with

/**
 * Keep the address a link to what is on the screen. It is after the #, which browsers do not
 * send, so no user or device key ends up in a server's log.
 */
function saveLink() {
  const parts = new URLSearchParams();
  for (const [name, id] of Object.entries(LINKED)) {
    const field = el(id);
    const usual = field.tagName === "SELECT" ? [...field.options].find(o => o.defaultSelected)?.value ?? "" : field.defaultValue;
    if (field.value !== usual) parts.set(name, name === "since" ? new Date(field.value).toISOString() : field.value);
  }
  const case_id = current?.case_id || linkedCase;
  if (case_id) parts.set("case", case_id);
  const open = Object.keys(PANELS).filter(id => el(id).open);
  if (open.length) parts.set("open", open.join(" "));
  const hash = parts.size ? "#" + parts : "";
  if (hash !== location.hash) history.replaceState(null, "", hash || location.pathname + location.search);
}

/** Put what the address says into the fields; false when it says nothing. */
function readLink() {
  const parts = new URLSearchParams(location.hash.slice(1));
  if (![...parts.keys()].some(name => name in LINKED || name === "case" || name === "open")) return false;
  el("search").reset();
  for (const [name, id] of Object.entries(LINKED)) {
    const field = el(id);
    const moment = name === "since" && new Date(parts.get(name));
    if (parts.has(name)) field.value = !moment ? parts.get(name) : isNaN(moment) ? "" : inField(moment);
    else if (field.tagName === "SELECT") field.value = ([...field.options].find(o => o.defaultSelected) || field.options[0]).value;
    if (field.selectedIndex === -1) field.selectedIndex = 0;  // a value it does not have
  }
  if (["device", "risk", "since"].some(name => parts.has(name))) el("more-filters").open = true;
  for (const id of Object.keys(PANELS)) el(id).open = (parts.get("open") || "").split(" ").includes(id);
  linkedCase = /^[0-9a-f]{12}$/.test(parts.get("case") || "") ? parts.get("case") : null;
  return true;
}

async function openLinked() {
  if (!linkedCase || needsKey()) return;
  const wanted = linkedCase;
  const c = await api("/v1/cases/" + wanted).catch(() => null);
  if (linkedCase !== wanted) return;
  linkedCase = null;
  if (c) goToCase(c);
  else saveLink();
}

async function copyLink() {
  saveLink();
  try {
    await navigator.clipboard.writeText(location.href);
    toast("Link copied. Whoever opens it needs a key of their own.");
  } catch { toast("The browser did not allow copying. The link is in the address bar.", {error: true}); }
}

addEventListener("hashchange", () => { if (readLink()) { current = null; el("detail").hidden = true; refresh(); } });

// ---------------------------------------------------------------- commands (FL-107)

const admin = () => Boolean(me?.permissions.includes("configure"));

function goTo(id) {
  const node = el(id);
  if (node.tagName === "DETAILS") node.open = true;
  node.scrollIntoView({block: "start"});
  (node.querySelector("summary, input, select") || node).focus({preventScroll: true});
}

function choose(id, value, load) {
  el(id).value = value;
  load();
  goTo(el(id).closest("section").id);
}

async function checkTrail() {
  try {
    const trail = await api("/v1/audit/check");
    if (!trail.enabled) toast("There is no audit trail here.");
    else if (trail.intact) toast("The audit trail is intact. Entries checked: " + trail.sealed.toLocaleString() + ".");
    else toast("The audit trail is not intact: " + trail.problem + ".", {error: true});
  } catch { /* the toast explains it */ }
}

const findPayments = decision => () => choose("f-decision", decision, () => results.load());
addCommands(
  {name: "Search transactions", run: () => goTo("search-panel")},
  {name: "Show payments to review", hint: "Filter", run: findPayments("review")},
  {name: "Show blocked payments", hint: "Filter", run: findPayments("block")},
  {name: "Clear the filters", when: () => Object.values(filters()).some(Boolean), run: clearFilters},
  ...[["Open cases", "open"], ["Cases under investigation", "investigating"], ["Closed cases", "closed"]].map(
    ([name, status]) => ({name, hint: "Cases", run: () => choose("case-status", status, () => cases.load())})),
  ...[["6 hours", "6"], ["24 hours", "24"], ["7 days", "168"]].map(
    ([span, hours]) => ({name: "Risk trend of " + span, hint: "Trend", run: () => choose("hours", hours, loadTrends)})),
  {name: "Select every case listed", hint: "Cases", when: () => !el("pick-all").disabled, run: () => {
    pick(el("cases").querySelectorAll("input"), true);
    goTo("cases-panel");
  }},
  {name: "Copy a link to this view", run: copyLink},
  {name: "Feature flags", hint: "Admin", when: admin, run: () => goTo("flags")},
  {name: "Errors in FraudLens", hint: "Admin", when: admin, run: () => goTo("errors")},
  {name: "Check the audit trail", hint: "Admin", when: admin, run: checkTrail},
  {name: "Signed-in devices", when: session, run: () => goTo("devices")},
  {name: "Sign out", when: session, run: signOut},
  {name: "Score a payment", hint: "Page", run: () => { location.href = "/"; }},
  {name: "Open the API docs", hint: "Page", run: () => { location.href = "/docs"; }},
);
typedCommands.push(
  typed => /^\d{1,19}$/.test(typed) && {name: "Find transaction " + typed, run: () => {
    el("search").reset();
    choose("f-txn", typed, () => results.load());
  }},
  typed => /^[0-9a-f]{12}$/.test(typed) && {name: "Open case " + typed, run: () => { linkedCase = typed; openLinked(); }},
);

// ---------------------------------------------------------------- events

el("devices").addEventListener("toggle", () => { if (el("devices").open) loadDevices(); });

for (const [id, load] of Object.entries(PANELS)) {
  el(id).addEventListener("toggle", () => { saveLink(); if (el(id).open && admin()) load(); });
}

let typing = 0;
/** Search once typing pauses, not on every key. */
function searchSoon() {
  clearTimeout(typing);
  typing = setTimeout(() => { if (el("search").checkValidity()) results.load(); }, 300);
}

el("search").addEventListener("input", searchSoon);
el("search").addEventListener("submit", e => { e.preventDefault(); clearTimeout(typing); if (check(el("search"))) results.load(); });
el("hours").addEventListener("change", loadTrends);
el("case-status").addEventListener("change", () => cases.load());
el("case-form").addEventListener("submit", e => { e.preventDefault(); save(); });
for (const node of document.querySelectorAll("[data-resolve]")) {
  node.addEventListener("click", () => resolve(node.dataset.resolve));
}
el("cases").addEventListener("change", ({target}) => pick([target], target.checked));
el("pick-all").addEventListener("change", ({target}) => pick(el("cases").querySelectorAll("input"), target.checked));
el("unpick").addEventListener("click", () => { pick(el("cases").querySelectorAll("input"), false); el("pick-all").focus(); });
el("bulk").addEventListener("submit", e => {
  e.preventDefault();
  if (!check(el("bulk"))) return;
  const assignee = el("bulk-assignee").value.trim();
  if (assignee) changePicked({assignee}, "assigned to " + assignee);
});
for (const node of document.querySelectorAll("[data-bulk]")) {
  node.addEventListener("click", () => changePicked({resolution: node.dataset.bulk}, "closed"));
}
setUpForm(el("bulk"));
setUpForm(el("sign-in"));
setUpForm(el("search"));
setUpForm(el("case-form"));
el("case-form").addEventListener("input", () => {
  fieldError(el("c-note"), "");
  keepDraft(current.case_id, typed());
});
el("drop-draft").addEventListener("click", () => {
  keepDraft(current.case_id, null);
  showCase(current);
  el("c-note").focus();
});
el("copy-case").addEventListener("click", copyLink);
el("zone").textContent = "Times are in your time zone, " + Intl.DateTimeFormat().resolvedOptions().timeZone + ".";
el("api-key").value = sessionStorage.getItem(KEY) || "";
el("api-key").addEventListener("input", () => fieldError(el("api-key"), ""));
el("api-key").addEventListener("change", () => { el("code-field").hidden = true; tryKey(); });
el("code").addEventListener("input", () => fieldError(el("code"), ""));
el("sign-in").addEventListener("submit", e => { e.preventDefault(); signIn(); });
el("sign-out").addEventListener("click", signOut);
drawSignIn();

/** One question with a new key before the others, so a wrong one counts as one wrong try. */
async function tryKey() {
  if (needsKey() || await whoAmI()) refresh(true);
}

function refresh(known = false) {
  if (!known) whoAmI();
  loadTrends();
  results.load();
  cases.load();
  openLinked();
}
const before = lastPlace();
if (before) goBackTo(before);
else {
  readLink();
  refresh();
}
