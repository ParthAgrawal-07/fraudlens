"use strict";
// What both pages share (FL-93): the dark mode button, field errors, toasts and undo.

const THEME = "fraudlens-theme";

/** Storage can be switched off in a browser; the pages work without it. */
function stored(key, value) {
  try {
    if (value === undefined) return localStorage.getItem(key);
    localStorage.setItem(key, value);
  } catch { /* the choice lasts until the page is left */ }
  return null;
}

function setUpTheme() {
  const button = document.getElementById("theme");
  const system = matchMedia("(prefers-color-scheme: dark)");
  const dark = () => (document.documentElement.dataset.theme || (system.matches ? "dark" : "light")) === "dark";
  const show = () => button.setAttribute("aria-pressed", String(dark()));
  button.addEventListener("click", () => {
    const theme = dark() ? "light" : "dark";
    document.documentElement.dataset.theme = theme;
    stored(THEME, theme);
    show();
  });
  system.addEventListener("change", show);
  // Another tab changed it.
  addEventListener("storage", event => {
    if (event.key === THEME) { document.documentElement.dataset.theme = event.newValue || ""; show(); }
  });
  show();
}

// ---------------------------------------------------------------- amounts, by the reader's country

/** Amounts are US dollars, written the way the reader's language and country write them. */
const usd = new Intl.NumberFormat([], {style: "currency", currency: "USD"});
/** A share between 0 and 1 as a percentage. */
const share = (value, digits = 1) => new Intl.NumberFormat([], {style: "percent",
  minimumFractionDigits: digits, maximumFractionDigits: digits}).format(value);

// ---------------------------------------------------------------- requests

/** Resolves after `ms`, or at once when `signal` aborts. */
const pause = (ms, signal) => new Promise(done => {
  setTimeout(done, ms);
  signal?.addEventListener("abort", done, {once: true});
});

/**
 * fetch, asking again when the network fails or the API is busy or restarting (FL-102). Only
 * where asking twice is safe: reads, and changes sent with an Idempotency-Key. It waits as long
 * as Retry-After says, or else up to 0.3, 0.6 and 1.2 seconds, by chance so that many pages do
 * not come back at the same moment. `each` is the seconds one try may take; none starts after
 * `total`. `again` is called before each new try.
 */
async function ask(path, options = {}, {each = 20, total = 20, signal = null, again = null} = {}) {
  const safe = (options.method || "GET") === "GET" || Boolean(options.headers?.["idempotency-key"]);
  const start = performance.now();
  for (let tries = 0; ; tries += 1) {
    let response = null;
    let error = null;
    try {
      const limit = AbortSignal.timeout(each * 1000);
      response = await fetch(path, {...options, signal: signal ? AbortSignal.any([limit, signal]) : limit});
      const after = response.headers.get("retry-after");
      if (![429, 502, 503, 504].includes(response.status) && !(response.status === 409 && after)) return response;
    } catch (problem) { error = problem; }
    const said = Number(response?.headers.get("retry-after")) * 1000;
    const wait = said || 300 * 2 ** tries * (0.5 + Math.random() / 2);
    const late = performance.now() - start + wait > total * 1000;
    if (!safe || signal?.aborted || tries === 3 || wait > 5000 || late) {
      if (error) throw error;
      return response;
    }
    again?.();
    await pause(wait, signal);
  }
}

// ---------------------------------------------------------------- toasts

/**
 * A short message at the bottom of the page. `id` replaces the toast with the same id. An
 * error stays until it is closed; others leave after `seconds`.
 */
function toast(text, {id = "", error = false, seconds = error ? 0 : 5, undo = null, closed = null} = {}) {
  if (id) dismiss(id);
  const node = document.createElement("div");
  node.className = error ? "toast error" : "toast";
  if (id) node.id = id;
  const words = document.createElement("p");
  words.textContent = text;
  node.append(words);
  let timer = 0;
  let left = seconds * 1000;
  let since = 0;
  const close = undone => {
    clearTimeout(timer);
    if (!node.isConnected) return;
    node.remove();
    if (undone) undo();
    else closed?.();
  };
  const button = (label, cls, undone, name) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = cls;
    b.textContent = label;
    if (name) b.setAttribute("aria-label", name);
    b.addEventListener("click", () => close(undone));
    node.append(b);
  };
  if (undo) button("Undo", "undo", true);
  button("×", "close", false, "Dismiss");
  const run = () => { since = performance.now(); timer = setTimeout(close, left); };
  const wait = () => { clearTimeout(timer); left -= performance.now() - since; };
  if (seconds) {
    if (undo) {
      const bar = document.createElement("span");
      bar.className = "left";
      bar.style.animationDuration = seconds + "s";
      node.append(bar);
    }
    let held = false;
    const hold = () => {
      const now = node.matches(":hover, :focus-within");
      if (now !== held) { held = now; (now ? wait : run)(); }
    };
    for (const kind of ["mouseenter", "mouseleave", "focusin"]) node.addEventListener(kind, hold);
    node.addEventListener("focusout", () => setTimeout(() => { if (node.isConnected) hold(); }));
    run();
  }
  node.closeToast = close;
  document.getElementById(error ? "alerts" : "messages").append(node);
  return node;
}

function dismiss(id) { document.getElementById(id)?.closeToast(false); }

const held = new Set();
/**
 * Say what is about to happen and wait a few seconds before it does. Resolves to true to go
 * ahead: when the time is up, the toast is closed or the page is left. False means undone.
 */
function undoable(text, seconds = 6) {
  return new Promise(done => {
    const node = toast(text, {seconds,
      undo: () => { held.delete(node); done(false); },
      closed: () => { held.delete(node); done(true); }});
    held.add(node);
  });
}
addEventListener("pagehide", () => { for (const node of [...held]) node.closeToast(false); });

// ---------------------------------------------------------------- field errors

const holder = input => input.closest("[data-field]") || input;

/** Say under a field what is wrong with it; an empty message takes it away. */
function fieldError(input, message) {
  const id = input.id + "-error";
  let note = document.getElementById(id);
  const described = (input.getAttribute("aria-describedby") || "").split(" ").filter(name => name && name !== id);
  if (!message) {
    note?.remove();
    input.removeAttribute("aria-invalid");
  } else {
    if (!note) {
      note = document.createElement("span");
      note.id = id;
      note.className = "field-error";
      holder(input).after(note);
    }
    note.textContent = message;
    input.setAttribute("aria-invalid", "true");
    described.unshift(id);
  }
  if (described.length) input.setAttribute("aria-describedby", described.join(" "));
  else input.removeAttribute("aria-describedby");
}

function explain(input) {
  const state = input.validity;
  if (state.valid) return "";
  if (state.badInput) return "Enter a number.";
  if (state.valueMissing) return input.dataset.missing || "Fill this in.";
  if (state.rangeUnderflow) return "Enter " + input.min + " or more.";
  if (state.rangeOverflow) return "Enter " + input.max + " or less.";
  if (state.stepMismatch) return input.dataset.step || "Enter a whole number.";
  if (state.patternMismatch && input.dataset.format) return input.dataset.format;
  return input.validationMessage;
}

/** Check every field, say what is wrong with each and go to the first; true when all are fine. */
function check(form) {
  const wrong = [...form.elements].filter(input => {
    if (!input.willValidate || !input.id) return false;
    fieldError(input, explain(input));
    return !input.validity.valid;
  });
  wrong[0]?.focus();
  return !wrong.length;
}

/** Replace the browser's own pop-up, which shows one problem and disappears. */
function setUpForm(form) {
  form.noValidate = true;
  form.addEventListener("change", ({target}) => { if (target.willValidate && target.id) fieldError(target, explain(target)); });
  form.addEventListener("input", ({target}) => {
    if (target.getAttribute("aria-invalid") && target.validity.valid) fieldError(target, "");
  });
  form.addEventListener("reset", () => { for (const input of form.elements) if (input.id) fieldError(input, ""); });
}

// ---------------------------------------------------------------- error reports

/** Tell the API about a script error nobody caught (FL-96): at most five from one page. */
let reports = 0;
function sendReport(error, where = "") {
  if (reports >= 5 || ["AbortError", "TimeoutError"].includes(error?.name)) return;
  reports += 1;
  // The first line of the stack that names a file, without the file's hash and host.
  const place = where || (/([\w.-]+\.js):(\d+)/.exec(error?.stack || "") || []).slice(1).join(":");
  fetch("/v1/client-errors", {method: "POST", keepalive: true, headers: {"content-type": "application/json"},
    body: JSON.stringify({type: String(error?.name || "Error").slice(0, 100), page: location.pathname.slice(0, 200),
      message: String(error?.message || error).slice(0, 2000), where: place.slice(0, 300)})}).catch(() => {});
}
addEventListener("error", event => {
  // A file that did not load has no error object; its tag deals with it.
  if (event instanceof ErrorEvent) sendReport(event.error || event, (event.filename || "").split("/").pop() + ":" + event.lineno);
});
addEventListener("unhandledrejection", event => sendReport(event.reason));

setUpTheme();
