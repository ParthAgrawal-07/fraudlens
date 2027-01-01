"use strict";
const el = id => document.getElementById(id);
const selection = id => el(id).selectedOptions[0];
const decisions = {
  approve: "Approve payment",
  review: "Send for manual review",
  block: "Block payment"
};

function payment() {
  const profile = selection("user").dataset;
  const device = el("device").value;
  const product = el("product").value;
  return {
    transaction_id: Date.now() * 1000 + Math.floor(Math.random() * 1000),
    user_key: el("user").value,
    amount: el("amount").valueAsNumber,
    product_key: product,
    product_cd: product,
    merchant_key: profile.merchant,
    p_email_domain: profile.merchant,
    device_key: device ? "demo-" + device : undefined,
    device_type: device || undefined
  };
}

function example() {
  el("curl").textContent = el("amount").validity.valid
    ? "curl -s " + location.origin + "/v1/score \\\n  -H 'content-type: application/json' \\\n" +
      (el("key-field").hidden ? "" : "  -H \"authorization: Bearer $FRAUDLENS_API_KEY\" \\\n") + "  -d '" +
      JSON.stringify(payment()) + "'"
    : "Enter a valid amount to generate a request.";
}

function selectUser() {
  const {description, product} = selection("user").dataset;
  el("description").textContent = description[0].toUpperCase() + description.slice(1) + ".";
  el("product").value = product;
  example();
}

async function readiness() {
  const link = el("health");
  let ready = false;
  try {
    const response = await fetch("/ready", {cache:"no-store", signal:AbortSignal.timeout(5000)});
    ready = response.ok && (await response.json()).status === "ready";
  } catch {
    // The service can still be starting. Keep the form usable.
  }
  link.dataset.ready = String(ready);
  link.querySelector("span").textContent = ready ? "API ready" : "Check API";
}

function assessment(state, badge, title, note, meta = "") {
  el("status").dataset.state = state;
  el("status").textContent = badge;
  el("summary").textContent = title;
  el("note").textContent = note;
  el("meta").textContent = meta;
  el("announcement").textContent = [title, note, meta].join(" ");
}

function clearResult() {
  el("marker").setAttribute("visibility", "hidden");
  el("risk").textContent = "—";
  el("reasons").replaceChildren();
  el("raw").textContent = "No response yet.";
}

/** Placeholder lines where the risk factors will be. */
function waiting() {
  for (const width of ["80%", "65%", "72%"]) {
    const line = document.createElement("li");
    line.setAttribute("aria-hidden", "true");
    line.className = "bar";
    line.style.width = width;
    el("reasons").append(line);
  }
}

function remember(values) {
  const row = document.createElement("tr");
  for (const value of values) {
    const cell = row.insertCell();
    cell.textContent = value;
  }
  const badge = el("status").cloneNode(true);
  badge.removeAttribute("id");
  row.insertCell().append(badge);
  const recent = el("recent");
  recent.prepend(row);
  if (recent.children.length > 5) recent.lastChild.remove();
  recent.closest("table").hidden = false;
  el("empty").hidden = true;
}

function percent(probability) {
  if (probability > 0 && probability < 0.0001) return "<" + share(0.0001, 2);
  if (probability < 1 && probability > 0.9999) return ">" + share(0.9999, 2);
  return share(probability, 2);
}

function showScore(data, body, elapsed) {
  const probability = data.fraud_probability;
  if (data.transaction_id !== body.transaction_id || !Object.hasOwn(decisions, data.decision) ||
      !Number.isFinite(probability) || probability < 0 || probability > 1 ||
      !Array.isArray(data.reasons) || !data.reasons.every(r => typeof r?.text === "string")) {
    throw new Error("Invalid score response");
  }
  const risk = percent(probability);
  const customer = selection("user").textContent;
  const amount = usd.format(body.amount);
  const device = selection("device").textContent;
  const context = [customer, amount, body.product_cd, device].join(" · ");
  const model = data.explanation_model === data.model_version
    ? "Approximate factors raising risk"
    : data.explanation_model.endsWith("(occlusion)")
      ? "Factors measured on the model"
      : "Approximate factors from " + data.explanation_model;
  const note = data.reasons.length ? model : "No positive risk factors were reported.";
  const fallback = data.candidate_failed ? " · Candidate unavailable, used champion" : "";
  assessment(data.decision, data.decision, context, note,
    data.model_version + " · " + elapsed + " ms round trip" + fallback);
  el("risk").textContent = risk;
  el("marker").setAttribute("transform", "rotate(" + (180 * probability) + " 150 143)");
  el("marker").setAttribute("visibility", "visible");
  for (const reason of data.reasons) {
    const item = document.createElement("li");
    item.textContent = reason.text;
    el("reasons").append(item);
  }
  el("announcement").textContent = [decisions[data.decision], risk + " estimated fraud risk",
    context, note, ...data.reasons.map(reason => reason.text)].join(". ");
  remember([customer, amount, body.product_cd, device, risk]);
}

function problem(response, data) {
  const issue = data?.errors?.[0];
  for (const error of data?.errors || []) {
    const input = {amount: "amount", user_key: "user", product_cd: "product", device_type: "device"}[error.loc?.at(-1)];
    if (input) fieldError(el(input), error.msg + ".");
  }
  if (response.status === 401 && !el("key-field").hidden) {
    const words = {"key-or-code": "This key is not valid, or it also needs a code. For a code, sign in on the dashboard in this tab, then leave this empty.",
      "session-over": "Your session is over. Sign in on the dashboard again."}[(data?.type || "").split("/").pop()];
    fieldError(el("api-key"), words || (el("api-key").value.trim() ? "This key is not valid." : el("api-key").dataset.missing));
  }
  if (response.status === 403) fieldError(el("api-key"), "This key may not score payments. Use a scorer or admin key.");
  const explanation = issue?.msg ? issue.loc.slice(1).join(" ") + " " + issue.msg : data?.detail;
  const message = typeof explanation === "string" ? explanation : "Check service readiness and try again later.";
  const ref = data?.request_id || response.headers.get("x-request-id");
  assessment("error", "HTTP " + response.status, "No score returned", message,
    ref ? "Request ID " + ref : "");
}

// The same Idempotency-Key makes asking again safe: if the first request was scored, its answer
// comes back instead of a second score.
const send = (headers, body) => ask("/v1/score", {method: "POST", headers, body}, {each: 30, total: 31,
  again: () => { el("summary").textContent = "No answer yet, asking again…"; }});

el("user").addEventListener("change", selectUser);
el("score").addEventListener("input", example);
setUpForm(el("score"));
el("score").addEventListener("reset", () => {
  const before = ["user", "amount", "product", "device"].map(id => [id, el(id).value]);
  // Undo brings back what was typed; the result of an earlier score is in the list below.
  setTimeout(() => {  // once the browser has reset the fields
    selectUser();
    el("api-key").value = sessionStorage.getItem("fraudlens-key") || "";
    if (before.some(([id, value]) => el(id).value !== value)) {
      toast("Form reset", {id: "form-reset", undo: () => {
        el("user").value = before[0][1];
        selectUser();
        for (const [id, value] of before) el(id).value = value;
        example();
      }});
    }
  });
  clearResult();
  assessment("", "Waiting", "Ready to score", "Submit a payment to see its decision and estimated risk.");
});
el("score").addEventListener("submit", async event => {
  event.preventDefault();
  if (el("fields").disabled || !check(el("score"))) return;
  const body = payment();
  const start = performance.now();
  const hadFocus = el("score").contains(document.activeElement);
  el("fields").disabled = el("reset").disabled = true;
  el("submit").querySelector("span").textContent = "Scoring…";
  clearResult();
  assessment("", "Scoring", "Assessing payment…", "The first request may take a little longer.");
  el("raw").textContent = "Waiting for a response…";
  waiting();
  try {
    const headers = {"content-type":"application/json"};
    const key = el("api-key").value.trim();
    // Without a key here, a session opened on the dashboard in this tab will do (FL-94).
    const token = key || JSON.parse(sessionStorage.getItem("fraudlens-session") || "null")?.token;
    if (key) sessionStorage.setItem("fraudlens-key", key);
    if (token) headers.authorization = "Bearer " + token;
    headers["idempotency-key"] = "demo-" + body.transaction_id;
    const response = await send(headers, JSON.stringify(body));
    const data = await response.json().catch(() => null);
    el("reasons").replaceChildren();
    el("raw").textContent = data ? JSON.stringify(data, null, 2) : "No JSON response.";
    if (response.ok) showScore(data, body, Math.round(performance.now() - start));
    else problem(response, data);
  } catch (error) {
    el("reasons").replaceChildren();
    if (el("raw").textContent === "Waiting for a response…") el("raw").textContent = "No response received.";
    assessment("error", "Unavailable", error.name === "TimeoutError" ? "Request timed out" : "No usable score",
      "The payment may already be recorded. Check API readiness before submitting another payment.",
      "Transaction ID " + body.transaction_id);
  } finally {
    el("fields").disabled = el("reset").disabled = false;
    el("submit").querySelector("span").textContent = "Score payment";
    if (hadFocus && document.activeElement === document.body) {
      el("submit").focus({preventScroll:true});
    }
    example();
    if (matchMedia("(max-width:760px)").matches) el("result").scrollIntoView({block:"nearest"});
    if (el("health").dataset.ready !== "true" || el("status").dataset.state === "error") readiness();
  }
});
selectUser();
readiness();
addCommands(
  {name: "Score this payment", run: () => el("score").requestSubmit()},
  {name: "Change the amount", run: () => el("amount").select()},
  {name: "Reset the form", run: () => el("reset").click()},
  {name: "Open the dashboard", hint: "Trends, search and cases", run: () => { location.href = "/dashboard"; }},
  {name: "Open the API docs", run: () => { location.href = "/docs"; }},
);

el("api-key").value = sessionStorage.getItem("fraudlens-key") || "";
