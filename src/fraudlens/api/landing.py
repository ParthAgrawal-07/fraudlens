"""Self-contained scoring demo. Only escaped values go into the HTML template."""

from html import escape

from fraudlens.core.demo import DEMO_CUSTOMERS

_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FraudLens · Transaction scoring</title>
<style>
*{box-sizing:border-box}
body{margin:0;font:16px/1.5 system-ui,sans-serif;color:#152e3e;background:#f4f7f7}
main,header{width:min(1040px,92%);margin:auto}
header,nav,.row,summary{display:flex;align-items:center;gap:16px;flex-wrap:wrap}
header,.row{justify-content:space-between}
header{padding:22px 0;border-bottom:1px solid #cddadc}
h1,h2,h3,p{margin:0}
h1{font-size:23px;letter-spacing:-1px}
h1:before{content:"";display:inline-block;width:13px;height:13px;border:5px solid #08766b;
border-radius:50%;margin-right:9px;vertical-align:-3px;box-shadow:4px 4px #152e3e}
a{color:#06655f;text-underline-offset:4px}
nav,.hint,small,li{font-size:14px}
h2{font-size:clamp(27px,4.8vw,44px);letter-spacing:-.045em;margin:32px 0 4px}
p,.hint,small{color:#496071}
.grid,.fields{display:grid;grid-template-columns:1fr 1fr;gap:18px}
.grid{margin:24px 0 18px}
section,details{background:white;border:1px solid #d5e0e2;border-radius:16px;
padding:clamp(16px,3vw,30px);min-width:0}
h3{font-size:18px}
label{display:block;font-size:14px;font-weight:600;margin-top:18px}
input,select,button{display:block;font:inherit;font-size:16px;font-weight:400;width:100%;
min-width:0;padding:12px;border-radius:8px;border:1px solid #adbdc5;margin-top:6px;
background:white;color:inherit}
button{font-weight:650;color:white;background:#076a61;border:0;cursor:pointer;margin:24px 0 10px}
button:hover{background:#064c48}
button:disabled{opacity:.6;cursor:wait}
:focus-visible{outline:3px solid #ca7917;outline-offset:3px}
#result{background:#122f40;color:white;border:none;overflow-wrap:anywhere}
#result p,#result small{color:#c5dae5}
#status{background:#27485c;border-radius:6px;padding:5px 12px;font-size:14px;font-weight:600}
#status[data-state=approve]{color:#94f3cf}
#status[data-state=block]{color:#ffb7ab}
#status[data-state=review]{color:#ffdc96}
#risk{display:block;font-size:50px;letter-spacing:-.04em;margin-top:12px}
meter{display:block;width:100%;height:18px;margin:5px 0 18px}
ul{padding-left:18px}
li{margin:8px 0}
pre{overflow:auto;background:#edf3f4;padding:14px;border-radius:8px;font-size:13px}
details{margin-bottom:12px;padding-block:16px}
summary{cursor:pointer;justify-content:space-between;font-weight:600}
summary:after{content:"+"}
details[open] summary:after{content:"-"}
footer{padding:12px 0 40px;overflow-wrap:anywhere}
@media(max-width:760px){.grid{grid-template-columns:100%}.fields{gap:8px}nav{gap:10px}}
</style>
</head>
<body>
<header><h1>FraudLens</h1><nav>
<a href="/docs">API docs</a><a href="/ready">Readiness</a><a href="/metrics">Metrics</a>
</nav></header>
<main>
<h2>Score a transaction</h2>
<p>Try a card payment to see its estimated fraud risk and the factors behind the decision.</p>
<div class="grid">
<section>
<h3>Payment details</h3>
<form id="score">
<label>Demo customer<select id="user">__OPTIONS__</select></label>
<small id="description"></small>
<label>Amount (USD)<input id="amount" type="number" min="0" step="0.01"
 inputmode="decimal" value="49.99" required></label>
<div class="fields">
<label>Product<select id="product"><option>W</option><option>R</option><option>C</option>
<option>H</option><option>S</option></select></label>
<label>Device<select id="device"><option value="">Unspecified</option>
<option value="demo-mobile">Mobile</option><option value="demo-desktop">Desktop</option>
</select></label></div>
<button id="submit" type="submit">Score payment →</button>
<p class="hint">__SEED__ Each successful payment updates the shared demo history.</p>
</form></section>
<section id="result" role="status" aria-live="polite" aria-atomic="true">
<div class="row"><h3>Risk assessment</h3><span id="status">Waiting</span></div>
<strong id="risk">—</strong><small>Estimated fraud probability</small>
<meter id="bar" min="0" max="1" value="0" aria-label="Fraud probability"></meter>
<p id="note">Submit a payment to see its decision and estimated risk.</p>
<ul id="reasons"></ul><small id="meta"></small>
</section>
</div>
<details><summary>Recent payments in this tab</summary><ul id="recent"></ul>
<small>Only the last five successful requests are shown. Reloading clears this list.</small>
</details>
<details><summary>API response</summary><pre id="raw">No response yet.</pre></details>
<details><summary>Try with curl</summary>
<p class="hint">Use a new transaction ID for each payment.</p><pre id="curl"></pre></details>
<footer class="hint">Champion <code>__MODEL__</code> · The first request may take longer
while the service starts. Use synthetic data only.</footer>
</main>
<script>
const el = id => document.getElementById(id);
const customer = () => el("user").selectedOptions[0].dataset;
const payment = () => ({
  transaction_id: Date.now()*1000 + Math.floor(Math.random()*1000),
  user_key: el("user").value, amount: Number(el("amount").value),
  product_key: el("product").value, merchant_key: customer().merchant,
  device_key: el("device").value || undefined
});
function example(){
  el("curl").textContent = "curl -s " + location.origin + "/v1/score \\\n" +
    "  -H 'content-type: application/json' \\\n  -d '" + JSON.stringify(payment()) + "'";
}
function selectUser(){
  el("description").textContent = customer().description;
  el("product").value = customer().product;
  example();
}
el("user").addEventListener("change",selectUser);
el("score").addEventListener("input",example);
selectUser();
function state(text){
  el("status").textContent = text;
  el("status").dataset.state = text;
}
function item(text){
  const li = document.createElement("li");
  li.textContent = text;
  return li;
}
el("score").addEventListener("submit",async event => {
  event.preventDefault();
  if (el("submit").disabled) return;
  const body = payment(), start = performance.now();
  el("submit").disabled = true;
  state("Scoring…");
  el("reasons").replaceChildren();
  el("risk").textContent = "—";
  el("bar").value = 0;
  for (const id of ["meta","raw","note"]) el(id).textContent = "";
  try {
    const response = await fetch("/v1/score", {
      method:"POST",headers:{"content-type":"application/json"},body:JSON.stringify(body),
      signal:AbortSignal.timeout(30000)
    });
    const data = await response.json();
    el("raw").textContent = JSON.stringify(data,null,2);
    if(!response.ok){
      state("HTTP " + response.status);
      el("note").textContent = typeof data.detail === "string" ? data.detail :
        "Scoring failed. Check the API response below for details.";
      return;
    }
    const risk = (data.fraud_probability*100).toFixed(2) + "%";
    state(data.decision);
    el("risk").textContent = risk;
    el("bar").value = data.fraud_probability;
    el("note").textContent = "Approximate reasons from the " + data.explanation_model +
      " surrogate" + (data.candidate_failed ? " · Candidate unavailable" : "");
    for(const reason of data.reasons) el("reasons").append(item(reason.text));
    el("meta").textContent = body.user_key + " · $" + body.amount.toFixed(2) + " · " +
      data.model_version + " · " + Math.round(performance.now()-start) + " ms round trip";
    el("recent").prepend(item(body.user_key+" · $"+body.amount.toFixed(2)+" · "+
      data.decision+" · "+risk));
    if(el("recent").children.length>5) el("recent").lastChild.remove();
  } catch {
    state("Unavailable");
    el("note").textContent = "No usable response. Check readiness before trying again.";
  } finally {
    el("submit").disabled = false;
    example();
  }
});
</script>
</body>
</html>
"""


def landing_page(model_version: str | None, *, seeded: bool = False) -> str:
    options = "".join(
        f'<option value="{escape(c.user_key)}" data-description="{escape(c.description)}" '
        f'data-product="{escape(c.product_key)}" data-merchant="{escape(c.merchant_key)}">'
        f"{escape(c.user_key)}</option>"
        for c in DEMO_CUSTOMERS
    )
    message = "Synthetic history was seeded." if seeded else "Demo history may be empty."
    return (
        _PAGE.replace("__OPTIONS__", options)
        .replace("__SEED__", message)
        .replace("__MODEL__", escape(model_version or "loading"))
    )
