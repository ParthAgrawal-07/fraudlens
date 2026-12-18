"""The page at ``/`` (FL-22): what the API is, a form that scores one transaction, and curl.

Plain HTML with a few lines of inline script and no outside assets, so it loads on a cold
free instance with nothing else to fetch. Every value put into the page is escaped.
"""

from __future__ import annotations

from html import escape

from fraudlens.core.demo import DEMO_CUSTOMERS

_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FraudLens</title>
<style>
  body {{ font: 16px/1.5 system-ui, sans-serif; max-width: 46rem; margin: 2rem auto;
         padding: 0 1rem; color: #1f2328; }}
  h1 {{ margin-bottom: 0; }}
  .muted {{ color: #59636e; }}
  form {{ display: grid; grid-template-columns: max-content 1fr; gap: .5rem 1rem;
          align-items: center; margin: 1rem 0; }}
  input, select, button {{ font: inherit; padding: .3rem .5rem; }}
  button {{ grid-column: 2; justify-self: start; cursor: pointer; }}
  pre {{ background: #f6f8fa; padding: 1rem; overflow-x: auto; border-radius: 6px; }}
  #result {{ min-height: 3rem; }}
</style>
</head>
<body>
<h1>FraudLens</h1>
<p class="muted">Real-time card fraud scoring with reasons. Model <code>{model}</code>.</p>
<p>Each transaction is scored by a distilled sequence model that reads the customer's
recent history from Redis, then explained by its top reasons. The demo customers below
have a short invented past, so their scores use real online features.</p>

<h2>Score a transaction</h2>
<form id="score">
  <label for="user">Customer</label>
  <select id="user">{options}</select>
  <label for="amount">Amount (USD)</label>
  <input id="amount" type="number" min="0" step="0.01" value="49.99" required>
  <button type="submit">Score</button>
</form>
<pre id="result" aria-live="polite">The response appears here.</pre>

<h2>With curl</h2>
<pre id="curl"></pre>
<p>API reference: <a href="docs">/docs</a> &middot; readiness: <a href="ready">/ready</a>
&middot; metrics: <a href="metrics">/metrics</a></p>
<p class="muted">A free instance sleeps when idle, so the first request after a pause can
take a little while. Demo data lives in memory and may be reset.</p>

<script>
const origin = window.location.origin;
document.getElementById("curl").textContent =
  "curl -s -X POST " + origin + "/v1/score \\\\\\n" +
  "  -H 'content-type: application/json' \\\\\\n" +
  "  -d '{{\\"transaction_id\\": 123456789, \\"amount\\": 49.99, " +
  "\\"user_key\\": \\"demo-regular\\"}}'";
document.getElementById("score").addEventListener("submit", async (event) => {{
  event.preventDefault();
  const out = document.getElementById("result");
  const body = {{
    transaction_id: Date.now() * 1000 + Math.floor(Math.random() * 1000),
    amount: Number(document.getElementById("amount").value),
    user_key: document.getElementById("user").value,
  }};
  out.textContent = "Scoring...";
  try {{
    const response = await fetch(origin + "/v1/score", {{
      method: "POST",
      headers: {{"content-type": "application/json"}},
      body: JSON.stringify(body),
    }});
    out.textContent = JSON.stringify(await response.json(), null, 2);
  }} catch (error) {{
    out.textContent = "Request failed: " + error;
  }}
}});
</script>
</body>
</html>
"""


def landing_page(model_version: str | None) -> str:
    """The HTML of ``/``; ``model_version`` is None while the model is still loading."""
    options = "".join(
        f'<option value="{escape(c.user_key)}">{escape(c.user_key)}: '
        f"{escape(c.description)}</option>"
        for c in DEMO_CUSTOMERS
    )
    return _PAGE.format(model=escape(model_version or "loading"), options=options)
