# ADR 0027 · Direct explanations by occlusion, and browser regression tests

## Context

Reasons come from a linear surrogate fitted to the student (ADR 0013). It is fast but
approximate, and on a given payment it can name a feature the model barely used. The
review rated explanations 7.5/10 for that reason. The two pages (demo and dashboard) had
no automated check in a browser, so a broken script or layout would ship unnoticed.

## Decision

- **`FRAUDLENS_EXPLANATIONS=direct`** explains each score with the served model itself:
  every input column of the current payment is set in turn to a neutral value (the
  training average for a number, "missing" for a category) and the model runs once on
  that batch. A column's contribution is the drop in the model's own log-odds without
  it. The response names it in `explanation_model` (`... (occlusion)`), and the demo page
  stops calling those factors approximate. The surrogate stays the default.
- **Browser regression tests** (`make test-browser`, marker `browser`) drive Chromium
  through Playwright against the real app on a loopback port: scoring a payment at 320,
  390, 768 and 1280 px with no sideways scrolling and no script errors, the browser's own
  validation, a 503, the key field with authentication on, and the dashboard's search,
  case and resolution flow. A CI job installs Chromium and fails, rather than skips, if
  it cannot start.

## Alternatives

- **Integrated gradients or SHAP on the student** need PyTorch or a sampling explainer in
  the API image. Occlusion needs only ONNX Runtime, which serving already loads.
- **One inference per column** would cost about 60 round trips; one batch costs one.
- **Screenshot diffs** catch pixel changes but fail on font and anti-aliasing
  differences between machines; the tests check behaviour and layout bounds instead.

## Consequences

Direct reasons cost one batched inference of about 60 rows per request. On the synthetic
fixture the explain stage took 0.68 ms at the median against 0.07 ms for the surrogate,
and the two named the same top reason for 57 of 216 payments, which is how far the
surrogate can be from the model. Occlusion contributions are exact for the model but not
additive, and they leave the history slots unchanged. Direct mode cannot be combined
with micro-batching, which caps the rows per call.
