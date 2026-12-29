# ADR 0039 · A security policy for every page, and HTTPS only

- Status: accepted
- Date: 2026-12-28
- Story: FL-99

## Context

The dashboard keeps an API key, or the session it opened, in the browser tab. The pages build
everything they show as text, never as HTML, but one mistake there would let a script in a
customer's name or a note read that key. Nothing in the browser would have stopped it. Render
sends plain HTTP on to HTTPS, but a browser that types the address still asks over HTTP first.

## Decision

- **A page names what may run on it.** `Content-Security-Policy` starts from nothing and allows
  the page's own files, its two small inline scripts by hash, and requests to this service only.
  The hashes are worked out from the page itself, so changing a script cannot leave an old one.
- **The CDN is allowed by folder, not by host.** Anyone can publish a script on jsDelivr. Only
  this repository's folder at the image's own commit is named, and each file is still checked
  against its hash (ADR 0033).
- **The CDN fallback is a listener**, no longer an attribute on each tag: an attribute would
  need `unsafe-hashes`.
- **Everything that is not a page may load nothing** (`default-src 'none'`).
- **`/docs` and `/redoc`** keep FastAPI's pages with a policy of their own. They write their
  styles into the page, so inline styles are allowed there; inline scripts are not. They ask
  for no fonts or icons elsewhere any more, and ReDoc shows without its logo.
- **`Strict-Transport-Security`** for a year. Browsers ignore it over plain HTTP, so local runs
  do not change.

## Alternatives considered

| Option | Why not chosen |
|---|---|
| A nonce per answer | Needs a new value in every page; the inline scripts never change, so a hash says the same. |
| `unsafe-inline` for scripts | Allows exactly what an attacker would inject. |
| `Content-Security-Policy-Report-Only` first | There are four pages, and a browser test loads and uses them with the policy on. |
| `includeSubDomains` and `preload` | The demo's address belongs to Render. |

## Consequences

A new inline script works without a change here, an inline event handler or `eval` does not. A
page that needs another address must name it in `page_policy`. The key is still readable by the
page's own code, so its own dependencies matter; it has none.
