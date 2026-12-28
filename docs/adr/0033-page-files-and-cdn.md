# ADR 0033 · Page files with content hashes, and a free CDN

- Status: accepted
- Date: 2026-12-27
- Story: FL-92

## Context

The two pages carried their CSS and JavaScript inside the HTML. Nothing could be cached: every
visit sent all of it again from one small instance in Singapore. Render's own edge cache is
only for paid services, and the demo must stay free.

## Decision

- **Files of their own.** `/assets/<hash>/<name>` serves each file. The hash is of its
  content, so browsers and caches may keep it for a year (`immutable`), and a changed file has
  a new address. The HTML itself is asked for every time (`no-cache`). A page links only its
  own files, so the demo never downloads the dashboard's code.
- **A CDN in front, by setting.** `FRAUDLENS_ASSET_CDN` names a folder with the same files.
  The demo uses jsDelivr, which serves any public GitHub repository at an exact commit, free
  and without an account or a request limit. `{build}` in the setting is the commit the image
  was built from, so a page never mixes versions.
- **The CDN is not trusted.** Every tag has the file's SHA-384 (`integrity`), so the browser
  refuses an altered file. If a file is refused, missing or unreachable, the page loads itself
  again with `?assets=own` and uses this service's files.

## Alternatives considered

| Option | Why not chosen |
|---|---|
| Render edge caching | Paid web services only. |
| Cloudflare or another proxy in front of the whole site | Needs an account and a domain of our own. Scores and cases must not be cached anyway. |
| A second, static site on Render for the pages | Free, but the pages and the API would deploy at different moments and need CORS or rewrites. |
| A bundler that splits the code | Two pages with one script each: there is nothing left to split. |

## Consequences

A visitor's browser asks jsDelivr for the files, so jsDelivr sees their address (not the page,
because of `Referrer-Policy: no-referrer`). Emptying `FRAUDLENS_ASSET_CDN` turns that off. If
jsDelivr hangs instead of failing, a first visit waits for the browser's own timeout.
A renamed or private repository makes the CDN copies disappear, and the pages fall back to
the service's own files.
