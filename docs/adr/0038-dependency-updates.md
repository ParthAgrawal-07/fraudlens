# ADR 0038 · Dependency updates every month, known vulnerabilities every week

- Status: accepted
- Date: 2026-12-27
- Story: FL-98

## Context

Every version was locked, and nothing moved the locks: an update happened when somebody thought
of it. The Mermaid checker had four known vulnerabilities (two rated high) in its lock file.

## Decision

- **Dependabot opens the updates** of the Python packages, GitHub Actions, the base image, the
  Compose images and the Mermaid checker once a month. Minor and patch versions come together;
  a major version of a Python package or an image comes alone.
- **A version waits seven days** first, because a broken or malicious release is mostly found
  and withdrawn within days. Security updates do not wait.
- **Nothing merges by itself.** A merge deploys the demo, so a person decides, with CI green.
- **`make audit` looks every locked package up** in the OSV and npm databases, each Monday and on
  pull requests that change a lock file. It is a workflow of its own, so a new report never
  blocks unrelated work. An advisory that cannot reach us and has no fix is accepted by name in
  the Makefile, and counts again as soon as there is a fix.
- Python stays at 3.12: the lock file is resolved for it only.

## Alternatives considered

| Option | Why not chosen |
|---|---|
| Renovate | More options, but another app with access to the repository. |
| Merging green updates automatically | Every merge deploys, and a new ONNX Runtime can move scores. |
| Weekly updates | Four times the pull requests for the same result. |
| The audit as part of CI | A vulnerability found tonight would stop tomorrow's unrelated fix. |

## Consequences

Dependabot security updates need a switch in the repository settings, which only the owner can
turn on. `uv audit` is still a preview, so its workflow pins the version of uv.
