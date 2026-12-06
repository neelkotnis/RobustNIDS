# 0002: Development workflow and AI assistance

**Status:** Accepted

## Context

The project is built with AI assistance. The repository must still have a clean,
honest history, and every change must be understood before it is committed.

## Decision

- Claude (Anthropic) acts as technical architect and writes code and tests. Each change
  is linted and tested before it is handed over.
- Neel reviews each change, applies it locally, runs the tests and experiments, and
  commits it under his own name in small, conventional commits
  (`feat(data): ...`, `test(splits): ...`, `docs(research): ...`).
- AI assistance is disclosed in the README rather than in per-commit trailers.
- No commit is backdated, and no commit is made for a change that has not been
  reviewed and run.
- Experiments run on Neel's machine, because the datasets and compute are there.
  Outputs are shared back for review before conclusions are drawn.
- Each milestone ends with a review against its acceptance criteria in
  [ROADMAP.md](../ROADMAP.md) and a set of explain-back questions answered by Neel.
- Architectural changes require a new decision record; accepted records are not edited
  but superseded.

## Consequences

Progress depends on review and local runs as well as code. In exchange, every commit
corresponds to a change that was read, run and understood.
