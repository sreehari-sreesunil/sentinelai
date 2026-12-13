# ADR 0001: One repo, one Python package `sentinel/`

- Status: accepted (13 Dec 2026)
- Decision ID: D1

## Context
SentinelAI has several runtime pieces (API, drift worker, agent, retrainer, UI)
that share the same data schemas, config and model-loading code.

## Options
1. One repo, one package `sentinel/`, thin service entrypoints.
2. One repo per service.

## Decision
Option 1. All logic lives in `sentinel/` (subpackages per concern: `data`,
`models`, later `api`, `drift`, `agent`). Each container only runs a small
entrypoint that imports from `sentinel`.

## Consequences
- One Docker base image, one dependency list, one CI pipeline.
- Shared schemas cannot drift apart between services.
- Trade-off: services cannot be versioned or released separately. Fine for one
  team and one demo; at larger scale we would split along the same subpackage lines.
