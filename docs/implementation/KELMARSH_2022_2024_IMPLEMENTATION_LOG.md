# Kelmarsh 2022-2024 multi-event refactor implementation log

## Baseline

- Starting branch: `implementation`
- Starting commit: `595cf07d9aa6855d3a6991f1f5861f6712c21898`
- Working branch: `refactor/kelmarsh-2022-2024-multievent`
- Branch creation: completed from the starting commit after locating the local
  Git installation.
- Execution Python: CPython 3.12.11 under uv.
- Dependency lock: `backend/uv.lock`, SHA-256
  `92A66A8C4F620B4480E26B547EE8DADB74C7FC3D9AF7A1C342E7434DF506E5EC`.
- Test baseline: 570 tests passed at 95.73% coverage before the V2 changes.
- Quality gates: Ruff lint, Ruff format, strict mypy, import-linter, full pytest,
  and coverage >=93%.

## Preservation commitments

- `configs/kelmarsh_scada.yaml` remains the legacy 2016-2021 mapping.
- `backend/app/fmea/rulesets/initial_v1.yaml` remains byte-for-byte unchanged.
- `EVENT_001` and its existing entry points remain available.
- Residual sign remains measured minus predicted.

## Methodology-affecting V2 changes

- New frozen 2022-2024 chronology and configuration profile.
- Provenance-preserving sparse-row reconstruction for repeated timestamps.
- Impossible thermal targets become missing rather than entering fitting.
- Status comments and 2022-2024 categories are retained.
- Case/milestone event registry replaces EVENT-001-only V2 orchestration.
- One ten-minute gap-aware episode definition is shared across V2 evaluation.
- Independent union and two-of-two same-direction strategies are explicit.
- FMEA v1 is interpreted only from persistence-qualified V2 episode evidence.
- Total and persistence-qualified false-alarm episodes are reported separately;
  strategies are matched on the lowest non-zero common total empirical burden.
- Both raw pressure channels pass through a pre-event engineering/data gate;
  event windows are a post-classification sanity check only.
- Particle and seven auxiliary signals remain context unless independently
  validated; they are not silently added as model targets.

## Preservation evidence

- `initial_v1.yaml` SHA-256 before and after implementation:
  `1222ED0F342578012FB8CDB0921EEA556BC9A676CACD1539304DDFB096164740`.
- Legacy EVENT-001 tests remain in the complete suite.
- V2 schema/mapping/profile: `2.0.0`; event registry: `1.0.0`.
- Residual sign remains `measured - predicted`.

## Completion record

- Ending verified code commit: `23af7aef173de60d5b393623e8b0e952f7fa5878`.
  The final documentation-only closure commit is reported in the handoff because
  a commit cannot record its own hash in its committed contents.
- Files changed: 46 tracked implementation/configuration/test/documentation files;
  30 generated result files remain reproducible untracked artifacts.
- Tests added: 34 explicit V2 regression tests across reconstruction, target
  quality, status parsing, registry, continuity/episodes, false alarms,
  multi-event evaluation, FMEA states/gating, signal feasibility, figures,
  end-to-end chronology, and monitoring-leakage isolation.
- Tests passed after final event-association correction: 606 passed, 0 failed,
  0 skipped.
- Coverage: 93.22% (required gate: 93%).
- Static gates: Ruff lint passed; Ruff formatting passed; strict mypy passed
  across 67 source files; import-linter contract passed across 66 application
  modules and 187 dependencies.
- Configuration versions: V2 profile 2.0.0; V2 mapping/schema 2.0.0; event
  registry 1.0.0
