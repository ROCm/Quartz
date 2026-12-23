# status.json Schema and Layout Changelog

Changelog for the status.json data contract: the document `schema_version` and
the layout of the published tree that consumers poll. The producer lives in
`scripts/receive_therock/` and the reference document in
`docs/status-json/status_json_reference.jsonc`.

The contract is versioned in-band by the `schema_version` field, not by git
tags. Schema versions follow a `MAJOR.MINOR` scheme: a major bump is a breaking
layout change; a minor bump is a backward-compatible addition that readers on
the same major can ignore. Layout and path changes are listed under the date
they shipped even when they do not move `schema_version`. Entries reference the
pull request that introduced the change.

## schema_version 2.4 - Unreleased

### Added

- `pipelines.rocm.test.wsl.<arch>`: test results of the linux ROCm build on
  WSL runners (`test_runs_on` containing `wsl`). There is no
  `rocm.build.wsl`; WSL reuses the linux build. A failed expected-to-fail
  (`(xfail)`) job makes the entry `failure`, even though GitHub concludes that
  run `success`.
- `summary.linux.rocm.test_wsl`: pass/fail counters over those WSL entries,
  with the same shape as `test`. Present only once a WSL test run has reported.
  WSL results do not feed `summary.linux.status` or `summary.overall_status`
  (#144).

## schema_version 2.3 - 2026-11-24

### Added

- `trigger_repository`: the GitHub `owner/repo` that runs
  `trigger_workflow_run_id`, usually `ROCm/rockrel`. The setup run and the
  top-level orchestrator set it together with the run ID. When any other event
  upgrades an older document to 2.3, the producer adds it from that event's run.
  Every 2.3 document therefore has the key; older documents do not, and all of
  them belong to runs in `ROCm/rockrel` (#138).

## schema_version 2.2 - 2026-11-10

### Added

- Status counters on the PyTorch and JAX `summary` build, one per Python x
  framework version build (#125).

## schema_version 2.1 - 2026-09-08

### Added

- `build_variant` and `therock_commit` build-metadata fields, carried from the
  orchestrator's setup run (#98).

### Changed

- The producer now restamps any on-disk document that shares the current major
  version to the current `schema_version`, and refuses to merge a document whose
  major version differs (breaking layout change) (#98).

## Layout changes (schema_version 2.0)

These changed the published tree or per-document fields without bumping
`schema_version`.

### 2026-09-21

- Publish a nightly-bkc status.json and compute `latest.json` for it (#102).

### 2026-09-08

- Publish the nightly status.json under `nightly/` instead of
  `release-nightly/` (#93).
- Restructure the prerelease tree: group under `prerelease/` by
  `major.minor` (#94).

## schema_version 2.0 - 2026-07-31

### Added

- Initial versioned status.json schema, defined by the Pydantic document model
  in `therock_status_document.py` (#40). First produced and published for
  TheRock releases in #42 (2026-08-06).
