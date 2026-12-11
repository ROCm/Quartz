# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for therock_update_status_json.

Two groups:
  - The document-level finalize path: a leaf event leaves the release
    `in_progress` (overall_status capped) and writes no `completed_at`, while
    the top-level release orchestrator's completed event stamps `completed_at`
    and uncaps `overall_status`. Per-platform orchestrators and an in-progress
    top-level orchestrator carry no document-level signal and are skipped.
  - The candidacy gate + write side effects: each non-qualifying payload
    returns None without touching disk; a missing-architectures leaf raises;
    nightly writes create the `latest.json` symlink (and `latest_good.json`
    only once the release finalizes successfully); prerelease routes to its own
    tree; and successive leaves merge into one document.

All cases run with `commit_and_push=False` (apply-on-disk dry run) so no git
operations happen, and `_utc_now` is stubbed to keep the clock check
deterministic and offline (no NTP).
"""

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

SCRIPT_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import therock_update_status_json as tusj  # noqa: E402
from therock_classify import classify  # noqa: E402
from therock_status_document import Status, StatusDocument  # noqa: E402
from therock_types import (  # noqa: E402
    ORCHESTRATOR_SPECS,
    Classification,
    TheRockDispatchEvent,
    WorkflowJobRecord,
    WorkflowRunRecord,
)

_RELEASE_VERSION = "7.14.0a20260619"
_NIGHTLY_DATE = "20260619"


@pytest.fixture(autouse=True)
def _frozen_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    # _utc_now() would otherwise hit NTP over the network and validate against
    # the run timestamps. Freeze it well after the fixture timestamps so the
    # drift guard always passes and the test stays offline.
    monkeypatch.setattr(
        tusj,
        "_utc_now",
        lambda: datetime(2026, 6, 24, 0, 0, tzinfo=timezone.utc),
    )


@pytest.fixture
def asan_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    # `asan-debug` documents are implemented but not produced (see
    # `tusj._TRACKED_BUILD_VARIANTS`); tests of that implementation track it.
    monkeypatch.setattr(
        tusj, "_TRACKED_BUILD_VARIANTS", frozenset({"release", "asan-debug"})
    )


def _run(
    *,
    path: str,
    platform: str,
    pipeline_type: str,
    pipeline_phase: str,
    architectures: list[str],
) -> WorkflowRunRecord:
    return WorkflowRunRecord(
        workflow_run_id=27797822902,
        run_number=1,
        run_attempt=1,
        name="run",
        display_title="run",
        trigger_event="workflow_dispatch",
        path=path,
        status="completed",
        conclusion="success",
        head_branch="main",
        head_sha="deadbeef",
        workflow_id=1,
        html_url="https://example/runs/1",
        created_at=datetime(2026, 6, 19, 15, 8, tzinfo=timezone.utc),
        run_started_at=datetime(2026, 6, 19, 15, 8, tzinfo=timezone.utc),
        updated_at=datetime(2026, 6, 19, 15, 18, tzinfo=timezone.utc),
        actor_login="octocat",
        pr_number=None,
        pr_title=None,
        release_type="nightly",
        rocm_version=_RELEASE_VERSION,
        inputs={},
        env={},
        parent_workflow=None,
        referenced_workflows=[],
        trigger_workflow_run_id=27797822902,
        jobs=[],
        classification=Classification(
            platform=platform,
            pipeline_type=pipeline_type,
            pipeline_phase=pipeline_phase,
            architectures=architectures,
            release_version=_RELEASE_VERSION,
            build_variant="release",
        ),
    )


def _leaf_run() -> WorkflowRunRecord:
    return _run(
        path=".github/workflows/multi_arch_build_portable_linux.yml",
        platform="linux",
        pipeline_type="rocm",
        pipeline_phase="build",
        architectures=["gfx942"],
    )


def _orchestrator_run(
    path: str = ".github/workflows/multi_arch_release.yml",
) -> WorkflowRunRecord:
    # Orchestrators classify to pipeline_type=orchestrator with a phase/platform
    # from ORCHESTRATOR_SPECS; the router keys off that tuple to finalize.
    spec = ORCHESTRATOR_SPECS[path.rsplit("/", 1)[-1]]
    return _run(
        path=path,
        platform=spec.platform,
        pipeline_type=spec.pipeline_type,
        pipeline_phase=spec.pipeline_phase,
        architectures=[],
    )


def _windows_leaf_run() -> WorkflowRunRecord:
    return _run(
        path=".github/workflows/multi_arch_build_windows.yml",
        platform="windows",
        pipeline_type="rocm",
        pipeline_phase="build",
        architectures=["gfx942"],
    )


_PRERELEASE_VERSION = "7.14.0rc1"
_PRERELEASE_BRANCH = "release/therock-7.14"


def _prerelease_leaf_run() -> WorkflowRunRecord:
    run = _leaf_run()
    run.release_type = "prerelease"
    run.head_branch = _PRERELEASE_BRANCH
    run.rocm_version = _PRERELEASE_VERSION
    run.classification.release_version = _PRERELEASE_VERSION
    return run


def _run_nightly_build_good(repo_dir: Path, date: str) -> None:
    """Emit a full leaf+orchestrator nightly build that finalizes all-green under
    nightly/<date>/. build_date follows created_at (not the version), so the date
    is set there. Each build is its own release run, so the date doubles as its
    owner run id: leaves route through it."""
    version = f"7.14.0a{date}"
    when = datetime(
        int(date[:4]), int(date[4:6]), int(date[6:8]), 15, 8, tzinfo=timezone.utc
    )
    for factory in (_leaf_run, _orchestrator_run):
        run = factory()
        run.workflow_run_id = int(date)
        run.trigger_workflow_run_id = int(date)
        run.rocm_version = version
        run.classification.release_version = version
        run.created_at = when
        tusj.update_status_json(_event(run), repo_dir=repo_dir, commit_and_push=False)


def _event(
    workflow_run: WorkflowRunRecord,
    *,
    event_type: str = "workflow_run_completed",
    repository: str = "ROCm/rockrel",
) -> TheRockDispatchEvent:
    # Mirror classify(), which copies the envelope repository onto the run.
    workflow_run.classification.repository = repository
    return TheRockDispatchEvent(
        event_type=event_type,
        repository=repository,
        action="",
        workflow_run=workflow_run,
        pull_request=None,
        push_event=None,
        raw={},
    )


def _load(status_path: Path) -> StatusDocument:
    return StatusDocument.from_dict(json.loads(status_path.read_text(encoding="utf-8")))


def _nightly_status_path(repo_dir: Path) -> Path:
    return repo_dir / "nightly" / _NIGHTLY_DATE / "status.json"


def _nightly_asan_status_path(repo_dir: Path) -> Path:
    return repo_dir / "nightly" / _NIGHTLY_DATE / "status_asan-debug.json"


def _establish_owner(
    repo_dir: Path,
    run_id: int = 27797822902,
    *,
    release_type: str = "nightly",
    version: str = _RELEASE_VERSION,
    head_branch: str | None = None,
) -> None:
    """Anchor document ownership the way the real pipeline does.

    The strict leaf gate drops any leaf that reaches an ownerless document, so
    ownership must be established first. The top-level orchestrator's
    in-progress event (or the setup run) is the only thing that records the
    owning run. A higher run id here takes over, resetting the previous run's
    detail -- the same reset a newer release run triggers in production.
    """
    if head_branch is None:
        head_branch = {
            "nightly": "main",
            "nightly-bkc": _BKC_BRANCH,
            "prerelease": _PRERELEASE_BRANCH,
        }[release_type]
    orch = _orchestrator_run()
    orch.workflow_run_id = run_id
    orch.conclusion = None
    orch.status = "in_progress"
    orch.release_type = release_type
    orch.rocm_version = version
    orch.head_branch = head_branch
    orch.classification.release_version = version
    tusj.update_status_json(
        _event(orch, event_type="workflow_run_in_progress"),
        repo_dir=repo_dir,
        commit_and_push=False,
    )


def _setup_run(
    run_id: int,
    *,
    build_variant: str = "release",
    therock_commit: str = "",
    release_type: str = "nightly",
    version: str = _RELEASE_VERSION,
) -> WorkflowRunRecord:
    """A completed setup_multi_arch.yml run. It executes via `workflow_call`, so
    its run id equals the top-level orchestrator's -- letting it anchor
    ownership before any leaf lands. `build_variant='asan-debug'` must never own
    the normal release document."""
    run = _run(
        path=".github/workflows/setup_multi_arch.yml",
        platform="",
        pipeline_type="setup",
        pipeline_phase="setup",
        architectures=[],
    )
    run.workflow_run_id = run_id
    run.release_type = release_type
    run.rocm_version = version
    run.classification.release_version = version
    run.classification.build_variant = build_variant
    run.classification.therock_commit = therock_commit
    return run


def test_leaf_event_leaves_release_in_progress(tmp_path: Path) -> None:
    _establish_owner(tmp_path)
    out = tusj.update_status_json(
        _event(_leaf_run()), repo_dir=tmp_path, commit_and_push=False
    )
    assert out == _nightly_status_path(tmp_path)
    doc = _load(out)
    # A build leaf alone does not end the release: capped + no stamp.
    assert doc.completed_at is None
    assert doc.summary.overall_status is Status.in_progress
    # The build leaf is held non-terminal too (#113): its per-stage notifies
    # share the run and any one finishing early must not flip it success. Only
    # the per-platform release orchestrator finalizes it.
    assert doc.summary.linux.rocm.build.status is Status.in_progress


def test_rocm_test_events_populate_test_rollup(tmp_path: Path) -> None:
    # Seed the platform with a rocm build leaf, then deliver two per-arch
    # `test_artifacts.yml` runs (rocm/test). Each arch contributes one entry to
    # the rocm.test counters (no variants).
    _establish_owner(tmp_path)
    tusj.update_status_json(
        _event(_leaf_run()), repo_dir=tmp_path, commit_and_push=False
    )
    passed = _run(
        path=".github/workflows/test_artifacts.yml",
        platform="linux",
        pipeline_type="rocm",
        pipeline_phase="test",
        architectures=["gfx942"],
    )
    failed = _run(
        path=".github/workflows/test_artifacts.yml",
        platform="linux",
        pipeline_type="rocm",
        pipeline_phase="test",
        architectures=["gfx1201"],
    )
    failed.conclusion = "failure"
    failed.classification.pipeline_phase = "test"

    tusj.update_status_json(_event(passed), repo_dir=tmp_path, commit_and_push=False)
    out = tusj.update_status_json(
        _event(failed), repo_dir=tmp_path, commit_and_push=False
    )

    doc = _load(out)
    test_rollup = doc.summary.linux.rocm.test
    assert test_rollup.success == 1
    assert test_rollup.failure == 1
    assert test_rollup.in_progress == 0
    # Per-arch leaves land under pipelines.rocm.test[linux][arch].
    assert set(doc.pipelines.rocm.test["linux"].keys()) == {"gfx942", "gfx1201"}


def _version_less_test_run(release_type: str, head_branch: str) -> WorkflowRunRecord:
    """A `test_artifacts.yml` run: dispatched without a version input, so it
    carries no release_version and reaches its document only through its owner."""
    test_run = _run(
        path=".github/workflows/test_artifacts.yml",
        platform="linux",
        pipeline_type="rocm",
        pipeline_phase="test",
        architectures=["gfx942"],
    )
    test_run.release_type = release_type
    test_run.head_branch = head_branch
    test_run.rocm_version = ""
    test_run.classification.release_version = ""
    return test_run


def test_version_less_test_event_routes_through_owner(tmp_path: Path) -> None:
    # The test run starts after UTC midnight, so its run date is a day past the
    # nightly it tests; routing through its owner still lands it in that nightly.
    _establish_owner(tmp_path)
    tusj.update_status_json(
        _event(_leaf_run()), repo_dir=tmp_path, commit_and_push=False
    )
    test_run = _version_less_test_run("nightly", "main")
    test_run.created_at = datetime(2026, 6, 20, 0, 12, tzinfo=timezone.utc)

    out = tusj.update_status_json(
        _event(test_run), repo_dir=tmp_path, commit_and_push=False
    )
    assert out == _nightly_status_path(tmp_path)
    doc = _load(out)
    # The build leaf's version is preserved; the test rollup is populated.
    assert doc.rocm_version == _RELEASE_VERSION
    assert doc.summary.linux.rocm.test.success == 1
    # Only the owner stamps build_date; the post-midnight test does not move it.
    assert doc.build_date == _NIGHTLY_DATE


def test_version_less_prerelease_test_event_routes_through_owner(
    tmp_path: Path,
) -> None:
    # Issue #130: a prerelease test_artifacts.yml event raised on its empty
    # release_version instead of recording its result.
    _establish_owner(tmp_path, release_type="prerelease", version=_PRERELEASE_VERSION)

    out = tusj.update_status_json(
        _event(_version_less_test_run("prerelease", _PRERELEASE_BRANCH)),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    assert out == tmp_path / "prerelease" / "7.14" / "7.14.0rc1" / "status.json"
    assert _load(out).summary.linux.rocm.test.success == 1


def test_version_less_bkc_test_event_routes_through_owner(tmp_path: Path) -> None:
    # Issue #130: the bkc twin of the prerelease case above.
    _establish_owner(tmp_path, release_type="nightly-bkc", version=_BKC_VERSION)

    out = tusj.update_status_json(
        _event(_version_less_test_run("nightly-bkc", _BKC_BRANCH)),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    assert out == _bkc_status_path(tmp_path)
    assert _load(out).summary.linux.rocm.test.success == 1


def test_leaf_never_creates_a_document(tmp_path: Path) -> None:
    # Only a setup or top-level orchestrator run creates a document; a versioned
    # leaf arriving before its owner anchored one writes nothing.
    out = tusj.update_status_json(
        _event(_leaf_run()), repo_dir=tmp_path, commit_and_push=False
    )
    assert out is None
    assert list(tmp_path.iterdir()) == []


def test_version_less_leaf_without_owned_document_is_skipped(tmp_path: Path) -> None:
    # The only document belongs to another run (e.g. a newer re-dispatch took it
    # over), so a version-less test of the superseded run has nowhere to land.
    _establish_owner(tmp_path, 29079513704)
    out = tusj.update_status_json(
        _event(_version_less_test_run("nightly", "main")),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    assert out is None
    assert _load(_nightly_status_path(tmp_path)).pipelines.rocm.test == {}


def test_version_less_in_progress_test_event_does_not_crash(tmp_path: Path) -> None:
    # The started (in_progress) event also carries no version; it must route
    # through its owner instead of raising on an empty release_version.
    _establish_owner(tmp_path)
    test_run = _run(
        path=".github/workflows/test_artifacts.yml",
        platform="linux",
        pipeline_type="rocm",
        pipeline_phase="test",
        architectures=["gfx942"],
    )
    test_run.status = "in_progress"
    test_run.conclusion = None
    test_run.rocm_version = ""
    test_run.classification.release_version = ""

    out = tusj.update_status_json(
        _event(test_run, event_type="workflow_run_in_progress"),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    assert out == _nightly_status_path(tmp_path)


@pytest.mark.parametrize(
    ("workflow", "platform"),
    [
        ("test_native_linux_packages_install.yml", "linux"),
        ("test_native_windows_packages_install.yml", "windows"),
    ],
)
def test_native_install_test_event_is_skipped(
    tmp_path: Path, workflow: str, platform: str
) -> None:
    # Native install tests are async sanity checks with no per-arch payload and
    # no native_packages test slot; they must be skipped, not raise.
    native_test = _run(
        path=f".github/workflows/{workflow}",
        platform=platform,
        pipeline_type="native_packages",
        pipeline_phase="test",
        architectures=[],
    )
    out = tusj.update_status_json(
        _event(native_test), repo_dir=tmp_path, commit_and_push=False
    )
    assert out is None


def test_orchestrator_completed_finalizes_release(tmp_path: Path) -> None:
    # Seed the document with the build leaf, then deliver the orchestrator's
    # completed event for the same release.
    tusj.update_status_json(
        _event(_leaf_run()), repo_dir=tmp_path, commit_and_push=False
    )
    out = tusj.update_status_json(
        _event(_orchestrator_run()), repo_dir=tmp_path, commit_and_push=False
    )
    assert out == _nightly_status_path(tmp_path)
    doc = _load(out)
    # The orchestrator's completed event stamps completed_at (run end time) and
    # uncaps overall_status.
    assert doc.completed_at == "2026-06-19T15:18:00Z"
    assert doc.summary.overall_status is Status.success


def test_orchestrator_start_then_finalize_records_owner_then_completes(
    tmp_path: Path,
) -> None:
    # Orchestrator lifecycle: a leaf reports, the top-level orchestrator's in-progress
    # event stamps the owning run id (orchestrator still running), then that same
    # orchestrator's completed event finalizes the document.
    tusj.update_status_json(
        _event(_leaf_run()), repo_dir=tmp_path, commit_and_push=False
    )

    orch = _orchestrator_run()
    orch.workflow_run_id = 29079513704
    orch.conclusion = None
    orch.status = "in_progress"
    orch.updated_at = None
    out = tusj.update_status_json(
        _event(orch, event_type="workflow_run_in_progress"),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    assert out == _nightly_status_path(tmp_path)
    doc = _load(out)
    assert doc.trigger_workflow_run_id == 29079513704
    assert doc.completed_at is None
    assert doc.summary.overall_status is Status.in_progress

    done = _orchestrator_run()
    done.workflow_run_id = 29079513704
    out = tusj.update_status_json(
        _event(done, event_type="workflow_run_completed"),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    doc = _load(out)
    assert doc.trigger_workflow_run_id == 29079513704
    assert doc.completed_at == "2026-06-19T15:18:00Z"
    assert doc.summary.overall_status is Status.success


def test_leaf_does_not_stamp_orchestrator_owner(tmp_path: Path) -> None:
    # The owner id is the top-level orchestrator run only; a leaf's immediate
    # parent (e.g. a per-platform orchestrator) must never be recorded as it.
    # Under the strict gate a leaf whose parent differs from the owner is dropped
    # outright -- it neither takes over ownership nor lands in the document.
    _establish_owner(tmp_path)
    leaf = _leaf_run()
    leaf.trigger_workflow_run_id = 123456
    tusj.update_status_json(_event(leaf), repo_dir=tmp_path, commit_and_push=False)
    doc = _load(_nightly_status_path(tmp_path))
    assert doc.trigger_workflow_run_id == 27797822902
    assert "linux" not in doc.pipelines.rocm.build


def test_orchestrator_start_captures_pytorch_jax_enable_flags(tmp_path: Path) -> None:
    # The orchestrator's own `workflow_run_in_progress` (start) event is
    # enough to capture build_pytorch/build_jax, before any leaf reports.
    orch = _orchestrator_run()
    orch.workflow_run_id = 29079513704
    orch.conclusion = None
    orch.status = "in_progress"
    orch.inputs = {"build_pytorch": False, "build_jax": True}
    tusj.update_status_json(
        _event(orch, event_type="workflow_run_in_progress"),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    doc = _load(_nightly_status_path(tmp_path))
    assert doc.pytorch_enabled is False
    assert doc.jax_enabled is True


def test_setup_run_captures_pytorch_jax_enable_flags(tmp_path: Path) -> None:
    # setup_multi_arch.yml executes via workflow_call and can anchor ownership
    # before the top-level orchestrator's own start event; its inputs carry
    # the same build_pytorch/build_jax flags and must be captured too.
    setup = _setup_run(27797822902)
    setup.inputs = {"build_pytorch": True, "build_jax": False}
    tusj.update_status_json(_event(setup), repo_dir=tmp_path, commit_and_push=False)
    doc = _load(_nightly_status_path(tmp_path))
    assert doc.pytorch_enabled is True
    assert doc.jax_enabled is False


def test_missing_enable_flag_inputs_leave_default_enabled(tmp_path: Path) -> None:
    # An orchestrator run that carries no build_pytorch/build_jax inputs (e.g.
    # an older workflow version) must not clobber the default-enabled state.
    _establish_owner(tmp_path)
    doc = _load(_nightly_status_path(tmp_path))
    assert doc.pytorch_enabled is True
    assert doc.jax_enabled is True


def test_string_enable_flag_inputs_are_parsed(tmp_path: Path) -> None:
    # Tolerate build_pytorch/build_jax arriving as the string "false"/"true"
    # rather than a native JSON bool.
    orch = _orchestrator_run()
    orch.workflow_run_id = 29079513704
    orch.conclusion = None
    orch.status = "in_progress"
    orch.inputs = {"build_pytorch": "false", "build_jax": "true"}
    tusj.update_status_json(
        _event(orch, event_type="workflow_run_in_progress"),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    doc = _load(_nightly_status_path(tmp_path))
    assert doc.pytorch_enabled is False
    assert doc.jax_enabled is True


def test_newer_owner_resets_enable_flags_and_build_metadata_to_default(
    tmp_path: Path,
) -> None:
    # A newer owner (re-dispatched release) must not inherit the previous run's
    # disabled pytorch/jax or its stamped TheRock commit -- it gets a fresh
    # default until its own setup run restamps. The newer orchestrator restamps
    # only its own build variant. Seed the older owner via a setup run, the only
    # event that stamps both the enable-flags and the commit.
    older = _setup_run(
        100,
        therock_commit="0123456789abcdef0123456789abcdef01234567",
    )
    older.inputs = {"build_pytorch": False, "build_jax": False}
    tusj.update_status_json(_event(older), repo_dir=tmp_path, commit_and_push=False)
    doc = _load(_nightly_status_path(tmp_path))
    assert doc.pytorch_enabled is False
    assert doc.jax_enabled is False
    assert doc.build_variant == "release"
    assert doc.therock_commit == "0123456789abcdef0123456789abcdef01234567"

    newer = _orchestrator_run()
    newer.workflow_run_id = 200
    tusj.update_status_json(
        _event(newer, event_type="workflow_run_in_progress"),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    doc = _load(_nightly_status_path(tmp_path))
    assert doc.trigger_workflow_run_id == 200
    assert doc.pytorch_enabled is True
    assert doc.jax_enabled is True
    assert doc.build_variant == "release"
    assert doc.therock_commit == ""


def test_setup_fills_build_metadata_after_orchestrator_owns(tmp_path: Path) -> None:
    # The top-level orchestrator's in-progress event can record ownership before
    # the setup run completes; it stamps its build variant but carries no TheRock
    # commit, so the commit stays at its "no signal" default until the later
    # setup completion (which shares the orchestrator's run id via workflow_call,
    # so it is never superseded) fills it in.
    orch = _orchestrator_run()
    orch.workflow_run_id = 27797822902
    orch.conclusion = None
    orch.status = "in_progress"
    tusj.update_status_json(
        _event(orch, event_type="workflow_run_in_progress"),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    doc = _load(_nightly_status_path(tmp_path))
    assert doc.build_variant == "release"
    assert doc.therock_commit == ""

    setup = _setup_run(
        27797822902,
        therock_commit="0123456789abcdef0123456789abcdef01234567",
    )
    tusj.update_status_json(_event(setup), repo_dir=tmp_path, commit_and_push=False)
    doc = _load(_nightly_status_path(tmp_path))
    assert doc.build_variant == "release"
    assert doc.therock_commit == "0123456789abcdef0123456789abcdef01234567"


def test_older_orchestrator_start_does_not_override_newer_owner(
    tmp_path: Path,
) -> None:
    newer = _orchestrator_run()
    newer.workflow_run_id = 29079513704
    tusj.update_status_json(
        _event(newer, event_type="workflow_run_in_progress"),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    older = _orchestrator_run()
    older.workflow_run_id = 29079225784
    tusj.update_status_json(
        _event(older, event_type="workflow_run_in_progress"),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    doc = _load(_nightly_status_path(tmp_path))
    assert doc.trigger_workflow_run_id == 29079513704


def _owner_event(
    run_id: int, *, attempt: int = 1, repository: str = "ROCm/rockrel"
) -> TheRockDispatchEvent:
    """In-progress top-level orchestrator event from `repository`."""
    orch = _orchestrator_run()
    orch.workflow_run_id = run_id
    orch.run_attempt = attempt
    orch.conclusion = None
    orch.status = "in_progress"
    return _event(orch, event_type="workflow_run_in_progress", repository=repository)


def test_owner_records_trigger_repository(tmp_path: Path) -> None:
    # The owning orchestrator's repository is stamped with its run id, and a
    # leaf of that run leaves it untouched.
    tusj.update_status_json(
        _owner_event(27797822902), repo_dir=tmp_path, commit_and_push=False
    )
    tusj.update_status_json(
        _event(_leaf_run()), repo_dir=tmp_path, commit_and_push=False
    )
    data = json.loads(_nightly_status_path(tmp_path).read_text(encoding="utf-8"))
    assert data["schema_version"] == "2.3"
    assert data["trigger_workflow_run_id"] == 27797822902
    assert data["trigger_repository"] == "ROCm/rockrel"


def test_newer_owner_replaces_trigger_repository_with_run_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The (run id, repository) pair moves together: a newer owner replaces
    # both, and a late event from the superseded run changes neither. Track
    # ROCm/TheRock as well so the two owners come from different repositories.
    monkeypatch.setattr(
        tusj, "_TRACKED_REPOSITORIES", frozenset({"rocm/rockrel", "rocm/therock"})
    )
    for event in (
        _owner_event(100, repository="ROCm/TheRock"),
        _owner_event(200),
        _owner_event(100, attempt=2, repository="ROCm/TheRock"),
    ):
        tusj.update_status_json(event, repo_dir=tmp_path, commit_and_push=False)
    doc = _load(_nightly_status_path(tmp_path))
    assert doc.trigger_workflow_run_id == 200
    assert doc.trigger_repository == "ROCm/rockrel"


@pytest.mark.parametrize("event_type", ["leaf", "owner"])
def test_upgrading_older_document_adds_trigger_repository(
    tmp_path: Path, event_type: str
) -> None:
    # A schema 2.2 document has no trigger_repository. Whichever event upgrades
    # it to 2.3 also records the repository, so every 2.3 document carries it.
    _establish_owner(tmp_path)
    path = _nightly_status_path(tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["schema_version"] = "2.2"
    del data["trigger_repository"]
    path.write_text(json.dumps(data), encoding="utf-8")

    run = _leaf_run() if event_type == "leaf" else _orchestrator_run()
    tusj.update_status_json(_event(run), repo_dir=tmp_path, commit_and_push=False)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["schema_version"] == "2.3"
    assert data["trigger_workflow_run_id"] == 27797822902
    assert data["trigger_repository"] == "ROCm/rockrel"


def test_rejected_event_does_not_upgrade_older_document(tmp_path: Path) -> None:
    # A leaf from another release is dropped by the owner gate, so it neither
    # writes the document nor fills in its repository.
    _establish_owner(tmp_path)
    path = _nightly_status_path(tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["schema_version"] = "2.2"
    del data["trigger_repository"]
    path.write_text(json.dumps(data), encoding="utf-8")

    leaf = _leaf_run()
    leaf.trigger_workflow_run_id = 123456
    tusj.update_status_json(_event(leaf), repo_dir=tmp_path, commit_and_push=False)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["schema_version"] == "2.2"
    assert "trigger_repository" not in data


@pytest.mark.parametrize(
    ("path", "pipeline_type"),
    [
        (".github/workflows/test_artifacts.yml", "rocm"),
        (".github/workflows/test_pytorch_wheels_full.yml", "pytorch"),
    ],
)
def test_ownerless_leaf_is_rejected_even_on_version_match(
    tmp_path: Path, path: str, pipeline_type: str
) -> None:
    # A leaf with no derived owner whose run id is not the owner is dropped, for
    # every pipeline, even when its release version matches the document's.
    _establish_owner(tmp_path, 29079513704)

    ownerless_test = _run(
        path=path,
        platform="linux",
        pipeline_type=pipeline_type,
        pipeline_phase="test",
        architectures=["gfx942"],
    )
    ownerless_test.workflow_run_id = 99999999999
    tusj.update_status_json(
        _event(ownerless_test), repo_dir=tmp_path, commit_and_push=False
    )
    doc = _load(_nightly_status_path(tmp_path))
    assert doc.summary.linux.rocm.test.success == 0
    assert doc.summary.linux.pytorch.test.success == 0
    # The rejected leaf must not disturb the document's recorded owner.
    assert doc.trigger_workflow_run_id == 29079513704


def test_per_platform_orchestrator_does_not_finalize(tmp_path: Path) -> None:
    _establish_owner(tmp_path)
    tusj.update_status_json(
        _event(_leaf_run()), repo_dir=tmp_path, commit_and_push=False
    )
    tusj.update_status_json(
        _event(_orchestrator_run(".github/workflows/multi_arch_release_linux.yml")),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    # Per-platform orchestrators now finalize the rocm build rollup (and CDN
    # URLs), but they own no *document-level* completion signal: only the
    # top-level orchestrator stamps completed_at / uncaps overall_status.
    doc = _load(_nightly_status_path(tmp_path))
    assert doc.completed_at is None
    assert doc.summary.overall_status is Status.in_progress


def test_prerelease_platform_orchestrator_replaces_s3_urls_with_cdn(
    tmp_path: Path,
) -> None:
    _establish_owner(tmp_path, release_type="prerelease", version=_PRERELEASE_VERSION)
    raw_s3 = "https://therock-prerelease-artifacts.s3.amazonaws.com/27797822902-linux"
    build = _prerelease_leaf_run()
    build.tarball_url = f"{raw_s3}/tarballs/"
    build.wheels_url = f"{raw_s3}/python/"
    tusj.update_status_json(_event(build), repo_dir=tmp_path, commit_and_push=False)

    release = _orchestrator_run(".github/workflows/multi_arch_release_linux.yml")
    release.release_type = "prerelease"
    release.head_branch = _PRERELEASE_BRANCH
    release.rocm_version = _PRERELEASE_VERSION
    release.classification.release_version = _PRERELEASE_VERSION
    release.tarball_url = "https://rc.repo.amd.com/rocm/core/tarball/"
    release.wheels_url = "https://rc.repo.amd.com/rocm/whl-next/"
    release.rpm_urls = {"rpm": "https://rc.repo.amd.com/rocm/core/packages/"}
    release.deb_urls = {"deb": "https://rc.repo.amd.com/rocm/core/packages/"}

    out = tusj.update_status_json(
        _event(release), repo_dir=tmp_path, commit_and_push=False
    )

    assert out == tmp_path / "prerelease" / "7.14" / "7.14.0rc1" / "status.json"
    doc = _load(out)
    assert doc.completed_at is None
    assert doc.summary.overall_status is Status.in_progress
    assert doc.summary.linux.urls == {
        "tarballs": "https://rc.repo.amd.com/rocm/core/tarball/",
        "wheels": "https://rc.repo.amd.com/rocm/whl-next/",
        "rpm": "https://rc.repo.amd.com/rocm/core/packages/",
        "deb": "https://rc.repo.amd.com/rocm/core/packages/",
    }


def test_orchestrator_without_release_version_is_skipped(tmp_path: Path) -> None:
    run = _orchestrator_run()
    run.classification.release_version = ""
    out = tusj.update_status_json(_event(run), repo_dir=tmp_path, commit_and_push=False)
    assert out is None


# --- issue #113: rocm build finalizes at the per-platform release orchestrator -
#
# The build leaf is capped in_progress (a stage finishing early must not flip it
# success). The per-platform release orchestrator's completed event is the single
# finalizer: it rolls up the build, the tarball/python packaging built from it,
# and the publish to the release buckets. Its `always()` notify fires on every
# path, so a publish failure -- or a hard build failure with skipped downstream --
# still lands a terminal rocm build status.


def _release_captured_outputs(
    *,
    build_artifacts: str = "success",
    build_tarballs: str = "success",
    build_python_packages: str = "success",
    publish_to_release_buckets: str = "success",
) -> dict[str, dict[str, object]]:
    return {
        "build_artifacts": {"result": build_artifacts, "outputs": {}},
        "build_tarballs": {"result": build_tarballs, "outputs": {}},
        "build_python_packages": {"result": build_python_packages, "outputs": {}},
        "publish_to_release_buckets": {
            "result": publish_to_release_buckets,
            "outputs": {},
        },
    }


def _release_linux_completion(
    captured_outputs: dict[str, dict[str, object]],
) -> WorkflowRunRecord:
    run = _orchestrator_run(".github/workflows/multi_arch_release_linux.yml")
    run.captured_outputs = captured_outputs
    return run


def _asan_release_linux_completion(run_id: int = 600) -> WorkflowRunRecord:
    """multi_arch_release_asan.yml's `linux_release` job: the Linux per-platform
    release orchestrator, run with the ASAN build variant. ASAN is Linux-only."""
    run = _release_linux_completion(_release_captured_outputs())
    run.workflow_run_id = run_id
    run.trigger_workflow_run_id = run_id
    run.classification.build_variant = "asan-debug"
    return run


def _seed_capped_build_leaf(tmp_path: Path) -> None:
    _establish_owner(tmp_path)
    tusj.update_status_json(
        _event(_leaf_run()), repo_dir=tmp_path, commit_and_push=False
    )
    # Capped: not terminal until the release orchestrator finalizes it.
    assert _linux_build_leaf(tmp_path).status is Status.in_progress


def test_release_platform_completion_rolls_up_all_success(tmp_path: Path) -> None:
    _seed_capped_build_leaf(tmp_path)
    tusj.update_status_json(
        _event(_release_linux_completion(_release_captured_outputs())),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    doc = _load(_nightly_status_path(tmp_path))
    leaf = doc.pipelines.rocm.build["linux"]
    assert leaf.status is Status.success
    assert leaf.completed_at is not None
    assert doc.summary.linux.rocm.build.status is Status.success


def test_release_platform_completion_publish_failure_fails_build(
    tmp_path: Path,
) -> None:
    # Compilation succeeded but the publish to release buckets failed: rocm build
    # rolls up to failure (the whole point of #113 -- publish is part of "build").
    _seed_capped_build_leaf(tmp_path)
    tusj.update_status_json(
        _event(
            _release_linux_completion(
                _release_captured_outputs(publish_to_release_buckets="failure")
            )
        ),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    doc = _load(_nightly_status_path(tmp_path))
    assert doc.pipelines.rocm.build["linux"].status is Status.failure
    assert doc.summary.linux.rocm.build.status is Status.failure


def test_release_platform_completion_build_failure_with_skipped_downstream(
    tmp_path: Path,
) -> None:
    # Hard build failure: build_artifacts fails, so tarball/python/publish are
    # skipped. worst-of(failure, skipped, ...) is failure, so rocm build fails.
    _seed_capped_build_leaf(tmp_path)
    tusj.update_status_json(
        _event(
            _release_linux_completion(
                _release_captured_outputs(
                    build_artifacts="failure",
                    build_tarballs="skipped",
                    build_python_packages="skipped",
                    publish_to_release_buckets="skipped",
                )
            )
        ),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    doc = _load(_nightly_status_path(tmp_path))
    assert doc.pipelines.rocm.build["linux"].status is Status.failure
    assert doc.summary.linux.rocm.build.status is Status.failure
    # The per-platform release does not stamp document-level completion.
    assert doc.completed_at is None


def test_release_platform_completion_without_prior_leaf_creates_it(
    tmp_path: Path,
) -> None:
    # Out-of-order / dropped build notify: the release orchestrator completes
    # before any build leaf was recorded. The rollup is authoritative on its own
    # (it reads the release orchestrator's needs, not the leaf), so it synthesizes
    # the terminal leaf rather than leaving the platform absent -- an absent leaf
    # would strand overall_status at in_progress forever.
    _establish_owner(tmp_path)
    assert "linux" not in _load(_nightly_status_path(tmp_path)).pipelines.rocm.build
    tusj.update_status_json(
        _event(_release_linux_completion(_release_captured_outputs())),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    leaf = _load(_nightly_status_path(tmp_path)).pipelines.rocm.build["linux"]
    assert leaf.status is Status.success
    assert leaf.started_at is not None
    assert leaf.completed_at is not None


def test_release_platform_completion_partial_outputs_stays_capped(
    tmp_path: Path,
) -> None:
    # Fail-closed: if one rollup job is missing from captured_outputs (dropped or
    # not yet reported), the build must NOT green on the surviving subset. It
    # stays capped in_progress until a complete rollup arrives.
    _seed_capped_build_leaf(tmp_path)
    partial = _release_captured_outputs()
    del partial["publish_to_release_buckets"]
    tusj.update_status_json(
        _event(_release_linux_completion(partial)),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    leaf = _linux_build_leaf(tmp_path)
    assert leaf.status is Status.in_progress
    assert leaf.completed_at is None


def _release_windows_completion(
    captured_outputs: dict[str, dict[str, object]],
) -> WorkflowRunRecord:
    run = _orchestrator_run(".github/workflows/multi_arch_release_windows.yml")
    run.captured_outputs = captured_outputs
    return run


def test_release_platform_completion_splits_artifacts_and_publish(
    tmp_path: Path,
) -> None:
    _seed_capped_build_leaf(tmp_path)
    tusj.update_status_json(
        _event(_release_linux_completion(_release_captured_outputs())),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    linux = _load(_nightly_status_path(tmp_path)).summary.linux
    assert linux.rocm.build.status is Status.success
    assert linux.rocm.build_artifacts is not None
    assert linux.rocm.build_artifacts.status is Status.success
    assert linux.publish is not None
    assert linux.publish.status is Status.success
    assert linux.publish.published_at is not None


def test_publish_failure_keeps_build_artifacts_success(tmp_path: Path) -> None:
    _seed_capped_build_leaf(tmp_path)
    tusj.update_status_json(
        _event(
            _release_linux_completion(
                _release_captured_outputs(publish_to_release_buckets="failure")
            )
        ),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    linux = _load(_nightly_status_path(tmp_path)).summary.linux
    assert linux.rocm.build.status is Status.failure
    assert linux.rocm.build_artifacts is not None
    assert linux.rocm.build_artifacts.status is Status.success
    assert linux.publish is not None
    assert linux.publish.status is Status.failure
    assert linux.publish.published_at is None


def test_build_failure_marks_artifacts_failed_and_publish_skipped(
    tmp_path: Path,
) -> None:
    _seed_capped_build_leaf(tmp_path)
    tusj.update_status_json(
        _event(
            _release_linux_completion(
                _release_captured_outputs(
                    build_artifacts="failure",
                    build_tarballs="skipped",
                    build_python_packages="skipped",
                    publish_to_release_buckets="skipped",
                )
            )
        ),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    linux = _load(_nightly_status_path(tmp_path)).summary.linux
    assert linux.rocm.build_artifacts is not None
    assert linux.rocm.build_artifacts.status is Status.failure
    assert linux.publish is not None
    assert linux.publish.status is Status.skipped
    assert linux.publish.published_at is None


def test_partial_outputs_leave_publish_absent(tmp_path: Path) -> None:
    # publish needs the full rollup payload; build_artifacts needs only its own
    # job, so it is still refreshed from the `build_artifacts` result.
    _seed_capped_build_leaf(tmp_path)
    partial = _release_captured_outputs(build_artifacts="failure")
    del partial["publish_to_release_buckets"]
    tusj.update_status_json(
        _event(_release_linux_completion(partial)),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    linux = _load(_nightly_status_path(tmp_path)).summary.linux
    assert linux.rocm.build_artifacts is not None
    assert linux.rocm.build_artifacts.status is Status.failure
    assert linux.publish is None


def _whole_build(
    *,
    conclusion: str | None = "success",
    attempt: int = 1,
    path: str = ".github/workflows/multi_arch_build_portable_linux.yml",
) -> WorkflowRunRecord:
    run = _leaf_run()
    run.path = path
    run.conclusion = conclusion
    run.run_attempt = attempt
    return run


def test_whole_build_completion_stamps_build_artifacts_before_publish(
    tmp_path: Path,
) -> None:
    # All build stages are done and on S3, but the release orchestrator has not
    # published yet: build_artifacts is final while rocm.build stays capped.
    _establish_owner(tmp_path)
    tusj.update_status_json(
        _event(_whole_build()), repo_dir=tmp_path, commit_and_push=False
    )
    linux = _load(_nightly_status_path(tmp_path)).summary.linux
    assert linux.rocm.build.status is Status.in_progress
    assert linux.rocm.build_artifacts is not None
    assert linux.rocm.build_artifacts.status is Status.success
    assert linux.publish is None


def test_whole_build_failure_marks_build_artifacts_failed(tmp_path: Path) -> None:
    _establish_owner(tmp_path)
    tusj.update_status_json(
        _event(_whole_build(conclusion="failure")),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    linux = _load(_nightly_status_path(tmp_path)).summary.linux
    assert linux.rocm.build.status is Status.in_progress
    assert linux.rocm.build_artifacts is not None
    assert linux.rocm.build_artifacts.status is Status.failure


@pytest.mark.parametrize(
    "path,conclusion",
    [
        # A single stage finishing says nothing about the remaining stages.
        (".github/workflows/multi_arch_build_portable_linux_artifacts.yml", "success"),
        # Tarball packaging maps to rocm/build but is not a build stage.
        (".github/workflows/multi_arch_build_tarballs.yml", "success"),
        # The whole build is still running.
        (".github/workflows/multi_arch_build_portable_linux.yml", None),
    ],
)
def test_only_whole_build_completion_stamps_build_artifacts(
    tmp_path: Path, path: str, conclusion: str | None
) -> None:
    _establish_owner(tmp_path)
    tusj.update_status_json(
        _event(_whole_build(path=path, conclusion=conclusion)),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    linux = _load(_nightly_status_path(tmp_path)).summary.linux
    assert linux.rocm.build_artifacts is None


def test_superseded_attempt_completion_does_not_stamp_build_artifacts(
    tmp_path: Path,
) -> None:
    _establish_owner(tmp_path)
    tusj.update_status_json(
        _event(_whole_build(conclusion=None, attempt=2)),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    tusj.update_status_json(
        _event(_whole_build(conclusion="success", attempt=1)),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    doc = _load(_nightly_status_path(tmp_path))
    assert doc.pipelines.rocm.build["linux"].run_attempt == 2
    assert doc.summary.linux.rocm.build_artifacts is None


def _start_orchestrator_rerun(tmp_path: Path, attempt: int = 2) -> None:
    rerun = _orchestrator_run()
    rerun.run_attempt = attempt
    rerun.conclusion = None
    rerun.status = "in_progress"
    tusj.update_status_json(
        _event(rerun, event_type="workflow_run_in_progress"),
        repo_dir=tmp_path,
        commit_and_push=False,
    )


def test_stale_release_completion_does_not_overwrite_current_attempt(
    tmp_path: Path,
) -> None:
    _seed_capped_build_leaf(tmp_path)
    tusj.update_status_json(
        _event(_release_linux_completion(_release_captured_outputs())),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    _start_orchestrator_rerun(tmp_path)
    tusj.update_status_json(
        _event(_whole_build(conclusion=None, attempt=2)),
        repo_dir=tmp_path,
        commit_and_push=False,
    )

    stale = _release_linux_completion(
        _release_captured_outputs(publish_to_release_buckets="failure")
    )
    tusj.update_status_json(_event(stale), repo_dir=tmp_path, commit_and_push=False)

    doc = _load(_nightly_status_path(tmp_path))
    leaf = doc.pipelines.rocm.build["linux"]
    assert leaf.run_attempt == 2
    assert leaf.status is Status.in_progress
    assert doc.summary.linux.rocm.build_artifacts is None
    assert doc.summary.linux.publish is None


def test_late_release_completion_finalizes_platform_not_rerun(
    tmp_path: Path,
) -> None:
    # Linux's attempt-1 release event is delivered after a partial rerun (for
    # windows) has started. Linux is not re-run, so this is its only finalizer.
    _seed_capped_build_leaf(tmp_path)
    _start_orchestrator_rerun(tmp_path)
    tusj.update_status_json(
        _event(_release_linux_completion(_release_captured_outputs())),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    doc = _load(_nightly_status_path(tmp_path))
    assert doc.pipelines.rocm.build["linux"].run_attempt == 1
    assert doc.summary.linux.rocm.build.status is Status.success
    assert doc.summary.linux.publish is not None
    assert doc.summary.linux.publish.status is Status.success


def test_release_completion_before_whole_build_notify_stays_finalized(
    tmp_path: Path,
) -> None:
    _seed_capped_build_leaf(tmp_path)
    tusj.update_status_json(
        _event(_release_linux_completion(_release_captured_outputs())),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    _start_orchestrator_rerun(tmp_path)

    release = _release_linux_completion(_release_captured_outputs())
    release.run_attempt = 2
    tusj.update_status_json(_event(release), repo_dir=tmp_path, commit_and_push=False)
    tusj.update_status_json(
        _event(_whole_build(attempt=2)), repo_dir=tmp_path, commit_and_push=False
    )

    doc = _load(_nightly_status_path(tmp_path))
    leaf = doc.pipelines.rocm.build["linux"]
    assert leaf.run_attempt == 2
    assert leaf.status is Status.success
    assert doc.summary.linux.rocm.build_artifacts is not None
    assert doc.summary.linux.rocm.build_artifacts.status is Status.success
    assert doc.summary.linux.publish is not None
    assert doc.summary.linux.publish.status is Status.success


def test_split_is_per_platform_and_survives_later_rebuilds(tmp_path: Path) -> None:
    _seed_capped_build_leaf(tmp_path)
    tusj.update_status_json(
        _event(
            _release_linux_completion(
                _release_captured_outputs(publish_to_release_buckets="failure")
            )
        ),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    windows_running = _windows_leaf_run()
    windows_running.conclusion = None
    tusj.update_status_json(
        _event(windows_running), repo_dir=tmp_path, commit_and_push=False
    )
    doc = _load(_nightly_status_path(tmp_path))
    assert doc.summary.linux.publish is not None
    assert doc.summary.linux.publish.status is Status.failure
    assert doc.summary.linux.rocm.build_artifacts is not None
    assert doc.summary.windows.publish is None
    assert doc.summary.windows.rocm.build_artifacts is None

    tusj.update_status_json(
        _event(_release_windows_completion(_release_captured_outputs())),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    doc = _load(_nightly_status_path(tmp_path))
    assert doc.summary.windows.publish is not None
    assert doc.summary.windows.publish.status is Status.success
    assert doc.summary.linux.publish is not None
    assert doc.summary.linux.publish.status is Status.failure


def test_partial_orchestrator_rerun_keeps_passing_platform_rollups(
    tmp_path: Path,
) -> None:
    # "Re-run failed jobs" after only windows failed: the linux release job is not
    # re-run and never reports again, so linux must keep its build_artifacts and
    # publish. Windows' own higher-attempt build notify clears its stale ones.
    _seed_capped_build_leaf(tmp_path)
    tusj.update_status_json(
        _event(_release_linux_completion(_release_captured_outputs())),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    tusj.update_status_json(
        _event(_windows_leaf_run()), repo_dir=tmp_path, commit_and_push=False
    )
    tusj.update_status_json(
        _event(
            _release_windows_completion(
                _release_captured_outputs(publish_to_release_buckets="failure")
            )
        ),
        repo_dir=tmp_path,
        commit_and_push=False,
    )

    _start_orchestrator_rerun(tmp_path)
    windows_rerun = _windows_leaf_run()
    windows_rerun.run_attempt = 2
    windows_rerun.conclusion = None
    tusj.update_status_json(
        _event(windows_rerun), repo_dir=tmp_path, commit_and_push=False
    )

    doc = _load(_nightly_status_path(tmp_path))
    assert doc.summary.linux.rocm.build.status is Status.success
    assert doc.summary.linux.rocm.build_artifacts is not None
    assert doc.summary.linux.rocm.build_artifacts.status is Status.success
    assert doc.summary.linux.publish is not None
    assert doc.summary.linux.publish.status is Status.success
    assert doc.summary.windows.rocm.build.status is Status.in_progress
    assert doc.summary.windows.rocm.build_artifacts is None
    assert doc.summary.windows.publish is None


def test_finalized_build_reopens_to_in_progress_on_rerun(tmp_path: Path) -> None:
    # #113 lifecycle end to end: the release orchestrator finalizes rocm build to
    # terminal success, then the build is re-dispatched (same run id, higher
    # attempt). Its capped in_progress notify wins the slot (should_replace:
    # higher attempt beats a terminal leaf), reopening rocm build to in_progress
    # until a release orchestrator finalizes it again.
    _seed_capped_build_leaf(tmp_path)
    tusj.update_status_json(
        _event(_release_linux_completion(_release_captured_outputs())),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    finalized = _load(_nightly_status_path(tmp_path))
    assert finalized.pipelines.rocm.build["linux"].status is Status.success
    assert finalized.summary.linux.rocm.build.status is Status.success
    assert finalized.summary.linux.rocm.build_artifacts is not None
    assert finalized.summary.linux.publish is not None

    # conclusion is irrelevant here: the rocm/build cap forces in_progress.
    rerun = _linux_build(27797822902, attempt=2, parent_run_id=27797822902)
    tusj.update_status_json(_event(rerun), repo_dir=tmp_path, commit_and_push=False)

    reopened = _load(_nightly_status_path(tmp_path))
    leaf = reopened.pipelines.rocm.build["linux"]
    assert leaf.run_attempt == 2
    assert leaf.status is Status.in_progress
    assert leaf.completed_at is None
    assert reopened.summary.linux.rocm.build.status is Status.in_progress
    assert reopened.summary.linux.rocm.build_artifacts is None
    assert reopened.summary.linux.publish is None


def test_from_dict_resolves_version_from_captured_setup_output() -> None:
    # The top-level orchestrator has no version input of its own; it recovers
    # the release version from its captured `setup` job output so the completed
    # event can route to a status.json.
    wr = WorkflowRunRecord.from_dict(
        {
            "id": 1,
            "path": ".github/workflows/multi_arch_release.yml",
            "release_type": "nightly",
            "captured_outputs": {
                "setup": {
                    "result": "success",
                    "outputs": {"rocm_package_version": _RELEASE_VERSION},
                },
                "linux_release": {"result": "success", "outputs": {}},
            },
        }
    )
    assert wr.rocm_version == _RELEASE_VERSION


# --- candidacy gate: non-qualifying payloads return None, write nothing ---


def test_untracked_event_type_is_skipped(tmp_path: Path) -> None:
    # `workflow_run_requested` is a known lifecycle event but not one the
    # updater tracks (only in_progress / completed are).
    out = tusj.update_status_json(
        _event(_leaf_run(), event_type="workflow_run_requested"),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    assert out is None
    assert list(tmp_path.iterdir()) == []


def test_wrong_repository_is_skipped(tmp_path: Path) -> None:
    out = tusj.update_status_json(
        _event(_leaf_run(), repository="ROCm/TheRock"),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    assert out is None
    assert list(tmp_path.iterdir()) == []


def test_repository_match_is_case_insensitive(tmp_path: Path) -> None:
    _establish_owner(tmp_path)
    out = tusj.update_status_json(
        _event(_leaf_run(), repository="ROCm/RockRel"),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    assert out == _nightly_status_path(tmp_path)


def test_dev_release_type_is_skipped(tmp_path: Path) -> None:
    run = _leaf_run()
    run.release_type = "dev"
    out = tusj.update_status_json(_event(run), repo_dir=tmp_path, commit_and_push=False)
    assert out is None
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "release_version",
    ["7.13.0.dev0", "7.13.0.dev0+g1234abc", "7.13.0dev0"],
)
def test_release_version_suffix_rejects_dev_builds(release_version: str) -> None:
    # The safety net: a dev-formatted release_version that reaches
    # _release_version_suffix (release_type unset, so the earlier "dev" gate did
    # not catch it) must raise rather than route to a release status.json.
    with pytest.raises(ValueError, match="dev build"):
        tusj._release_version_suffix(release_version)


@pytest.mark.parametrize(
    "release_version,expected",
    [("7.13.0a20260415", "20260415"), ("7.13.0rc1", "rc1")],
)
def test_release_version_suffix_extracts_release_suffixes(
    release_version: str, expected: str
) -> None:
    assert tusj._release_version_suffix(release_version) == expected


@pytest.mark.parametrize("release_type", ["nightly", "nightly-bkc", "prerelease"])
def test_status_json_path_rejects_empty_version(
    tmp_path: Path, release_type: str
) -> None:
    with pytest.raises(ValueError, match="without a release_version"):
        tusj._status_json_path(tmp_path, release_type, "", "release")


def test_unclassified_leaf_is_skipped(tmp_path: Path) -> None:
    # A non-orchestrator path that classified to an empty platform/pipeline
    # (e.g. an unmatched fan-out) is not a release pipeline -> skip.
    run = _leaf_run()
    run.classification.platform = ""
    run.classification.pipeline_type = ""
    out = tusj.update_status_json(_event(run), repo_dir=tmp_path, commit_and_push=False)
    assert out is None
    assert list(tmp_path.iterdir()) == []


def test_leaf_without_architectures_raises(tmp_path: Path) -> None:
    run = _leaf_run()
    run.classification.architectures = []
    with pytest.raises(ValueError, match="no\\s+architectures"):
        tusj.update_status_json(_event(run), repo_dir=tmp_path, commit_and_push=False)


# --- write side effects: symlinks, prerelease routing, merge -------------


def test_nightly_leaf_creates_latest_symlink_but_not_latest_good(
    tmp_path: Path,
) -> None:
    _establish_owner(tmp_path)
    out = tusj.update_status_json(
        _event(_leaf_run()), repo_dir=tmp_path, commit_and_push=False
    )
    assert out == _nightly_status_path(tmp_path)

    latest = tmp_path / "nightly" / "latest.json"
    assert latest.is_symlink()
    assert latest.readlink().parts[0] == _NIGHTLY_DATE

    # latest_good only tracks a successful release; the leaf alone keeps the
    # release capped at in_progress, so no snapshot yet.
    assert not (tmp_path / "nightly" / "latest_good.json").exists()


def test_finalized_release_points_latest_good_at_status(tmp_path: Path) -> None:
    tusj.update_status_json(
        _event(_leaf_run()), repo_dir=tmp_path, commit_and_push=False
    )
    tusj.update_status_json(
        _event(_orchestrator_run()), repo_dir=tmp_path, commit_and_push=False
    )

    latest_good = tmp_path / "nightly" / "latest_good.json"
    assert latest_good.is_symlink()  # single-hop symlink to the dated status.json
    assert latest_good.readlink() == Path(f"{_NIGHTLY_DATE}/status.json")
    resolved = StatusDocument.from_dict(
        json.loads((latest_good.parent / latest_good.readlink()).read_text("utf-8"))
    )
    assert resolved.summary.overall_status is Status.success
    assert resolved.build_date == _NIGHTLY_DATE


@pytest.mark.usefixtures("asan_enabled")
def test_finalized_asan_release_updates_only_asan_pointers(
    tmp_path: Path,
) -> None:
    setup = _setup_run(600, build_variant="asan-debug")
    setup.inputs = {"build_pytorch": False, "build_jax": False}
    tusj.update_status_json(
        _event(setup),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    leaf = _leaf_run()
    leaf.trigger_workflow_run_id = 600
    leaf.classification.build_variant = "asan-debug"
    tusj.update_status_json(_event(leaf), repo_dir=tmp_path, commit_and_push=False)
    tusj.update_status_json(
        _event(_asan_release_linux_completion()),
        repo_dir=tmp_path,
        commit_and_push=False,
    )

    orchestrator = _orchestrator_run(".github/workflows/multi_arch_release_asan.yml")
    orchestrator.workflow_run_id = 600
    orchestrator.classification.build_variant = "asan-debug"
    tusj.update_status_json(
        _event(orchestrator), repo_dir=tmp_path, commit_and_push=False
    )

    nightly_root = tmp_path / "nightly"
    latest = nightly_root / "latest_asan-debug.json"
    latest_good = nightly_root / "latest_good_asan-debug.json"
    assert latest.readlink() == Path(f"{_NIGHTLY_DATE}/status_asan-debug.json")
    assert latest_good.readlink() == Path(f"{_NIGHTLY_DATE}/status_asan-debug.json")
    assert not (nightly_root / "latest.json").exists()
    assert not (nightly_root / "latest_good.json").exists()


@pytest.mark.usefixtures("asan_enabled")
def test_reopened_asan_build_never_falls_back_to_a_release_document(
    tmp_path: Path,
) -> None:
    # The latest-good recompute stays inside one variant. A green release build
    # in the same dated directory is no substitute for the reopened ASAN one, so
    # the ASAN pointer is dropped rather than repointed at `status.json`.
    setup = _setup_run(600, build_variant="asan-debug")
    setup.inputs = {"build_pytorch": False, "build_jax": False}
    tusj.update_status_json(_event(setup), repo_dir=tmp_path, commit_and_push=False)
    asan_leaf = _leaf_run()
    asan_leaf.trigger_workflow_run_id = 600
    asan_leaf.classification.build_variant = "asan-debug"
    tusj.update_status_json(_event(asan_leaf), repo_dir=tmp_path, commit_and_push=False)
    tusj.update_status_json(
        _event(_asan_release_linux_completion()),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    asan_orchestrator = _orchestrator_run(
        ".github/workflows/multi_arch_release_asan.yml"
    )
    asan_orchestrator.workflow_run_id = 600
    asan_orchestrator.classification.build_variant = "asan-debug"
    tusj.update_status_json(
        _event(asan_orchestrator), repo_dir=tmp_path, commit_and_push=False
    )

    # A green release build lands in that same dated directory.
    tusj.update_status_json(
        _event(_leaf_run()), repo_dir=tmp_path, commit_and_push=False
    )
    tusj.update_status_json(
        _event(_orchestrator_run()), repo_dir=tmp_path, commit_and_push=False
    )
    tusj.update_status_json(
        _event(_release_linux_completion(_release_captured_outputs())),
        repo_dir=tmp_path,
        commit_and_push=False,
    )

    nightly_root = tmp_path / "nightly"
    asan_good = nightly_root / "latest_good_asan-debug.json"
    release_good = nightly_root / "latest_good.json"
    assert asan_good.readlink() == Path(f"{_NIGHTLY_DATE}/status_asan-debug.json")
    assert release_good.readlink() == Path(f"{_NIGHTLY_DATE}/status.json")

    # A new owner reopens the ASAN build, leaving no green ASAN build anywhere.
    reopen = _setup_run(700, build_variant="asan-debug")
    reopen.inputs = {"build_pytorch": False, "build_jax": False}
    tusj.update_status_json(_event(reopen), repo_dir=tmp_path, commit_and_push=False)

    assert not asan_good.is_symlink()
    assert not asan_good.exists()
    # The release variant's pointer is none of that update's business.
    assert release_good.readlink() == Path(f"{_NIGHTLY_DATE}/status.json")


def test_reopen_drops_latest_good_when_no_green_build_remains(
    tmp_path: Path,
) -> None:
    # The pointer targets the live document, not a copy of it, so re-opening that
    # same build back to in_progress would otherwise leave latest_good.json
    # advertising a build that no longer passes. With no other green sibling to
    # fall back to, the pointer is dropped.
    tusj.update_status_json(
        _event(_leaf_run()), repo_dir=tmp_path, commit_and_push=False
    )
    tusj.update_status_json(
        _event(_orchestrator_run()), repo_dir=tmp_path, commit_and_push=False
    )
    latest_good = tmp_path / "nightly" / "latest_good.json"
    assert latest_good.is_symlink()

    rerun = _orchestrator_run()
    rerun.run_attempt = 2
    tusj.update_status_json(
        _event(rerun, event_type="workflow_run_in_progress"),
        repo_dir=tmp_path,
        commit_and_push=False,
    )

    doc = _load(_nightly_status_path(tmp_path))
    assert doc.summary.overall_status is Status.in_progress
    assert not latest_good.is_symlink()
    assert not latest_good.exists()

    # The re-run finishing all-green re-establishes the pointer.
    rerun_done = _orchestrator_run()
    rerun_done.run_attempt = 2
    tusj.update_status_json(
        _event(rerun_done), repo_dir=tmp_path, commit_and_push=False
    )
    assert latest_good.is_symlink()
    assert latest_good.readlink() == Path(f"{_NIGHTLY_DATE}/status.json")


def test_nightly_reopen_repoints_latest_good_to_previous_green(
    tmp_path: Path,
) -> None:
    # Two green nightly dates. latest_good targets the newer one; a new owner
    # re-opening that build must repoint it to the older green date rather than
    # drop it.
    older_date = "20260619"
    newer_date = "20260620"
    _run_nightly_build_good(tmp_path, older_date)
    _run_nightly_build_good(tmp_path, newer_date)
    latest_good = tmp_path / "nightly" / "latest_good.json"
    assert latest_good.readlink() == Path(newer_date) / "status.json"

    # A higher run id takes over the newer build, reopening it to in_progress.
    reopen = _orchestrator_run()
    reopen.workflow_run_id = 29079513704
    reopen.conclusion = None
    reopen.status = "in_progress"
    reopen.created_at = datetime(2026, 6, 20, 15, 8, tzinfo=timezone.utc)
    reopen.rocm_version = f"7.14.0a{newer_date}"
    reopen.classification.release_version = f"7.14.0a{newer_date}"
    tusj.update_status_json(
        _event(reopen, event_type="workflow_run_in_progress"),
        repo_dir=tmp_path,
        commit_and_push=False,
    )

    assert latest_good.readlink() == Path(older_date) / "status.json"


def _prerelease_leaf_run_version(version: str, owner_run_id: int) -> WorkflowRunRecord:
    run = _prerelease_leaf_run()
    run.trigger_workflow_run_id = owner_run_id
    run.rocm_version = version
    run.classification.release_version = version
    return run


def test_prerelease_routes_to_nested_version_tree(tmp_path: Path) -> None:
    _establish_owner(tmp_path, release_type="prerelease", version=_PRERELEASE_VERSION)
    out = tusj.update_status_json(
        _event(_prerelease_leaf_run()), repo_dir=tmp_path, commit_and_push=False
    )
    # prerelease/<major.minor>/<full>/status.json
    assert out == tmp_path / "prerelease" / "7.14" / "7.14.0rc1" / "status.json"
    assert not (tmp_path / "nightly").exists()


def test_prerelease_creates_latest_symlink(tmp_path: Path) -> None:
    _establish_owner(tmp_path, release_type="prerelease", version=_PRERELEASE_VERSION)
    tusj.update_status_json(
        _event(_prerelease_leaf_run()), repo_dir=tmp_path, commit_and_push=False
    )
    latest = tmp_path / "prerelease" / "latest.json"
    assert latest.is_symlink()
    assert latest.readlink() == Path("7.14/7.14.0rc1/status.json")
    # The per-line pointer tracks the newest candidate within one major.minor line.
    line_latest = tmp_path / "prerelease" / "7.14" / "latest.json"
    assert line_latest.is_symlink()
    assert line_latest.readlink() == Path("7.14.0rc1/status.json")
    # prerelease has no notion of latest_good.
    assert not (tmp_path / "prerelease" / "latest_good.json").exists()


@pytest.mark.usefixtures("asan_enabled")
def test_prerelease_asan_creates_variant_specific_latest_symlinks(
    tmp_path: Path,
) -> None:
    setup = _setup_run(
        600,
        build_variant="asan-debug",
        release_type="prerelease",
        version=_PRERELEASE_VERSION,
    )
    setup.head_branch = _PRERELEASE_BRANCH
    out = tusj.update_status_json(
        _event(setup), repo_dir=tmp_path, commit_and_push=False
    )

    assert out == (
        tmp_path / "prerelease" / "7.14" / "7.14.0rc1" / "status_asan-debug.json"
    )
    assert not (out.parent / "status.json").exists()
    prerelease_root = tmp_path / "prerelease"
    assert (prerelease_root / "latest_asan-debug.json").readlink() == Path(
        "7.14/7.14.0rc1/status_asan-debug.json"
    )
    assert (prerelease_root / "7.14" / "latest_asan-debug.json").readlink() == Path(
        "7.14.0rc1/status_asan-debug.json"
    )
    assert not (prerelease_root / "latest.json").exists()


def test_prerelease_latest_advances_to_newer_candidate(tmp_path: Path) -> None:
    _establish_owner(tmp_path, 100, release_type="prerelease", version="7.14.0rc1")
    tusj.update_status_json(
        _event(_prerelease_leaf_run_version("7.14.0rc1", 100)),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    _establish_owner(tmp_path, 200, release_type="prerelease", version="7.14.0rc2")
    tusj.update_status_json(
        _event(_prerelease_leaf_run_version("7.14.0rc2", 200)),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    latest = tmp_path / "prerelease" / "latest.json"
    assert latest.readlink() == Path("7.14/7.14.0rc2/status.json")


def test_prerelease_latest_does_not_regress_to_older_candidate(
    tmp_path: Path,
) -> None:
    # rc10 is numerically newer than rc2 even though it sorts lower lexically.
    _establish_owner(tmp_path, 100, release_type="prerelease", version="7.14.0rc10")
    tusj.update_status_json(
        _event(_prerelease_leaf_run_version("7.14.0rc10", 100)),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    _establish_owner(tmp_path, 200, release_type="prerelease", version="7.14.0rc2")
    tusj.update_status_json(
        _event(_prerelease_leaf_run_version("7.14.0rc2", 200)),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    latest = tmp_path / "prerelease" / "latest.json"
    assert latest.readlink() == Path("7.14/7.14.0rc10/status.json")


def test_prerelease_line_latest_advances_across_patches(tmp_path: Path) -> None:
    # Patch releases of one line share a major.minor directory; its latest.json
    # advances from the .0 candidate to the .1 candidate.
    _establish_owner(tmp_path, 100, release_type="prerelease", version="7.14.0rc2")
    tusj.update_status_json(
        _event(_prerelease_leaf_run_version("7.14.0rc2", 100)),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    _establish_owner(tmp_path, 200, release_type="prerelease", version="7.14.1rc1")
    tusj.update_status_json(
        _event(_prerelease_leaf_run_version("7.14.1rc1", 200)),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    line_latest = tmp_path / "prerelease" / "7.14" / "latest.json"
    assert line_latest.readlink() == Path("7.14.1rc1/status.json")
    assert (tmp_path / "prerelease" / "latest.json").readlink() == Path(
        "7.14/7.14.1rc1/status.json"
    )


def test_prerelease_line_latest_isolated_per_line(tmp_path: Path) -> None:
    # Two release lines coexist. Each major.minor pointer tracks its own line;
    # the top-level pointer tracks the highest version overall.
    _establish_owner(tmp_path, 100, release_type="prerelease", version="10.0.0rc1")
    tusj.update_status_json(
        _event(_prerelease_leaf_run_version("10.0.0rc1", 100)),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    _establish_owner(tmp_path, 200, release_type="prerelease", version="7.14.0rc1")
    tusj.update_status_json(
        _event(_prerelease_leaf_run_version("7.14.0rc1", 200)),
        repo_dir=tmp_path,
        commit_and_push=False,
    )

    assert (tmp_path / "prerelease" / "7.14" / "latest.json").readlink() == Path(
        "7.14.0rc1/status.json"
    )
    assert (tmp_path / "prerelease" / "10.0" / "latest.json").readlink() == Path(
        "10.0.0rc1/status.json"
    )
    assert (tmp_path / "prerelease" / "latest.json").readlink() == Path(
        "10.0/10.0.0rc1/status.json"
    )


# --- bkc nightly: nightly-version/bkc-date routing, per-version pointers, branch guard --

_BKC_BRANCH = "release/bkc/therock-10.1-20260825"
_BKC_NIGHTLY_VERSION = "10.1.0a20260825"
_BKC_DATE = "20260831"
_BKC_VERSION = f"{_BKC_NIGHTLY_VERSION}+bkc.{_BKC_DATE}"


def _bkc_leaf_run(
    version: str = _BKC_VERSION, owner_run_id: int = 27797822902
) -> WorkflowRunRecord:
    run = _leaf_run()
    run.trigger_workflow_run_id = owner_run_id
    run.release_type = "nightly-bkc"
    run.head_branch = _BKC_BRANCH
    run.rocm_version = version
    run.classification.release_version = version
    return run


def _bkc_orchestrator_run(
    version: str = _BKC_VERSION, run_id: int = 27797822902
) -> WorkflowRunRecord:
    run = _orchestrator_run()
    run.workflow_run_id = run_id
    run.trigger_workflow_run_id = run_id
    run.release_type = "nightly-bkc"
    run.head_branch = _BKC_BRANCH
    run.rocm_version = version
    run.classification.release_version = version
    return run


def _bkc_status_path(repo_dir: Path) -> Path:
    return repo_dir / "nightly-bkc" / _BKC_NIGHTLY_VERSION / _BKC_DATE / "status.json"


# The bkc helpers below emit one release run per (nightly_version, bkc_date)
# build. Each needs its own owner run id, since leaves route through it; every
# build these tests emit has a distinct bkc date, so the date doubles as the id.


def _run_bkc_leaf(repo_dir: Path, nightly_version: str, bkc_date: str) -> None:
    """Establish ownership then emit a leaf for one bkc (nightly_version, bkc_date)
    build, writing its status.json and refreshing every latest.json pointer.
    """
    version = f"{nightly_version}+bkc.{bkc_date}"
    _establish_owner(
        repo_dir,
        int(bkc_date),
        release_type="nightly-bkc",
        version=version,
        head_branch=_BKC_BRANCH,
    )
    tusj.update_status_json(
        _event(_bkc_leaf_run(version, int(bkc_date))),
        repo_dir=repo_dir,
        commit_and_push=False,
    )


def _run_bkc_build_good(repo_dir: Path, nightly_version: str, bkc_date: str) -> None:
    """Emit a full leaf+orchestrator bkc build that finalizes all-green, so the
    top-level `latest_good.json` gate fires."""
    version = f"{nightly_version}+bkc.{bkc_date}"
    tusj.update_status_json(
        _event(_bkc_leaf_run(version, int(bkc_date))),
        repo_dir=repo_dir,
        commit_and_push=False,
    )
    tusj.update_status_json(
        _event(_bkc_orchestrator_run(version, int(bkc_date))),
        repo_dir=repo_dir,
        commit_and_push=False,
    )


@pytest.mark.parametrize(
    "version",
    [
        f"{_BKC_NIGHTLY_VERSION}+bkc.{_BKC_DATE}",  # rocm PEP 440 local
        f"{_BKC_NIGHTLY_VERSION}.bkc.{_BKC_DATE}",  # native deb/rpm (normalized)
        f"{_BKC_NIGHTLY_VERSION}-bkc.{_BKC_DATE}",  # pytorch framework local
    ],
)
def test_bkc_routes_to_nightly_version_date_tree(tmp_path: Path, version: str) -> None:
    # All three producer separators normalize to the same (nightly_version, bkc_date) dir.
    _establish_owner(tmp_path, release_type="nightly-bkc", version=_BKC_VERSION)
    out = tusj.update_status_json(
        _event(_bkc_leaf_run(version)), repo_dir=tmp_path, commit_and_push=False
    )
    assert out == _bkc_status_path(tmp_path)
    assert not (tmp_path / "nightly").exists()


def test_bkc_leaf_creates_latest_symlink_but_not_latest_good(
    tmp_path: Path,
) -> None:
    _establish_owner(
        tmp_path,
        release_type="nightly-bkc",
        version=_BKC_VERSION,
        head_branch=_BKC_BRANCH,
    )
    out = tusj.update_status_json(
        _event(_bkc_leaf_run()), repo_dir=tmp_path, commit_and_push=False
    )
    assert out == _bkc_status_path(tmp_path)

    latest = tmp_path / "nightly-bkc" / _BKC_NIGHTLY_VERSION / "latest.json"
    assert latest.is_symlink()
    assert latest.readlink() == Path(_BKC_DATE) / "status.json"

    # A leaf alone keeps the release in_progress, so no good snapshot yet.
    assert not (
        tmp_path / "nightly-bkc" / _BKC_NIGHTLY_VERSION / "latest_good.json"
    ).exists()


def test_bkc_finalized_points_latest_good_at_status(tmp_path: Path) -> None:
    tusj.update_status_json(
        _event(_bkc_leaf_run()), repo_dir=tmp_path, commit_and_push=False
    )
    tusj.update_status_json(
        _event(_bkc_orchestrator_run()), repo_dir=tmp_path, commit_and_push=False
    )

    latest_good = tmp_path / "nightly-bkc" / _BKC_NIGHTLY_VERSION / "latest_good.json"
    assert latest_good.is_symlink()
    assert latest_good.readlink() == Path(f"{_BKC_DATE}/status.json")
    resolved = StatusDocument.from_dict(
        json.loads((latest_good.parent / latest_good.readlink()).read_text("utf-8"))
    )
    assert resolved.summary.overall_status is Status.success


@pytest.mark.usefixtures("asan_enabled")
def test_bkc_asan_updates_variant_specific_pointers(
    tmp_path: Path,
) -> None:
    setup = _setup_run(
        600,
        build_variant="asan-debug",
        release_type="nightly-bkc",
        version=_BKC_VERSION,
    )
    setup.head_branch = _BKC_BRANCH
    setup.inputs = {"build_pytorch": False, "build_jax": False}
    tusj.update_status_json(_event(setup), repo_dir=tmp_path, commit_and_push=False)

    leaf = _bkc_leaf_run()
    leaf.trigger_workflow_run_id = 600
    leaf.classification.build_variant = "asan-debug"
    tusj.update_status_json(_event(leaf), repo_dir=tmp_path, commit_and_push=False)

    release = _asan_release_linux_completion()
    release.release_type = "nightly-bkc"
    release.head_branch = _BKC_BRANCH
    release.rocm_version = _BKC_VERSION
    release.classification.release_version = _BKC_VERSION
    tusj.update_status_json(_event(release), repo_dir=tmp_path, commit_and_push=False)

    orchestrator = _orchestrator_run(".github/workflows/multi_arch_release_asan.yml")
    orchestrator.workflow_run_id = 600
    orchestrator.release_type = "nightly-bkc"
    orchestrator.head_branch = _BKC_BRANCH
    orchestrator.rocm_version = _BKC_VERSION
    orchestrator.classification.release_version = _BKC_VERSION
    orchestrator.classification.build_variant = "asan-debug"
    out = tusj.update_status_json(
        _event(orchestrator), repo_dir=tmp_path, commit_and_push=False
    )

    assert out == (
        tmp_path
        / "nightly-bkc"
        / _BKC_NIGHTLY_VERSION
        / _BKC_DATE
        / "status_asan-debug.json"
    )
    assert not (out.parent / "status.json").exists()
    bkc_root = tmp_path / "nightly-bkc"
    version_root = bkc_root / _BKC_NIGHTLY_VERSION
    target = Path(_BKC_DATE) / "status_asan-debug.json"
    assert (version_root / "latest_asan-debug.json").readlink() == target
    assert (version_root / "latest_good_asan-debug.json").readlink() == target
    top_target = Path(_BKC_NIGHTLY_VERSION) / target
    assert (bkc_root / "latest_asan-debug.json").readlink() == top_target
    assert (bkc_root / "latest_good_asan-debug.json").readlink() == top_target
    assert not (bkc_root / "latest.json").exists()


def test_bkc_build_date_is_the_owner_start_not_each_run_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # build_date is the date the owning orchestrator was created, so a child
    # dispatched after midnight does not move it; consumers deduplicate on
    # (rocm_version, build_date).
    bkc_day = datetime.strptime(_BKC_DATE, "%Y%m%d").replace(tzinfo=timezone.utc)
    # The fixtures' clock predates the bkc date; move it past both runs.
    monkeypatch.setattr(tusj, "_utc_now", lambda: bkc_day + timedelta(days=2))
    owner = _bkc_orchestrator_run()
    owner.status = "in_progress"
    owner.conclusion = None
    owner.created_at = bkc_day + timedelta(hours=22)
    tusj.update_status_json(
        _event(owner, event_type="workflow_run_in_progress"),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    assert _load(_bkc_status_path(tmp_path)).build_date == _BKC_DATE

    later = _bkc_leaf_run()
    later.created_at = bkc_day + timedelta(days=1, minutes=12)  # after midnight
    later.run_started_at = later.created_at
    later.updated_at = later.created_at
    out = tusj.update_status_json(
        _event(later), repo_dir=tmp_path, commit_and_push=False
    )
    assert out == _bkc_status_path(tmp_path)
    doc = _load(out)
    assert "linux" in doc.pipelines.rocm.build  # the leaf landed...
    assert doc.build_date == _BKC_DATE  # ...without moving build_date


def test_bkc_reopen_drops_good_pointers_when_no_green_remains(
    tmp_path: Path,
) -> None:
    # Both good pointers target the build that re-opens back to in_progress, and
    # it is the only build in the tree, so the recompute finds no green fallback
    # at either level and drops both pointers.
    _run_bkc_build_good(tmp_path, _BKC_NIGHTLY_VERSION, _BKC_DATE)
    per_nightly_good = (
        tmp_path / "nightly-bkc" / _BKC_NIGHTLY_VERSION / "latest_good.json"
    )
    top_good = tmp_path / "nightly-bkc" / "latest_good.json"
    assert per_nightly_good.is_symlink()
    assert top_good.is_symlink()

    rerun = _bkc_orchestrator_run()
    rerun.run_attempt = 2
    tusj.update_status_json(
        _event(rerun, event_type="workflow_run_in_progress"),
        repo_dir=tmp_path,
        commit_and_push=False,
    )

    assert (
        _load(_bkc_status_path(tmp_path)).summary.overall_status is Status.in_progress
    )
    assert not per_nightly_good.exists()
    assert not top_good.exists()


def test_bkc_reopen_repoints_subdir_good_to_previous_green(
    tmp_path: Path,
) -> None:
    # Two green builds under one nightly version. The subdir good pointer targets
    # the newer bkc_date; a new owner re-opening that build must repoint it to the
    # older green sibling rather than drop it.
    older = "20260831"
    newer = "20260905"
    _run_bkc_build_good(tmp_path, _BKC_NIGHTLY_VERSION, older)
    _run_bkc_build_good(tmp_path, _BKC_NIGHTLY_VERSION, newer)
    subdir_good = tmp_path / "nightly-bkc" / _BKC_NIGHTLY_VERSION / "latest_good.json"
    top_good = tmp_path / "nightly-bkc" / "latest_good.json"
    assert subdir_good.readlink() == Path(newer) / "status.json"
    assert top_good.readlink() == Path(_BKC_NIGHTLY_VERSION) / newer / "status.json"

    # A higher run id takes over the newer build, reopening it to in_progress.
    _establish_owner(
        tmp_path,
        29079513704,
        release_type="nightly-bkc",
        version=f"{_BKC_NIGHTLY_VERSION}+bkc.{newer}",
        head_branch=_BKC_BRANCH,
    )

    assert subdir_good.readlink() == Path(older) / "status.json"
    assert top_good.readlink() == Path(_BKC_NIGHTLY_VERSION) / older / "status.json"


def test_bkc_reopen_repoints_top_good_to_lower_nightly_version(
    tmp_path: Path,
) -> None:
    # Two nightly versions, one green build each. The high version wins both top
    # pointers; a later green low version must not regress them; then a new owner
    # re-opening the high build drops its (only) subdir good and the top good
    # pointer falls back to the lower version's green build.
    low_version = "7.14.2a20260826"
    low_date = "20260905"
    high_version = "10.1.0a20260825"
    high_date = "20260831"
    top_high_target = Path(high_version) / high_date / "status.json"
    low_target = Path(low_date) / "status.json"
    top_low_target = Path(low_version) / low_date / "status.json"
    top_good = tmp_path / "nightly-bkc" / "latest_good.json"
    top_latest = tmp_path / "nightly-bkc" / "latest.json"
    low_latest = tmp_path / "nightly-bkc" / Path(low_version) / "latest.json"
    high_subdir_good = tmp_path / "nightly-bkc" / high_version / "latest_good.json"

    _run_bkc_build_good(tmp_path, high_version, high_date)
    assert top_good.readlink() == top_high_target

    # A later, all-green lower nightly version must not regress either top pointer.
    _run_bkc_build_good(tmp_path, low_version, low_date)
    assert top_good.readlink() == top_high_target
    assert top_latest.readlink() == top_high_target
    assert low_latest.readlink() == low_target

    # A higher run id takes over the high-version build, reopening it to in_progress.
    _establish_owner(
        tmp_path,
        29079513704,
        release_type="nightly-bkc",
        version=f"{high_version}+bkc.{high_date}",
        head_branch=_BKC_BRANCH,
    )

    # Its lone subdir good is gone, so the top good pointer regresses to the low version.
    assert not high_subdir_good.exists()
    assert top_good.readlink() == top_low_target
    assert top_latest.readlink() == top_high_target


def test_bkc_in_progress_build_leaves_another_builds_good_pointer_alone(
    tmp_path: Path,
) -> None:
    # The recompute only fires for the pointer aimed at the build being updated: a
    # newer bkc date starting up leaves the good pointer earned by an older one
    # untouched, since that pointer does not target the in-progress build.
    _run_bkc_build_good(tmp_path, _BKC_NIGHTLY_VERSION, _BKC_DATE)
    _run_bkc_leaf(tmp_path, _BKC_NIGHTLY_VERSION, "20260905")

    per_nightly_good = (
        tmp_path / "nightly-bkc" / _BKC_NIGHTLY_VERSION / "latest_good.json"
    )
    assert per_nightly_good.readlink() == Path(f"{_BKC_DATE}/status.json")
    top_good = tmp_path / "nightly-bkc" / "latest_good.json"
    assert top_good.readlink() == Path(_BKC_NIGHTLY_VERSION) / _BKC_DATE / "status.json"


def test_bkc_top_latest_points_at_concrete_status(tmp_path: Path) -> None:
    _run_bkc_leaf(tmp_path, _BKC_NIGHTLY_VERSION, _BKC_DATE)

    top = tmp_path / "nightly-bkc" / "latest.json"
    assert top.is_symlink()
    # Single-hop straight to the dated status.json, never a symlink-to-symlink.
    assert top.readlink() == Path(_BKC_NIGHTLY_VERSION) / _BKC_DATE / "status.json"
    assert (top.parent / top.readlink()).is_file()
    # Top-level latest_good is deferred, matching prerelease.
    assert not (tmp_path / "nightly-bkc" / "latest_good.json").exists()


def test_bkc_top_latest_highest_nightly_version_wins_regardless_of_order(
    tmp_path: Path,
) -> None:
    high = Path("10.1.0a20260825") / "20260831" / "status.json"

    # A lower nightly version with a NEWER build date arrives first...
    _run_bkc_leaf(tmp_path, "7.14.2a20260826", "20260905")
    # ...then the higher nightly version takes over even though its build is a day older.
    _run_bkc_leaf(tmp_path, "10.1.0a20260825", "20260831")
    top = tmp_path / "nightly-bkc" / "latest.json"
    assert top.readlink() == high

    # A later lower-version build must not regress the top-level pointer.
    _run_bkc_leaf(tmp_path, "7.14.2a20260826", "20260910")
    assert top.readlink() == high


def test_bkc_top_latest_advances_within_same_nightly_version(tmp_path: Path) -> None:
    # Within one nightly version the newer bkc_date is the newer build and wins the tiebreak.
    _run_bkc_leaf(tmp_path, _BKC_NIGHTLY_VERSION, "20260831")
    _run_bkc_leaf(tmp_path, _BKC_NIGHTLY_VERSION, "20260905")

    top = tmp_path / "nightly-bkc" / "latest.json"
    assert top.readlink() == Path(_BKC_NIGHTLY_VERSION) / "20260905" / "status.json"


def test_bkc_top_latest_good_absent_while_in_progress(tmp_path: Path) -> None:
    # A leaf alone leaves the top build in_progress: latest.json advances, but the
    # good pointer is withheld until it finishes all-green.
    _run_bkc_leaf(tmp_path, _BKC_NIGHTLY_VERSION, _BKC_DATE)

    assert (tmp_path / "nightly-bkc" / "latest.json").is_symlink()
    assert not (tmp_path / "nightly-bkc" / "latest_good.json").exists()


def test_bkc_top_latest_good_does_not_regress_to_lower_nightly_version(
    tmp_path: Path,
) -> None:
    high = Path("10.1.0a20260825") / "20260831" / "status.json"
    _run_bkc_build_good(tmp_path, "10.1.0a20260825", "20260831")
    good = tmp_path / "nightly-bkc" / "latest_good.json"
    assert good.is_symlink()
    assert good.readlink() == high
    assert (good.parent / good.readlink()).is_file()  # single-hop, resolves to a file

    # A newer, all-green lower nightly version must not overwrite the top-level good pointer.
    _run_bkc_build_good(tmp_path, "7.14.2a20260826", "20260905")
    assert good.readlink() == high


def test_bkc_top_latest_good_advances_to_higher_good_nightly_version(
    tmp_path: Path,
) -> None:
    _run_bkc_build_good(tmp_path, "7.14.2a20260826", "20260905")
    good = tmp_path / "nightly-bkc" / "latest_good.json"
    assert good.readlink() == Path("7.14.2a20260826") / "20260905" / "status.json"

    # A higher nightly version finishing good takes over the top-level good pointer.
    _run_bkc_build_good(tmp_path, "10.1.0a20260825", "20260831")
    assert good.readlink() == Path("10.1.0a20260825") / "20260831" / "status.json"


def test_bkc_top_latest_good_advances_below_in_progress_latest(tmp_path: Path) -> None:
    # The good pointer tracks the highest all-green build independently of
    # latest.json. Even when latest.json sits on a higher nightly version that never
    # went green, a lower nightly version finishing good must still advance the good pointer.
    good = tmp_path / "nightly-bkc" / "latest_good.json"
    latest = tmp_path / "nightly-bkc" / "latest.json"

    _run_bkc_build_good(tmp_path, "7.13.0a20260801", "20260810")
    assert good.readlink() == Path("7.13.0a20260801") / "20260810" / "status.json"

    # A higher nightly version is only in progress: it owns latest.json but not latest_good.
    _run_bkc_leaf(tmp_path, "10.0.1a20260701", "20260905")
    assert latest.readlink() == Path("10.0.1a20260701") / "20260905" / "status.json"
    assert good.readlink() == Path("7.13.0a20260801") / "20260810" / "status.json"

    # A middle nightly version finishes all-green: below latest.json but above the current
    # good target, so the good pointer advances while latest.json stays put.
    _run_bkc_build_good(tmp_path, "7.14.0a20260901", "20260910")
    assert latest.readlink() == Path("10.0.1a20260701") / "20260905" / "status.json"
    assert good.readlink() == Path("7.14.0a20260901") / "20260910" / "status.json"


def test_nightly_off_main_branch_raises(tmp_path: Path) -> None:
    run = _leaf_run()
    run.head_branch = "users/someone/feature"
    with pytest.raises(ValueError, match="must be built from 'main'"):
        tusj.update_status_json(_event(run), repo_dir=tmp_path, commit_and_push=False)


def test_bkc_off_release_branch_raises(tmp_path: Path) -> None:
    run = _bkc_leaf_run()
    run.head_branch = "main"
    with pytest.raises(ValueError, match="release/bkc/"):
        tusj.update_status_json(_event(run), repo_dir=tmp_path, commit_and_push=False)


def test_prerelease_off_disallowed_branch_raises(tmp_path: Path) -> None:
    run = _prerelease_leaf_run()
    run.head_branch = "release/bkc/therock-10.1-20260825"
    with pytest.raises(ValueError, match="release/therock-"):
        tusj.update_status_json(_event(run), repo_dir=tmp_path, commit_and_push=False)


def test_prerelease_off_main_branch_raises(tmp_path: Path) -> None:
    # main no longer produces prereleases; only release/therock-... does.
    run = _prerelease_leaf_run()
    run.head_branch = "main"
    with pytest.raises(ValueError, match="release/therock-"):
        tusj.update_status_json(_event(run), repo_dir=tmp_path, commit_and_push=False)


def test_prerelease_from_release_therock_branch_routes(tmp_path: Path) -> None:
    _establish_owner(tmp_path, release_type="prerelease", version=_PRERELEASE_VERSION)
    run = _prerelease_leaf_run()
    run.head_branch = "release/therock-7.14"
    out = tusj.update_status_json(_event(run), repo_dir=tmp_path, commit_and_push=False)
    assert out == tmp_path / "prerelease" / "7.14" / "7.14.0rc1" / "status.json"


def test_successive_leaves_merge_into_one_document(tmp_path: Path) -> None:
    _establish_owner(tmp_path)
    out = tusj.update_status_json(
        _event(_leaf_run()), repo_dir=tmp_path, commit_and_push=False
    )
    tusj.update_status_json(
        _event(_windows_leaf_run()), repo_dir=tmp_path, commit_and_push=False
    )
    doc = _load(out)
    # Both platform builds landed in the same release document (each capped
    # in_progress until its per-platform release orchestrator finalizes it).
    assert "linux" in doc.pipelines.rocm.build
    assert "windows" in doc.pipelines.rocm.build
    assert doc.summary.linux.rocm.build.status is Status.in_progress
    assert doc.summary.windows.rocm.build.status is Status.in_progress


# --- platform artifact URLs: gated by leaf acceptance, pinned to one run -----


def _s3_base(run_id: int) -> str:
    return f"https://therock-nightly-artifacts.s3.amazonaws.com/{run_id}-linux"


def _linux_build_with_urls(
    run_id: int,
    *,
    attempt: int = 1,
    conclusion: str = "success",
    parent_run_id: int | None = None,
) -> WorkflowRunRecord:
    run = _leaf_run()
    run.workflow_run_id = run_id
    run.run_attempt = attempt
    run.conclusion = conclusion
    run.trigger_workflow_run_id = parent_run_id
    base = _s3_base(run_id)
    run.tarball_url = f"{base}/tarballs/"
    run.wheels_url = f"{base}/python/"
    run.artifacts_url = f"{base}/index.html"
    return run


def _linux_native_rpm_with_urls(
    run_id: int, *, attempt: int = 1, parent_run_id: int | None = None
) -> WorkflowRunRecord:
    run = _run(
        path=".github/workflows/multi_arch_build_native_linux_packages.yml",
        platform="linux",
        pipeline_type="native_packages",
        pipeline_phase="rpm",
        architectures=["gfx942"],
    )
    run.workflow_run_id = run_id
    run.run_attempt = attempt
    run.trigger_workflow_run_id = parent_run_id
    run.rpm_urls = {"rpm": f"{_s3_base(run_id)}/rpm/"}
    return run


def test_urls_pin_to_build_run_and_clear_stale_on_supersede(tmp_path: Path) -> None:
    # Run A owns the document: its rocm build + native rpm form one URL block.
    _establish_owner(tmp_path, 100)
    tusj.update_status_json(
        _event(_linux_build_with_urls(100, parent_run_id=100)),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    tusj.update_status_json(
        _event(_linux_native_rpm_with_urls(100, parent_run_id=100)),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    urls = _load(_nightly_status_path(tmp_path)).summary.linux.urls
    assert "100-linux" in urls["artifacts"]
    assert "100-linux" in urls["rpm"]

    # Run B takes over ownership (a newer release run) and rebuilds. The takeover
    # resets A's detail, so the block is rebuilt from B alone; A's rpm URL (a run
    # B never produced) is gone rather than left dangling next to B's artifacts.
    _establish_owner(tmp_path, 200)
    tusj.update_status_json(
        _event(_linux_build_with_urls(200, parent_run_id=200)),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    urls = _load(_nightly_status_path(tmp_path)).summary.linux.urls
    assert "200-linux" in urls["artifacts"]
    assert "200-linux" in urls["wheels"]
    assert "200-linux" in urls["tarballs"]
    assert "rpm" not in urls


def test_stale_build_event_does_not_clobber_urls(tmp_path: Path) -> None:
    # Run B owns the document and the block.
    _establish_owner(tmp_path, 200)
    tusj.update_status_json(
        _event(_linux_build_with_urls(200, attempt=2, parent_run_id=200)),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    # A late event from the superseded run A belongs to a different owner, so the
    # strict gate rejects its leaf -- and it must not move the URLs either.
    tusj.update_status_json(
        _event(_linux_build_with_urls(100, attempt=1, parent_run_id=100)),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    urls = _load(_nightly_status_path(tmp_path)).summary.linux.urls
    assert "200-linux" in urls["artifacts"]


def test_native_urls_only_fill_for_the_owning_run(tmp_path: Path) -> None:
    # Build owned by run B; a native event from a different run A must not inject
    # its rpm URL (that would mix run ids across the block).
    _establish_owner(tmp_path, 200)
    tusj.update_status_json(
        _event(_linux_build_with_urls(200, parent_run_id=200)),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    tusj.update_status_json(
        _event(_linux_native_rpm_with_urls(100, parent_run_id=100)),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    assert "rpm" not in _load(_nightly_status_path(tmp_path)).summary.linux.urls

    # A native event from the owning run B does populate rpm.
    tusj.update_status_json(
        _event(_linux_native_rpm_with_urls(200, parent_run_id=200)),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    urls = _load(_nightly_status_path(tmp_path)).summary.linux.urls
    assert "200-linux" in urls["rpm"]


def test_dry_run_performs_no_git_operations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # commit_and_push=False must never shell out to git; make any call explode.
    def _boom(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("git must not be called in dry-run mode")

    monkeypatch.setattr(tusj, "_git", _boom)
    monkeypatch.setattr(tusj, "_commit_and_push", _boom)

    _establish_owner(tmp_path)
    out = tusj.update_status_json(
        _event(_leaf_run()), repo_dir=tmp_path, commit_and_push=False
    )
    assert out == _nightly_status_path(tmp_path)
    assert not (tmp_path / ".git").exists()


# --- push-race retry hardening ----------------------------------------------


def _completed(returncode: int, stderr: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(
        args=["git"], returncode=returncode, stdout="", stderr=stderr
    )


def _fake_git(push_result: subprocess.CompletedProcess):
    """A `_git` stand-in: `diff --cached` reports staged changes, `push` returns
    the supplied result, everything else succeeds."""

    def _run(args, cwd, check=True):
        if args[:2] == ["diff", "--cached"]:
            return _completed(1)  # 1 => there are staged changes
        if args[0] == "push":
            return push_result
        return _completed(0)

    return _run


def test_commit_and_push_done_on_clean_push(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tusj, "_git", _fake_git(_completed(0)))
    assert (
        tusj._commit_and_push(Path("/x"), [Path("/x/status.json")], "m")
        is tusj._PushOutcome.DONE
    )


def test_commit_and_push_retry_on_non_fast_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stderr = (
        "! [rejected]        main -> main (fetch first)\n"
        "error: failed to push some refs"
    )
    monkeypatch.setattr(tusj, "_git", _fake_git(_completed(1, stderr)))
    assert (
        tusj._commit_and_push(Path("/x"), [Path("/x/status.json")], "m")
        is tusj._PushOutcome.RETRY
    )


def test_commit_and_push_fatal_on_protected_branch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stderr = (
        "! [remote rejected] main -> main (protected branch hook declined)\n"
        "error: failed to push some refs"
    )
    monkeypatch.setattr(tusj, "_git", _fake_git(_completed(1, stderr)))
    assert (
        tusj._commit_and_push(Path("/x"), [Path("/x/status.json")], "m")
        is tusj._PushOutcome.FATAL
    )


def test_commit_and_push_noop_when_nothing_staged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _run(args, cwd, check=True):
        if args[:2] == ["diff", "--cached"]:
            return _completed(0)  # 0 => nothing staged
        if args[0] in ("commit", "push"):
            raise AssertionError(f"must not run git {args[0]} for a no-op")
        return _completed(0)

    monkeypatch.setattr(tusj, "_git", _run)
    assert (
        tusj._commit_and_push(Path("/x"), [Path("/x/status.json")], "m")
        is tusj._PushOutcome.DONE
    )


# Positive coverage is generated from the source list so a new marker added to
# `_RETRYABLE_GIT_STDERR` is tested for free. Each marker is embedded in a
# realistic line and upper-cased to also exercise the case-insensitive match.
@pytest.mark.parametrize("marker", tusj._RETRYABLE_GIT_STDERR)
def test_every_retryable_marker_is_classified_retryable(marker: str) -> None:
    assert tusj._git_stderr_is_retryable(f"error: {marker.upper()}")
    assert tusj._git_stderr_is_retryable(f"fatal: {marker.upper()}")


# Fatal strings are the complement of the retry list -- they cannot be derived
# from it, so they stay explicit. The bare "[remote rejected]" case guards that
# no ambiguous server-refusal marker leaked into `_RETRYABLE_GIT_STDERR`.
@pytest.mark.parametrize(
    "stderr",
    [
        "remote: Permission to repo denied",
        "fatal: Authentication failed",
        "protected branch hook declined",
        "! [remote rejected] main -> main (pre-receive hook declined)",
    ],
)
def test_git_stderr_fatal_classification(stderr: str) -> None:
    assert tusj._git_stderr_is_retryable(stderr) is False


def test_sync_to_upstream_false_on_fetch_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _run(args, cwd, check=True):
        if args[0] == "fetch":
            return _completed(1, "fatal: unable to access")
        raise AssertionError("reset must not run after a failed fetch")

    monkeypatch.setattr(tusj, "_git", _run)
    assert tusj._sync_to_upstream(Path("/x")) is False


def test_sync_to_upstream_true_on_success(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tusj, "_git", lambda args, cwd, check=True: _completed(0))
    assert tusj._sync_to_upstream(Path("/x")) is True


def test_max_wait_seconds_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUARTZ_STATUS_PUSH_MAX_WAIT_SEC", "120")
    assert tusj._max_wait_seconds() == 120.0


def test_max_wait_seconds_invalid_env_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QUARTZ_STATUS_PUSH_MAX_WAIT_SEC", "nonsense")
    assert tusj._max_wait_seconds() == tusj._DEFAULT_MAX_WAIT_SEC
    monkeypatch.setenv("QUARTZ_STATUS_PUSH_MAX_WAIT_SEC", "-3")
    assert tusj._max_wait_seconds() == tusj._DEFAULT_MAX_WAIT_SEC


# --- deadline-based retry -----------------------------------------------------


def test_update_status_json_retries_until_deadline_then_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A push that always loses the race must keep retrying until the
    # wall-clock deadline elapses (not a fixed attempt count), then raise.
    monkeypatch.setattr(tusj, "INITIAL_JITTER_SEC", 0.0)
    monkeypatch.setattr(tusj, "BACKOFF_BASE_SEC", 0.0)
    monkeypatch.setattr(tusj, "BACKOFF_CAP_SEC", 0.0)
    monkeypatch.setattr(tusj, "_max_wait_seconds", lambda: 0.05)
    monkeypatch.setattr(tusj, "_clear_stale_git_locks", lambda repo_dir: None)
    monkeypatch.setattr(tusj, "_sync_to_upstream", lambda repo_dir: True)
    monkeypatch.setattr(
        tusj, "_commit_and_push", lambda *a, **k: tusj._PushOutcome.RETRY
    )

    _establish_owner(tmp_path)
    with pytest.raises(RuntimeError, match="deadline exceeded"):
        tusj.update_status_json(
            _event(_leaf_run()), repo_dir=tmp_path, commit_and_push=True
        )


def test_update_status_json_succeeds_after_transient_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tusj, "INITIAL_JITTER_SEC", 0.0)
    monkeypatch.setattr(tusj, "BACKOFF_BASE_SEC", 0.0)
    monkeypatch.setattr(tusj, "BACKOFF_CAP_SEC", 0.0)
    monkeypatch.setattr(tusj, "_clear_stale_git_locks", lambda repo_dir: None)
    monkeypatch.setattr(tusj, "_sync_to_upstream", lambda repo_dir: True)

    outcomes = iter(
        [tusj._PushOutcome.RETRY, tusj._PushOutcome.RETRY, tusj._PushOutcome.DONE]
    )
    monkeypatch.setattr(tusj, "_commit_and_push", lambda *a, **k: next(outcomes))

    _establish_owner(tmp_path)
    out = tusj.update_status_json(
        _event(_leaf_run()), repo_dir=tmp_path, commit_and_push=True
    )
    assert out == _nightly_status_path(tmp_path)


@pytest.mark.parametrize(
    "leaf",
    [_leaf_run, lambda: _version_less_test_run("nightly", "main")],
    ids=["versioned", "version_less"],
)
def test_leaf_finds_owner_document_pushed_after_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, leaf
) -> None:
    # The owner's document lands upstream after this receiver checked out the
    # repo. The leaf lookup must run on the synced tree, not on the stale
    # checkout, or the event is dropped for good.
    monkeypatch.setattr(tusj, "INITIAL_JITTER_SEC", 0.0)
    monkeypatch.setattr(tusj, "_clear_stale_git_locks", lambda repo_dir: None)

    def _sync(repo_dir: Path) -> bool:
        _establish_owner(repo_dir)
        return True

    monkeypatch.setattr(tusj, "_sync_to_upstream", _sync)
    monkeypatch.setattr(
        tusj, "_commit_and_push", lambda *a, **k: tusj._PushOutcome.DONE
    )

    # The stale checkout has no document; only the sync brings it in.
    assert not _nightly_status_path(tmp_path).exists()
    out = tusj.update_status_json(
        _event(leaf()), repo_dir=tmp_path, commit_and_push=True
    )
    assert out == _nightly_status_path(tmp_path)


def test_leaf_without_document_after_sync_is_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Still no owner document on the synced tree: skip without committing.
    monkeypatch.setattr(tusj, "INITIAL_JITTER_SEC", 0.0)
    monkeypatch.setattr(tusj, "_clear_stale_git_locks", lambda repo_dir: None)
    monkeypatch.setattr(tusj, "_sync_to_upstream", lambda repo_dir: True)

    def _no_commit(*a, **k):
        raise AssertionError("must not commit when no document exists")

    monkeypatch.setattr(tusj, "_commit_and_push", _no_commit)

    out = tusj.update_status_json(
        _event(_version_less_test_run("nightly", "main")),
        repo_dir=tmp_path,
        commit_and_push=True,
    )
    assert out is None


# --- stale .git lock recovery -----------------------------------------------


def test_commit_and_push_retry_on_index_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    # A stale-lock wedge surfaces on `git add`; it must classify as RETRY (the
    # next attempt clears the lock) rather than raising out of the loop.
    stderr = (
        "fatal: Unable to create '/w/.git/index.lock': File exists.\n"
        "Another git process seems to be running in this repository"
    )

    def _run(args, cwd, check=True):
        if args[0] == "add":
            return _completed(128, stderr)
        raise AssertionError(f"must not run git {args[0]} after a failed add")

    monkeypatch.setattr(tusj, "_git", _run)
    assert (
        tusj._commit_and_push(Path("/w"), [Path("/w/status.json")], "m")
        is tusj._PushOutcome.RETRY
    )


def test_clear_stale_git_locks_removes_old_but_keeps_fresh(tmp_path: Path) -> None:
    git_dir = tmp_path / ".git"
    (git_dir / "refs" / "heads").mkdir(parents=True)

    stale_index = git_dir / "index.lock"
    stale_index.write_text("")
    stale_ref = git_dir / "refs" / "heads" / "main.lock"
    stale_ref.write_text("")
    old = time.time() - 10 * 60  # 10 minutes ago
    os.utime(stale_index, (old, old))
    os.utime(stale_ref, (old, old))

    fresh = git_dir / "shallow.lock"
    fresh.write_text("")  # just created -> recent

    tusj._clear_stale_git_locks(tmp_path)

    assert not stale_index.exists(), "stale index.lock should be removed"
    assert not stale_ref.exists(), "stale ref lock should be removed"
    assert fresh.exists(), "a recent lock must be left in place"


def test_clear_stale_git_locks_noop_without_git_dir(tmp_path: Path) -> None:
    # No `.git` directory: must be a safe no-op, not an error.
    tusj._clear_stale_git_locks(tmp_path)


# --- two overlapping same-date runs (run-recency arbitration) ----------------
#
# Two release runs on the same nightly date share one status.json (the path is
# keyed by date, not run id) and share each per-arch leaf slot. Arbitration
# keeps the document consistent to the newest run: RunLeaf.should_replace
# prefers the larger `run_id` (GitHub ids increase monotonically, so the larger
# id is the later run), falling back to `run_attempt` + the don't-downgrade
# terminal guard only within a single run. The orchestrator finalize applies the
# same rule at the document level via `trigger_workflow_run_id`.
#
# Deriving the effective owner run id itself is classify()'s job now (see
# DeriveEffectiveOwnerRunIdTest in therock_classify_test.py); by the time a
# WorkflowRunRecord reaches update_status_json, trigger_workflow_run_id is
# already the resolved owner, so this test data sets it directly.


def _linux_build(
    run_id: int,
    *,
    attempt: int = 1,
    conclusion: str = "success",
    parent_run_id: int | None = None,
) -> WorkflowRunRecord:
    """A rocm/build linux leaf for one run. `conclusion=""` => in_progress."""
    run = _leaf_run()
    run.workflow_run_id = run_id
    run.run_attempt = attempt
    run.conclusion = conclusion
    run.trigger_workflow_run_id = parent_run_id
    return run


def _linux_build_leaf(repo_dir: Path):
    return _load(_nightly_status_path(repo_dir)).pipelines.rocm.build["linux"]


def test_newer_run_takes_over_slot_after_ownership_change(tmp_path: Path) -> None:
    # Older run (100) owns the document and finishes the build. A newer run (200)
    # then takes over ownership (a re-dispatched release), which resets the
    # previous run's detail; run 200's own in_progress build is all that remains,
    # so the document tracks the run that is actually current.
    _establish_owner(tmp_path, 100)
    tusj.update_status_json(
        _event(_linux_build(100, conclusion="success", parent_run_id=100)),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    _establish_owner(tmp_path, 200)
    tusj.update_status_json(
        _event(_linux_build(200, conclusion="", parent_run_id=200)),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    leaf = _linux_build_leaf(tmp_path)
    assert leaf.run_id == 200
    assert leaf.status is Status.in_progress


def test_stale_older_run_never_overwrites_newer(tmp_path: Path) -> None:
    # Newer run (200) owns the document and finishes first. A late build event
    # from the superseded run (100) belongs to a different owner, so the strict
    # gate rejects it -- the newer run keeps the slot regardless of arrival order.
    _establish_owner(tmp_path, 200)
    tusj.update_status_json(
        _event(_linux_build(200, conclusion="success", parent_run_id=200)),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    tusj.update_status_json(
        _event(_linux_build(100, conclusion="success", parent_run_id=100)),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    assert _linux_build_leaf(tmp_path).run_id == 200


def test_out_of_order_completed_then_started_keeps_terminal(tmp_path: Path) -> None:
    # Same run, reordered delivery: the completed event lands before the started
    # one. The stray in_progress must not downgrade the finished leaf. Build
    # leaves are always capped in_progress (#113), so this end-to-end
    # do-not-downgrade guard rides on a terminal-capable test leaf.
    _establish_owner(tmp_path)
    tusj.update_status_json(
        _event(_leaf_run()), repo_dir=tmp_path, commit_and_push=False
    )
    done = _run(
        path=".github/workflows/test_artifacts.yml",
        platform="linux",
        pipeline_type="rocm",
        pipeline_phase="test",
        architectures=["gfx942"],
    )
    started = _run(
        path=".github/workflows/test_artifacts.yml",
        platform="linux",
        pipeline_type="rocm",
        pipeline_phase="test",
        architectures=["gfx942"],
    )
    started.status = "in_progress"
    started.conclusion = None

    tusj.update_status_json(_event(done), repo_dir=tmp_path, commit_and_push=False)
    tusj.update_status_json(_event(started), repo_dir=tmp_path, commit_and_push=False)

    leaf = _load(_nightly_status_path(tmp_path)).pipelines.rocm.test["linux"]["gfx942"]
    assert leaf.status is Status.success
    assert leaf.completed_at is not None


def test_higher_attempt_supersedes_even_when_in_progress(tmp_path: Path) -> None:
    # A re-run (attempt 2) of the same run supersedes the finished attempt 1 even
    # though the re-run is only in_progress: a higher attempt always wins.
    _establish_owner(tmp_path, 100)
    tusj.update_status_json(
        _event(_linux_build(100, attempt=1, conclusion="success", parent_run_id=100)),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    tusj.update_status_json(
        _event(_linux_build(100, attempt=2, conclusion="", parent_run_id=100)),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    leaf = _linux_build_leaf(tmp_path)
    assert leaf.run_attempt == 2
    assert leaf.status is Status.in_progress


def test_newer_orchestrator_finalize_records_owning_run(tmp_path: Path) -> None:
    # The top-level orchestrator's completed event stamps the document and
    # records its run id as the owner in trigger_workflow_run_id.
    run = _orchestrator_run()
    run.workflow_run_id = 29079513704
    out = tusj.update_status_json(_event(run), repo_dir=tmp_path, commit_and_push=False)
    doc = _load(out)
    assert doc.trigger_workflow_run_id == 29079513704
    assert doc.completed_at is not None


def test_superseded_orchestrator_finalize_is_ignored(tmp_path: Path) -> None:
    # The newer orchestrator (larger id) finalizes as success and owns the doc.
    newer = _orchestrator_run()
    newer.workflow_run_id = 29079513704
    tusj.update_status_json(_event(newer), repo_dir=tmp_path, commit_and_push=False)

    # The older orchestrator (smaller id) completes later as a failure. It is a
    # superseded run, so its conclusion must not stomp the newer success.
    older = _orchestrator_run()
    older.workflow_run_id = 29079225784
    older.conclusion = "failure"
    tusj.update_status_json(_event(older), repo_dir=tmp_path, commit_and_push=False)

    doc = _load(_nightly_status_path(tmp_path))
    assert doc.trigger_workflow_run_id == 29079513704
    assert doc.orchestrator_conclusion is Status.success
    assert doc.summary.overall_status is Status.success


def test_newer_orchestrator_owner_resets_previous_run_leaves(tmp_path: Path) -> None:
    older = _orchestrator_run()
    older.workflow_run_id = 100
    tusj.update_status_json(
        _event(older, event_type="workflow_run_in_progress"),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    tusj.update_status_json(
        _event(_linux_build(101, parent_run_id=100)),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    assert _linux_build_leaf(tmp_path).run_id == 101

    newer = _orchestrator_run()
    newer.workflow_run_id = 200
    tusj.update_status_json(
        _event(newer, event_type="workflow_run_in_progress"),
        repo_dir=tmp_path,
        commit_and_push=False,
    )

    doc = _load(_nightly_status_path(tmp_path))
    assert doc.trigger_workflow_run_id == 200
    assert "linux" not in doc.pipelines.rocm.build
    assert doc.summary.overall_status is Status.in_progress


def test_newer_orchestrator_owner_refreshes_created_at(tmp_path: Path) -> None:
    # `created_at` is sticky (set once), but a supersede must re-point it at the
    # new owner run so it agrees with `build_date`; otherwise the document shows
    # two different runs across its two date fields.
    older = _orchestrator_run()
    older.workflow_run_id = 100
    older.created_at = datetime(2026, 6, 19, 15, 8, tzinfo=timezone.utc)
    tusj.update_status_json(
        _event(older, event_type="workflow_run_in_progress"),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    assert _load(_nightly_status_path(tmp_path)).created_at == "2026-06-19T15:08:00Z"

    newer = _orchestrator_run()
    newer.workflow_run_id = 200
    newer.created_at = datetime(2026, 6, 20, 15, 8, tzinfo=timezone.utc)
    tusj.update_status_json(
        _event(newer, event_type="workflow_run_in_progress"),
        repo_dir=tmp_path,
        commit_and_push=False,
    )

    doc = _load(_nightly_status_path(tmp_path))
    assert doc.created_at == "2026-06-20T15:08:00Z"
    assert doc.build_date == "20260620"


def test_superseded_parent_leaf_is_ignored_even_with_newer_child_id(
    tmp_path: Path,
) -> None:
    owner = _orchestrator_run()
    owner.workflow_run_id = 200
    tusj.update_status_json(
        _event(owner, event_type="workflow_run_in_progress"),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    tusj.update_status_json(
        _event(_linux_build(201, parent_run_id=200)),
        repo_dir=tmp_path,
        commit_and_push=False,
    )

    stale = _linux_build(300, conclusion="failure", parent_run_id=100)
    tusj.update_status_json(_event(stale), repo_dir=tmp_path, commit_and_push=False)

    leaf = _linux_build_leaf(tmp_path)
    assert leaf.run_id == 201
    assert leaf.status is Status.in_progress


def test_newer_parent_leaf_never_takes_over_owner(
    tmp_path: Path,
) -> None:
    # A leaf from a different (even newer) run must never promote itself to owner
    # -- only the owner-writer path (orchestrator start / setup) may change
    # ownership. This is the core of the strict gate: without it an asan run's
    # leaves, whose run id is higher, would hijack the normal release document.
    owner = _orchestrator_run()
    owner.workflow_run_id = 100
    tusj.update_status_json(
        _event(owner, event_type="workflow_run_in_progress"),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    tusj.update_status_json(
        _event(_linux_build(101, parent_run_id=100)),
        repo_dir=tmp_path,
        commit_and_push=False,
    )

    newer_leaf = _windows_leaf_run()
    newer_leaf.workflow_run_id = 202
    newer_leaf.trigger_workflow_run_id = 200
    newer_leaf.conclusion = "failure"
    tusj.update_status_json(
        _event(newer_leaf), repo_dir=tmp_path, commit_and_push=False
    )

    doc = _load(_nightly_status_path(tmp_path))
    # Owner unchanged; the owner's linux leaf stays; the foreign leaf is dropped.
    assert doc.trigger_workflow_run_id == 100
    assert doc.pipelines.rocm.build["linux"].run_id == 101
    assert "windows" not in doc.pipelines.rocm.build


# --- issues #65/#108: release and ASAN documents stay isolated ---------------
#
# An asan release is a second, later run (higher run id) that shares the release
# version and nightly date. Each setup anchors its own document, and each leaf is
# routed by build_variant and admitted only to the matching owner.


def test_setup_release_run_anchors_owner_and_admits_leaf(tmp_path: Path) -> None:
    # A normal setup_multi_arch.yml run executes via workflow_call, so its run id
    # is the top-level orchestrator's. It records ownership before any leaf, so a
    # leaf that names it as parent is admitted.
    tusj.update_status_json(
        _event(_setup_run(500)), repo_dir=tmp_path, commit_and_push=False
    )
    doc = _load(_nightly_status_path(tmp_path))
    assert doc.trigger_workflow_run_id == 500

    leaf = _leaf_run()
    leaf.trigger_workflow_run_id = 500
    tusj.update_status_json(_event(leaf), repo_dir=tmp_path, commit_and_push=False)
    doc = _load(_nightly_status_path(tmp_path))
    # The leaf was admitted (it landed under the owner's build tree); it stays
    # capped in_progress until the release orchestrator finalizes it.
    assert "linux" in doc.pipelines.rocm.build
    assert doc.summary.linux.rocm.build.status is Status.in_progress


def _assert_no_nightly_documents(repo_dir: Path) -> None:
    nightly_date_dir = repo_dir / "nightly" / _NIGHTLY_DATE
    assert not nightly_date_dir.exists() or not any(nightly_date_dir.iterdir())


# Setup has no untracked fallback: an empty variant means no `quartz_tracking_id`.
@pytest.mark.parametrize(
    "build_variant", ["asan", "host-asan", "host-asan-debug", "tsan", ""]
)
def test_setup_unsupported_variant_does_not_create_document(
    tmp_path: Path, build_variant: str
) -> None:
    out = tusj.update_status_json(
        _event(_setup_run(600, build_variant=build_variant)),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    assert out is None
    _assert_no_nightly_documents(tmp_path)


def test_leaf_with_unsupported_variant_is_rejected(tmp_path: Path) -> None:
    _establish_owner(tmp_path, 500)
    leaf = _leaf_run()
    leaf.trigger_workflow_run_id = 500
    leaf.classification.build_variant = "tsan"
    out = tusj.update_status_json(
        _event(leaf), repo_dir=tmp_path, commit_and_push=False
    )
    assert out is None
    assert not (tmp_path / "nightly" / _NIGHTLY_DATE / "status_tsan.json").exists()
    assert "linux" not in _load(_nightly_status_path(tmp_path)).pipelines.rocm.build


@pytest.mark.usefixtures("asan_enabled")
def test_setup_asan_run_anchors_its_own_document(tmp_path: Path) -> None:
    out = tusj.update_status_json(
        _event(_setup_run(600, build_variant="asan-debug")),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    assert out == _nightly_asan_status_path(tmp_path)
    assert not _nightly_status_path(tmp_path).exists()
    doc = _load(out)
    assert doc.trigger_workflow_run_id == 600
    assert doc.build_variant == "asan-debug"


@pytest.mark.usefixtures("asan_enabled")
def test_asan_orchestrator_finalizes_asan_debug_document(tmp_path: Path) -> None:
    setup = _setup_run(600, build_variant="asan-debug")
    tusj.update_status_json(_event(setup), repo_dir=tmp_path, commit_and_push=False)

    orchestrator = _orchestrator_run(".github/workflows/multi_arch_release_asan.yml")
    orchestrator.workflow_run_id = 600
    orchestrator.classification.build_variant = "asan-debug"
    out = tusj.update_status_json(
        _event(orchestrator), repo_dir=tmp_path, commit_and_push=False
    )
    assert out == _nightly_asan_status_path(tmp_path)
    assert not _nightly_status_path(tmp_path).exists()
    doc = _load(out)
    assert doc.completed_at == "2026-06-19T15:18:00Z"
    assert doc.build_variant == "asan-debug"


def _scheduled_asan_release(event: str, run_id: int = 600) -> WorkflowRunRecord:
    """TheRock's `multi_arch_release_asan.yml` from rockrel's schedule, as it
    reports itself.

    Same shape as `multi_arch_release.yml`: rockrel's schedule passes
    `release_type: nightly`, so it is declared in `toJSON(inputs)`, and no
    `build_variant` input exists. On completion the version arrives through
    `toJSON(needs)`, from setup's `rocm_package_version` output, and carries the
    ASAN marker.
    """
    raw: dict[str, object] = {
        "id": run_id,
        "run_attempt": 1,
        "event": "schedule",
        "path": ".github/workflows/multi_arch_release_asan.yml",
        "status": "completed" if event == "workflow_run_completed" else "in_progress",
        "conclusion": "success" if event == "workflow_run_completed" else None,
        "head_branch": "main",
        "created_at": "2026-06-19T15:08:00Z",
        "run_started_at": "2026-06-19T15:08:00Z",
        "updated_at": "2026-06-19T15:18:00Z",
        "inputs": {"release_type": "nightly"},
    }
    if event == "workflow_run_completed":
        raw["captured_outputs"] = {
            "setup": {
                "result": "success",
                "outputs": {"rocm_package_version": f"{_RELEASE_VERSION}+asan"},
            }
        }
    run = WorkflowRunRecord.from_dict(raw)
    classify(run, "ROCm/rockrel")
    return run


def test_scheduled_asan_release_is_a_nightly_asan_debug_build() -> None:
    run = _scheduled_asan_release("workflow_run_completed")
    assert run.release_type == "nightly"
    assert run.classification.build_variant == "asan-debug"
    assert run.classification.release_version == _RELEASE_VERSION
    assert run.classification.version_marker == "+asan"
    assert run.trigger_workflow_run_id == 600


@pytest.mark.usefixtures("asan_enabled")
def test_scheduled_asan_release_finalizes_asan_debug_document(
    tmp_path: Path,
) -> None:
    setup = _setup_run(
        600, build_variant="asan-debug", version=f"{_RELEASE_VERSION}+asan"
    )
    setup.classification.release_version = _RELEASE_VERSION
    setup.classification.version_marker = "+asan"
    tusj.update_status_json(_event(setup), repo_dir=tmp_path, commit_and_push=False)
    # The started report carries no version yet, so only setup anchors the owner.
    started = tusj.update_status_json(
        _event(
            _scheduled_asan_release("workflow_run_in_progress"),
            event_type="workflow_run_in_progress",
        ),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    assert started is None

    out = tusj.update_status_json(
        _event(_scheduled_asan_release("workflow_run_completed")),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    assert out == _nightly_asan_status_path(tmp_path)
    assert not _nightly_status_path(tmp_path).exists()
    doc = _load(out)
    assert doc.completed_at is not None
    assert doc.build_variant == "asan-debug"
    assert doc.rocm_version == f"{_RELEASE_VERSION}+asan"
    assert doc.trigger_workflow_run_id == 600


@pytest.mark.usefixtures("asan_enabled")
def test_asan_leaf_cannot_pollute_normally_owned_document(tmp_path: Path) -> None:
    # Core #65 regression: the normal setup run (500) owns the document. The asan
    # release runs later as run 600; its test leaves name 600 as their parent.
    # The strict gate drops them, so asan results never enter the normal document.
    tusj.update_status_json(
        _event(_setup_run(500)), repo_dir=tmp_path, commit_and_push=False
    )

    asan_leaf = _run(
        path=".github/workflows/test_artifacts.yml",
        platform="linux",
        pipeline_type="rocm",
        pipeline_phase="test",
        architectures=["gfx942"],
    )
    asan_leaf.workflow_run_id = 601
    asan_leaf.trigger_workflow_run_id = 600
    asan_leaf.classification.build_variant = "asan-debug"
    tusj.update_status_json(_event(asan_leaf), repo_dir=tmp_path, commit_and_push=False)

    doc = _load(_nightly_status_path(tmp_path))
    assert doc.trigger_workflow_run_id == 500
    assert doc.summary.linux.rocm.test.success == 0


@pytest.mark.usefixtures("asan_enabled")
def test_release_and_asan_documents_coexist_and_finalize_independently(
    tmp_path: Path,
) -> None:
    tusj.update_status_json(
        _event(_setup_run(500)), repo_dir=tmp_path, commit_and_push=False
    )
    tusj.update_status_json(
        _event(_setup_run(600, build_variant="asan-debug")),
        repo_dir=tmp_path,
        commit_and_push=False,
    )

    release_leaf = _leaf_run()
    release_leaf.workflow_run_id = 501
    release_leaf.trigger_workflow_run_id = 500
    tusj.update_status_json(
        _event(release_leaf), repo_dir=tmp_path, commit_and_push=False
    )

    asan_leaf = _leaf_run()
    asan_leaf.workflow_run_id = 601
    asan_leaf.trigger_workflow_run_id = 600
    asan_leaf.classification.build_variant = "asan-debug"
    tusj.update_status_json(_event(asan_leaf), repo_dir=tmp_path, commit_and_push=False)

    asan_orchestrator = _orchestrator_run(
        ".github/workflows/multi_arch_release_asan.yml"
    )
    asan_orchestrator.workflow_run_id = 600
    asan_orchestrator.classification.build_variant = "asan-debug"
    out = tusj.update_status_json(
        _event(asan_orchestrator), repo_dir=tmp_path, commit_and_push=False
    )

    assert out == _nightly_asan_status_path(tmp_path)
    release_doc = _load(_nightly_status_path(tmp_path))
    asan_doc = _load(_nightly_asan_status_path(tmp_path))
    assert release_doc.completed_at is None
    assert release_doc.trigger_workflow_run_id == 500
    assert release_doc.build_variant == "release"
    assert release_doc.pipelines.rocm.build["linux"].run_id == 501
    assert asan_doc.completed_at == "2026-06-19T15:18:00Z"
    assert asan_doc.trigger_workflow_run_id == 600
    assert asan_doc.build_variant == "asan-debug"
    assert asan_doc.pipelines.rocm.build["linux"].run_id == 601


# --- variant isolation through classify() ------------------------------------
#
# Every event here is a raw producer payload run through `from_dict` and
# `classify()`, so the document it lands in is decided by the shipped
# `derive_build_variant` / `derive_effective_owner_run_id`, never by
# classification fields assigned in the test.


def _raw_run(
    run_id: int,
    path: str,
    inputs: dict[str, object],
    *,
    head_branch: str = "main",
    captured_outputs: dict[str, dict[str, object]] | None = None,
) -> dict[str, object]:
    raw: dict[str, object] = {
        "id": run_id,
        "run_attempt": 1,
        "event": "workflow_dispatch",
        "path": path,
        "status": "completed",
        "conclusion": "success",
        "head_branch": head_branch,
        "created_at": "2026-06-19T15:08:00Z",
        "run_started_at": "2026-06-19T15:08:00Z",
        "updated_at": "2026-06-19T15:18:00Z",
        "inputs": inputs,
    }
    if captured_outputs is not None:
        raw["captured_outputs"] = captured_outputs
    return raw


def _classified(raw: dict[str, object]) -> WorkflowRunRecord:
    run = WorkflowRunRecord.from_dict(raw)
    classify(run, "ROCm/rockrel")
    return run


@dataclass(frozen=True)
class _ReleaseRun:
    """One top-level release run (`owner`) and the events its producers send.

    `tracking_id` is what the orchestrator stamps on every workflow it triggers;
    setup and the per-platform release share the orchestrator's run id
    (`workflow_call`), while the build and PyTorch leaves are dispatched runs
    with their own ids.
    """

    owner: int
    build_variant: str
    version: str
    release_type: str = "nightly"
    head_branch: str = "main"
    tracking_id: str = ""

    @property
    def orchestrator_path(self) -> str:
        if self.build_variant == "asan-debug":
            return ".github/workflows/multi_arch_release_asan.yml"
        return ".github/workflows/multi_arch_release.yml"

    def _tracking_id(self) -> str:
        return (
            self.tracking_id or f"{self.owner};{self.release_type};{self.build_variant}"
        )

    def setup(self) -> WorkflowRunRecord:
        return _classified(
            _raw_run(
                self.owner,
                ".github/workflows/setup_multi_arch.yml",
                {
                    "build_variant": self.build_variant,
                    "quartz_tracking_id": self._tracking_id(),
                    "release_type": self.release_type,
                    "build_pytorch": True,
                    "build_jax": False,
                },
                head_branch=self.head_branch,
                captured_outputs={
                    "setup": {
                        "result": "success",
                        "outputs": {"rocm_package_version": self.version},
                    }
                },
            )
        )

    def build_leaf(self) -> WorkflowRunRecord:
        return _classified(
            _raw_run(
                self.owner + 1,
                ".github/workflows/multi_arch_build_portable_linux.yml",
                {
                    "release_type": self.release_type,
                    "rocm_version": self.version,
                    "amdgpu_families": "gfx942",
                    "quartz_tracking_id": self._tracking_id(),
                },
                head_branch=self.head_branch,
            )
        )

    def pytorch_leaf(self) -> WorkflowRunRecord:
        return _classified(
            _raw_run(
                self.owner + 2,
                ".github/workflows/multi_arch_release_linux_pytorch_wheels.yml",
                {
                    "release_type": self.release_type,
                    "rocm_version": self.version,
                    "amdgpu_families": "gfx942",
                    "quartz_tracking_id": self._tracking_id(),
                },
                head_branch=self.head_branch,
            )
        )

    def linux_release(self) -> WorkflowRunRecord:
        return _classified(
            _raw_run(
                self.owner,
                ".github/workflows/multi_arch_release_linux.yml",
                {
                    "release_type": self.release_type,
                    "rocm_package_version": self.version,
                    "quartz_tracking_id": self._tracking_id(),
                },
                head_branch=self.head_branch,
                captured_outputs=_release_captured_outputs(),
            )
        )

    def orchestrator(
        self, inputs: dict[str, object] | None = None
    ) -> WorkflowRunRecord:
        return _classified(
            _raw_run(
                self.owner,
                self.orchestrator_path,
                {"release_type": self.release_type, **(inputs or {})},
                head_branch=self.head_branch,
                captured_outputs={
                    "setup": {
                        "result": "success",
                        "outputs": {"rocm_package_version": self.version},
                    }
                },
            )
        )

    def progress_events(self) -> list[WorkflowRunRecord]:
        return [
            self.setup(),
            self.build_leaf(),
            self.pytorch_leaf(),
            self.linux_release(),
        ]


_RELEASE_RUN = _ReleaseRun(500, "release", _RELEASE_VERSION)
_ASAN_RUN = _ReleaseRun(600, "asan-debug", f"{_RELEASE_VERSION}+asan")


def _deliver(repo_dir: Path, runs: list[WorkflowRunRecord]) -> list[Path | None]:
    return [
        tusj.update_status_json(_event(run), repo_dir=repo_dir, commit_and_push=False)
        for run in runs
    ]


def _assert_owned_and_finalized(doc: StatusDocument, release: _ReleaseRun) -> None:
    assert doc.trigger_workflow_run_id == release.owner
    assert doc.build_variant == release.build_variant
    assert doc.rocm_version == release.version
    assert doc.completed_at == "2026-06-19T15:18:00Z"
    assert doc.summary.overall_status is Status.success
    assert doc.pipelines.rocm.build["linux"].run_id == release.owner + 1
    assert doc.pipelines.pytorch.build["linux"].run_id == release.owner + 2


def test_classified_events_route_by_tracking_id_variant() -> None:
    for release in (_RELEASE_RUN, _ASAN_RUN):
        events = [*release.progress_events(), release.orchestrator()]
        assert {run.classification.build_variant for run in events} == {
            release.build_variant
        }
        assert {run.trigger_workflow_run_id for run in events} == {release.owner}


@pytest.mark.usefixtures("asan_enabled")
def test_nightly_variants_own_and_finalize_independently(tmp_path: Path) -> None:
    release_path = _nightly_status_path(tmp_path)
    asan_path = _nightly_asan_status_path(tmp_path)
    nightly_root = tmp_path / "nightly"

    assert set(_deliver(tmp_path, _ASAN_RUN.progress_events())) == {asan_path}
    asan_snapshot = asan_path.read_bytes()
    asan_latest = (nightly_root / "latest_asan-debug.json").readlink()

    release_events = [*_RELEASE_RUN.progress_events(), _RELEASE_RUN.orchestrator()]
    assert set(_deliver(tmp_path, release_events)) == {release_path}
    assert asan_path.read_bytes() == asan_snapshot
    assert (nightly_root / "latest_asan-debug.json").readlink() == asan_latest
    assert not (nightly_root / "latest_good_asan-debug.json").exists()
    release_snapshot = release_path.read_bytes()

    assert _deliver(tmp_path, [_ASAN_RUN.orchestrator()]) == [asan_path]
    assert release_path.read_bytes() == release_snapshot

    _assert_owned_and_finalized(_load(release_path), _RELEASE_RUN)
    _assert_owned_and_finalized(_load(asan_path), _ASAN_RUN)
    release_target = Path(_NIGHTLY_DATE) / "status.json"
    asan_target = Path(_NIGHTLY_DATE) / "status_asan-debug.json"
    assert (nightly_root / "latest.json").readlink() == release_target
    assert (nightly_root / "latest_good.json").readlink() == release_target
    assert (nightly_root / "latest_asan-debug.json").readlink() == asan_target
    assert (nightly_root / "latest_good_asan-debug.json").readlink() == asan_target


def test_asan_documents_are_not_produced(tmp_path: Path) -> None:
    asan_events = [*_ASAN_RUN.progress_events(), _ASAN_RUN.orchestrator()]
    assert _deliver(tmp_path, asan_events) == [None] * len(asan_events)
    release_events = [*_RELEASE_RUN.progress_events(), _RELEASE_RUN.orchestrator()]
    assert set(_deliver(tmp_path, release_events)) == {_nightly_status_path(tmp_path)}

    _assert_owned_and_finalized(_load(_nightly_status_path(tmp_path)), _RELEASE_RUN)
    nightly_root = tmp_path / "nightly"
    assert sorted(p.name for p in nightly_root.iterdir()) == [
        _NIGHTLY_DATE,
        "latest.json",
        "latest_good.json",
    ]
    assert not _nightly_asan_status_path(tmp_path).exists()


@pytest.mark.usefixtures("asan_enabled")
def test_bkc_variants_keep_version_and_top_level_pointers_apart(
    tmp_path: Path,
) -> None:
    release = _ReleaseRun(
        500,
        "release",
        _BKC_VERSION,
        release_type="nightly-bkc",
        head_branch=_BKC_BRANCH,
    )
    asan = _ReleaseRun(
        600,
        "asan-debug",
        f"{_BKC_VERSION}.asan",
        release_type="nightly-bkc",
        head_branch=_BKC_BRANCH,
    )
    bkc_root = tmp_path / "nightly-bkc"
    version_root = bkc_root / _BKC_NIGHTLY_VERSION
    release_path = version_root / _BKC_DATE / "status.json"
    asan_path = version_root / _BKC_DATE / "status_asan-debug.json"

    assert set(
        _deliver(tmp_path, [*release.progress_events(), release.orchestrator()])
    ) == {release_path}
    assert not asan_path.exists()
    assert not (bkc_root / "latest_asan-debug.json").exists()
    release_snapshot = release_path.read_bytes()

    assert set(_deliver(tmp_path, [*asan.progress_events(), asan.orchestrator()])) == {
        asan_path
    }
    assert release_path.read_bytes() == release_snapshot

    _assert_owned_and_finalized(_load(release_path), release)
    _assert_owned_and_finalized(_load(asan_path), asan)
    release_target = Path(_BKC_DATE) / "status.json"
    asan_target = Path(_BKC_DATE) / "status_asan-debug.json"
    assert (version_root / "latest.json").readlink() == release_target
    assert (version_root / "latest_good.json").readlink() == release_target
    assert (version_root / "latest_asan-debug.json").readlink() == asan_target
    assert (version_root / "latest_good_asan-debug.json").readlink() == asan_target
    top_release = Path(_BKC_NIGHTLY_VERSION) / release_target
    top_asan = Path(_BKC_NIGHTLY_VERSION) / asan_target
    assert (bkc_root / "latest.json").readlink() == top_release
    assert (bkc_root / "latest_good.json").readlink() == top_release
    assert (bkc_root / "latest_asan-debug.json").readlink() == top_asan
    assert (bkc_root / "latest_good_asan-debug.json").readlink() == top_asan


def test_untracked_variant_events_create_no_document(tmp_path: Path) -> None:
    # "asan" is a known TheRock variant, but no status document tracks it.
    untracked = _ReleaseRun(700, "asan", f"{_RELEASE_VERSION}+asan")
    events = [
        *untracked.progress_events(),
        _ASAN_RUN.orchestrator(inputs={"build_variant": "asan"}),
    ]
    assert {run.classification.build_variant for run in events} == {"asan"}
    assert _deliver(tmp_path, events) == [None] * len(events)
    assert not (tmp_path / "nightly").exists()


def test_two_field_tracking_id_release_populates_its_document(tmp_path: Path) -> None:
    # TODO: drop with 2-field `quartz_tracking_id` support.
    two_field = _ReleaseRun(500, "release", _RELEASE_VERSION, tracking_id="500;nightly")
    events = [*two_field.progress_events(), two_field.orchestrator()]
    assert {run.classification.build_variant for run in events} == {"release"}
    assert set(_deliver(tmp_path, events)) == {_nightly_status_path(tmp_path)}

    _assert_owned_and_finalized(_load(_nightly_status_path(tmp_path)), two_field)
    assert not _nightly_asan_status_path(tmp_path).exists()


# --- orchestrator re-run: ownership is (run_id, run_attempt) -----------------
#
# A GitHub re-run keeps the run id but bumps run_attempt, so ownership is the
# pair and not the id alone. Attempt 2 re-opens attempt 1's finalized document
# while keeping the passing leaves (partial re-runs only re-report failed ones),
# and a late attempt-1 completion is rejected rather than overwriting attempt 2.


def test_rerun_higher_attempt_reopens_finalized_document(tmp_path: Path) -> None:
    # Attempt 1 finalizes the release as failure. The orchestrator is then
    # re-run: attempt 2's in_progress (same run id, higher attempt) must re-open
    # the document -- drop completed_at and recap overall_status to in_progress
    # -- yet keep the passing leaves, since a partial re-run never re-reports them.
    orch1 = _orchestrator_run()
    orch1.workflow_run_id = 100
    orch1.run_attempt = 1
    orch1.conclusion = "failure"
    tusj.update_status_json(
        _event(orch1, event_type="workflow_run_in_progress"),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    tusj.update_status_json(
        _event(_linux_build(101, parent_run_id=100)),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    tusj.update_status_json(_event(orch1), repo_dir=tmp_path, commit_and_push=False)

    finalized = _load(_nightly_status_path(tmp_path))
    assert finalized.completed_at is not None
    assert finalized.trigger_run_attempt == 1
    assert finalized.orchestrator_conclusion is Status.failure
    assert finalized.summary.overall_status is Status.failure

    orch2 = _orchestrator_run()
    orch2.workflow_run_id = 100
    orch2.run_attempt = 2
    tusj.update_status_json(
        _event(orch2, event_type="workflow_run_in_progress"),
        repo_dir=tmp_path,
        commit_and_push=False,
    )

    doc = _load(_nightly_status_path(tmp_path))
    assert doc.trigger_workflow_run_id == 100
    assert doc.trigger_run_attempt == 2
    # Re-opened: no longer finalized, back to in_progress...
    assert doc.completed_at is None
    assert doc.orchestrator_conclusion is None
    assert doc.summary.overall_status is Status.in_progress
    # ... but the build leaf from attempt 1 survives (partial re-run keeps it);
    # it stays capped in_progress (finalized only by the release orchestrator).
    assert _linux_build_leaf(tmp_path).run_id == 101
    assert _linux_build_leaf(tmp_path).status is Status.in_progress


def test_stale_lower_attempt_completion_does_not_overwrite_newer(
    tmp_path: Path,
) -> None:
    # Attempt 2 is running (in_progress) after a re-run. A delayed attempt-1
    # completion then arrives. It is a superseded attempt, so its finalize must
    # be rejected -- the document must not be stamped completed by attempt 1.
    orch2 = _orchestrator_run()
    orch2.workflow_run_id = 100
    orch2.run_attempt = 2
    tusj.update_status_json(
        _event(orch2, event_type="workflow_run_in_progress"),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    assert _load(_nightly_status_path(tmp_path)).trigger_run_attempt == 2

    stale = _orchestrator_run()
    stale.workflow_run_id = 100
    stale.run_attempt = 1
    stale.conclusion = "failure"
    tusj.update_status_json(_event(stale), repo_dir=tmp_path, commit_and_push=False)

    doc = _load(_nightly_status_path(tmp_path))
    assert doc.trigger_run_attempt == 2
    assert doc.completed_at is None
    assert doc.orchestrator_conclusion is None
    assert doc.summary.overall_status is Status.in_progress


# --- variant derivation (pytorch/jax py x torch/jax) -------------------------
#
# Builds fan the matrix axis out across jobs named `Build | py X | torch Y`, so
# each cell becomes one variant. Tests run a single (py, ref) per dispatch and
# name their jobs by arch, so the cell is read from the dispatch inputs instead.
# jax uses the `jax_version` axis key. Non-matrixed pipelines (rocm) get no variants.


def _job(
    name: str,
    *,
    conclusion: str | None = "success",
    started: str | None = "09:00",
    completed: str | None = "11:00",
) -> WorkflowJobRecord:
    def _dt(hm: str | None) -> datetime | None:
        if hm is None:
            return None
        h, m = (int(x) for x in hm.split(":"))
        return datetime(2026, 6, 19, h, m, tzinfo=timezone.utc)

    return WorkflowJobRecord(
        job_id=0,
        name=name,
        status="completed" if conclusion else "in_progress",
        conclusion=conclusion,
        created_at=_dt(started),
        started_at=_dt(started),
        completed_at=_dt(completed) if conclusion else None,
        runner_name="",
        labels=[],
        steps=[],
        summary="",
        metrics={},
    )


def _variant_run(
    *,
    pipeline_type: str,
    pipeline_phase: str,
    jobs: list[WorkflowJobRecord] | None = None,
    inputs: dict | None = None,
    run_id: int = 100,
    run_attempt: int = 1,
    conclusion: str | None = "success",
    architectures: list[str] | None = None,
    path: str = ".github/workflows/x.yml",
) -> WorkflowRunRecord:
    run = _run(
        path=path,
        platform="linux",
        pipeline_type=pipeline_type,
        pipeline_phase=pipeline_phase,
        architectures=architectures or [],
    )
    run.workflow_run_id = run_id
    run.run_attempt = run_attempt
    run.conclusion = conclusion
    run.status = "completed" if conclusion else "in_progress"
    run.jobs = jobs or []
    run.inputs = inputs or {}
    return run


def test_pytorch_build_variants_from_matrix_job_names() -> None:
    run = _variant_run(
        pipeline_type="pytorch",
        pipeline_phase="build",
        run_id=555,
        jobs=[
            _job("Build | py 3.10 | torch release/2.10"),
            _job("Build | py 3.12 | torch release/2.10"),
        ],
    )
    variants = tusj._derive_variants(run)
    assert [v.matrix for v in variants] == [
        {"py": "3.10", "torch": "release/2.10"},
        {"py": "3.12", "torch": "release/2.10"},
    ]
    assert all(v.run_id == 555 and v.status is Status.success for v in variants)


def test_build_leaf_excludes_nested_test_subjobs() -> None:
    # A reusable-workflow build run's job list carries both the cell's build
    # sub-job and its nested per-arch test sub-jobs. The build leaf must reflect
    # the build sub-job alone: an in-progress (or failed) nested test job belongs
    # to the test leaf and must not drag the build cell's status or completion
    # (the #82 regression, where the build leaf absorbed test cells).
    run = _variant_run(
        pipeline_type="pytorch",
        pipeline_phase="build",
        jobs=[
            _job("Build | py 3.12 | torch release/2.10 / build_pytorch_wheels"),
            _job(
                "Build | py 3.12 | torch release/2.10 / Test | gfx942",
                conclusion=None,
                completed=None,
            ),
        ],
    )
    variants = tusj._derive_variants(run)
    assert len(variants) == 1
    assert variants[0].matrix == {"py": "3.12", "torch": "release/2.10"}
    assert variants[0].status is Status.success
    assert variants[0].completed_at is not None


def test_jax_build_variants_use_jax_version_axis() -> None:
    run = _variant_run(
        pipeline_type="jax",
        pipeline_phase="build",
        jobs=[_job("Build | py 3.12 | jax rocm-jaxlib-v0.9.1")],
    )
    variants = tusj._derive_variants(run)
    assert variants[0].matrix == {"py": "3.12", "jax_version": "0.9.1"}


def test_pytorch_test_variant_read_from_inputs_when_jobs_lack_axis() -> None:
    run = _variant_run(
        pipeline_type="pytorch",
        pipeline_phase="test",
        architectures=["gfx942"],
        run_id=900,
        jobs=[_job("Test PyTorch Full | gfx94X-dcgpu")],
        inputs={"python_version": "3.12", "pytorch_git_ref": "release/2.10"},
    )
    variants = tusj._derive_variants(run)
    assert len(variants) == 1
    assert variants[0].matrix == {"py": "3.12", "torch": "release/2.10"}
    assert variants[0].run_id == 900


def test_jax_test_variant_reads_jax_ref_input() -> None:
    # Only the full `jax_ref` input is present (no explicit `jax_version`); it is
    # read and stripped to the bare version for the axis.
    run = _variant_run(
        pipeline_type="jax",
        pipeline_phase="test",
        inputs={"python_version": "3.11", "jax_ref": "rocm-jaxlib-v0.9.1"},
        jobs=[_job("Test JAX | gfx942")],
    )
    variants = tusj._derive_variants(run)
    assert variants[0].matrix == {"py": "3.11", "jax_version": "0.9.1"}


def test_jax_test_variant_prefers_explicit_jax_version_input() -> None:
    # When TheRock supplies both, the bare `jax_version` input wins over `jax_ref`.
    run = _variant_run(
        pipeline_type="jax",
        pipeline_phase="test",
        inputs={
            "python_version": "3.11",
            "jax_ref": "rocm-jaxlib-v0.9.1",
            "jax_version": "0.9.1",
        },
        jobs=[_job("Test JAX | gfx942")],
    )
    variants = tusj._derive_variants(run)
    assert variants[0].matrix == {"py": "3.11", "jax_version": "0.9.1"}


def test_jax_ref_prefixed_and_bare_spellings_collapse_to_one_cell() -> None:
    # The two spellings of one jax cell -- the build job's git-ref tail
    # ("jax rocm-jaxlib-v0.11.0") and the bare-version form the release
    # orchestrator / test dispatch inputs use ("0.11.0") -- must land on a single
    # (py, version) key. Before normalization each spelling keyed its own variant,
    # doubling every jax build and test count.
    from_job = tusj._derive_variants(
        _variant_run(
            pipeline_type="jax",
            pipeline_phase="build",
            jobs=[_job("Build | py 3.12 | jax rocm-jaxlib-v0.11.0")],
        )
    )
    from_input = tusj._derive_variants(
        _variant_run(
            pipeline_type="jax",
            pipeline_phase="test",
            inputs={"python_version": "3.12", "jax_ref": "0.11.0"},
            jobs=[_job("Test JAX | gfx942")],
        )
    )
    assert from_job[0].matrix == {"py": "3.12", "jax_version": "0.11.0"}
    assert from_input[0].matrix == {"py": "3.12", "jax_version": "0.11.0"}
    assert from_job[0].key() == from_input[0].key()

    merged = tusj.merge_matrix_test_leaf(
        tusj.RunLeaf(status=Status.in_progress, variants=from_job),
        tusj.RunLeaf(status=Status.success, variants=from_input),
    )
    assert len(merged.variants) == 1


def test_rocm_run_has_no_variants() -> None:
    run = _variant_run(
        pipeline_type="rocm", pipeline_phase="build", jobs=[_job("Build ROCm")]
    )
    assert tusj._derive_variants(run) is None


def test_test_run_without_axis_inputs_has_no_variants() -> None:
    run = _variant_run(
        pipeline_type="pytorch",
        pipeline_phase="test",
        inputs={},
        jobs=[_job("Test PyTorch Full | gfx94X-dcgpu")],
    )
    assert tusj._derive_variants(run) is None


def test_build_variants_merge_across_runs_into_platform_leaf() -> None:
    # Each (py, torch) cell is its own run; the platform build leaf aggregates
    # them, carrying only a rolled-up status plus the per-run variants.
    doc = StatusDocument()
    for rid, py in ((801, "3.10"), (802, "3.12")):
        run = _variant_run(
            pipeline_type="pytorch",
            pipeline_phase="build",
            run_id=rid,
            jobs=[_job(f"Build | py {py} | torch release/2.10")],
        )
        assert doc.upsert_leaf("linux", "", "pytorch", "build", tusj._create_leaf(run))

    build = doc.pipelines.pytorch.build["linux"]
    assert {v.run_id for v in build.variants} == {801, 802}
    assert {v.matrix["py"] for v in build.variants} == {"3.10", "3.12"}
    assert build.status is Status.success


def test_test_leaf_carries_its_own_run_state_and_variant() -> None:
    doc = StatusDocument()
    run = _variant_run(
        pipeline_type="pytorch",
        pipeline_phase="test",
        architectures=["gfx942"],
        run_id=900,
        inputs={"python_version": "3.12", "pytorch_git_ref": "release/2.10"},
        jobs=[_job("Test PyTorch Full | gfx94X-dcgpu")],
    )
    assert doc.upsert_leaf("linux", "gfx942", "pytorch", "test", tusj._create_leaf(run))

    leaf = doc.pipelines.pytorch.test["linux"]["gfx942"]
    assert leaf.run_id == 900
    assert leaf.variants is not None and len(leaf.variants) == 1
    assert leaf.variants[0].matrix == {"py": "3.12", "torch": "release/2.10"}


def test_completed_fanout_build_refreshes_same_run_test_leaves() -> None:
    # The delegated wheel release run reports one shared run id. Earlier payloads
    # can project its job snapshot into per-arch test leaves while a matrix cell
    # is still running; the final completed build-phase payload must retire those
    # same-run test leaves even though it is classified as build.
    doc = StatusDocument()
    stale_test = _variant_run(
        pipeline_type="pytorch",
        pipeline_phase="test",
        architectures=["gfx110X-all"],
        run_id=901,
        conclusion=None,
        jobs=[
            _job("Build | py 3.12 | torch release/2.10 / Build"),
            _job(
                "Build | py 3.12 | torch release/2.10 / Test | gfx110X-all",
                conclusion=None,
                completed=None,
            ),
        ],
    )
    doc.upsert_leaf(
        "linux", "gfx110X-all", "pytorch", "test", tusj._create_leaf(stale_test)
    )

    completed_build = _variant_run(
        pipeline_type="pytorch",
        pipeline_phase="build",
        run_id=901,
        jobs=[
            _job("Build | py 3.12 | torch release/2.10 / Build"),
            _job("Build | py 3.12 | torch release/2.10 / Test | gfx110X-all"),
        ],
    )
    # Deliberately mismatched vs. the linux leaf above: this proves the match
    # is keyed on (run_id, run_attempt) alone, not platform. That's safe in
    # practice -- GitHub's run_id is unique per repository across every
    # workflow/platform, so a real linux and windows run can never collide on
    # one -- but it's an isolation technique, not a model of real data; don't
    # read it as "a windows run can update a linux leaf" in production.
    completed_build.classification.platform = "windows"
    tusj._merge_run_into_document(
        doc, completed_build, tusj._create_leaf(completed_build)
    )

    leaf = doc.pipelines.pytorch.test["linux"]["gfx110X-all"]
    assert leaf.status is Status.success
    assert leaf.completed_at == "2026-06-19T15:18:00Z"
    assert leaf.variants is not None
    assert leaf.variants[0].status is Status.success


def test_completed_fanout_build_does_not_leak_status_across_architectures() -> None:
    # Two GPUs are tested under the *same* (py, torch) build cell. The
    # matrix-cell key parsed from job names carries no arch, so refreshing
    # same-run test leaves must not broadcast one architecture's outcome onto
    # another's: gfx1101 failing must not drag down gfx942's passing leaf.
    doc = StatusDocument()
    for arch in ("gfx942", "gfx1101"):
        stale_test = _variant_run(
            pipeline_type="pytorch",
            pipeline_phase="test",
            architectures=[arch],
            run_id=901,
            conclusion=None,
            jobs=[
                _job("Build | py 3.12 | torch release/2.10 / Build"),
                _job(
                    f"Build | py 3.12 | torch release/2.10 / Test | {arch}",
                    conclusion=None,
                    completed=None,
                ),
            ],
        )
        doc.upsert_leaf("linux", arch, "pytorch", "test", tusj._create_leaf(stale_test))

    completed_build = _variant_run(
        pipeline_type="pytorch",
        pipeline_phase="build",
        run_id=901,
        conclusion="failure",
        jobs=[
            _job("Build | py 3.12 | torch release/2.10 / Build"),
            _job("Build | py 3.12 | torch release/2.10 / Test | gfx942"),
            _job(
                "Build | py 3.12 | torch release/2.10 / Test | gfx1101",
                conclusion="failure",
            ),
        ],
    )
    tusj._merge_run_into_document(
        doc, completed_build, tusj._create_leaf(completed_build)
    )

    assert doc.pipelines.pytorch.test["linux"]["gfx942"].status is Status.success
    assert doc.pipelines.pytorch.test["linux"]["gfx1101"].status is Status.failure


def test_multi_arch_test_event_does_not_leak_or_alias_across_architectures() -> None:
    # Distinct from the fanout-build case above (a *build* run whose nested
    # test jobs get refreshed into already-existing per-arch test leaves):
    # this pins _merge_run_into_document's own multi_arch branch, for a
    # single *test*-phase event that itself reports more than one
    # architecture in cls.architectures. No dispatcher today fans a single
    # test-phase run across several different GPUs (each test run reports
    # exactly one arch), but nothing prevents one from doing so in the
    # future -- if it did, the two architectures' leaves must be genuinely
    # independent objects, not aliases sharing one leaf/variants list.
    run = _variant_run(
        pipeline_type="pytorch",
        pipeline_phase="test",
        architectures=["gfx942", "gfx1101"],
        run_id=904,
        conclusion="failure",
        jobs=[
            _job("py 3.12 | torch release/2.10 / Test | gfx942"),
            _job(
                "py 3.12 | torch release/2.10 / Test | gfx1101",
                conclusion="failure",
            ),
        ],
    )
    doc = StatusDocument()
    tusj._merge_run_into_document(doc, run, tusj._create_leaf(run))

    gfx942 = doc.pipelines.pytorch.test["linux"]["gfx942"]
    gfx1101 = doc.pipelines.pytorch.test["linux"]["gfx1101"]
    assert gfx942.status is Status.success
    assert gfx1101.status is Status.failure
    assert gfx942 is not gfx1101
    assert gfx942.variants is not gfx1101.variants


def test_fanout_projection_uses_variant_rollup_not_raw_run_conclusion() -> None:
    # The build run's own top-level GitHub conclusion is not necessarily the
    # worst-of its matrix cells (e.g. a cell whose nested test job failed does
    # not always flip the run's own conclusion). A projected test leaf must
    # take the worst-of its own variants, not the raw run conclusion.
    doc = StatusDocument()
    stale_test = _variant_run(
        pipeline_type="pytorch",
        pipeline_phase="test",
        architectures=["gfx110X-all"],
        run_id=902,
        conclusion=None,
        jobs=[
            _job("Build | py 3.12 | torch release/2.10 / Build"),
            _job(
                "Build | py 3.12 | torch release/2.10 / Test | gfx110X-all",
                conclusion=None,
                completed=None,
            ),
        ],
    )
    doc.upsert_leaf(
        "linux", "gfx110X-all", "pytorch", "test", tusj._create_leaf(stale_test)
    )

    # The run's own conclusion reports success even though its nested test
    # job for this cell failed.
    completed_build = _variant_run(
        pipeline_type="pytorch",
        pipeline_phase="build",
        run_id=902,
        conclusion="success",
        jobs=[
            _job("Build | py 3.12 | torch release/2.10 / Build"),
            _job(
                "Build | py 3.12 | torch release/2.10 / Test | gfx110X-all",
                conclusion="failure",
            ),
        ],
    )
    completed_build.classification.platform = "windows"
    tusj._merge_run_into_document(
        doc, completed_build, tusj._create_leaf(completed_build)
    )

    leaf = doc.pipelines.pytorch.test["linux"]["gfx110X-all"]
    assert leaf.status is Status.failure
    assert leaf.variants is not None
    assert leaf.variants[0].status is Status.failure


def test_fanout_projection_folds_raw_run_conclusion_into_rollup() -> None:
    # The inverse of the case above: every reported cell looks clean, but the
    # run itself was cancelled (e.g. a cell whose job never even started, so
    # it never shows up in `variants` at all). The projected test leaf must
    # still surface that cancellation rather than reporting the variants'
    # all-success rollup verbatim.
    doc = StatusDocument()
    stale_test = _variant_run(
        pipeline_type="pytorch",
        pipeline_phase="test",
        architectures=["gfx110X-all"],
        run_id=903,
        conclusion=None,
        jobs=[
            _job(
                "Build | py 3.12 | torch release/2.10 / Test | gfx110X-all",
                conclusion=None,
                completed=None,
            ),
        ],
    )
    doc.upsert_leaf(
        "linux", "gfx110X-all", "pytorch", "test", tusj._create_leaf(stale_test)
    )

    # Same platform as the stale leaf above: this test is about the
    # cancellation-folding logic, not about the (run_id, run_attempt)-only
    # matching (already covered by
    # test_completed_fanout_build_refreshes_same_run_test_leaves), so it
    # doesn't need a platform mismatch to make its point.
    # The py 3.12 build sub-job succeeded (a test job for that cell only exists
    # because its build did): the run-level "cancelled" comes from some *other*
    # cell that never started, not from this cell's build.
    cancelled_build = _variant_run(
        pipeline_type="pytorch",
        pipeline_phase="build",
        run_id=903,
        conclusion="cancelled",
        jobs=[
            _job(
                "Build | py 3.12 | torch release/2.10 / Build",
                conclusion="success",
            ),
            _job(
                "Build | py 3.12 | torch release/2.10 / Test | gfx110X-all",
                conclusion="success",
            ),
        ],
    )
    tusj._merge_run_into_document(
        doc, cancelled_build, tusj._create_leaf(cancelled_build)
    )

    leaf = doc.pipelines.pytorch.test["linux"]["gfx110X-all"]
    assert leaf.status is Status.cancelled

    # The build leaf keeps its own success: the cancelled run conclusion folds
    # into the test rollup (above), but must not drag down a build cell whose
    # build sub-job succeeded (#82).
    build_leaf = doc.pipelines.pytorch.build["linux"]
    assert build_leaf.status is Status.success
    assert build_leaf.variants is not None
    assert {v.matrix.get("py") for v in build_leaf.variants} == {"3.12"}
    assert build_leaf.variants[0].status is Status.success


def test_build_leaf_own_tail_ref_wins_and_test_only_cell_excluded() -> None:
    # A calling orchestrator (e.g. rockrel) wraps TheRock's own build job in a
    # differently-cased ancestor segment carrying a looser ref:
    #   "Release | py 3.12 | JAX 0.11.0 / Build | py 3.12 | jax rocm-jaxlib-v0.11.0"
    # The build job's own tail (lowercase, full ref) must win over that ancestor.
    # A py 3.13 cell that expands into a nested test sub-job ONLY (no build job of
    # its own) is a test cell, not a build cell: it borrows the uppercase ancestor
    # ref and must be excluded from the build leaf entirely -- the #82 regression,
    # where that phantom cell doubled the build leaf and let its cancelled test
    # flip the build status.
    run = _variant_run(
        pipeline_type="jax",
        pipeline_phase="build",
        jobs=[
            _job(
                "build_jax_wheels / Release | py 3.12 | JAX 0.11.0 / "
                "Build | py 3.12 | jax rocm-jaxlib-v0.11.0"
            ),
            _job(
                "build_jax_wheels / Release | py 3.13 | JAX 0.11.0 / "
                "Test | gfx94X-dcgpu | linux-gfx942-1gpu-ccs-csp-ossci-rocm / "
                "Test JAX | gfx94X-dcgpu",
                conclusion="cancelled",
            ),
        ],
    )
    variants = tusj._derive_variants(run)
    by_py = {v.matrix["py"]: v for v in variants}
    assert set(by_py) == {"3.12"}
    assert by_py["3.12"].matrix["jax_version"] == "0.11.0"
    assert by_py["3.12"].status is Status.success


def test_jax_rockrel_build_leaf_not_flipped_by_cancelled_test() -> None:
    # The #82 shape end-to-end: a rockrel-orchestrated jax build run whose nested
    # test sub-job was cancelled. The test job borrows the uppercase ancestor ref
    # ("JAX 0.10.2" -> "0.10.2") while the build job's own tail carries the full
    # ref ("rocm-jaxlib-v0.10.2"); before the fix those landed as two cells and
    # the cancelled test flipped the build. The build leaf must now stay success
    # and carry exactly one cell.
    doc = StatusDocument()
    run = _variant_run(
        pipeline_type="jax",
        pipeline_phase="build",
        run_id=930,
        conclusion="success",
        jobs=[
            _job(
                "build_jax_wheels / Release | py 3.12 | JAX 0.10.2 / "
                "Build | py 3.12 | jax rocm-jaxlib-v0.10.2"
            ),
            _job(
                "build_jax_wheels / Release | py 3.12 | JAX 0.10.2 / "
                "Test | gfx94X-dcgpu | linux-gfx942-1gpu / Test JAX | gfx94X-dcgpu",
                conclusion="cancelled",
            ),
        ],
    )
    tusj._merge_run_into_document(doc, run, tusj._create_leaf(run))

    build_leaf = doc.pipelines.jax.build["linux"]
    assert build_leaf.status is Status.success
    assert len(build_leaf.variants) == 1
    assert build_leaf.variants[0].matrix == {
        "py": "3.12",
        "jax_version": "0.10.2",
    }


def test_pytorch_framework_labelled_test_subjob_excluded_from_build() -> None:
    # A pytorch test sub-job names its framework -- "Test PyTorch | <arch>" --
    # so the build/test split must recognize the labelled form as readily as the
    # bare one. A failed test cell belongs to the test leaf and must leave its
    # cell's build status untouched.
    run = _variant_run(
        pipeline_type="pytorch",
        pipeline_phase="build",
        jobs=[
            _job(
                "release / Build | py 3.11 | torch release/2.12 / "
                "Build | py 3.11 | torch release/2.12"
            ),
            _job(
                "release / Build | py 3.11 | torch release/2.12 / "
                "Test PyTorch | gfx1151",
                conclusion="failure",
            ),
        ],
    )
    variants = tusj._derive_variants(run)
    assert len(variants) == 1
    assert variants[0].matrix == {"py": "3.11", "torch": "release/2.12"}
    assert variants[0].status is Status.success


def test_pytorch_configure_tests_job_is_not_a_test_subjob() -> None:
    # The split keys on a whole "Test" word, not any occurrence of it: each cell
    # runs a build-side "Configure PyTorch Tests | <plan>" job whose status
    # belongs to the build leaf, so it stays on the build side despite its name
    # containing "Tests |".
    assert not tusj._is_test_subjob("Configure PyTorch Tests | standard")
    assert not tusj._is_test_subjob("Configure PyTorch Tests | none")
    assert tusj._is_test_subjob("Test PyTorch | gfx1151")
    assert tusj._is_test_subjob("Test | gfx942")
    # The arch read is the job's own, never the runner label beside it.
    assert tusj._TEST_ARCH_JOB_RE.findall(
        "Test PyTorch | gfx94X-dcgpu | linux-gfx942-1gpu-ossci-rocm"
    ) == ["gfx94X-dcgpu"]


def test_pytorch_build_leaf_not_flipped_by_failed_framework_labelled_test() -> None:
    # One pytorch build run in which a single cell (py 3.11) is the only one
    # whose tests ran, and those tests failed; every other cell skipped its tests.
    # The failure belongs to the test half, so every build cell reads success and
    # so does the build leaf.
    doc = StatusDocument()
    jobs = [
        _job(
            "release / Build | py 3.11 | torch release/2.12 / "
            "Build | py 3.11 | torch release/2.12"
        ),
        _job(
            "release / Build | py 3.11 | torch release/2.12 / "
            "Configure PyTorch Tests | standard"
        ),
        _job(
            "release / Build | py 3.11 | torch release/2.12 / "
            "Test PyTorch | gfx94X-dcgpu",
            conclusion="failure",
        ),
        _job(
            "release / Build | py 3.12 | torch release/2.12 / "
            "Build | py 3.12 | torch release/2.12"
        ),
        _job(
            "release / Build | py 3.12 | torch release/2.12 / "
            "Configure PyTorch Tests | none"
        ),
    ]
    run = _variant_run(
        pipeline_type="pytorch",
        pipeline_phase="build",
        run_id=1111,
        conclusion="failure",
        jobs=jobs,
    )
    tusj._merge_run_into_document(doc, run, tusj._create_leaf(run))

    build_leaf = doc.pipelines.pytorch.build["linux"]
    assert {
        (v.matrix["py"], v.matrix["torch"]): v.status for v in build_leaf.variants
    } == {
        ("3.11", "release/2.12"): Status.success,
        ("3.12", "release/2.12"): Status.success,
    }
    assert build_leaf.status is Status.success

    # The failure is not dropped on the floor: the same split routes it to the
    # test half, scoped to the arch it actually ran on, which is what reaches the
    # test leaf once that arch's own notify creates it.
    test_variants = tusj._variants_from_jobs(
        run, "torch", arch="gfx94X-dcgpu", phase="test"
    )
    assert [(v.matrix, v.status) for v in test_variants] == [
        ({"py": "3.11", "torch": "release/2.12"}, Status.failure)
    ]


def test_test_snapshot_finalizes_same_run_build_leaf() -> None:
    # Shared-run topology: a pytorch/jax build workflow calls its test workflow
    # via workflow_call, so the reusable test's own notify carries the whole
    # parent run's job list -- the finished build sub-jobs included. The build
    # leaf can be stuck in_progress (its finalizing notify not yet fired) when a
    # test-phase notify arrives mid-run with the build sub-job already terminal.
    # That test snapshot must finalize the same-run build leaf early.
    doc = StatusDocument()

    building = _variant_run(
        pipeline_type="pytorch",
        pipeline_phase="build",
        run_id=910,
        conclusion=None,
        jobs=[
            _job(
                "Build | py 3.12 | torch release/2.10 / Build",
                conclusion=None,
                completed=None,
            ),
        ],
    )
    tusj._merge_run_into_document(doc, building, tusj._create_leaf(building))
    assert doc.pipelines.pytorch.build["linux"].status is Status.in_progress

    # The nested test workflow (same run id) reports: the build sub-job has now
    # finished, plus its own still-running test job.
    test_run = _variant_run(
        pipeline_type="pytorch",
        pipeline_phase="test",
        architectures=["gfx942"],
        run_id=910,
        conclusion=None,
        jobs=[
            _job("Build | py 3.12 | torch release/2.10 / Build"),
            _job(
                "Build | py 3.12 | torch release/2.10 / Test | gfx942",
                conclusion=None,
                completed=None,
            ),
        ],
    )
    tusj._merge_run_into_document(doc, test_run, tusj._create_leaf(test_run))

    build_leaf = doc.pipelines.pytorch.build["linux"]
    assert build_leaf.status is Status.success
    assert build_leaf.completed_at is not None
    assert len(build_leaf.variants) == 1
    assert build_leaf.variants[0].matrix == {"py": "3.12", "torch": "release/2.10"}
    # The test snapshot's still-running test job must not appear in the build
    # leaf; the test leaf tracks it instead.
    assert doc.pipelines.pytorch.test["linux"]["gfx942"].status is Status.in_progress

    # Finalizing the build leaf early must not mark the pipeline done: the
    # rollup still shows the build as success but pytorch -- and the run
    # overall -- stays in_progress while the test cell runs.
    assert doc.summary.linux.pytorch.build.status is Status.success
    assert doc.summary.linux.pytorch.test.in_progress == 1
    assert doc.summary.overall_status is Status.in_progress


def test_standalone_test_run_does_not_touch_build_leaf() -> None:
    # A standalone test dispatch (test_pytorch_wheels_full.yml) has its OWN run
    # id, distinct from the build run's. Its snapshot must never rewrite the real
    # build run's leaf -- the mirror is guarded to the shared-run id.
    doc = StatusDocument()
    build = _variant_run(
        pipeline_type="pytorch",
        pipeline_phase="build",
        run_id=920,
        jobs=[_job("Build | py 3.12 | torch release/2.10 / Build")],
    )
    tusj._merge_run_into_document(doc, build, tusj._create_leaf(build))
    assert doc.pipelines.pytorch.build["linux"].status is Status.success

    standalone_test = _variant_run(
        pipeline_type="pytorch",
        pipeline_phase="test",
        architectures=["gfx942"],
        run_id=921,
        conclusion="failure",
        jobs=[
            _job(
                "Build | py 3.12 | torch release/2.10 / Test | gfx942",
                conclusion="failure",
            ),
        ],
    )
    tusj._merge_run_into_document(
        doc, standalone_test, tusj._create_leaf(standalone_test)
    )

    after = doc.pipelines.pytorch.build["linux"]
    assert after.status is Status.success
    assert len(after.variants) == 1
    assert after.variants[0].run_id == 920
    assert after.variants[0].status is Status.success


def test_skip_workflow_names_are_all_disregarded(tmp_path: Path) -> None:
    # Guards the generic `_SKIP_WORKFLOW_NAMES` mechanism itself, not just the
    # one workflow it was introduced for: whatever is in the set must be
    # disregarded outright, with nothing written to status.json.
    for name in tusj._SKIP_WORKFLOW_NAMES:
        run = _run(
            path=name,
            platform="linux",
            pipeline_type="rocm",
            pipeline_phase="test",
            architectures=["gfx1151"],
        )
        out = tusj.update_status_json(
            _event(run), repo_dir=tmp_path, commit_and_push=False
        )
        assert out is None, f"{name!r} was not disregarded"
    assert not any(tmp_path.rglob("status.json"))


@pytest.mark.parametrize(
    ("workflow", "platform", "pipeline_type", "pipeline_phase"),
    [
        ("test_multi_arch_linux_xla.yml", "linux", "xla", "test"),
        (
            "multi_arch_build_native_windows_packages.yml",
            "windows",
            "native_packages",
            "msi",
        ),
    ],
)
def test_completion_without_status_json_slot_leaves_document_unchanged(
    tmp_path: Path,
    workflow: str,
    platform: str,
    pipeline_type: str,
    pipeline_phase: str,
) -> None:
    # These classify to a slot status.json does not have (`xla`,
    # `native_packages.msi`). A tracked run reaching an existing, owned document
    # must be skipped before `upsert_leaf` (which would fail on the missing slot)
    # and must leave the document unchanged.
    _establish_owner(tmp_path)
    status_path = _nightly_status_path(tmp_path)
    before = status_path.read_text(encoding="utf-8")
    run = _run(
        path=f".github/workflows/{workflow}",
        platform=platform,
        pipeline_type=pipeline_type,
        pipeline_phase=pipeline_phase,
        architectures=["gfx950"],
    )
    out = tusj.update_status_json(_event(run), repo_dir=tmp_path, commit_and_push=False)
    assert out is None
    assert status_path.read_text(encoding="utf-8") == before


def test_wsl_test_completion_leaves_document_unchanged(tmp_path: Path) -> None:
    # `upsert_leaf` would accept a `wsl` platform key (`TestPhase` is a free-form
    # dict), so this checks the explicit guard that keeps it out of the document
    # until the schema adds a `wsl` slot.
    _establish_owner(tmp_path)
    status_path = _nightly_status_path(tmp_path)
    before = status_path.read_text(encoding="utf-8")
    run = _run(
        path=".github/workflows/test_artifacts.yml",
        platform="wsl",
        pipeline_type="rocm",
        pipeline_phase="test",
        architectures=["gfx110X-all"],
    )
    out = tusj.update_status_json(_event(run), repo_dir=tmp_path, commit_and_push=False)
    assert out is None
    assert status_path.read_text(encoding="utf-8") == before


def _test_component_run(
    *,
    job_name: str,
    conclusion: str | None = "success",
    run_id: int = 200,
) -> WorkflowRunRecord:
    """A `test_component.yml` completion for one ROCm component."""
    run = _run(
        path="test_component.yml",
        platform="linux",
        pipeline_type="rocm",
        pipeline_phase="test",
        architectures=["gfx1151"],
    )
    run.workflow_run_id = run_id
    run.conclusion = conclusion
    run.inputs = {"component": json.dumps({"job_name": job_name, "total_shards": 3})}
    return run


def test_test_component_completion_is_skipped(tmp_path: Path) -> None:
    # test_component.yml is registered in WORKFLOW_SPECS solely so
    # classification doesn't raise; its per-component completions must be
    # disregarded entirely (component-level granularity is not yet decided),
    # not written anywhere.
    out = tusj.update_status_json(
        _event(_test_component_run(job_name="hipblaslt")),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    assert out is None
    assert not any(tmp_path.rglob("status.json"))


def test_test_component_completion_does_not_affect_artifact_level_leaf(
    tmp_path: Path,
) -> None:
    # A failing test_component.yml completion arriving either before or after
    # test_artifacts.yml's own (artifact-level) report must not influence the
    # [platform][arch] leaf at all -- it stays exactly what test_artifacts.yml
    # itself reported, with no variants.
    _establish_owner(tmp_path)
    tusj.update_status_json(
        _event(
            _test_component_run(job_name="hipblaslt", conclusion="failure", run_id=201)
        ),
        repo_dir=tmp_path,
        commit_and_push=False,
    )
    artifact_run = _run(
        path=".github/workflows/test_artifacts.yml",
        platform="linux",
        pipeline_type="rocm",
        pipeline_phase="test",
        architectures=["gfx1151"],
    )
    out = tusj.update_status_json(
        _event(artifact_run), repo_dir=tmp_path, commit_and_push=False
    )
    assert out is not None
    leaf = _load(out).pipelines.rocm.test["linux"]["gfx1151"]
    assert leaf.status is Status.success
    assert leaf.variants is None
