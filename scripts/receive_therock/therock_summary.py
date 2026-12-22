#!/usr/bin/env python
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from collections import Counter
from collections.abc import Iterable

from therock_status_document import (
    BuildRollup,
    NativePackagesRollup,
    Pipeline,
    PipelineRollup,
    PlatformSummary,
    RunLeaf,
    Status,
    StatusDocument,
    Summary,
    TestRollup,
    rollup_sibling_statuses,
    rollup_statuses,
)
from therock_types import EXPECTED_PIPELINE_TYPES

# pytorch/jax are the only pipelines with a per-release enable-flag (this
# release's own `build_pytorch` / `build_jax` dispatch inputs, see
# `StatusDocument.pytorch_enabled` / `.jax_enabled`). rocm and native_packages
# have none: both are unconditional `workflow_call` builds the orchestrator
# always dispatches and waits on.
_PIPELINE_ENABLE_FLAGS: frozenset[str] = frozenset({"pytorch", "jax"})


def _pipeline_enabled(doc: StatusDocument, pipeline_type: str, platform: str) -> bool:
    """Whether `pipeline_type` is expected to run this release on `platform`.

    jax/native_packages are linux-only and never run on windows, regardless of
    any enable-flag. rocm/pytorch run on both platforms and have no
    platform-specific gate. pytorch/jax additionally carry a per-release
    enable-flag (this release's own `build_pytorch` / `build_jax` dispatch
    inputs, see `StatusDocument.pytorch_enabled` / `.jax_enabled`).
    """
    if pipeline_type in ("jax", "native_packages") and platform != "linux":
        return False
    if pipeline_type == "pytorch":
        return doc.pytorch_enabled
    if pipeline_type == "jax":
        return doc.jax_enabled
    return True


def freeze_requested_architectures(
    doc: StatusDocument,
    platform: str,
    pipeline_type: str,
    pipeline_phase: str,
    architectures: list[str],
) -> None:
    if pipeline_type != "rocm" or pipeline_phase != "build":
        return
    if platform == "linux" and not doc.linux_architectures:
        doc.linux_architectures = list(architectures)
    elif platform == "windows" and not doc.windows_architectures:
        doc.windows_architectures = list(architectures)


def rebuild_summary(doc: StatusDocument) -> None:
    """Rebuild `doc.summary` from the pipeline tree into the typed `Summary`.

    Both platforms are always emitted; only platforms that carry data (a
    requested arch or any run) contribute to `overall_status`.

    `overall_status` is capped at `in_progress` until the orchestrator's
    completed event stamps `doc.completed_at` (see
    `therock_update_status_json._finalize_orchestrator`). Terminal leaf rollups alone
    do not mean the release is done: more leaves may still report and the
    orchestrator may still be running. Once `doc.completed_at` is set, the
    worst-of rollup over the platforms stands. `rebuild_summary` never sets
    `completed_at` itself.

    Per-platform `status` fields are not capped: they always reflect the live
    worst-of rollup so a platform that has already finished reads its real
    state even while the release as a whole is still in progress.
    """
    linux, linux_has_data = _build_platform_summary(doc, "linux")
    windows, windows_has_data = _build_platform_summary(doc, "windows")

    platform_statuses: list[Status] = []
    if linux_has_data:
        platform_statuses.append(linux.status)
    if windows_has_data:
        platform_statuses.append(windows.status)

    if doc.completed_at is not None:
        # Fold the orchestrator's own conclusion into the worst-of so a
        # cancelled or failed release outranks any leaf successes. A `success`
        # orchestrator is a no-op here (worst-of keeps the worst leaf).
        statuses = list(platform_statuses)
        conclusion = doc.orchestrator_conclusion
        if conclusion is not None:
            statuses.append(conclusion)
        # A decisive-negative orchestrator conclusion (failure / cancelled) is
        # authoritative: a leaf that never reported a terminal event cannot
        # un-fail or un-cancel a finished release, so drop `in_progress` here so
        # the negative conclusion wins.
        if conclusion in (Status.failure, Status.cancelled):
            statuses = [s for s in statuses if s is not Status.in_progress]
        overall_status = rollup_statuses(statuses, Status.in_progress)
    else:
        overall_status = Status.in_progress
    doc.summary = Summary(overall_status=overall_status, linux=linux, windows=windows)


def _build_platform_summary(
    doc: StatusDocument, platform: str
) -> tuple[PlatformSummary, bool]:
    """Build a platform's rollup; the bool flags whether it carries any data.

    rocm/pytorch run on both platforms and are always projected; an unstarted
    pipeline collapses to an `unstarted_status` placeholder. jax and
    native_packages are linux-only: pass them only when they carry data and let
    `for_platform` supply the linux placeholder (and the windows `None`).

    The same `unstarted_status` (see `_unstarted_pipeline_status`) both renders
    the placeholder and, while the release is live and some expected pipeline is
    unreported, feeds the platform worst-of -- so the platform never reads e.g.
    `success` while a pipeline it will still run renders below it. Once finalized
    it is not injected: a never-reported pipeline did not run this release.

    Everything downstream (pytorch/jax/native, and rocm test) gates on the rocm
    *build* via GitHub `needs:`, so the build outcome drives both the platform
    status and what the unstarted children render:

        rocm.build     platform status               unstarted children
        -----------    --------------------------    ------------------
        success        in_progress (live)            in_progress
                       -> success once finalized
        in_progress    in_progress                   in_progress
        cancelled      cancelled                     cancelled
        failure        failure                       skipped

    Each pipeline (rocm, pytorch, jax, native_packages) first rolls its own
    leaves up to a single status with `rollup_statuses`. Those per-pipeline
    statuses, plus a placeholder for any pipeline that has not reported,
    then combine into the platform status with `rollup_sibling_statuses`: if
    any pipeline is still in_progress, the platform stays in_progress.
    """
    architectures = (
        doc.linux_architectures if platform == "linux" else doc.windows_architectures
    )
    urls = doc.linux_urls if platform == "linux" else doc.windows_urls

    rocm_seen: list[Status] = []
    pytorch_seen: list[Status] = []
    jax_seen: list[Status] = []
    native_seen: list[Status] = []
    rocm = _pipeline_rollup(doc.pipelines.rocm, platform, rocm_seen)
    pytorch = _pipeline_rollup(doc.pipelines.pytorch, platform, pytorch_seen)
    jax = _pipeline_rollup(doc.pipelines.jax, platform, jax_seen)
    native_packages = _native_rollup(doc, platform, native_seen)

    empty_platform_status = Status.in_progress if architectures else Status.skipped
    unstarted_status = _unstarted_pipeline_status(doc, platform, empty_platform_status)

    rollups = {
        "rocm": (rocm, rocm_seen),
        "pytorch": (pytorch, pytorch_seen),
        "jax": (jax, jax_seen),
        "native_packages": (native_packages, native_seen),
    }

    sibling_statuses: list[Status] = []
    placeholder_statuses: dict[str, Status] = {}
    has_data = bool(architectures)
    for pipeline_type in EXPECTED_PIPELINE_TYPES[platform]:
        rollup_obj, seen = rollups[pipeline_type]
        if rollup_obj is not None:
            has_data = True
            sibling_statuses.append(rollup_statuses(seen, empty_platform_status))
            continue
        if not _pipeline_enabled(doc, pipeline_type, platform):
            placeholder_statuses[pipeline_type] = Status.skipped
            continue
        placeholder_statuses[pipeline_type] = unstarted_status
        if pipeline_type in _PIPELINE_ENABLE_FLAGS or doc.completed_at is None:
            sibling_statuses.append(unstarted_status)

    def _placeholder(pipeline_type: str) -> PipelineRollup:
        return PipelineRollup(
            build=BuildRollup(
                status=placeholder_statuses.get(pipeline_type, unstarted_status)
            )
        )

    rocm_rollup = rocm or _placeholder("rocm")
    fields: dict[str, object] = {
        "status": rollup_sibling_statuses(sibling_statuses, empty_platform_status),
        "architectures": list(architectures),
        "urls": dict(urls),
        "rocm": rocm_rollup,
        "pytorch": pytorch or _placeholder("pytorch"),
    }
    if platform == "linux":
        rocm_rollup.test_wsl = _wsl_test_rollup(doc)
        fields["jax"] = jax if jax is not None else _placeholder("jax")
        if native_packages is not None:
            fields["native_packages"] = native_packages
        else:
            native_status = placeholder_statuses.get(
                "native_packages", unstarted_status
            )
            fields["native_packages"] = NativePackagesRollup(
                rpm=BuildRollup(status=native_status),
                deb=BuildRollup(status=native_status),
            )

    return PlatformSummary.for_platform(platform, **fields), has_data


def _unstarted_pipeline_status(
    doc: StatusDocument, platform: str, empty_platform_status: Status
) -> Status:
    """The eventual status of an expected pipeline that has not reported a leaf.

    Every downstream pipeline (pytorch/jax/native packages, and rocm test) is
    gated on the rocm *build* via GitHub `needs:`. A terminal-negative build
    never opens that gate, so the unstarted pipelines will never run and inherit
    the outcome GitHub assigns a blocked `needs:` job: a cancelled build ->
    `cancelled`; a failed build -> `skipped`. This holds whether the release is
    live or finalized -- the build never dispatched downstream either way. A
    cancelled/failed rocm *test* gates nothing (downstream only needs the build),
    so it never reaches here. Otherwise the pipeline is still pending:
    `empty_platform_status`.
    """
    rocm_build = doc.pipelines.rocm.build.get(platform)
    status = rocm_build.status if rocm_build is not None else None
    if status is Status.cancelled:
        return Status.cancelled
    if status is Status.failure:
        return Status.skipped
    return empty_platform_status


def _pipeline_rollup(
    pipe: Pipeline, platform: str, seen_statuses: list[Status]
) -> PipelineRollup | None:
    """Roll one pipeline up: build keeps its worst-of status and matrix-cell
    counts when present, while test keeps per-status counts. Returns `None`
    when this platform has neither a build nor a test leaf, so the pipeline is
    dropped from the projection instead of emitting a placeholder."""
    build_leaf = pipe.build.get(platform)
    arch_map = pipe.test.get(platform)
    full_arch_map = pipe.test_full.get(platform)
    if build_leaf is None and not arch_map and not full_arch_map:
        return None
    rollup = PipelineRollup()
    if build_leaf is not None:
        seen_statuses.append(build_leaf.status)
        rollup.build = _build_rollup(build_leaf)
    test_status_start = len(seen_statuses)
    if arch_map:
        rollup.test = _test_rollup(arch_map.values(), seen_statuses)
    if full_arch_map:
        rollup.test_full = _test_rollup(full_arch_map.values(), seen_statuses)
    if build_leaf is None:
        # Some delegated framework workflows report test leaves for a platform
        # without a separate build leaf in that platform's detail tree. Do not
        # leave the mandatory build projection looking live once those test
        # leaves have reached a terminal state.
        rollup.build = BuildRollup(
            status=rollup_statuses(
                seen_statuses[test_status_start:], Status.in_progress
            )
        )
    return rollup


def _wsl_test_rollup(doc: StatusDocument) -> TestRollup | None:
    """Counts across `pipelines.rocm.test.wsl`, or `None` when no WSL run has
    reported.

    WSL runs test the linux rocm build, so their counts sit beside the native
    linux `test` counts in `summary.linux.rocm`. The statuses are collected into
    a list that is discarded, so WSL results never move the linux status,
    `overall_status`, or the `latest_good` pointer that follows it.
    """
    arch_map = doc.pipelines.rocm.test.get("wsl")
    if not arch_map:
        return None
    return _test_rollup(arch_map.values(), [])


def _native_rollup(
    doc: StatusDocument, platform: str, seen_statuses: list[Status]
) -> NativePackagesRollup | None:
    """Native packages are placed without a platform; the producer only builds
    them for linux, so they only count there. Returns `None` when neither rpm nor
    deb has reported, dropping the pipeline so the expected-pipeline placeholder
    (gate-derived: cancelled / skipped / pending) covers it.

    rpm and deb are both blocking `workflow_call` builds, so the orchestrator
    cannot finalize until both are terminal or gated-skipped. A side still missing
    while the release is live is genuinely pending (`in_progress`) and holds the
    platform below `success`; a side still missing once finalized was gated out and
    renders `skipped` (it never produced, and cannot wedge the finished release)."""
    if platform != "linux":
        return None
    native = doc.pipelines.native_packages
    if native.rpm is None and native.deb is None:
        return None
    missing = Status.skipped if doc.completed_at is not None else Status.in_progress
    rpm_status = native.rpm.status if native.rpm is not None else missing
    deb_status = native.deb.status if native.deb is not None else missing
    seen_statuses.append(rpm_status)
    seen_statuses.append(deb_status)
    return NativePackagesRollup(
        rpm=BuildRollup(status=rpm_status),
        deb=BuildRollup(status=deb_status),
    )


def _build_rollup(leaf: RunLeaf) -> BuildRollup:
    """The build leaf's worst-of status, plus per-status counts over its matrix
    cells when it fanned out (pytorch / jax). A single-run build carries no
    counts."""
    if not leaf.variants:
        return BuildRollup(status=leaf.status)
    counter = Counter(v.status for v in leaf.variants)
    return BuildRollup(
        status=leaf.status,
        success=counter[Status.success],
        failure=counter[Status.failure],
        in_progress=counter[Status.in_progress],
        cancelled=counter[Status.cancelled],
        skipped=counter[Status.skipped],
    )


def _test_rollup(leaves: Iterable[RunLeaf], seen_statuses: list[Status]) -> TestRollup:
    """Per-status counts across every test leaf and matrix cell of a phase."""
    counter: Counter[Status] = Counter()
    for leaf in leaves:
        cells = _cell_statuses(leaf)
        for status in cells:
            counter[status] += 1
            seen_statuses.append(status)
        if leaf.variants:
            seen_statuses.append(leaf.status)
    return TestRollup(
        success=counter[Status.success],
        failure=counter[Status.failure],
        in_progress=counter[Status.in_progress],
        cancelled=counter[Status.cancelled],
        skipped=counter[Status.skipped],
    )


def _cell_statuses(leaf: RunLeaf) -> list[Status]:
    """The matrix-cell statuses a leaf contributes to the per-status counts:
    one per variant when the leaf fanned out, else the leaf's own status. The
    leaf's workflow-level `status` is folded into the platform worst-of
    separately by `_test_rollup` (it is not itself a cell)."""
    if leaf.variants:
        return [v.status for v in leaf.variants]
    return [leaf.status]
