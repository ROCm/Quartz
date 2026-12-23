#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for therock_classify version derivation."""

import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))

from therock_classify import (
    classify,
    derive_architectures,
    derive_build_variant,
    derive_deb_urls,
    derive_effective_owner_run_id,
    derive_platform_and_pipeline,
    derive_release_cdn_urls,
    derive_release_type,
    derive_release_version,
    derive_rpm_urls,
    derive_tarball_url,
    derive_therock_commit,
    derive_version_marker,
)
from therock_types import ORCHESTRATOR_SPECS, WorkflowJobRecord, WorkflowRunRecord


def _make_record(
    *,
    rocm_version: str = "",
    release_type: str | None = None,
    inputs: dict | None = None,
) -> WorkflowRunRecord:
    """Minimal record carrying only the fields the version derivers read."""
    return WorkflowRunRecord(
        workflow_run_id=1,
        run_number=1,
        run_attempt=1,
        name="",
        display_title="",
        trigger_event="",
        path="",
        status="completed",
        conclusion="success",
        head_branch="",
        head_sha="",
        workflow_id=1,
        html_url="",
        created_at=None,
        run_started_at=None,
        updated_at=None,
        actor_login="",
        pr_number=None,
        pr_title=None,
        release_type=release_type,
        rocm_version=rocm_version,
        inputs=inputs or {},
        env={},
        parent_workflow=None,
        referenced_workflows=[],
        trigger_workflow_run_id=None,
        jobs=[],
    )


_SHA = "db2fd412ed7fcadf306cdcf19f09cdd998544197"


class DeriveReleaseVersionTest(unittest.TestCase):
    def test_empty_returns_none(self):
        self.assertIsNone(derive_release_version(_make_record(rocm_version="")))
        self.assertIsNone(derive_release_version(_make_record(rocm_version="   ")))

    def test_wheel_versions_pass_through(self):
        for v in ("7.10.0", "7.10.0rc0", "7.10.0a20251124", "7.10.0.dev0+abc123"):
            with self.subTest(v=v):
                self.assertEqual(
                    derive_release_version(_make_record(rocm_version=v)), v
                )

    def test_framework_composite_stripped_to_rocm_part(self):
        rec = _make_record(rocm_version="torchvision-0.23.0a0+rocm7.14.0a20260520")
        self.assertEqual(derive_release_version(rec), "7.14.0a20260520")

    def test_asan_marker_is_dropped(self):
        # ASAN versions from TheRock#7508: `.asan` appended, or `+asan` when the
        # version has no local segment yet.
        cases = {
            "10.2.0a20261005.asan": "10.2.0a20261005",
            "10.2.0a20261005+asan": "10.2.0a20261005",
            "10.2.0rc1.asan": "10.2.0rc1",
            "10.2.0rc1+asan": "10.2.0rc1",
            "10.1.0a20260811+bkc.20260813.asan": "10.1.0a20260811+bkc.20260813",
            "2.12.0+rocm10.1.0a20260823.asan": "10.1.0a20260823",
            "2.13.0+rocm10.1.0a20260811.bkc.20260813.asan": (
                "10.1.0a20260811+bkc.20260813"
            ),
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                rec = _make_record(rocm_version=raw)
                self.assertEqual(derive_release_version(rec), expected)

    def test_asan_inside_a_version_is_not_a_marker(self):
        rec = _make_record(rocm_version="7.10.0.dev0+asanfeature")
        self.assertEqual(derive_release_version(rec), "7.10.0.dev0+asanfeature")
        self.assertEqual(derive_version_marker(rec), "")


class DeriveVersionMarkerTest(unittest.TestCase):
    def test_marker_is_kept_verbatim(self):
        cases = {
            "10.2.0a20261005.asan": ".asan",
            "10.2.0a20261005+asan": "+asan",
            "10.2.0rc1+asan": "+asan",
            "10.1.0a20260811+bkc.20260813.asan": ".asan",
            "2.12.0+rocm10.1.0a20260823.asan": ".asan",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                rec = _make_record(rocm_version=raw)
                self.assertEqual(derive_version_marker(rec), expected)

    def test_no_marker_is_empty(self):
        for raw in ("", "10.2.0a20261005", "2.12.0+rocm10.1.0a20260823"):
            with self.subTest(raw=raw):
                rec = _make_record(rocm_version=raw)
                self.assertEqual(derive_version_marker(rec), "")

    def test_torch_version_fallback_end_to_end(self):
        # test_pytorch_wheels_full.yml only carries `torch_version` (see
        # WorkflowRunRecord.from_dict's rocm_version fallback chain); confirm
        # the full path from raw dispatch inputs to a routable release_version.
        wr = WorkflowRunRecord.from_dict(
            {"inputs": {"torch_version": "2.12.0+rocm7.15.0a20260702"}}
        )
        self.assertEqual(derive_release_version(wr), "7.15.0a20260702")

    def test_native_nightly(self):
        rec = _make_record(rocm_version="7.14.0~20260617")
        self.assertEqual(derive_release_version(rec), "7.14.0a20260617")

    def test_native_prerelease_rpm(self):
        rec = _make_record(rocm_version="7.10.0~rc0")
        self.assertEqual(derive_release_version(rec), "7.10.0rc0")

    def test_native_prerelease_deb(self):
        rec = _make_record(rocm_version="7.10.0~pre0")
        self.assertEqual(derive_release_version(rec), "7.10.0rc0")

    def test_rpm_dev_uses_full_sha_from_ref(self):
        rec = _make_record(
            rocm_version="7.13.0~20260508gdb2fd412", inputs={"ref": _SHA}
        )
        self.assertEqual(derive_release_version(rec), f"7.13.0.dev0+{_SHA}")

    def test_rpm_dev_falls_back_to_short_sha_without_ref(self):
        rec = _make_record(rocm_version="7.13.0~20260508gdb2fd412")
        self.assertEqual(derive_release_version(rec), "7.13.0.dev0+db2fd412")

    def test_deb_dev_uses_full_sha_from_ref(self):
        rec = _make_record(
            rocm_version="7.13.0~dev20260508-25535422208", inputs={"ref": _SHA}
        )
        self.assertEqual(derive_release_version(rec), f"7.13.0.dev0+{_SHA}")

    def test_deb_dev_falls_back_to_date_runid_without_ref(self):
        rec = _make_record(rocm_version="7.13.0~dev20260508-25535422208")
        self.assertEqual(
            derive_release_version(rec), "7.13.0.dev0+20260508.25535422208"
        )

    def test_non_sha_ref_is_ignored(self):
        # A branch name in `ref` must not be used as the dev local segment.
        rec = _make_record(
            rocm_version="7.13.0~20260508gdb2fd412", inputs={"ref": "main"}
        )
        self.assertEqual(derive_release_version(rec), "7.13.0.dev0+db2fd412")

    def test_bkc_rocm_local_passes_through(self):
        # rocm wheel form: already the canonical PEP 440 local segment.
        rec = _make_record(rocm_version="10.1.0a20260825+bkc.20260831")
        self.assertEqual(derive_release_version(rec), "10.1.0a20260825+bkc.20260831")

    def test_bkc_native_normalizes_tilde_base(self):
        # deb/rpm `~` base becomes `a`; the `.bkc.` separator canonicalizes to `+bkc.`.
        rec = _make_record(rocm_version="10.1.0~20260825.bkc.20260831")
        self.assertEqual(derive_release_version(rec), "10.1.0a20260825+bkc.20260831")

    def test_bkc_framework_stripped_to_rocm_part(self):
        # framework `-bkc.` separator canonicalizes to the wheel `+bkc.` form.
        rec = _make_record(rocm_version="2.12.0+rocm10.1.0a20260811-bkc.20260813")
        self.assertEqual(derive_release_version(rec), "10.1.0a20260811+bkc.20260813")


class DeriveReleaseTypeTest(unittest.TestCase):
    def test_returns_declared_type(self):
        self.assertEqual(derive_release_type(_make_record(release_type="dev")), "dev")

    def test_missing_type_returns_empty(self):
        self.assertEqual(derive_release_type(_make_record(release_type=None)), "")

    def test_independent_of_version_string(self):
        # A bare release-looking version can still be a dev publish.
        rec = _make_record(rocm_version="7.13.0", release_type="dev")
        self.assertEqual(derive_release_type(rec), "dev")

    def test_asan_orchestrator_keeps_its_declared_type(self):
        run = _orchestrator_run(".github/workflows/multi_arch_release_asan.yml")
        run.release_type = "prerelease"
        self.assertEqual(derive_release_type(run), "prerelease")

    def test_undeclared_type_is_empty_for_every_run(self):
        asan = _orchestrator_run(".github/workflows/multi_arch_release_asan.yml")
        asan.trigger_event = "schedule"
        release = _orchestrator_run()
        release.trigger_event = "schedule"
        leaf = _leaf_run()
        leaf.trigger_event = "schedule"
        for run in (asan, release, leaf):
            with self.subTest(path=run.path, event=run.trigger_event):
                self.assertEqual(derive_release_type(run), "")


_THEROCK_SHA = "0123456789abcdef0123456789abcdef01234567"


class DeriveTheRockCommitTest(unittest.TestCase):
    def _with_captured(
        self, outputs: dict, *, pipeline_type: str = "setup"
    ) -> WorkflowRunRecord:
        rec = _make_record()
        rec.classification.pipeline_type = pipeline_type
        rec.captured_outputs = {"setup": {"result": "success", "outputs": outputs}}
        return rec

    def test_reads_commit_step_output(self):
        rec = self._with_captured({"commit": _THEROCK_SHA})
        self.assertEqual(derive_therock_commit(rec), _THEROCK_SHA)

    def test_missing_commit_returns_empty(self):
        rec = self._with_captured({"rocm_package_version": "7.14.0a20260619"})
        self.assertEqual(derive_therock_commit(rec), "")

    def test_non_sha_commit_is_rejected(self):
        # A short sha or a branch name must not pass the 40-hex guard.
        rec = self._with_captured({"commit": "main"})
        self.assertEqual(derive_therock_commit(rec), "")

    def test_non_setup_run_is_ignored(self):
        # A stray `commit` output on a non-setup run must never be picked up.
        rec = self._with_captured({"commit": _THEROCK_SHA}, pipeline_type="rocm")
        self.assertEqual(derive_therock_commit(rec), "")


def _publish_outputs(result: str = "success") -> dict:
    """`toJSON(needs)`-shaped captured outputs with the publish job result."""
    return {"publish_to_release_buckets": {"result": result, "outputs": {}}}


def _release_record(
    *,
    path: str,
    release_type: str,
    release_version: str = "",
    source_run_id: str | None = None,
    captured_outputs: dict | None = None,
) -> WorkflowRunRecord:
    rec = _make_record(release_type=release_type)
    rec.path = path
    rec.classification.release_version = release_version
    rec.classification.source_run_id = source_run_id
    rec.captured_outputs = (
        captured_outputs if captured_outputs is not None else _publish_outputs()
    )
    return rec


class DeriveReleaseCdnUrlsTest(unittest.TestCase):
    def test_nightly_linux_has_dated_package_segment(self):
        rec = _release_record(
            path=".github/workflows/multi_arch_release_linux.yml",
            release_type="nightly",
            release_version="7.14.0a20260619",
            source_run_id="27797822902",
        )
        urls = derive_release_cdn_urls(rec)
        base = "https://nightly.repo.amd.com/rocm/"
        self.assertEqual(urls.tarball_url, f"{base}core/tarball/")
        self.assertEqual(urls.wheels_url, f"{base}whl-next/")
        seg = f"{base}core/packages/<os-profile>"
        self.assertEqual(urls.rpm_urls, {"rpm": f"{seg}/20260619-27797822902/"})
        self.assertEqual(urls.deb_urls, {"deb": f"{seg}/20260619-27797822902/"})

    def test_prerelease_linux_has_no_dated_segment(self):
        rec = _release_record(
            path=".github/workflows/multi_arch_release_linux.yml",
            release_type="prerelease",
            release_version="7.10.0rc2",
            source_run_id="27797822902",
        )
        urls = derive_release_cdn_urls(rec)
        base = "https://rc.repo.amd.com/rocm/"
        self.assertEqual(urls.rpm_urls, {"rpm": f"{base}core/packages/"})
        self.assertEqual(urls.deb_urls, {"deb": f"{base}core/packages/"})

    def test_bkc_linux_dated_segment_uses_the_bkc_date(self):
        # bkc publishes per-run like nightly (only prerelease overwrites a fixed
        # prefix), and the segment carries the bkc run date, not the nightly date
        # the build was cut from.
        rec = _release_record(
            path=".github/workflows/multi_arch_release_linux.yml",
            release_type="nightly-bkc",
            release_version="10.1.0a20260825+bkc.20260831",
            source_run_id="27797822902",
        )
        urls = derive_release_cdn_urls(rec)
        base = "https://bkc.repo.amd.com/rocm/"
        self.assertEqual(urls.tarball_url, f"{base}core/tarball/")
        self.assertEqual(urls.wheels_url, f"{base}whl-next/")
        seg = f"{base}core/packages/<os-profile>"
        self.assertEqual(urls.rpm_urls, {"rpm": f"{seg}/20260831-27797822902/"})
        self.assertEqual(urls.deb_urls, {"deb": f"{seg}/20260831-27797822902/"})

    def test_windows_has_no_native_package_urls(self):
        rec = _release_record(
            path=".github/workflows/multi_arch_release_windows.yml",
            release_type="nightly",
            release_version="7.14.0a20260619",
            source_run_id="27797822902",
        )
        urls = derive_release_cdn_urls(rec)
        self.assertEqual(urls.wheels_url, "https://nightly.repo.amd.com/rocm/whl-next/")
        self.assertEqual(urls.rpm_urls, {})
        self.assertEqual(urls.deb_urls, {})

    def test_non_release_orchestrator_returns_none(self):
        rec = _release_record(
            path=".github/workflows/multi_arch_build_portable_linux.yml",
            release_type="nightly",
            release_version="7.14.0a20260619",
            source_run_id="27797822902",
        )
        self.assertIsNone(derive_release_cdn_urls(rec))

    def test_dev_release_type_returns_none(self):
        rec = _release_record(
            path=".github/workflows/multi_arch_release_linux.yml",
            release_type="dev",
            release_version="7.14.0a20260619",
            source_run_id="27797822902",
        )
        self.assertIsNone(derive_release_cdn_urls(rec))

    def test_publish_not_succeeded_returns_none(self):
        rec = _release_record(
            path=".github/workflows/multi_arch_release_linux.yml",
            release_type="nightly",
            release_version="7.14.0a20260619",
            source_run_id="27797822902",
            captured_outputs=_publish_outputs("failure"),
        )
        self.assertIsNone(derive_release_cdn_urls(rec))

    def test_publish_job_absent_returns_none(self):
        rec = _release_record(
            path=".github/workflows/multi_arch_release_linux.yml",
            release_type="nightly",
            release_version="7.14.0a20260619",
            source_run_id="27797822902",
            captured_outputs={},
        )
        self.assertIsNone(derive_release_cdn_urls(rec))

    def test_nightly_linux_missing_run_id_falls_back_to_base(self):
        rec = _release_record(
            path=".github/workflows/multi_arch_release_linux.yml",
            release_type="nightly",
            release_version="7.14.0a20260619",
            source_run_id=None,
        )
        urls = derive_release_cdn_urls(rec)
        base = "https://nightly.repo.amd.com/rocm/core/packages/"
        self.assertEqual(urls.rpm_urls, {"rpm": base})
        self.assertEqual(urls.deb_urls, {"deb": base})


def _native_record(*, pipeline_phase: str, repo_url: str | None) -> WorkflowRunRecord:
    rec = _make_record()
    rec.classification.pipeline_type = "native_packages"
    rec.classification.pipeline_phase = pipeline_phase
    if repo_url is not None:
        rec.captured_outputs = {
            "build_native_packages": {
                "result": "success",
                "outputs": {"package_repository_url": repo_url},
            }
        }
    return rec


class NativePackageUrlsTest(unittest.TestCase):
    def test_rpm_url_from_captured_output(self):
        url = "https://therock-nightly-artifacts.s3.amazonaws.com/27797822902-linux/packages/rpm/"
        rec = _native_record(pipeline_phase="rpm", repo_url=url)
        self.assertEqual(derive_rpm_urls(rec), {"rpm": url})

    def test_deb_url_from_captured_output(self):
        url = "https://therock-nightly-artifacts.s3.amazonaws.com/27797822902-linux/packages/deb/"
        rec = _native_record(pipeline_phase="deb", repo_url=url)
        self.assertEqual(derive_deb_urls(rec), {"deb": url})

    def test_missing_output_returns_empty(self):
        rec = _native_record(pipeline_phase="rpm", repo_url=None)
        self.assertEqual(derive_rpm_urls(rec), {})

    def test_wrong_pipeline_type_returns_empty(self):
        rec = _native_record(pipeline_phase="rpm", repo_url="https://x/repo/")
        rec.classification.pipeline_type = "rocm"
        self.assertEqual(derive_rpm_urls(rec), {})

    def test_phase_mismatch_returns_empty(self):
        # A deb-phase record must not yield an rpm URL, and vice versa.
        rec = _native_record(pipeline_phase="deb", repo_url="https://x/repo/")
        self.assertEqual(derive_rpm_urls(rec), {})

    def _reconstructable_record(self, pipeline_phase: str) -> WorkflowRunRecord:
        # the deriver must fall back to the per-run S3 repo path
        rec = _native_record(pipeline_phase=pipeline_phase, repo_url=None)
        rec.release_type = "nightly"
        rec.classification.platform = "linux"
        rec.classification.source_run_id = "27797822902"
        return rec

    def test_rpm_url_falls_back_to_reconstructed_s3_path(self):
        rec = self._reconstructable_record("rpm")
        self.assertEqual(
            derive_rpm_urls(rec),
            {
                "rpm": "https://therock-nightly-artifacts.s3.amazonaws.com/"
                "27797822902-linux/packages/rpm/x86_64/"
            },
        )

    def test_deb_url_falls_back_to_reconstructed_s3_path(self):
        rec = self._reconstructable_record("deb")
        self.assertEqual(
            derive_deb_urls(rec),
            {
                "deb": "https://therock-nightly-artifacts.s3.amazonaws.com/"
                "27797822902-linux/packages/deb/"
            },
        )

    def test_captured_output_preferred_over_reconstruction(self):
        # When the authoritative URL is present it wins over the fallback.
        rec = self._reconstructable_record("rpm")
        rec.captured_outputs = {
            "build_native_packages": {
                "result": "success",
                "outputs": {"package_repository_url": "https://authoritative/rpm/"},
            }
        }
        self.assertEqual(derive_rpm_urls(rec), {"rpm": "https://authoritative/rpm/"})

    def test_no_reconstruction_without_run_id(self):
        # Missing source_run_id -> no base -> still empty (no bogus URL).
        rec = self._reconstructable_record("rpm")
        rec.classification.source_run_id = None
        self.assertEqual(derive_rpm_urls(rec), {})


class DeriveTarballUrlTest(unittest.TestCase):
    def _build_record(self) -> WorkflowRunRecord:
        rec = _make_record()
        rec.classification.pipeline_type = "rocm"
        rec.classification.pipeline_phase = "build"
        rec.release_type = "nightly"
        rec.classification.platform = "linux"
        rec.classification.source_run_id = "27797822902"
        return rec

    def test_returns_single_tarballs_directory(self):
        # The status document only records the tarballs directory, so the
        # deriver emits one directory URL rather than a per-family map.
        rec = self._build_record()
        self.assertEqual(
            derive_tarball_url(rec),
            "https://therock-nightly-artifacts.s3.amazonaws.com/"
            "27797822902-linux/tarballs/",
        )

    def test_directory_is_independent_of_architectures_and_version(self):
        # Unlike the old per-family form, the directory needs neither the
        # release_version nor the architecture list.
        rec = self._build_record()
        rec.classification.architectures = []
        rec.classification.release_version = ""
        self.assertEqual(
            derive_tarball_url(rec),
            "https://therock-nightly-artifacts.s3.amazonaws.com/"
            "27797822902-linux/tarballs/",
        )

    def test_bkc_uses_bkc_artifacts_bucket(self):
        rec = self._build_record()
        rec.release_type = "nightly-bkc"
        self.assertEqual(
            derive_tarball_url(rec),
            "https://therock-bkc-artifacts.s3.amazonaws.com/"
            "27797822902-linux/tarballs/",
        )

    def test_wrong_pipeline_returns_none(self):
        rec = self._build_record()
        rec.classification.pipeline_type = "native_packages"
        self.assertIsNone(derive_tarball_url(rec))

    def test_wrong_phase_returns_none(self):
        rec = self._build_record()
        rec.classification.pipeline_phase = "test"
        self.assertIsNone(derive_tarball_url(rec))

    def test_no_artifact_base_returns_none(self):
        rec = self._build_record()
        rec.classification.source_run_id = None
        self.assertIsNone(derive_tarball_url(rec))


def _path_record(path: str, inputs: dict | None = None) -> WorkflowRunRecord:
    rec = _make_record(inputs=inputs)
    rec.path = path
    return rec


def _job(name: str) -> WorkflowJobRecord:
    return WorkflowJobRecord(
        job_id=1,
        name=name,
        status="in_progress",
        conclusion=None,
        created_at=None,
        started_at=None,
        completed_at=None,
        runner_name="",
        labels=[],
        steps=[],
        summary="",
        metrics={},
    )


class DeriveArchitecturesTest(unittest.TestCase):
    def test_amdgpu_families_comma_string(self):
        rec = _make_record(inputs={"amdgpu_families": "gfx94x, gfx110x"})
        self.assertEqual(derive_architectures(rec), ["gfx94x", "gfx110x"])

    def test_amdgpu_families_list(self):
        rec = _make_record(inputs={"amdgpu_families": ["gfx94x", "gfx110x"]})
        self.assertEqual(derive_architectures(rec), ["gfx94x", "gfx110x"])

    def test_split_accepts_both_separators_regardless_of_key(self):
        # `_split_families` splits on `[;,]` for any key, not per-key: the
        # producer uses `,` for amdgpu_families and `;` for dist_amdgpu_families,
        # but either separator (and a mix) must parse from either key. Pins the
        # behavior so a future "split per-key" change is caught.
        semi = _make_record(inputs={"amdgpu_families": "gfx906;gfx908"})
        self.assertEqual(derive_architectures(semi), ["gfx906", "gfx908"])

        mixed = _make_record(inputs={"amdgpu_families": "gfx906;gfx908,gfx90a"})
        self.assertEqual(derive_architectures(mixed), ["gfx906", "gfx908", "gfx90a"])

        comma_in_dist = _make_record(inputs={"dist_amdgpu_families": "gfx900,gfx906"})
        self.assertEqual(derive_architectures(comma_in_dist), ["gfx900", "gfx906"])

    def test_empty_family_list_means_none(self):
        # A present list key wins even when empty ("none"): not rescued by
        # dist_amdgpu_families or the job-name fallback.
        rec = _make_record(
            inputs={"amdgpu_families": [], "dist_amdgpu_families": "gfx906;gfx908"}
        )
        self.assertEqual(derive_architectures(rec), [])

    def test_single_amdgpu_family_wins_when_set(self):
        rec = _make_record(
            inputs={"amdgpu_family": "gfx906", "dist_amdgpu_families": "gfx906;gfx908"}
        )
        self.assertEqual(derive_architectures(rec), ["gfx906"])

    def test_empty_single_family_falls_through_to_dist(self):
        # The artifacts / native / tarballs umbrella runs carry
        # `amdgpu_family: ""` and describe the fan-out only via the
        # semicolon-joined `dist_amdgpu_families`.
        rec = _make_record(
            inputs={
                "amdgpu_family": "",
                "dist_amdgpu_families": "gfx94X-dcgpu;gfx110X-all;gfx1151",
            }
        )
        self.assertEqual(
            derive_architectures(rec), ["gfx94X-dcgpu", "gfx110X-all", "gfx1151"]
        )

    def test_dist_amdgpu_families_without_single_key(self):
        rec = _make_record(inputs={"dist_amdgpu_families": "gfx900;gfx906"})
        self.assertEqual(derive_architectures(rec), ["gfx900", "gfx906"])

    def test_test_amdgpu_family_used_for_jax_multiarch(self):
        # JAX wheels are a single Multiarch build with no `amdgpu_families`
        # fan-out; the run's only family is `test_amdgpu_family`.
        rec = _make_record(inputs={"test_amdgpu_family": "gfx94X-dcgpu"})
        self.assertEqual(derive_architectures(rec), ["gfx94X-dcgpu"])

    def test_explicit_families_take_precedence_over_test_family(self):
        rec = _make_record(
            inputs={
                "amdgpu_families": "gfx906",
                "test_amdgpu_family": "gfx94X-dcgpu",
            }
        )
        self.assertEqual(derive_architectures(rec), ["gfx906"])

    def test_job_name_fallback_when_no_arch_input(self):
        rec = _make_record(inputs={})
        rec.jobs = [_job("Build (gfx94X-dcgpu, linux)"), _job("Build (gfx110X-all)")]
        self.assertEqual(derive_architectures(rec), ["gfx94X-dcgpu", "gfx110X-all"])


class DerivePlatformAndPipelineTest(unittest.TestCase):
    def test_setup_is_global_setup_leaf(self):
        rec = _path_record(".github/workflows/setup_multi_arch.yml")
        self.assertEqual(derive_platform_and_pipeline(rec), ("", "setup", "setup"))

    def test_orchestrators_classify_as_orchestrator_pipeline(self):
        # Orchestrators own no leaf; they classify to pipeline_type=orchestrator
        # with a phase naming the orchestrator and a platform ("" top-level,
        # "linux"/"windows" per-platform).
        cases = {
            "multi_arch_release.yml": ("", "orchestrator", "release"),
            "multi_arch_release_asan.yml": ("", "orchestrator", "release-asan"),
            "multi_arch_release_linux.yml": (
                "linux",
                "orchestrator",
                "release-linux",
            ),
            "multi_arch_release_windows.yml": (
                "windows",
                "orchestrator",
                "release-windows",
            ),
            "multi_arch_repackage.yml": ("", "orchestrator", "repackage"),
            "build_portable_linux_python_packages.yml": (
                "linux",
                "orchestrator",
                "python-packages",
            ),
            "build_windows_python_packages.yml": (
                "windows",
                "orchestrator",
                "python-packages",
            ),
        }
        for wf, expected in cases.items():
            with self.subTest(wf=wf):
                rec = _path_record(f".github/workflows/{wf}")
                self.assertEqual(derive_platform_and_pipeline(rec), expected)

    def test_orchestrator_lookalike_not_in_specs_raises(self):
        # An orchestrator-shaped filename that is NOT in ORCHESTRATOR_SPECS must
        # fall through to the raise, not be fuzzy-matched to a registered one.
        rec = _path_record(".github/workflows/multi_arch_release_macos.yml")
        with self.assertRaises(ValueError):
            derive_platform_and_pipeline(rec)

    def test_native_packages_fan_out_by_input(self):
        path = ".github/workflows/multi_arch_build_native_linux_packages.yml"
        rpm = _path_record(path, inputs={"native_package_type": "rpm"})
        deb = _path_record(path, inputs={"native_package_type": "deb"})
        self.assertEqual(
            derive_platform_and_pipeline(rpm), ("linux", "native_packages", "rpm")
        )
        self.assertEqual(
            derive_platform_and_pipeline(deb), ("linux", "native_packages", "deb")
        )

    def test_unregistered_workflow_raises(self):
        rec = _path_record(".github/workflows/does_not_exist.yml")
        with self.assertRaises(ValueError):
            derive_platform_and_pipeline(rec)

    def test_python_packages_are_per_platform_orchestrators(self):
        # Build sub-steps that package the ROCm wheels self-report (notify_quartz
        # in every workflow, each passing its own `reporting_workflow`). They are
        # captured as per-platform orchestrators -- no leaf, no completion signal
        # -- rather than raising like an unregistered workflow.
        for wf, platform in (
            ("build_portable_linux_python_packages.yml", "linux"),
            ("build_windows_python_packages.yml", "windows"),
        ):
            with self.subTest(wf=wf):
                rec = _path_record(f".github/workflows/{wf}")
                self.assertEqual(
                    derive_platform_and_pipeline(rec),
                    (platform, "orchestrator", "python-packages"),
                )

    def test_pytorch_wheels_platform_comes_from_runner_label(self):
        path = ".github/workflows/test_pytorch_wheels.yml"
        linux = _path_record(
            path,
            inputs={"amdgpu_family": "gfx94X-dcgpu", "test_runs_on": "linux-gfx942"},
        )
        windows = _path_record(
            path,
            inputs={
                "amdgpu_family": "gfx110X-all",
                "test_runs_on": "windows-gfx110X-gpu-rocm",
            },
        )
        self.assertEqual(
            derive_platform_and_pipeline(linux), ("linux", "pytorch", "test")
        )
        self.assertEqual(
            derive_platform_and_pipeline(windows), ("windows", "pytorch", "test")
        )

    def test_delegated_wheel_build_workflows_are_registered(self):
        cases = {
            "multi_arch_build_portable_linux_pytorch_wheels.yml": (
                "linux",
                "pytorch",
                "build",
            ),
            "multi_arch_build_windows_pytorch_wheels.yml": (
                "windows",
                "pytorch",
                "build",
            ),
            "multi_arch_build_linux_jax_wheels.yml": (
                "linux",
                "jax",
                "build",
            ),
        }
        for wf, expected in cases.items():
            with self.subTest(wf=wf):
                rec = _path_record(f".github/workflows/{wf}")
                self.assertEqual(derive_platform_and_pipeline(rec), expected)

    def test_pytorch_wheels_full_is_distinct_test_full_phase(self):
        # The full suite must NOT share the smoke test's `test` leaf: both can
        # run for the same build, so it routes to the sibling `test-full` phase.
        rec = _path_record(".github/workflows/test_pytorch_wheels_full.yml")
        self.assertEqual(
            derive_platform_and_pipeline(rec), ("linux", "pytorch", "test-full")
        )

    def test_test_artifacts_is_rocm_test_leaf_platform_from_runner(self):
        # `test_artifacts.yml` is dispatched per-arch by both release
        # orchestrators; platform comes from the `test_runs_on` runner label.
        path = ".github/workflows/test_artifacts.yml"
        linux = _path_record(
            path,
            inputs={"amdgpu_families": "gfx942", "test_runs_on": "linux-mi300-1gpu"},
        )
        windows = _path_record(
            path,
            inputs={"amdgpu_families": "gfx1100", "test_runs_on": "windows-strix-gpu"},
        )
        self.assertEqual(derive_platform_and_pipeline(linux), ("linux", "rocm", "test"))
        self.assertEqual(
            derive_platform_and_pipeline(windows), ("windows", "rocm", "test")
        )
        for label in ("wsl-gfx1101-gpu-rocm", "test-wsl-gfx120X-gpu-rocm"):
            with self.subTest(label=label):
                wsl = _path_record(
                    path,
                    inputs={"amdgpu_families": "gfx110X-all", "test_runs_on": label},
                )
                self.assertEqual(
                    derive_platform_and_pipeline(wsl), ("wsl", "rocm", "test")
                )

    def test_test_artifacts_defaults_to_linux_without_windows_runner(self):
        rec = _path_record(
            ".github/workflows/test_artifacts.yml",
            inputs={"amdgpu_families": "gfx942"},
        )
        self.assertEqual(derive_platform_and_pipeline(rec), ("linux", "rocm", "test"))

    def test_test_multi_arch_linux_jax_wheels_is_jax_test_leaf(self):
        # JAX is linux-only; arch comes from `test_amdgpu_family`.
        rec = _path_record(
            ".github/workflows/test_multi_arch_linux_jax_wheels.yml",
            inputs={"test_amdgpu_family": "gfx94X-dcgpu"},
        )
        self.assertEqual(derive_platform_and_pipeline(rec), ("linux", "jax", "test"))
        self.assertEqual(derive_architectures(rec), ["gfx94X-dcgpu"])

    def test_workflows_without_status_json_leaf_are_registered(self):
        # None of these has a status.json slot yet: the XLA test and the MSI build
        # are in `_SKIP_WORKFLOW_NAMES`, the MSI install test is skipped like the
        # linux native install test. They still need a spec, or classification
        # raises and the receive workflow fails once they report.
        cases = {
            "test_multi_arch_linux_xla.yml": ("linux", "xla", "test"),
            "multi_arch_build_native_windows_packages.yml": (
                "windows",
                "native_packages",
                "msi",
            ),
            "test_native_windows_packages_install.yml": (
                "windows",
                "native_packages",
                "test",
            ),
        }
        for wf, expected in cases.items():
            with self.subTest(wf=wf):
                rec = _path_record(f".github/workflows/{wf}")
                self.assertEqual(derive_platform_and_pipeline(rec), expected)


def _leaf_run() -> WorkflowRunRecord:
    rec = _make_record()
    rec.path = ".github/workflows/multi_arch_build_portable_linux.yml"
    rec.classification.platform = "linux"
    rec.classification.pipeline_type = "rocm"
    rec.classification.pipeline_phase = "build"
    return rec


def _orchestrator_run(
    path: str = ".github/workflows/multi_arch_release.yml",
) -> WorkflowRunRecord:
    # Orchestrators classify to pipeline_type=orchestrator with a phase/platform
    # from ORCHESTRATOR_SPECS; derive_effective_owner_run_id keys off that tuple
    # to treat a top-level (finalizing) orchestrator as its own owner.
    spec = ORCHESTRATOR_SPECS[path.rsplit("/", 1)[-1]]
    rec = _make_record()
    rec.path = path
    rec.classification.platform = spec.platform
    rec.classification.pipeline_type = spec.pipeline_type
    rec.classification.pipeline_phase = spec.pipeline_phase
    return rec


class DeriveEffectiveOwnerRunIdTest(unittest.TestCase):
    def test_top_level_orchestrator_is_self(self):
        # The orchestrator generates `quartz_tracking_id` from its own
        # `github.run_id` but does not carry it on its own inputs, so it owns
        # itself via the base case.
        run = _orchestrator_run()
        run.workflow_run_id = 29079513704
        self.assertEqual(derive_effective_owner_run_id(run), 29079513704)

    def test_top_level_asan_orchestrator_is_self(self):
        run = _orchestrator_run(".github/workflows/multi_arch_release_asan.yml")
        run.workflow_run_id = 29079513705
        self.assertEqual(derive_effective_owner_run_id(run), 29079513705)

    def test_descendant_uses_quartz_tracking_id(self):
        # Every triggered workflow carries the top-level owner in the propagated
        # id, regardless of its immediate GitHub parent.
        run = _leaf_run()
        run.inputs = {"quartz_tracking_id": "29079513704;nightly"}
        run.parent_workflow = {
            "id": 29080000000,
            "name": "multi_arch_release_linux.yml",
        }
        self.assertEqual(derive_effective_owner_run_id(run), 29079513704)

    def test_three_field_id_supplies_the_owner(self):
        run = _leaf_run()
        run.inputs = {"quartz_tracking_id": "29079513704;nightly;asan-debug"}
        self.assertEqual(derive_effective_owner_run_id(run), 29079513704)

    def test_too_few_tracking_id_fields_raise(self):
        # The release type is required; a bare run id is a producer bug.
        for value in ("29079513704", "29079513704;"):
            with self.subTest(value=value):
                run = _leaf_run()
                run.inputs = {"quartz_tracking_id": value}
                with self.assertRaises(ValueError):
                    derive_effective_owner_run_id(run)

    def test_too_many_tracking_id_fields_raise(self):
        run = _leaf_run()
        run.inputs = {"quartz_tracking_id": "29079513704;nightly;asan;extra"}
        with self.assertRaises(ValueError):
            derive_effective_owner_run_id(run)

    def test_no_quartz_tracking_id_returns_none(self):
        # Untracked runs (CI, tracking disabled) carry no owner: the immediate
        # GitHub parent is no longer used as a fallback.
        run = _leaf_run()
        run.trigger_workflow_run_id = 123456
        run.parent_workflow = {"id": 123456, "name": "multi_arch_release_linux.yml"}
        self.assertIsNone(derive_effective_owner_run_id(run))

    def test_empty_quartz_tracking_id_returns_none(self):
        run = _leaf_run()
        run.inputs = {"quartz_tracking_id": ""}
        self.assertIsNone(derive_effective_owner_run_id(run))


class DeriveBuildVariantTest(unittest.TestCase):
    def test_tracking_id_wins_over_direct_input(self):
        # A run's own `build_variant` input never picks the document: only the
        # orchestrator-stamped id does.
        run = _leaf_run()
        run.inputs = {
            "build_variant": "release",
            "quartz_tracking_id": "123;nightly;asan-debug",
        }
        self.assertEqual(derive_build_variant(run), "asan-debug")

    def test_tracking_id_supplies_descendant_variant(self):
        run = _leaf_run()
        run.inputs = {"quartz_tracking_id": "123;nightly;asan-debug"}
        self.assertEqual(derive_build_variant(run), "asan-debug")

    def test_two_field_tracking_id_is_release(self):
        # TODO: drop with 2-field `quartz_tracking_id` support.
        run = _leaf_run()
        run.inputs = {
            "quartz_tracking_id": "123;nightly",
            "build_variant": "asan-debug",
        }
        self.assertEqual(derive_build_variant(run), "release")

    def test_untracked_run_has_no_variant(self):
        # A direct input without a tracking id (manual dispatch, CI) claims nothing,
        # and neither does an ASAN version marker.
        run = _leaf_run()
        run.inputs = {"build_variant": "asan-debug"}
        run.rocm_version = "2.12.0+rocm10.1.0a20260823.asan"
        self.assertEqual(derive_build_variant(run), "")

    def test_too_few_tracking_id_fields_raise(self):
        run = _leaf_run()
        run.inputs = {"quartz_tracking_id": "123"}
        with self.assertRaises(ValueError):
            derive_build_variant(run)

    def test_too_many_tracking_id_fields_raise(self):
        run = _leaf_run()
        run.inputs = {"quartz_tracking_id": "123;nightly;asan;extra"}
        with self.assertRaises(ValueError):
            derive_build_variant(run)

    def test_orchestrator_without_input_uses_its_phase_variant(self):
        for path, expected in (
            (".github/workflows/multi_arch_release.yml", "release"),
            (".github/workflows/multi_arch_release_asan.yml", "asan-debug"),
        ):
            with self.subTest(path=path):
                run = _orchestrator_run(path)
                run.inputs = {}
                self.assertEqual(derive_build_variant(run), expected)

    def test_orchestrator_input_is_taken_verbatim(self):
        for path in (
            ".github/workflows/multi_arch_release.yml",
            ".github/workflows/multi_arch_release_asan.yml",
        ):
            with self.subTest(path=path):
                run = _orchestrator_run(path)
                run.inputs = {"build_variant": "asan"}
                self.assertEqual(derive_build_variant(run), "asan")

    def test_orchestrator_input_matching_its_phase_is_returned(self):
        for path, variant in (
            (".github/workflows/multi_arch_release.yml", "release"),
            (".github/workflows/multi_arch_release_asan.yml", "asan-debug"),
        ):
            with self.subTest(path=path):
                run = _orchestrator_run(path)
                run.inputs = {"build_variant": variant}
                self.assertEqual(derive_build_variant(run), variant)

    def test_orchestrator_tracked_input_conflicting_with_its_phase_raises(self):
        for path, variant, phase_variant in (
            (".github/workflows/multi_arch_release.yml", "asan-debug", "release"),
            (".github/workflows/multi_arch_release_asan.yml", "release", "asan-debug"),
        ):
            with self.subTest(path=path):
                run = _orchestrator_run(path)
                run.workflow_run_id = 4242
                run.inputs = {"build_variant": variant}
                with self.assertRaisesRegex(
                    ValueError,
                    f"run 4242 declares build_variant='{variant}' but its phase "
                    f"builds '{phase_variant}'",
                ):
                    derive_build_variant(run)

    def test_orchestrator_unknown_input_raises(self):
        for path in (
            ".github/workflows/multi_arch_release.yml",
            ".github/workflows/multi_arch_release_asan.yml",
        ):
            with self.subTest(path=path):
                run = _orchestrator_run(path)
                run.workflow_run_id = 4242
                run.inputs = {"build_variant": "bogus"}
                with self.assertRaisesRegex(
                    ValueError, "run 4242 declares unknown build_variant='bogus'"
                ):
                    derive_build_variant(run)

    def test_setup_unknown_input_raises(self):
        run = _make_record(
            inputs={
                "build_variant": "bogus",
                "quartz_tracking_id": "123;nightly;release",
            }
        )
        run.path = ".github/workflows/setup_multi_arch.yml"
        run.classification.pipeline_type = "setup"
        run.classification.pipeline_phase = "setup"
        with self.assertRaisesRegex(ValueError, "unknown build_variant='bogus'"):
            derive_build_variant(run)

    def test_setup_input_is_taken_verbatim(self):
        # TODO: drop the 2-field "123;nightly" case with 2-field id support.
        for tracking_id in ("123;nightly;asan-debug", "123;nightly", ""):
            with self.subTest(tracking_id=tracking_id):
                run = _make_record(
                    inputs={
                        "build_variant": "asan-debug",
                        "quartz_tracking_id": tracking_id,
                    }
                )
                run.path = ".github/workflows/setup_multi_arch.yml"
                run.classification.pipeline_type = "setup"
                run.classification.pipeline_phase = "setup"
                self.assertEqual(derive_build_variant(run), "asan-debug")

    def test_setup_input_conflicting_with_tracking_id_raises(self):
        run = _make_record(
            inputs={
                "build_variant": "asan-debug",
                "quartz_tracking_id": "123;nightly;release",
            }
        )
        run.path = ".github/workflows/setup_multi_arch.yml"
        run.classification.pipeline_type = "setup"
        run.classification.pipeline_phase = "setup"
        with self.assertRaisesRegex(ValueError, "build_variant='asan-debug'"):
            derive_build_variant(run)

    def test_setup_without_input_falls_back_to_tracking_id(self):
        run = _make_record(inputs={"quartz_tracking_id": "123;nightly;asan-debug"})
        run.path = ".github/workflows/setup_multi_arch.yml"
        run.classification.pipeline_type = "setup"
        run.classification.pipeline_phase = "setup"
        self.assertEqual(derive_build_variant(run), "asan-debug")


class ClassifyOwnerNormalizationOrderingTest(unittest.TestCase):
    """`classify()` must normalize the owner AFTER deriving source_run_id.

    `derive_source_run_id` reads `trigger_workflow_run_id` as its fallback, so it
    must see the *immediate* GitHub parent -- but `classify()` then overwrites
    that field with the resolved top-level owner. If someone reorders the two
    calls, source_run_id would resolve off the already-overwritten owner. This
    pins the ordering the "Normalize last" comment describes.
    """

    def test_source_run_id_sees_immediate_parent_not_resolved_owner(self):
        run = _make_record(
            release_type="nightly",
            # `quartz_tracking_id` carries the top-level owner (999) without an
            # `artifact_run_id`, which would otherwise short-circuit
            # derive_source_run_id and mask the ordering it depends on.
            inputs={"quartz_tracking_id": "999;nightly;release"},
        )
        run.path = ".github/workflows/multi_arch_build_portable_linux.yml"
        run.trigger_workflow_run_id = 111  # immediate GitHub parent

        classify(run, "ROCm/rockrel")

        # source_run_id keyed off the immediate parent (111), proving it ran
        # before normalization; trigger_workflow_run_id is the resolved owner.
        self.assertEqual(run.classification.source_run_id, "111")
        self.assertEqual(run.trigger_workflow_run_id, 999)


class ClassifyRepositoryTest(unittest.TestCase):
    def _run(self) -> WorkflowRunRecord:
        run = _make_record(release_type="nightly")
        run.path = ".github/workflows/multi_arch_build_portable_linux.yml"
        return run

    def test_copies_envelope_repository(self):
        run = self._run()
        classify(run, "ROCm/rockrel")
        self.assertEqual(run.classification.repository, "ROCm/rockrel")

    def test_empty_repository_raises(self):
        with self.assertRaisesRegex(ValueError, "empty repository"):
            classify(self._run(), "")


if __name__ == "__main__":
    unittest.main()
