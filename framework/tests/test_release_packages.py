import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "prepare_release_assets", ROOT / "scripts/release/prepare-release-assets.py"
)
release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release)
REVISION = "1" * 40


@pytest.fixture
def inputs(tmp_path):
    root = tmp_path / "source"
    (root / "scripts").mkdir(parents=True)
    for name in ("install.sh", "install.ps1"):
        shutil.copyfile(ROOT / "scripts" / name, root / "scripts" / name)
    directories = {}
    for suffix, (platform, extension, _) in release.PACKAGES.items():
        directory = tmp_path / suffix
        directory.mkdir()
        name = f"inferssd-261109.250-{suffix}"
        archive = directory / (name + extension)
        archive.write_bytes((suffix + " checked package").encode())
        package = {
            "schema": "inferssd-package 1",
            "name": name,
            "platform": platform,
            "file": archive.name,
            "size": archive.stat().st_size,
            "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
            "version": "261109.250",
            "tag": "261109.250",
            "revision": REVISION,
            "build": 250,
            "date": "2026-11-09",
            "label": "261109.250.1111111",
        }
        (directory / (name + ".json")).write_text(json.dumps(package))
        directories[suffix] = directory
    return root, directories, tmp_path / "assets"


def prepare(inputs, tag="261109.250", revision=REVISION, signed_installer=None):
    root, directories, output = inputs
    return release.prepare(
        root, directories, output, tag, revision, "wici-ai/inferssd", signed_installer
    )


SIGNATURE = b"\r\n# SIG # Begin signature block\r\n# MIIx\r\n# SIG # End signature block\r\n"


def test_one_release_contains_every_package_and_both_pinned_installers(inputs):
    root, _, output = inputs
    originals = {
        name: (root / "scripts" / name).read_bytes() for name in ("install.sh", "install.ps1")
    }
    files = prepare(inputs)
    assert len(files) == 8 and set(files) == {p.name for p in output.iterdir()}
    assert {
        "install.sh",
        "install.ps1",
        "latest-macos.json",
        "latest-windows-vulkan.json",
        "latest-windows-cuda.json",
    } <= set(files)
    for platform, _, listing in release.PACKAGES.values():
        package = json.loads((output / listing).read_text())
        assert package["platform"] == platform and package["revision"] == REVISION
        assert (
            package["url"]
            == "https://github.com/wici-ai/inferssd/releases/download/261109.250/" + package["file"]
        )
        assert (output / package["file"]).exists()
    shell = (output / "install.sh").read_text()
    powershell = (output / "install.ps1").read_text()
    assert "DEFAULT_REF=261109.250" in shell
    assert (
        "PACKAGES=https://github.com/wici-ai/inferssd/releases/download/261109.250/latest-macos.json"
        in shell
    )
    assert "$DefaultRef = '261109.250'" in powershell
    base = "https://github.com/wici-ai/inferssd/releases/download/261109.250/"
    assert f"$VulkanPackages = '{base}latest-windows-vulkan.json'" in powershell
    assert f"$CudaPackages = '{base}latest-windows-cuda.json'" in powershell
    for name, original in originals.items():
        assert (root / "scripts" / name).read_bytes() == original


@pytest.mark.parametrize(
    "field,value",
    [
        ("version", "261109.251"),
        ("tag", None),
        ("tag", "261109.251"),
        ("tag", "v261109.250"),
        ("name", "inferssd-261109.250.1111111-windows-x64-cuda"),
        ("revision", "2" * 40),
        ("build", 251),
        ("label", "another-build"),
        ("sha256", "0" * 64),
        ("size", 1),
    ],
)
def test_other_version_commit_build_or_changed_bytes_cannot_enter_a_release(inputs, field, value):
    _, directories, output = inputs
    listing = next(directories["windows-x64-cuda"].glob("*.json"))
    package = json.loads(listing.read_text())
    package[field] = value
    listing.write_text(json.dumps(package))
    with pytest.raises(ValueError):
        prepare(inputs)
    assert not output.exists()


def test_missing_platform_and_existing_assets_are_not_silently_replaced(inputs):
    _, directories, output = inputs
    manifest = next(directories["windows-x64-vulkan"].glob("*.json"))
    saved = manifest.read_bytes()
    manifest.unlink()
    with pytest.raises(ValueError, match="expected one checked"):
        prepare(inputs)
    manifest.write_bytes(saved)
    output.mkdir()
    existing = output / "install.ps1"
    existing.write_text("published bytes")
    with pytest.raises(ValueError, match="existing assets were preserved"):
        prepare(inputs)
    assert existing.read_text() == "published bytes"


def test_the_signed_pinned_installer_is_published_byte_for_byte(inputs, tmp_path):
    root, _, output = inputs
    pinned = release.pinned_powershell(root, "261109.250", "wici-ai/inferssd")
    signed = tmp_path / "signed-install.ps1"
    signed.write_bytes(pinned.encode() + SIGNATURE)
    prepare(inputs, signed_installer=signed)
    assert (output / "install.ps1").read_bytes() == signed.read_bytes()
    assert "$DefaultRef = '261109.250'" in pinned


@pytest.mark.parametrize(
    "change",
    [
        lambda body: body.replace(b"261109.250", b"261109.249", 1) + SIGNATURE,
        lambda body: body + b"Write-Output 'added'\n" + SIGNATURE,
        lambda body: body,
    ],
)
def test_a_signed_installer_must_be_the_pinned_installer(inputs, tmp_path, change):
    root, _, output = inputs
    pinned = release.pinned_powershell(root, "261109.250", "wici-ai/inferssd").encode()
    signed = tmp_path / "signed-install.ps1"
    signed.write_bytes(change(pinned))
    with pytest.raises(ValueError, match="pinned installer"):
        prepare(inputs, signed_installer=signed)
    assert not output.exists()


def test_the_signing_job_writes_the_same_pinned_installer(tmp_path):
    written = tmp_path / "out" / "install.ps1"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/release/prepare-release-assets.py"),
            "--pinned-install-ps1",
            str(written),
            "--tag",
            "261109.250",
            "--repository",
            "wici-ai/inferssd",
        ],
        check=True,
    )
    expected = release.pinned_powershell(ROOT, "261109.250", "wici-ai/inferssd")
    assert written.read_bytes() == expected.encode()


def test_released_windows_packages_are_signed_before_their_check():
    yaml = pytest.importorskip("yaml")
    jobs = yaml.load(
        (ROOT / ".github/workflows/package-windows.yml").read_text(), Loader=yaml.BaseLoader
    )["jobs"]
    sign = jobs["sign"]
    assert sign["needs"] == "build" and sign["environment"] == "windows-signing"
    assert sign["if"] == "inputs.release_tag"
    uploads = [s for s in sign["steps"] if s.get("uses", "").startswith("actions/upload-artifact")]
    # Each backend's signing replaces that backend's built package with the signed one.
    assert {s["with"]["name"] for s in uploads if s["with"].get("overwrite") == "true"} == {
        "package-windows-x64-${{ matrix.backend }}",
    }
    assert set(jobs["check"]["needs"]) == {"build", "sign"}


def test_the_tag_and_commit_must_be_the_packages(inputs):
    with pytest.raises(ValueError, match="release version and tag commit"):
        prepare(inputs, tag="261109.251")
    # A tag of the old form names no release now.
    with pytest.raises(ValueError, match="<yymmdd>.<build>"):
        prepare(inputs, tag="v0.1.3")
    with pytest.raises(ValueError, match="tag commit"):
        prepare(inputs, revision="3" * 40)


def test_release_notes_put_highlights_and_installation_before_the_changes(tmp_path):
    (tmp_path / "CHANGELOG.md").write_text(
        "# Changelog\n\n## 261118.294 - 2026-11-18\n\nSigned packages.\n\n"
        "## 0.1.4 - 2026-11-10\n\nOlder.\n"
    )
    changes = "## What's Changed\n* ci: one release (#1)\n"
    notes = release.release_notes(tmp_path, "261118.294", "wici-ai/inferssd", changes)
    base = "https://github.com/wici-ai/inferssd/releases/download/261118.294"
    assert notes.startswith("Signed packages.\n\n### Install or upgrade\n")
    assert f"curl -fsSL {base}/install.sh | sh" in notes
    assert f"irm {base}/install.ps1 | iex" in notes
    assert notes.endswith(changes) and "Older." not in notes
    # A release without a section of its own has the installation and the changes alone.
    plain = release.release_notes(tmp_path, "261119.301", "wici-ai/inferssd", changes)
    assert plain.startswith("### Install or upgrade\n") and plain.endswith(changes)


def test_release_notes_name_pull_requests_and_credit_every_contributor(tmp_path):
    (tmp_path / "CHANGELOG.md").write_text("# Changelog\n")
    pull = "https://github.com/wici-ai/inferssd/pull"
    changes = (
        "## What's Changed\n"
        f"* engine: one thing by @Chikati in {pull}/164\n"
        f"* model: another by @Bi666666 in {pull}/292\n"
        f"* docs: a third by @Chikati in {pull}/310\n"
        f"* ci: bump by @dependabot[bot] in {pull}/311\n"
        "* an entry GitHub may write otherwise\n"
        "\n## New Contributors\n"
        f"* @Bi666666 made their first contribution in {pull}/292\n"
        "\n**Full Changelog**: https://github.com/wici-ai/inferssd/compare/v0.1.4...v0.1.5\n"
    )
    notes = release.release_notes(tmp_path, "261119.301", "wici-ai/inferssd", changes)
    changed = notes[notes.index("## What's Changed") :]
    assert changed == (
        "## What's Changed\n"
        "* engine: one thing (#164)\n"
        "* model: another (#292)\n"
        "* docs: a third (#310)\n"
        "* ci: bump (#311)\n"
        "* an entry GitHub may write otherwise\n"
        "\n## Contributors\n\n"
        "@Chikati, @Bi666666\n"
        "\n**Full Changelog**: https://github.com/wici-ai/inferssd/compare/v0.1.4...v0.1.5\n"
    )


def test_every_published_package_is_a_release_of_main():
    yaml = pytest.importorskip("yaml")
    workflow = yaml.load(
        (ROOT / ".github/workflows/release.yml").read_text(), Loader=yaml.BaseLoader
    )
    assert set(workflow["on"]) == {"workflow_dispatch"}
    # The version is that of main's head, or of the earlier commit of main that revision names;
    # github_release says whether a GitHub release is made, and inherit_prefix_caches carries
    # forward compatible prefix-cache.json entries (skipping exclude_prefix_cache_models).
    inputs = workflow["on"]["workflow_dispatch"]["inputs"]
    assert set(inputs) == {
        "pr_translations",
        "github_release",
        "revision",
        "inherit_prefix_caches",
        "exclude_prefix_cache_models",
        "platforms",
        "fast_check",
        "include_docker",
    }
    assert inputs["pr_translations"]["type"] == "string"
    assert inputs["pr_translations"]["default"] == "{}"
    assert inputs["pr_translations"].get("required", "false") == "false"
    assert inputs["github_release"]["type"] == "boolean"
    assert inputs["github_release"]["default"] == "true"
    assert inputs["revision"]["type"] == "string"
    assert inputs["revision"]["default"] == ""
    assert inputs["inherit_prefix_caches"]["type"] == "boolean"
    assert inputs["inherit_prefix_caches"]["default"] == "true"
    assert inputs["exclude_prefix_cache_models"]["type"] == "string"
    assert inputs["exclude_prefix_cache_models"]["default"] == ""
    assert inputs["platforms"]["type"] == "choice"
    assert inputs["platforms"]["default"] == "all"
    assert inputs["fast_check"]["type"] == "boolean"
    assert inputs["fast_check"]["default"] == "false"
    assert inputs["include_docker"]["type"] == "boolean"
    assert inputs["include_docker"]["default"] == "true"
    jobs = workflow["jobs"]
    assert "pr-digest" not in jobs
    assert not (ROOT / ".github/workflows/pr-digest.yml").exists()
    release_with = {
        "source_ref": "${{ needs.validate.outputs.revision }}",
        "release_tag": "${{ needs.validate.outputs.tag }}",
    }
    assert jobs["macos"]["uses"] == "./.github/workflows/package-macos.yml"
    assert jobs["macos"]["with"] == {**release_with, "fast_check": "${{ inputs.fast_check }}"}
    # Each Windows package in a call of its own, so one does not wait for the other.
    for backend in ("vulkan", "cuda"):
        call = jobs[f"windows-{backend}"]
        assert call["uses"] == "./.github/workflows/package-windows.yml"
        assert call["with"] == {**release_with, "backends": f'["{backend}"]'}
    # Every secret the Windows package workflow reads is declared, required and passed by name: a
    # reusable workflow's job reads an environment secret only when its caller passes it, and an
    # unpassed one is an empty string, which once left the signing job without its credential.
    windows_text = (ROOT / ".github/workflows/package-windows.yml").read_text()
    windows = yaml.load(windows_text, Loader=yaml.BaseLoader)
    declared = windows["on"]["workflow_call"]["secrets"]
    assert set(re.findall(r"secrets\.([A-Z_]+)", windows_text)) == set(declared)
    signing = {"ES_USERNAME", "ES_PASSWORD", "ES_CREDENTIAL_ID", "ES_TOTP_SECRET"}
    assert set(declared) == {"APP_VERSIONING_TOKEN"} | signing
    assert all(entry["required"] == "true" for entry in declared.values())
    for backend in ("vulkan", "cuda"):
        assert jobs[f"windows-{backend}"]["secrets"] == {
            name: f"${{{{ secrets.{name} }}}}" for name in declared
        }
    version = next(s for s in jobs["validate"]["steps"] if s.get("id") == "version")
    assert version["env"] == {
        "REVISION": "${{ inputs.revision }}",
        "GITHUB_RELEASE": "${{ inputs.github_release }}",
        "PLATFORMS": "${{ inputs.platforms }}",
    }
    choice = version["run"]
    assert "refs/heads/main" in choice
    # The commit named must be main's head or in its history.
    assert 'git merge-base --is-ancestor "$revision" HEAD' in choice
    assert '--date=format-local:%y%m%d "$revision").$(git rev-list --count "$revision")' in choice
    # A version that is already a tag stops the run before anything is built or published.
    assert 'git rev-parse -q --verify "refs/tags/$tag"' in choice
    # Each package reaches the CDN and its package list once its own package checks pass, not
    # when the slowest does.
    published = {
        "publish-macos": ("macos", "package-macos", "dist/macos"),
        "publish-windows-vulkan": (
            "windows-vulkan",
            "package-windows-x64-vulkan",
            "dist/windows-vulkan",
        ),
        "publish-windows-cuda": ("windows-cuda", "package-windows-x64-cuda", "dist/windows-cuda"),
    }
    for job, (package, artifact, dist) in published.items():
        assert jobs[job]["runs-on"] == "ubuntu-24.04"
        assert set(jobs[job]["needs"]) == {"validate", package}
        steps = jobs[job]["steps"]
        assert any(s.get("with", {}).get("name") == artifact for s in steps)
        run = next(s["run"] for s in steps if "Publish the" in s.get("name", ""))
        assert "scripts/release/publish-package.py" in run
        assert "scripts/publish-package.py" in run
        assert run.rstrip().endswith(f'"$publisher" {dist}')
    # Published releases carry forward compatible prefix caches in prefix-cache.json.
    reg_prefix = jobs["register-prefix-caches"]
    assert set(reg_prefix["needs"]) == {"validate", *published}
    assert "inputs.inherit_prefix_caches" in reg_prefix["if"]
    reg_run = next(
        s["run"] for s in reg_prefix["steps"] if "prefix-cache.json" in s.get("name", "")
    )
    assert "scripts/release/publish-prefix-caches.py" in reg_run
    assert "--register-engine" in reg_run and "--from-engine auto" in reg_run
    # The GitHub release comes last, once every package is published, and only when asked for with
    # all platforms.
    release = jobs["release"]
    assert release["runs-on"] == "ubuntu-24.04"
    assert release["if"] == "inputs.github_release && inputs.platforms == 'all'"
    assert set(release["needs"]) == {"validate", *(p for p, _, _ in published.values()), *published}
    preparation = next(s["run"] for s in release["steps"] if "Prepare both" in s.get("name", ""))
    assert "--signed-install-ps1 dist/install-windows/install.ps1" in preparation
    notes = next(s["run"] for s in release["steps"] if s.get("name") == "Write the release notes")
    assert 'target_commitish="$RELEASE_REVISION"' in notes
    assert 'previous_tag_name="$PREVIOUS"' in notes
    assert ".inputs.pr_translations" in notes
    assert 'pr-digest.py --notes release-notes.md --tag "$TAG"' in notes
    assert "git push" not in notes and "release-assets/" not in notes
    assert release["steps"][-1]["with"]["path"] == "out/release-digest/index.html"
    poster_files = jobs["poster"]["steps"][-1]["with"]["path"].splitlines()
    assert poster_files == [
        "out/release-digest/index.html",
        "out/release-digest/poster.png",
        "out/release-digest/poster.*.png",
    ]
    check = next(s for s in jobs["validate"]["steps"] if "--check-copy" in s.get("run", ""))
    assert check["if"] == "inputs.github_release"
    assert jobs["poster"]["needs"] == "release"
    assert jobs["poster"]["permissions"] == {"contents": "read"}
    assert any("pr-poster.py" in s.get("run", "") for s in jobs["poster"]["steps"])
    publication = next(
        s["run"] for s in release["steps"] if "Publish the release" in s.get("name", "")
    )
    assert "--notes-file release-notes.md" in publication
    assert "--draft --target" in publication and "--draft=false --latest" in publication
    assert "its release and assets will not be replaced" in publication
    assert "publish-package.py" not in yaml.dump(release)
    # The Windows package workflow packages the backends it is given, each signed on its own, one
    # signing at a time; the Vulkan package's signing also signs the pinned installer, once a run.
    backends = windows["on"]["workflow_call"]["inputs"]["backends"]
    assert backends["required"] == "false" and backends["default"] == '["vulkan", "cuda"]'
    every = """${{ fromJSON(inputs.backends || '["vulkan", "cuda"]') }}"""
    for job in ("build", "sign", "check"):
        assert windows["jobs"][job]["strategy"]["matrix"]["backend"] == every
    assert "inputs.backends" in windows["concurrency"]["group"]
    assert windows["jobs"]["check"]["strategy"]["matrix"]["phase"] == ["Relocate", "Install"]
    # Package builds route CUDA and Vulkan to dedicated build runners when configured,
    # falling back to the larger hosted runner; checks keep using windows-2025.
    build_on = windows["jobs"]["build"]["runs-on"]
    assert build_on == (
        "${{ matrix.backend == 'cuda' && (vars.INFERSSD_WINDOWS_CUDA_BUILD_RUNNER"
        " || vars.INFERSSD_WINDOWS_BUILD_RUNNER || 'release-packaging-runner-windows')"
        " || (vars.INFERSSD_WINDOWS_VULKAN_BUILD_RUNNER || vars.INFERSSD_WINDOWS_BUILD_RUNNER"
        " || 'release-packaging-runner-windows') }}"
    )
    win_build_step = next(
        s for s in windows["jobs"]["build"]["steps"] if "relocatable engine" in s.get("name", "")
    )
    assert "INFERSSD_CUDA_COMPILER_LAUNCHER" not in win_build_step["env"]
    win_check_step = next(
        s
        for s in windows["jobs"]["check"]["steps"]
        if "without developer tools" in s.get("name", "")
    )
    assert "Parameters.ContainsKey('Phase')" in win_check_step["run"]
    assert windows["jobs"]["sign"]["runs-on"] == (
        "${{ vars.INFERSSD_WINDOWS_SIGN_RUNNER || 'windows-2025' }}"
    )
    assert windows["jobs"]["check"]["runs-on"] == "windows-2025"
    sign = windows["jobs"]["sign"]
    assert sign["concurrency"] == {"group": "windows-signing", "cancel-in-progress": "false"}
    installer = [
        s
        for s in sign["steps"]
        if "install" in (s.get("name", "") + str(s.get("with", {}))).lower()
    ]
    assert installer and all(s["if"] == "matrix.backend == 'vulkan'" for s in installer)
    # The package workflows build and check; only Release publishes. Packages are built only for a
    # release and by hand: no pull request or merge builds one.
    for name in ("macos", "windows"):
        package_workflow = yaml.load(
            (ROOT / f".github/workflows/package-{name}.yml").read_text(),
            Loader=yaml.BaseLoader,
        )
        assert set(package_workflow["on"]) == {"workflow_call", "workflow_dispatch"}
        assert "publish" not in package_workflow["jobs"]
        dispatch_inputs = (package_workflow["on"]["workflow_dispatch"] or {}).get("inputs") or {}
        assert set(dispatch_inputs) <= {"backends", "fast_check"}
        # Release calls via workflow_call inherit github.event_name == 'workflow_dispatch' from
        # release.yml, so inline fast_check must gate on inputs.release_tag instead.
        check_if = package_workflow["jobs"]["check"]["if"]
        assert "inputs.release_tag" in check_if
        assert "github.event_name" not in check_if
        inline_step = next(
            s for s in package_workflow["jobs"]["build"]["steps"] if "inline" in s.get("name", "")
        )
        assert "!inputs.release_tag" in inline_step["if"]
        assert "github.event_name" not in inline_step["if"]


def test_ci_manifest_partition_covers_inventory_and_isolates_outliers():
    mod_spec = importlib.util.spec_from_file_location(
        "run_ci_manifest", ROOT / "scripts/ci/run-ci-manifest.py"
    )
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)

    tests = [
        {"name": "test-kv-cache-grow-deepseek41"},
        {"name": "test-kv-cache-grow-qwen35moe"},
        {"name": "test-dsv41-engram-layouts"},
        *({"name": f"case_{i}"} for i in range(12)),
    ]
    shards = [mod.partition(tests, s, 8) for s in range(1, 9)]
    assert [t["name"] for t in shards[0]] == ["test-kv-cache-grow-deepseek41"]
    seen = [t["name"] for group in shards for t in group]
    assert len(seen) == len(tests) and set(seen) == {t["name"] for t in tests}
    assert mod.estimate("test-dsv41-engram-layouts") < mod.estimate("test-kv-cache-grow-qwen35moe")
    with pytest.raises(SystemExit):
        mod.partition([{"name": "dup"}, {"name": "dup"}], 1, 1)


def test_native_build_directory_hashes_cmakelists_and_configure_flags():
    yaml = pytest.importorskip("yaml")
    action_path = ROOT / ".github/actions/native-build-directory/action.yml"
    text = action_path.read_text(encoding="utf-8")
    assert "CMakeLists.txt" in text
    assert "engine/**/CMakeLists.txt" in text
    assert "engine/ggml/cmake/**" in text
    assert "engine/ggml/src/ggml-cpu/cmake/**" in text
    assert "configure-flags:" in text
    assert "$CONFIGURE_FLAGS" in text
    assert "retain-count:" in text
    assert "active-protection-minutes:" in text
    assert "min-free-gib:" in text

    action = yaml.load(text, Loader=yaml.BaseLoader)
    protection_minutes = int(action["inputs"]["active-protection-minutes"]["default"])
    max_caller_timeout = 0
    for wf_path in sorted((ROOT / ".github/workflows").glob("*.yml")):
        wf_text = wf_path.read_text(encoding="utf-8")
        if "native-build-directory" not in wf_text:
            continue
        wf = yaml.load(wf_text, Loader=yaml.BaseLoader)
        for job in (wf.get("jobs") or {}).values():
            steps = job.get("steps") or []
            if any("native-build-directory" in str(step.get("uses", "")) for step in steps):
                timeout = int(job.get("timeout-minutes", 360))
                max_caller_timeout = max(max_caller_timeout, timeout)
    assert max_caller_timeout > 0
    assert protection_minutes > max_caller_timeout

    win_cache = (ROOT / ".github/actions/windows-compiler-cache/action.yml").read_text(
        encoding="utf-8"
    )
    win_reset = (ROOT / ".github/actions/windows-compiler-cache/reset-sccache.ps1").read_text(
        encoding="utf-8"
    )
    assert "reset-sccache.ps1" in win_cache
    assert "SCCACHE_ERROR_LOG=" in win_cache
    assert "SCCACHE_SERVER_PORT=" in win_reset
    assert "SCCACHE_ERROR_LOG=" in win_reset
    native_build = (ROOT / ".github/workflows/ci-native-build.yml").read_text(encoding="utf-8")
    assert 'rm -f "$RUNNER_TEMP/linux-ci-bundle.tar"' in native_build
    assert "windows-ci-bundle.zip" in native_build and "Remove-Item" in native_build


def test_windows_compiler_cache_resets_persistent_sccache_daemon():
    yaml = pytest.importorskip("yaml")
    action = yaml.load(
        (ROOT / ".github/actions/windows-compiler-cache/action.yml").read_text(encoding="utf-8"),
        Loader=yaml.BaseLoader,
    )
    steps = action["runs"]["steps"]
    by_name = {step["name"]: step for step in steps}
    names = [step["name"] for step in steps]

    cfg_run = by_name["Configure local compiler caching"]["run"]
    assert "SCCACHE_ERROR_LOG=" in cfg_run
    assert "SCCACHE_LOG=" in cfg_run

    assert "Reset persistent sccache server" in by_name
    assert names.index("Reset persistent sccache server") > names.index("Set up sccache")
    reset_step = by_name["Reset persistent sccache server"]
    assert reset_step["if"] == "runner.environment == 'self-hosted'"
    assert reset_step["shell"] == "pwsh"
    assert "reset-sccache.ps1" in reset_step["run"]

    reset_script = (ROOT / ".github/actions/windows-compiler-cache/reset-sccache.ps1").read_text(
        encoding="utf-8"
    )
    for token in (
        "inferssd-sccache-runtime",
        "slot-$slotId.json",
        "start_time_utc_ticks",
        "Test-ClaimedByOtherSlot",
        "Test-SameSlotLegacyStats",
        "Test-PortBindable",
        "Stop-OwnedDaemon",
        "System.Threading.Mutex",
        "--show-stats",
        "--stop-server",
        "--start-server",
        "WaitForExit(",
        "Stop-Process",
        "SCCACHE_SERVER_PORT=",
        "SCCACHE_ERROR_LOG=",
    ):
        assert token in reset_script, f"reset-sccache.ps1 missing {token}"

    pkg_win_text = (ROOT / ".github/workflows/package-windows.yml").read_text(encoding="utf-8")
    assert ".github/actions/windows-compiler-cache" in pkg_win_text

    for wf_rel, job_name in (
        (".github/workflows/accelerator-build.yml", "windows-cuda-compile"),
        (".github/workflows/ci-native-build.yml", "windows"),
        (".github/workflows/package-windows.yml", "build"),
    ):
        wf = yaml.load((ROOT / wf_rel).read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
        job_steps = wf["jobs"][job_name]["steps"]
        diag_steps = [s for s in job_steps if s.get("name") == "Print sccache error log on failure"]
        assert len(diag_steps) == 1, f"{wf_rel}:{job_name} missing sccache error log step"
        assert diag_steps[0].get("if") == "failure()"
        assert diag_steps[0].get("shell") == "pwsh"
        assert "SCCACHE_ERROR_LOG" in diag_steps[0].get("run", "")


def test_windows_sccache_reset_handles_slot_collision_and_stale_daemon(tmp_path):
    if sys.platform != "win32":
        pytest.skip("Exercises Windows PowerShell sccache daemon ownership and port isolation")

    import socket
    import struct

    def slot_port(runner_name: str, backend: str) -> int:
        digest = hashlib.sha256(f"{runner_name}:{backend}".encode()).digest()
        return 4230 + (struct.unpack("<H", digest[:2])[0] % 700)

    def slot_id(runner_name: str, backend: str) -> str:
        return hashlib.sha256(f"{runner_name}:{backend}".encode()).hexdigest()[:16]

    def port_is_free(port: int) -> bool:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            try:
                sock.bind(("127.0.0.1", port))
                return True
            except OSError:
                return False

    def pid_alive(pid: int) -> bool:
        cmd = (
            f"if (Get-Process -Id {pid} -ErrorAction SilentlyContinue) "
            "{ exit 0 } else { exit 1 }"
        )
        res = subprocess.run(
            ["pwsh", "-NoProfile", "-Command", cmd],
            capture_output=True,
            text=True,
            check=False,
        )
        return res.returncode == 0

    def kill_pid(pid: int) -> None:
        subprocess.run(
            [
                "pwsh",
                "-NoProfile",
                "-Command",
                f"Stop-Process -Id {pid} -Force -ErrorAction SilentlyContinue",
            ],
            capture_output=True,
            text=True,
            check=False,
        )

    assert slot_port("windows-4", "package-cuda") == 4793
    assert slot_port("windows-5", "llvm-cpu") == 4793

    runner_a, backend_a = "windows-4", "package-cuda"
    runner_b, backend_b = "windows-5", "llvm-cpu"
    collide_port = 4793
    if not port_is_free(collide_port):
        seen: dict[int, tuple[str, str]] = {}
        found = None
        for idx in range(1, 2000):
            cand = (f"test-slot-{idx}", "cuda")
            p = slot_port(*cand)
            if p in seen and port_is_free(p):
                found = (seen[p], cand, p)
                break
            seen[p] = cand
        assert found is not None, "Could not find a free colliding port pair"
        (runner_a, backend_a), (runner_b, backend_b), collide_port = found

    mock_py = tmp_path / "mock_sccache.py"
    mock_py.write_text(
        textwrap.dedent(
            """\
            import os
            import socket
            import subprocess
            import sys
            import time
            from pathlib import Path

            port = int(os.environ["SCCACHE_SERVER_PORT"])
            events_path = os.environ.get("MOCK_EVENTS_LOG", "")

            def log_event(msg: str) -> None:
                if events_path:
                    with open(events_path, "a", encoding="utf-8") as fh:
                        fh.write(msg + "\\n")

            def run_daemon() -> None:
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                sock.bind(("127.0.0.1", port))
                sock.listen(16)
                bucket = os.environ.get("SCCACHE_GCS_BUCKET", "")
                prefix = os.environ.get("SCCACHE_GCS_KEY_PREFIX", "")
                cache_dir = os.environ.get("SCCACHE_DIR", "")
                basedirs = os.environ.get("SCCACHE_BASEDIRS", "")
                hang_stop = os.environ.get("MOCK_HANG_STOP") == "1"
                if bucket:
                    loc = f"gcs, name: {bucket}, prefix: /{prefix.strip('/')}/"
                else:
                    loc = f'Local disk: "{cache_dir}"'
                bases = ", ".join(
                    p.replace("\\\\", "/").rstrip("/") + "/"
                    for p in basedirs.split(";")
                    if p.strip()
                )
                stats_body = (
                    f"Cache location                       {loc}\\n"
                    f"Base directories                     {bases}\\n"
                ).encode("utf-8")
                pid_file = os.environ.get("MOCK_DAEMON_PID_FILE", "")
                if pid_file:
                    Path(pid_file).write_text(str(os.getpid()), encoding="utf-8")
                while True:
                    conn, _ = sock.accept()
                    try:
                        cmd = conn.recv(64).decode("utf-8", errors="ignore").strip()
                        if cmd == "PING":
                            conn.sendall(b"PONG\\n")
                        elif cmd == "STATS":
                            conn.sendall(stats_body)
                        elif cmd == "STOP":
                            log_event(f"stop:{port}:{os.getpid()}")
                            if hang_stop:
                                time.sleep(30)
                                continue
                            conn.sendall(b"OK\\n")
                            conn.close()
                            sock.close()
                            os._exit(0)
                    except ConnectionError:
                        pass  # a client that timed out ends its own connection, not the daemon
                    finally:
                        try:
                            conn.close()
                        except OSError:
                            pass

            def send_cmd(cmd: str, timeout: float = 5.0) -> bytes:
                with socket.create_connection(("127.0.0.1", port), timeout=timeout) as conn:
                    conn.settimeout(timeout)
                    conn.sendall((cmd + "\\n").encode("utf-8"))
                    chunks = []
                    while True:
                        data = conn.recv(4096)
                        if not data:
                            break
                        chunks.append(data)
                    return b"".join(chunks)

            mode = sys.argv[1] if len(sys.argv) > 1 else ""
            if mode == "--daemon":
                run_daemon()
            elif mode == "--start-server":
                flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(
                    subprocess, "CREATE_NEW_PROCESS_GROUP", 0
                )
                daemon_log = Path(__file__).with_name(f"daemon-{port}-{os.getpid()}.log")
                with open(daemon_log, "wb") as log:
                    daemon = subprocess.Popen(
                        [sys.executable, __file__, "--daemon"],
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=log,
                        close_fds=True,
                        creationflags=flags,
                    )
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    try:
                        if send_cmd("PING", timeout=0.5).strip() == b"PONG":
                            print("sccache: Starting the server...")
                            raise SystemExit(0)
                    except OSError:
                        time.sleep(0.05)
                sys.stderr.write(f"mock sccache daemon on port {port}: exit={daemon.poll()}\\n")
                sys.stderr.write(daemon_log.read_text(encoding="utf-8", errors="replace"))
                raise SystemExit(2)
            elif mode == "--show-stats":
                try:
                    sys.stdout.write(send_cmd("STATS", timeout=5.0).decode("utf-8"))
                    raise SystemExit(0)
                except OSError:
                    raise SystemExit(2)
            elif mode == "--stop-server":
                try:
                    if send_cmd("STOP", timeout=30.0).strip() == b"OK":
                        raise SystemExit(0)
                    raise SystemExit(2)
                except OSError:
                    raise SystemExit(2)
            raise SystemExit(2)
            """
        ),
        encoding="utf-8",
    )
    mock_cmd = tmp_path / "mock_sccache.cmd"
    mock_cmd.write_text(f'@"{sys.executable}" "{mock_py}" %*\r\n', encoding="utf-8")

    events_log = tmp_path / "events.log"
    reset_script = ROOT / ".github/actions/windows-compiler-cache/reset-sccache.ps1"
    lock_name = f"Local\\inferssd-test-sccache-{os.getpid()}-{int(time.time() * 1000)}"
    proc_name = Path(sys.executable).stem
    spawned_pids: list[int] = []

    def run_reset(
        *,
        runner_name: str,
        backend: str,
        tool_cache: Path,
        workspace: Path,
        gcs_bucket: str = "test-sccache-bucket",
        hang_stop: bool = False,
        stop_timeout_ms: int = 800,
    ) -> tuple[dict[str, str], dict[str, object]]:
        gh_env = tmp_path / f"gh-env-{runner_name}-{backend}-{len(spawned_pids)}.txt"
        gh_env.write_text("", encoding="utf-8")
        temp_dir = tmp_path / f"temp-{runner_name}"
        workspace.mkdir(parents=True, exist_ok=True)
        temp_dir.mkdir(parents=True, exist_ok=True)
        tool_cache.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env.update(
            {
                "RUNNER_NAME": runner_name,
                "RUNNER_ARCH": "X64",
                "RUNNER_ENVIRONMENT": "self-hosted",
                "RUNNER_TOOL_CACHE": str(tool_cache),
                "RUNNER_TEMP": str(temp_dir),
                "GITHUB_WORKSPACE": str(workspace),
                "GITHUB_ENV": str(gh_env),
                "SCCACHE_BASEDIRS": f"{workspace};{temp_dir}",
                "SCCACHE_GCS_BUCKET": gcs_bucket,
                "SCCACHE_GCS_KEY_PREFIX": f"inferssd/windows/x64/{backend}",
                "MOCK_EVENTS_LOG": str(events_log),
                "MOCK_HANG_STOP": "1" if hang_stop else "0",
            }
        )
        res = subprocess.run(
            [
                "pwsh",
                "-NoProfile",
                "-File",
                str(reset_script),
                "-Backend",
                backend,
                "-GcsBucket",
                gcs_bucket,
                "-SccachePath",
                str(mock_cmd),
                "-ExpectedProcessName",
                proc_name,
                "-StopTimeoutMs",
                str(stop_timeout_ms),
                "-PortFreeGraceMs",
                "400",
                "-PortFreeKillMs",
                "2500",
                "-StatsTimeoutMs",
                "2000",
                "-LockName",
                lock_name,
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
        parsed_env: dict[str, str] = {}
        for line in gh_env.read_text(encoding="utf-8").splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                parsed_env[k] = v
        state_file = (
            tool_cache / "inferssd-sccache-runtime" / f"slot-{slot_id(runner_name, backend)}.json"
        )
        state = json.loads(state_file.read_text(encoding="utf-8-sig"))
        spawned_pids.append(int(state["pid"]))
        return parsed_env, state

    def start_standalone_legacy(
        *, port: int, workspace: Path, backend: str, gcs_bucket: str = "test-sccache-bucket"
    ) -> int:
        workspace.mkdir(parents=True, exist_ok=True)
        temp_dir = tmp_path / f"legacy-temp-{port}-{len(spawned_pids)}"
        temp_dir.mkdir(parents=True, exist_ok=True)
        pid_file = tmp_path / f"legacy-pid-{port}-{len(spawned_pids)}.txt"
        env = os.environ.copy()
        env.update(
            {
                "SCCACHE_SERVER_PORT": str(port),
                "SCCACHE_BASEDIRS": f"{workspace};{temp_dir}",
                "SCCACHE_GCS_BUCKET": gcs_bucket,
                "SCCACHE_GCS_KEY_PREFIX": f"inferssd/windows/x64/{backend}",
                "MOCK_EVENTS_LOG": str(events_log),
                "MOCK_DAEMON_PID_FILE": str(pid_file),
            }
        )
        res = subprocess.run(
            [sys.executable, str(mock_py), "--start-server"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr
        pid = int(pid_file.read_text(encoding="utf-8").strip())
        spawned_pids.append(pid)
        return pid

    try:
        shared_cache = tmp_path / "shared-toolcache"
        ws_a = tmp_path / "ws-a"
        ws_b = tmp_path / "ws-b"

        # 1a. Collision with claimed live foreign daemon sharing the same tool cache.
        env_a, state_a = run_reset(
            runner_name=runner_a, backend=backend_a, tool_cache=shared_cache, workspace=ws_a
        )
        assert int(env_a["SCCACHE_SERVER_PORT"]) == collide_port
        pid_a = int(state_a["pid"])
        assert pid_alive(pid_a)

        env_b, state_b = run_reset(
            runner_name=runner_b, backend=backend_b, tool_cache=shared_cache, workspace=ws_b
        )
        port_b = int(env_b["SCCACHE_SERVER_PORT"])
        pid_b = int(state_b["pid"])
        assert port_b != collide_port
        assert pid_alive(pid_a)
        assert pid_alive(pid_b)
        events = events_log.read_text(encoding="utf-8") if events_log.exists() else ""
        assert f"stop:{collide_port}:{pid_a}" not in events

        # 1b. Collision with a separate runner tool cache (no shared slot state file).
        separate_cache_b = tmp_path / "separate-toolcache-b"
        env_b2, state_b2 = run_reset(
            runner_name=runner_b, backend=backend_b, tool_cache=separate_cache_b, workspace=ws_b
        )
        assert int(env_b2["SCCACHE_SERVER_PORT"]) != collide_port
        assert pid_alive(pid_a)
        events = events_log.read_text(encoding="utf-8") if events_log.exists() else ""
        assert f"stop:{collide_port}:{pid_a}" not in events

        # Clean up 1a/1b daemons before testing legacy foreign collision on collide_port.
        for pid in (pid_a, pid_b, int(state_b2["pid"])):
            kill_pid(pid)
        deadline = time.monotonic() + 3.0
        while not port_is_free(collide_port) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert port_is_free(collide_port)

        # 2. Collision with an unrecorded legacy foreign daemon on collide_port.
        legacy_foreign_pid = start_standalone_legacy(
            port=collide_port, workspace=ws_a, backend=backend_a
        )
        legacy_cache_b = tmp_path / "legacy-foreign-check-b"
        env_b3, state_b3 = run_reset(
            runner_name=runner_b, backend=backend_b, tool_cache=legacy_cache_b, workspace=ws_b
        )
        assert int(env_b3["SCCACHE_SERVER_PORT"]) != collide_port
        assert pid_alive(legacy_foreign_pid)
        events = events_log.read_text(encoding="utf-8") if events_log.exists() else ""
        assert f"stop:{collide_port}:{legacy_foreign_pid}" not in events
        kill_pid(legacy_foreign_pid)
        kill_pid(int(state_b3["pid"]))

        # 3a. Graceful recovery of a stale same-slot daemon.
        recover_runner = "windows-recover-slot"
        recover_backend = "cuda"
        recover_cache = tmp_path / "recover-toolcache"
        recover_ws = tmp_path / "ws-recover"
        env_r1, state_r1 = run_reset(
            runner_name=recover_runner,
            backend=recover_backend,
            tool_cache=recover_cache,
            workspace=recover_ws,
        )
        port_r = int(env_r1["SCCACHE_SERVER_PORT"])
        pid_r1 = int(state_r1["pid"])
        assert pid_alive(pid_r1)

        env_r2, state_r2 = run_reset(
            runner_name=recover_runner,
            backend=recover_backend,
            tool_cache=recover_cache,
            workspace=recover_ws,
            hang_stop=True,
        )
        pid_r2 = int(state_r2["pid"])
        assert int(env_r2["SCCACHE_SERVER_PORT"]) == port_r
        assert pid_r2 != pid_r1
        assert not pid_alive(pid_r1)
        assert pid_alive(pid_r2)
        assert f"stop:{port_r}:{pid_r1}" in events_log.read_text(encoding="utf-8")

        # 3b. Force-termination recovery of a deadlocked same-slot daemon whose --stop-server hangs.
        env_r3, state_r3 = run_reset(
            runner_name=recover_runner,
            backend=recover_backend,
            tool_cache=recover_cache,
            workspace=recover_ws,
            stop_timeout_ms=600,
        )
        pid_r3 = int(state_r3["pid"])
        assert int(env_r3["SCCACHE_SERVER_PORT"]) == port_r
        assert pid_r3 != pid_r2
        assert not pid_alive(pid_r2)
        assert pid_alive(pid_r3)
        kill_pid(pid_r3)

        # 4. One-time bootstrap recovery of an unrecorded legacy same-slot daemon.
        deadline = time.monotonic() + 3.0
        while not port_is_free(port_r) and time.monotonic() < deadline:
            time.sleep(0.05)
        for sf in (recover_cache / "inferssd-sccache-runtime").glob("slot-*.json"):
            sf.unlink()
        legacy_same_pid = start_standalone_legacy(
            port=port_r, workspace=recover_ws, backend=recover_backend
        )
        env_r4, state_r4 = run_reset(
            runner_name=recover_runner,
            backend=recover_backend,
            tool_cache=recover_cache,
            workspace=recover_ws,
        )
        pid_r4 = int(state_r4["pid"])
        assert int(env_r4["SCCACHE_SERVER_PORT"]) == port_r
        assert pid_r4 != legacy_same_pid
        assert not pid_alive(legacy_same_pid)
        assert pid_alive(pid_r4)
        assert f"stop:{port_r}:{legacy_same_pid}" in events_log.read_text(encoding="utf-8")
    finally:
        for pid in set(spawned_pids):
            kill_pid(pid)


def test_windows_sccache_failure_log_steps_execute_in_pwsh(tmp_path):
    pattern = re.compile(
        r"(?m)^      - name: Print sccache error log on failure\n"
        r"        if: failure\(\)\n"
        r"        shell: pwsh\n"
        r"        run: \|\n"
        r"(?P<body>(?:          .*\n?)+)"
    )
    commands: list[tuple[str, str]] = []
    for wf_rel in (
        ".github/workflows/accelerator-build.yml",
        ".github/workflows/ci-native-build.yml",
        ".github/workflows/package-windows.yml",
    ):
        text = (ROOT / wf_rel).read_text(encoding="utf-8")
        matches = list(pattern.finditer(text))
        assert len(matches) == 1, f"{wf_rel} expected exactly one failure-log step"
        cmd = textwrap.dedent(matches[0].group("body"))
        assert "SCCACHE_ERROR_LOG" in cmd
        commands.append((wf_rel, cmd))

    if sys.platform != "win32":
        pytest.skip("Exercises Windows PowerShell failure-log diagnostics")

    sample_log = tmp_path / "sccache-sample.log"
    sample_log.write_text(
        "\n".join(f"line-{i:03d}" for i in range(1, 251)) + "\n", encoding="utf-8"
    )
    absent_log = tmp_path / "does-not-exist.log"

    for wf_rel, cmd in commands:
        # Sample log (>200 lines): prints the last 200 lines cleanly.
        env_present = os.environ.copy()
        env_present["SCCACHE_ERROR_LOG"] = str(sample_log)
        res_present = subprocess.run(
            ["pwsh", "-NoProfile", "-Command", cmd],
            env=env_present,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_present.returncode == 0, f"{wf_rel}: {res_present.stderr}"
        assert "line-051" in res_present.stdout, wf_rel
        assert "line-250" in res_present.stdout, wf_rel
        assert "line-050" not in res_present.stdout, wf_rel

        # Absent log file: succeeds cleanly with no output.
        env_absent = os.environ.copy()
        env_absent["SCCACHE_ERROR_LOG"] = str(absent_log)
        res_absent = subprocess.run(
            ["pwsh", "-NoProfile", "-Command", cmd],
            env=env_absent,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_absent.returncode == 0, f"{wf_rel}: {res_absent.stderr}"
        assert res_absent.stdout.strip() == "", wf_rel

        # Unset SCCACHE_ERROR_LOG: succeeds cleanly with no output.
        env_unset = os.environ.copy()
        env_unset.pop("SCCACHE_ERROR_LOG", None)
        res_unset = subprocess.run(
            ["pwsh", "-NoProfile", "-Command", cmd],
            env=env_unset,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_unset.returncode == 0, f"{wf_rel}: {res_unset.stderr}"
        assert res_unset.stdout.strip() == "", wf_rel


def test_package_windows_sparse_checkout_and_cache_setup(tmp_path):
    wf_text = (ROOT / ".github/workflows/package-windows.yml").read_text(encoding="utf-8")
    sparse_match = re.search(
        r"(?m)^          path: (?P<path>\S+)\n"
        r"          sparse-checkout: \|\n"
        r"(?P<entries>(?:            \S+\n)+)",
        wf_text,
    )
    assert sparse_match is not None
    checkout_path = sparse_match.group("path")
    sparse_paths = [
        line.strip() for line in sparse_match.group("entries").splitlines() if line.strip()
    ]
    assert checkout_path == ".workflow-tools"
    assert ".github/actions/windows-compiler-cache" in sparse_paths

    uses_match = re.search(
        r"(?m)^      - name: Set up Windows compiler cache\n"
        r"        uses: (?P<uses>\S+)\n",
        wf_text,
    )
    assert uses_match is not None
    assert uses_match.group("uses") == "./.workflow-tools/.github/actions/windows-compiler-cache"

    # Exercise the exact cone sparse-checkout from package-windows.yml against HEAD
    # (works on branchless detached shallow checkouts as well as worktrees).
    obj_dir = subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "--path-format=absolute", "--git-path", "objects"],
        text=True,
    ).strip()
    tree_sha = subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD^{tree}"],
        text=True,
    ).strip()
    tools_dir = tmp_path / checkout_path
    tools_dir.mkdir(parents=True)
    git_env = dict(os.environ, GIT_ALTERNATE_OBJECT_DIRECTORIES=obj_dir)
    for git_cmd in (
        ["git", "-C", str(tools_dir), "init", "-q"],
        ["git", "-C", str(tools_dir), "sparse-checkout", "init", "--cone"],
        ["git", "-C", str(tools_dir), "sparse-checkout", "set", *sparse_paths],
        ["git", "-C", str(tools_dir), "read-tree", "-mu", tree_sha],
    ):
        res = subprocess.run(git_cmd, env=git_env, capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"{git_cmd}: {res.stderr}"

    action_dir = tools_dir / ".github/actions/windows-compiler-cache"
    action_yml = action_dir / "action.yml"
    reset_ps1 = action_dir / "reset-sccache.ps1"
    assert action_yml.is_file()
    assert reset_ps1.is_file()
    assert not (tools_dir / "engine").exists()

    cfg_match = re.search(
        r"(?m)^    - name: Configure local compiler caching\n"
        r"      shell: pwsh\n"
        r"(?:      .*\n)*?"
        r"      run: \|\n"
        r"(?P<body>(?:        .*\n?)+?)"
        r"(?=^    - name: |\Z)",
        action_yml.read_text(encoding="utf-8"),
    )
    assert cfg_match is not None
    cfg_script = textwrap.dedent(cfg_match.group("body"))

    if sys.platform != "win32":
        return

    for backend in ("package-vulkan", "package-cuda"):
        gh_env = tmp_path / f"pkg-env-{backend}.txt"
        gh_env.write_text("", encoding="utf-8")
        ws = tmp_path / f"ws-{backend}"
        temp_dir = tmp_path / f"temp-{backend}"
        tool_cache = tmp_path / f"tc-{backend}"
        for d in (ws, temp_dir, tool_cache):
            d.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env.update(
            {
                "BACKEND": backend,
                "GCS_BUCKET": "test-pkg-bucket",
                "RUNNER_ENVIRONMENT": "self-hosted",
                "RUNNER_ARCH": "X64",
                "RUNNER_TOOL_CACHE": str(tool_cache),
                "RUNNER_TEMP": str(temp_dir),
                "GITHUB_WORKSPACE": str(ws),
                "GITHUB_ENV": str(gh_env),
            }
        )
        res = subprocess.run(
            ["pwsh", "-NoProfile", "-Command", cfg_script],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"{backend}: {res.stderr}"
        parsed = dict(
            line.split("=", 1)
            for line in gh_env.read_text(encoding="utf-8").splitlines()
            if "=" in line
        )
        assert parsed["SCCACHE_GHA_ENABLED"] == "false"
        assert parsed["SCCACHE_LOG"] == "warn"
        assert parsed["SCCACHE_GCS_BUCKET"] == "test-pkg-bucket"
        assert parsed["SCCACHE_GCS_RW_MODE"] == "READ_WRITE"
        assert parsed["SCCACHE_GCS_KEY_PREFIX"] == f"inferssd/windows/x64/{backend}"

        # Also verify the hosted path writes SCCACHE_ERROR_LOG and SCCACHE_DIR.
        gh_env_hosted = tmp_path / f"pkg-env-hosted-{backend}.txt"
        gh_env_hosted.write_text("", encoding="utf-8")
        env_hosted = dict(env)
        env_hosted["RUNNER_ENVIRONMENT"] = "github-hosted"
        env_hosted["GCS_BUCKET"] = ""
        env_hosted["GITHUB_ENV"] = str(gh_env_hosted)
        res_hosted = subprocess.run(
            ["pwsh", "-NoProfile", "-Command", cfg_script],
            env=env_hosted,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_hosted.returncode == 0, f"{backend} hosted: {res_hosted.stderr}"
        parsed_hosted = dict(
            line.split("=", 1)
            for line in gh_env_hosted.read_text(encoding="utf-8").splitlines()
            if "=" in line
        )
        assert parsed_hosted["SCCACHE_ERROR_LOG"].endswith(f"sccache-{backend}.log")
        assert parsed_hosted["SCCACHE_DIR"].endswith(os.path.join(".cache", "compiler"))


def test_native_build_directory_preserves_unrelated_iv_tool_and_evicts_vulkan_slots(tmp_path):
    if sys.platform == "win32":
        pytest.skip("Exercises Linux bash execution of native-build-directory")
    action_text = (ROOT / ".github/actions/native-build-directory/action.yml").read_text(
        encoding="utf-8"
    )
    match = re.search(r"(?ms)^      run: \|\n(?P<body>(?:        .*|\n)+)\Z", action_text)
    assert match is not None
    script = textwrap.dedent(match.group("body"))

    stub_bin = tmp_path / "stub-bin"
    stub_bin.mkdir()
    for tool in ("cmake", "ninja", "cc", "c++", "glslc"):
        p = stub_bin / tool
        p.write_text("#!/usr/bin/env bash\necho stub-1.0\n", encoding="utf-8")
        p.chmod(0o755)

    def make_df_shim(avail_kb: int) -> None:
        df_shim = stub_bin / "df"
        df_shim.write_text(
            "#!/usr/bin/env bash\n"
            "echo 'Filesystem 1024-blocks Used Available Capacity Mounted on'\n"
            f"echo '/dev/root 200000000 50000000 {avail_kb} 25% /'\n",
            encoding="utf-8",
        )
        df_shim.chmod(0o755)

    now = time.time()
    old_500m = now - 500 * 60
    old_8d = now - 8 * 86400
    active_120m = now - 120 * 60

    def run_action(cache_root: Path, avail_kb: int, preset_inputs: str) -> Path:
        make_df_shim(avail_kb)
        gh_env = tmp_path / f"github-env-{preset_inputs}"
        gh_env.write_text("", encoding="utf-8")
        env = os.environ.copy()
        env.update(
            {
                "PATH": f"{stub_bin}:{env.get('PATH', '')}",
                "GITHUB_REPOSITORY": "wici-ai/inferssd",
                "GITHUB_ENV": str(gh_env),
                "RUNNER_OS": "Linux",
                "RUNNER_ENVIRONMENT": "self-hosted",
                "RUNNER_TOOL_CACHE": str(cache_root),
                "PRESET": "linux-vulkan",
                "TOOLCHAIN_IMAGE": "",
                "BUILD_PURPOSE": "package-vulkan",
                "CONFIGURE_FLAGS": "",
                "RETAIN_COUNT": "2",
                "ACTIVE_PROTECTION_MINUTES": "255",
                "MIN_FREE_GIB": "25",
                "PRESET_INPUTS": preset_inputs,
            }
        )
        res = subprocess.run(
            ["bash", "-euo", "pipefail", "-c", script],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr
        for line in gh_env.read_text(encoding="utf-8").splitlines():
            if line.startswith("INFERSSD_BUILD_DIR="):
                return Path(line.split("=", 1)[1])
        raise AssertionError("INFERSSD_BUILD_DIR not written")

    # 1. Normal free space (100 GiB): 7-day sweep and retain-count=2 evict eligible iv-<16 hex>
    # slots while neither counting nor removing unrelated iv-* directories (both old and recent).
    cache_normal = tmp_path / "cache-normal"
    unrelated = cache_normal / "iv-other-tool"
    unrelated.mkdir(parents=True)
    marker = unrelated / "marker"
    marker.write_text("keep", encoding="utf-8")
    os.utime(unrelated, (old_8d, old_8d))

    unrelated_recent = cache_normal / "iv-recent-tool"
    unrelated_recent.mkdir(parents=True)
    marker_recent = unrelated_recent / "marker"
    marker_recent.write_text("keep-recent", encoding="utf-8")
    os.utime(unrelated_recent, (now - 600, now - 600))

    slot_8d = cache_normal / "iv-1111111111111111"
    slot_old = cache_normal / "iv-2222222222222222"
    slot_keep = cache_normal / "iv-3333333333333333"
    for d, ts in (
        (slot_8d, old_8d),
        (slot_old, old_500m - 600),
        (slot_keep, old_500m),
    ):
        d.mkdir(parents=True)
        os.utime(d, (ts, ts))

    selected_normal = run_action(cache_normal, avail_kb=100 * 1048576, preset_inputs="normal")
    assert selected_normal.is_dir()
    assert marker.read_text(encoding="utf-8") == "keep"
    assert marker_recent.read_text(encoding="utf-8") == "keep-recent"
    assert not slot_8d.exists()
    assert not slot_old.exists()
    # slot_keep is the 2nd newest managed Vulkan slot (unrelated_recent was not counted)
    assert slot_keep.is_dir()

    # 2. Low free space (1 GiB < 25 GiB): purges inactive iv-<16 hex> and inactive cross-preset
    # 40-hex build slots while still preserving iv-other-tool, active slots, and unrelated tools.
    cache_low = tmp_path / "cache-low"
    unrelated_low = cache_low / "iv-other-tool"
    unrelated_low.mkdir(parents=True)
    marker_low = unrelated_low / "marker"
    marker_low.write_text("keep", encoding="utf-8")
    os.utime(unrelated_low, (old_500m, old_500m))

    slot_low_evict = cache_low / "iv-5555555555555555"
    slot_low_active = cache_low / "iv-6666666666666666"
    rocm_evict = cache_low / "inferssd-build" / ("linux-rocm-" + "a" * 40)
    nested_parent = cache_low / "inferssd-build" / "package-custom"
    nested_active = nested_parent / ("windows-cuda-" + "b" * 40)
    sccache_tool = cache_low / "sccache" / "0.21.0"
    for d in (slot_low_evict, slot_low_active, rocm_evict, nested_active, sccache_tool):
        d.mkdir(parents=True)
    os.utime(slot_low_evict, (old_500m, old_500m))
    os.utime(slot_low_active, (active_120m, active_120m))
    os.utime(rocm_evict, (old_500m, old_500m))
    os.utime(nested_parent, (old_500m, old_500m))
    os.utime(nested_active, (active_120m, active_120m))
    os.utime(sccache_tool, (old_500m, old_500m))

    selected_low = run_action(cache_low, avail_kb=1024 * 1024, preset_inputs="low")
    assert selected_low.is_dir()
    assert marker_low.read_text(encoding="utf-8") == "keep"
    assert not slot_low_evict.exists()
    assert slot_low_active.is_dir()
    assert not rocm_evict.exists()
    assert nested_active.is_dir()
    assert sccache_tool.is_dir()


def test_ci_native_build_temp_bundle_cleanup_executes_in_target_shell(tmp_path):
    wf_text = (ROOT / ".github/workflows/ci-native-build.yml").read_text(encoding="utf-8")
    matches = re.findall(
        r"(?m)^      - name: Remove temporary bundle archive\n"
        r"        if: always\(\)\n"
        r"        shell: (?P<shell>bash|pwsh)\n"
        r"        run: (?P<cmd>.+)$",
        wf_text,
    )
    cmds = dict(matches)
    assert set(cmds) == {"bash", "pwsh"}

    env = os.environ.copy()
    env["RUNNER_TEMP"] = str(tmp_path)

    if sys.platform.startswith("linux"):
        cmd = cmds["bash"]
        bundle = tmp_path / "linux-ci-bundle.tar"
        bundle.write_bytes(b"tar-payload")
        res_present = subprocess.run(
            ["bash", "-euo", "pipefail", "-c", cmd], env=env, capture_output=True, text=True
        )
        assert res_present.returncode == 0, res_present.stderr
        assert not bundle.exists()
        res_absent = subprocess.run(
            ["bash", "-euo", "pipefail", "-c", cmd], env=env, capture_output=True, text=True
        )
        assert res_absent.returncode == 0, res_absent.stderr
    elif sys.platform == "win32":
        cmd = cmds["pwsh"]
        bundle = tmp_path / "windows-ci-bundle.zip"
        bundle.write_bytes(b"zip-payload")
        res_present = subprocess.run(
            ["pwsh", "-NoProfile", "-Command", cmd], env=env, capture_output=True, text=True
        )
        assert res_present.returncode == 0, res_present.stderr
        assert not bundle.exists()
        res_absent = subprocess.run(
            ["pwsh", "-NoProfile", "-Command", cmd], env=env, capture_output=True, text=True
        )
        assert res_absent.returncode == 0, res_absent.stderr
    else:
        pytest.skip("Executed on Linux and Windows CI runners")


def test_ci_macos_shards_stay_within_org_concurrency_budget():
    yaml = pytest.importorskip("yaml")
    ci = yaml.load(
        (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"),
        Loader=yaml.BaseLoader,
    )
    changes = ci["jobs"]["changes"]
    assert changes["runs-on"] == "ubuntu-24.04"
    assert "native" in changes["outputs"]
    shards = ci["jobs"]["macos"]["strategy"]["matrix"]["shard"]
    assert 1 <= len(shards) <= 4
    assert "INFERSSD_MACOS_HEAVY_TEST_RUNNER" in ci["jobs"]["macos"]["runs-on"]
    assert ci["jobs"]["macos"]["needs"] == "changes"
    assert "needs.changes.outputs.native == 'true'" in ci["jobs"]["macos"]["if"]
    assert ci["jobs"]["cpu-unit-shard"]["needs"] == ["changes", "linux-build"]
    assert len(ci["jobs"]["cpu-unit-shard"]["strategy"]["matrix"]["shard"]) == 8
    assert ci["jobs"]["windows"]["needs"] == ["changes", "windows-build"]
    assert len(ci["jobs"]["windows"]["strategy"]["matrix"]["shard"]) == 8
    assert "cpu-smoke" not in ci["jobs"]
    assert "INFERSSD_WINDOWS_SSD_RUNNER" not in ci["jobs"]["windows-framework"]["runs-on"]
    assert ci["jobs"]["linux-build"]["needs"] == "changes"
    assert "needs.changes.outputs.native == 'true'" in ci["jobs"]["linux-build"]["if"]
    assert ci["jobs"]["windows-build"]["needs"] == "changes"
    assert "needs.changes.outputs.native == 'true'" in ci["jobs"]["windows-build"]["if"]
    assert set(ci["jobs"]["cpu-unit"]["needs"]) == {"changes", "linux-build", "cpu-unit-shard"}
    cpu_unit_run = ci["jobs"]["cpu-unit"]["steps"][0]["run"]
    assert 'test "$CHANGES_RESULT" = success' in cpu_unit_run
    assert 'if [ "$NATIVE_CHANGED" != true ]' in cpu_unit_run
    assert ci["jobs"]["linux-build"]["uses"].split("@") == [
        "wici-ai/inferssd/.github/workflows/ci-native-build.yml",
        "main",
    ]
    assert ci["jobs"]["windows-build"]["uses"].split("@") == [
        "wici-ai/inferssd/.github/workflows/ci-native-build.yml",
        "main",
    ]
    cuda = yaml.load(
        (ROOT / ".github/workflows/cuda.yml").read_text(encoding="utf-8"),
        Loader=yaml.BaseLoader,
    )
    assert cuda["jobs"]["accelerator"]["uses"].split("@") == [
        "wici-ai/inferssd/.github/workflows/accelerator-build.yml",
        "main",
    ]


def test_ci_changes_classifier_and_simulator_coverage():
    yaml = pytest.importorskip("yaml")
    import re

    ci = yaml.load(
        (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"),
        Loader=yaml.BaseLoader,
    )
    # The MoE copy simulator test is pure Python and must run in the always-on lint job
    # so changes to the simulator or its test are never skipped by native gating.
    lint_runs = "\n".join(s.get("run", "") for s in ci["jobs"]["lint"]["steps"])
    assert "scripts/tests/test-moe-copy-lru-sim.py" in lint_runs

    # Extract and exercise the exact NATIVE_PATTERNS regexes from the changes job.
    detect_run = ci["jobs"]["changes"]["steps"][0]["run"]
    raw_patterns = re.findall(r're\.compile\(r"([^"]+)"\)', detect_run)
    assert raw_patterns
    patterns = [re.compile(p) for p in raw_patterns]

    def is_native(path: str) -> bool:
        return any(p.search(path) for p in patterns)

    # Docs-only and pure-Python simulator changes skip native builds.
    assert not is_native("docs/README.md")
    assert not is_native("scripts/moe-copy-lru-sim.py")
    assert not is_native("scripts/dev/moe-copy-lru-sim.py")
    assert not is_native("scripts/tests/test-moe-copy-lru-sim.py")

    # Native engine, CMake, and native CI script changes trigger native builds.
    for path in (
        "engine/src/llama-context.cpp",
        "CMakeLists.txt",
        "CMakePresets.json",
        ".github/workflows/ci.yml",
        ".github/workflows/ci-native-build.yml",
        "scripts/inferssd/run-ci-manifest.py",
        "scripts/ci/run-ci-manifest.py",
        "scripts/engine-resources.py",
        "scripts/dev/engine-resources.py",
    ):
        assert is_native(path), path


def test_ci_manifest_relativizes_partitions_and_executes(tmp_path):
    mod_spec = importlib.util.spec_from_file_location(
        "run_ci_manifest", ROOT / "scripts/ci/run-ci-manifest.py"
    )
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)

    build_dir = tmp_path / "b"
    src_dir = tmp_path / "s"
    (build_dir / "bin").mkdir(parents=True)
    src_dir.mkdir(parents=True)
    ok_script = src_dir / "ok.py"
    ok_script.write_text("import sys; print('ok', sys.argv[1])\n", encoding="utf-8")

    rel_cmd = mod._relativize(
        str(build_dir / "bin" / "test-a"),
        mod._path_variants(build_dir),
        mod._path_variants(src_dir),
    )
    assert rel_cmd == "@BUILD@/bin/test-a"

    manifest = tmp_path / "ci-tests-manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "version": 1,
                "tests": [
                    {
                        "name": "portable_a",
                        "command": ["@PYTHON@", "@SRC@/ok.py", "a"],
                        "labels": ["ci"],
                        "working_directory": "@BUILD@/engine/tests",
                        "environment": [],
                        "timeout": 30,
                        "skip_return_code": 77,
                    },
                    {
                        "name": "device_b",
                        "command": ["@PYTHON@", "@SRC@/ok.py", "b"],
                        "labels": ["ci", "device", "envelope"],
                        "working_directory": "@BUILD@/engine/tests",
                        "environment": [],
                        "timeout": 30,
                        "skip_return_code": 77,
                    },
                ],
                "extra_files": [],
            }
        ),
        encoding="utf-8",
    )
    rc = mod.run_manifest(manifest, build_dir, src_dir, 1, 1, 2, True)
    assert rc == 0
    assert mod._needs_serial({"labels": ["ci"], "command": ["@BUILD@/bin/test-qwen4-dspark"]}, True)
    assert mod._needs_serial(
        {
            "name": "test-inkling2-rel-bias-chunk",
            "labels": ["ci"],
            "command": ["@BUILD@/bin/test-llama-archs", "--inkling2-rel-bias-chunk", "-s", "42"],
        },
        True,
    )
    assert not mod._needs_serial(
        {
            "name": "test-inkling2-rel-bias-chunk",
            "labels": ["ci"],
            "command": ["@BUILD@/bin/test-llama-archs", "--inkling2-rel-bias-chunk", "-s", "42"],
        },
        False,
    )
    assert not mod._needs_serial(
        {
            "name": "test-dsa-tiled-select",
            "labels": ["ci", "unit"],
            "command": ["@BUILD@/bin/test-llama-archs", "--dsa-tiled-select", "-s", "42"],
        },
        True,
    )
    assert mod._needs_serial(
        {"labels": ["ci"], "run_serial": True, "command": ["@BUILD@/bin/test-graph-lane"]}, False
    )
    assert mod._needs_serial(
        {"name": "ssd_cpu_sink_cache_t2_fixed0", "labels": ["ci", "device", "cgroup"]}, False
    )
    assert mod._needs_serial({"name": "ssd_cpu_prefill", "labels": ["ci", "device"]}, False)
    assert mod._needs_serial(
        {"name": "ssd_cpu_sink_early_cache", "labels": ["ci", "device", "envelope"]}, False
    )
    assert not mod._needs_serial(
        {"name": "ssd_cpu_sink_activation_t16_d8_ready0", "labels": ["ci", "device", "envelope"]},
        True,
    )
    assert mod._needs_serial(
        {
            "name": "ssd_cpu_sink_swiglu_workspace_q8_0_model_ready",
            "labels": ["ci", "device"],
        },
        False,
    )
    assert not mod._needs_serial(
        {"name": "ssd_cpu_sink_swiglu_q2", "labels": ["ci", "device"]}, True
    )
    assert not mod._needs_serial(
        {"labels": ["ci"], "command": ["@BUILD@/bin/test-qwen4-tokenizer"]}, True
    )
    assert mod._evaluate_outcome(
        {"pass_regex": ["absent[.]gguf: "]}, 1, "absent.gguf: missing"
    ) == (True, False)
    assert mod._evaluate_outcome(
        {"pass_regex": ["ok"], "fail_regex": ["unexpected backend"]}, 0, "ok unexpected backend"
    ) == (False, False)
    assert mod._evaluate_outcome({"will_fail": True}, 1, "err") == (True, False)
    (build_dir / "build.ninja").write_text(
        "build test-alpha: phony bin/test-alpha\n"
        "build test-beta: phony bin/test-beta\n"
        "build inferssd-server: phony bin/inferssd-server\n",
        encoding="utf-8",
    )
    (build_dir / "CTestTestfile.cmake").write_text(
        f'add_test([=[beta]=] "{build_dir.as_posix()}/bin/test-beta" "--flag")\n',
        encoding="utf-8",
    )
    tgt_tests = [
        {"name": "alpha", "command": [f"{build_dir.as_posix()}/bin/test-alpha"], "properties": []},
        {"name": "beta", "properties": []},
        {"name": "server_x", "command": ["python3", "x.py"], "properties": []},
    ]
    assert mod._targets_for_tests(build_dir, tgt_tests, 1, 1) == [
        "inferssd-server",
        "test-alpha",
        "test-beta",
    ]


def test_release_workflows_resolve_both_new_and_legacy_script_layouts():
    """Release workflows may check out pre-reorganization revisions via source_ref / revision."""
    yaml = pytest.importorskip("yaml")
    checks = {
        ".github/workflows/package-windows.yml": [
            ("scripts/release/install-cuda-redist.ps1", "scripts/install-cuda-redist.ps1"),
            (r"scripts\release\package-windows.ps1", r"scripts\package-windows.ps1"),
            ("scripts/release/check-package-windows.ps1", "scripts/check-package-windows.ps1"),
            ("scripts/release/prepare-release-assets.py", "scripts/prepare-release-assets.py"),
            ("scripts/release/package-windows-sign.ps1", "scripts/package-windows-sign.ps1"),
        ],
        ".github/workflows/package-macos.yml": [
            ("scripts/release/package-macos.sh", "scripts/package-macos.sh"),
            (
                "scripts/release/package-macos-requirements.txt",
                "scripts/package-macos-requirements.txt",
            ),
            ("scripts/release/check-package-macos.sh", "scripts/check-package-macos.sh"),
        ],
        ".github/workflows/docker.yml": [
            ("scripts/release/docker/cuda.Dockerfile", "scripts/docker/cuda.Dockerfile"),
        ],
        ".github/workflows/release.yml": [
            ("scripts/release/publish-package.py", "scripts/publish-package.py"),
            ("scripts/release/publish-prefix-caches.py", "scripts/publish-prefix-caches.py"),
            ("scripts/release/prepare-release-assets.py", "scripts/prepare-release-assets.py"),
        ],
    }
    for rel_path, pairs in checks.items():
        text = (ROOT / rel_path).read_text(encoding="utf-8")
        yaml.load(text, Loader=yaml.BaseLoader)
        for new_path, legacy_path in pairs:
            assert new_path in text, f"{rel_path} missing {new_path}"
            assert legacy_path in text, f"{rel_path} missing legacy fallback {legacy_path}"
    # Verify Windows packager passes %PACKAGER% in both INFERSSD_BUILD_DIR branches.
    win_wf = yaml.load(
        (ROOT / ".github/workflows/package-windows.yml").read_text(encoding="utf-8"),
        Loader=yaml.BaseLoader,
    )
    build_run = next(
        s["run"]
        for s in win_wf["jobs"]["build"]["steps"]
        if "relocatable engine" in s.get("name", "")
    )
    assert build_run.count('-File "%PACKAGER%"') == 2
    assert r"-File scripts\package-windows.ps1" not in build_run
