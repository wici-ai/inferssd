"""The common package publisher keeps each platform's latest list separate."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


@pytest.mark.parametrize("corrupt_installer", [False, True])
@pytest.mark.parametrize(
    "suffix,platform,extension,listing,script_name",
    [
        ("macos-arm64", "darwin-arm64", ".tar.gz", "latest-macos.json", "install.sh"),
        ("windows-x64-vulkan", "windows-x64", ".zip", "latest-windows-vulkan.json", "install.ps1"),
        ("windows-x64-cuda", "windows-x64", ".zip", "latest-windows-cuda.json", "install.ps1"),
    ],
)
def test_publish_verified_package_to_its_platform_list(
    tmp_path, monkeypatch, suffix, platform, extension, listing, script_name, corrupt_installer
):
    script = Path(__file__).resolve().parents[2] / "scripts/release/publish-package.py"
    spec = importlib.util.spec_from_file_location("publisher", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    name = "inferssd-261109.401-" + suffix
    archive = tmp_path / (name + extension)
    archive.write_bytes(b"verified package")
    package = {
        "schema": "inferssd-package 1",
        "platform": platform,
        "name": name,
        "file": archive.name,
        "size": archive.stat().st_size,
        "version": "261109.401",
        "tag": "261109.401",
        "build": 401,
        "label": "261109.401.aaaaaaa",
        "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
    }
    (tmp_path / (name + ".json")).write_text(json.dumps(package))
    installer = (script.parents[1] / script_name).read_bytes()
    installer_name = "inferssd-261109.401-" + script_name
    files = {archive.name: archive.read_bytes(), installer_name: installer}
    url, requests = "https://cdn.example/", []

    def call(method, address, body=None, headers=None, token=None):
        requests.append((method, address, body))
        if method == "GET" and address.endswith("/config/" + listing):
            return 404, b""
        if method == "POST":
            upload = json.loads(body)
            data = files[upload["name"]]
            assert upload["sha256"] == hashlib.sha256(data).hexdigest()
            assert upload["length"] == len(data)
            return 200, json.dumps({"status": "exists", "url": url + upload["name"]}).encode()
        if method == "GET" and address.startswith(url):
            if corrupt_installer and address == url + installer_name:
                return 200, b"wrong installer"
            return 200, files[address[len(url) :]]
        if method == "PUT" and address.endswith("/config/" + listing):
            assert json.loads(body) == {
                **package,
                "url": url + archive.name,
                "installer": {
                    "url": url + installer_name,
                    "size": len(installer),
                    "sha256": hashlib.sha256(installer).hexdigest(),
                },
            }
            return 200, b'{"url":"https://config.example/list"}'
        raise AssertionError((method, address))

    monkeypatch.setattr(module, "call", call)
    monkeypatch.setenv("APP_VERSIONING_TOKEN", "test-only-token")
    monkeypatch.setattr(module.sys, "argv", [str(script), str(tmp_path)])
    if corrupt_installer:
        with pytest.raises(SystemExit, match="does not serve"):
            module.main()
        assert not any(method == "PUT" for method, _, _ in requests)
        return
    module.main()
    assert requests[0][1].endswith("/config/" + listing)
    assert requests[-1][1].endswith("/config/" + listing)
    # The list names both files only after the CDN has served them.
    served = {address for method, address, _ in requests[:-1] if method == "GET"}
    assert served >= {url + name for name in files}


@pytest.mark.parametrize(
    "change",
    [
        {"tag": None},
        {"tag": "261109.402"},
        {"version": "0.1.5", "tag": "v0.1.5"},
        {"name": "inferssd-261109.401.aaaaaaa-macos-arm64"},
    ],
)
def test_only_a_release_package_named_by_its_version_is_published(tmp_path, monkeypatch, change):
    script = Path(__file__).resolve().parents[2] / "scripts/release/publish-package.py"
    spec = importlib.util.spec_from_file_location("publisher", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    name = "inferssd-261109.401-macos-arm64"
    archive = tmp_path / (name + ".tar.gz")
    archive.write_bytes(b"verified package")
    package = {
        "schema": "inferssd-package 1",
        "platform": "darwin-arm64",
        "name": name,
        "file": archive.name,
        "size": archive.stat().st_size,
        "version": "261109.401",
        "tag": "261109.401",
        "build": 401,
        "label": "261109.401.aaaaaaa",
        "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        **change,
    }
    (tmp_path / (name + ".json")).write_text(json.dumps(package))

    def call(*arguments, **keywords):
        raise AssertionError("nothing is uploaded")

    monkeypatch.setattr(module, "call", call)
    monkeypatch.setenv("APP_VERSIONING_TOKEN", "test-only-token")
    monkeypatch.setattr(module.sys, "argv", [str(script), str(tmp_path)])
    with pytest.raises(SystemExit, match="release|version"):
        module.main()
