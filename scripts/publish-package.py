#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Publish a released platform package and point its package list at it.

Usage: APP_VERSIONING_TOKEN=... scripts/publish-package.py DIST_DIR

DIST_DIR holds one release's macOS tar.gz or Windows ZIP (Vulkan or CUDA), named by its version,
and its .json; the Release workflow publishes each package of a release. The archive goes to
cdn.wici.ai/apps/inferssd/ through WiCi AI's release service, which hands out an upload URL for it,
as the desktop app's releases do. Then the package list, the .json with the archive's URL added,
replaces latest-macos.json, latest-windows-vulkan.json or latest-windows-cuda.json, which the
installers read. The list never moves to an older build.

The CDN keeps a file for a year, so a name never gets other bytes: a package built again for a
version already uploaded is refused. Re-run the failed release job of the Release run that built
it instead; it uploads the same bytes, which the service skips. See docs/macos-package.md.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

SERVICE = os.environ.get("INFERSSD_PUBLISH_SERVICE", "https://appapi.wici.ai/versioning/inferssd")
# Each package by the suffix of its name: its platform, package list and archive extension.
LISTS = {"macos-arm64": ("darwin-arm64", "latest-macos.json", ".tar.gz"),
         "windows-x64-vulkan": ("windows-x64", "latest-windows-vulkan.json", ".zip"),
         "windows-x64-cuda": ("windows-x64", "latest-windows-cuda.json", ".zip")}
# The CDN in front of the service refuses Python's default User-Agent.
AGENT = "inferssd-publish"


def call(
    method: str,
    url: str,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
    token: str | None = None,
) -> tuple[int, bytes]:
    request = urllib.request.Request(
        url, data=body, method=method, headers={"User-Agent": AGENT, **(headers or {})}
    )
    if token:
        request.add_header("Authorization", "Bearer " + token)
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def head(url: str) -> tuple[int, int | None]:
    request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": AGENT})
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            raw = response.headers.get("Content-Length")
            length = int(raw) if raw is not None and raw.isdigit() else None
            return response.status, length
    except urllib.error.HTTPError as error:
        return error.code, None


def verify_served(url: str, expected_size: int, expected_digest: str, verify_download: bool) -> None:
    if not verify_download:
        status, content_length = head(url)
        if status == 200 and content_length == expected_size:
            return
        if status not in (405, 501) and not (status == 200 and content_length is None):
            fail(f"{url} does not serve the package (status {status}, length {content_length})")
    status, served = call("GET", url)
    if status != 200 or hashlib.sha256(served).hexdigest() != expected_digest:
        fail(f"{url} does not serve the package (status {status})")


def fail(message: str) -> None:
    sys.exit("publish-package: " + message)


def main() -> None:
    args = sys.argv[1:]
    verify_download = os.environ.get("INFERSSD_PUBLISH_VERIFY_DOWNLOAD") == "1"
    if "--verify-download" in args:
        verify_download = True
        args = [arg for arg in args if arg != "--verify-download"]
    if len(args) != 1:
        fail("usage: publish-package.py [--verify-download] DIST_DIR")
    token = os.environ.get("APP_VERSIONING_TOKEN")
    if not token:
        fail("APP_VERSIONING_TOKEN is not set")
    folder = Path(args[0])
    found = [(suffix, path) for suffix in LISTS for path in sorted(folder.glob(f"inferssd-*-{suffix}.json"))]
    if len(found) != 1:
        fail(f"expected one package in {args[0]}, found {len(found)}")
    suffix, manifest = found[0]
    package = json.loads(manifest.read_text(encoding="utf-8"))
    platform, listing_name, extension = LISTS[suffix]
    if package.get("platform") != platform:
        fail("the package platform does not match its name")
    tag = package.get("tag")
    if (not isinstance(tag, str) or not re.fullmatch(r"[0-9]{6}\.[1-9][0-9]*", tag)
            or package.get("version") != tag):
        fail("only a release's package is published: it has no release tag")
    name = package.get("name")
    if name != f"inferssd-{tag}-{suffix}" or package.get("file") != name + extension:
        fail("the package filename does not match its platform and version")
    archive = manifest.with_name(package["file"])
    data = archive.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    matches = digest == package["sha256"] and len(data) == package["size"]
    if package["schema"] != "inferssd-package 1" or not matches:
        fail(f"{archive.name} does not match {manifest.name}")

    status, body = call("GET", f"{SERVICE}/config/{listing_name}")
    if status == 200:
        current = json.loads(body)
        if current.get("build", 0) > package["build"]:
            fail(
                f"{listing_name} already names build {current['build']} ({current.get('label')}), "
                f"later than {package['build']}"
            )
    elif status != 404:
        fail(f"reading {listing_name} answered {status}")

    name = archive.name
    status, body = call(
        "POST",
        f"{SERVICE}/upload",
        json.dumps({"name": name, "length": len(data), "sha256": digest}).encode(),
        {"Content-Type": "application/json"},
        token,
    )
    if status != 200:
        fail(f"the upload request answered {status}: {body[:300]!r}")
    upload = json.loads(body)
    if upload["status"] == "ready":
        if upload.get("replacing"):
            fail(
                f"{name} is already published with other bytes, and the CDN may keep that copy "
                "for a year: re-run the release job of the Release run that built it, "
                "or release again"
            )
        status, body = call("PUT", upload["upload_url"], data, upload["headers"])
        if status != 200:
            fail(f"the upload answered {status}: {body[:300]!r}")
        print(f"Uploaded {name} ({len(data)} bytes)")
    elif upload["status"] == "exists":
        print(f"{name} is already published")
    else:
        fail(f"unexpected upload answer {upload!r}")

    # Verify the CDN serves the uploaded archive before the package list points at it.
    verify_served(upload["url"], len(data), digest, verify_download)
    listing = json.dumps({**package, "url": upload["url"]}, indent=2).encode() + b"\n"
    status, body = call(
        "PUT", f"{SERVICE}/config/{listing_name}", listing, {"Content-Type": "application/json"}, token
    )
    if status != 200:
        fail(f"writing {listing_name} answered {status}: {body[:300]!r}")
    stored = json.loads(body)
    print(f"{stored['url']} now names {upload['url']}")
    print(f"{package['label']}, sha256 {digest}")


if __name__ == "__main__":
    main()
