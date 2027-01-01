"""Offline CLI contract probes. Test an executable, installed wrapper or Python package."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def require(condition, label):
    if not condition:
        raise ValueError(label)


def one_json(output):
    require(len(output.splitlines()) == 1, "stdout must be one JSON line")
    obj = json.loads(output)
    require(isinstance(obj, dict), "expected JSON object")
    return obj


def contracts(options, root):
    listing = Path(__file__).with_name("listing.json").read_text(encoding="utf-8")
    names = json.loads(listing)["files"]
    parts = [names[1], names[0]]
    model_root = root / "\u672c\u5730 models"
    for folder in ("group-a", "group-b"):
        for name in names:
            if folder == "group-b" and name == "mmproj-F16.gguf":
                continue
            path = model_root / folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"fixture")
    home = root / "home"
    profile = root / "profile"
    home.mkdir()
    profile.mkdir()
    # Keep the loader and OS paths needed by packaged builds, without inheriting
    # account credentials, user configuration or another InferSSD installation.
    env = {
        key: os.environ[key]
        for key in (
            "PATH",
            "LD_LIBRARY_PATH",
            "DYLD_LIBRARY_PATH",
            "SYSTEMROOT",
            "WINDIR",
            "SYSTEMDRIVE",
            "PATHEXT",
            "COMSPEC",
            "PROGRAMFILES",
            "PROGRAMDATA",
            "NUMBER_OF_PROCESSORS",
            "PROCESSOR_ARCHITECTURE",
        )
        if key in os.environ
    }
    env.update(
        LANG="C",
        TMPDIR=str(root),
        TMP=str(root),
        TEMP=str(root),
        HOME=str(home),
        APPDATA=str(profile),
        USERPROFILE=str(home),
        LOCALAPPDATA=str(profile),
        XDG_STATE_HOME=str(profile),
        HF_HOME=str(home / "hf"),
        INFERSSD_HOME=str(root / "data"),
        INFERSSD_RESOURCES=str(options.resources),
        PYTHONUTF8="1",
        HF_HUB_OFFLINE="1",
        NO_COLOR="1",
    )
    if options.cli:
        # The macOS shell launcher locates its bundled Python relative to its own path.
        exe = options.cli.resolve(strict=True)
        if os.name == "nt":
            require(exe.suffix.lower() == ".exe", "use the native inferssd.exe on Windows")
        cmd = [str(exe)]
    else:
        cmd = [sys.executable, "-I", "-X", "utf8", "-m", "inferssd"]

    def run(*args, code=0, data=""):
        p = subprocess.run(
            [*cmd, *args],
            cwd=root,
            input=data,
            encoding="utf-8",
            errors="strict",
            capture_output=True,
            timeout=40,
            env=env,
            check=False,
            shell=False,
        )
        require(p.returncode == code, f"exit {p.returncode}, expected {code}. {p.stderr[:240]}")
        if code == 2:
            require(not p.stdout.strip() and p.stderr.strip(), "usage errors must go to stderr")
            if args[0] == "chat":
                error_text = " ".join(p.stderr.lower().split())
                require(
                    " chat " in error_text
                    and "unrecognized arguments" not in error_text
                    and "invalid choice: 'chat'" not in error_text,
                    "expected chat-specific usage, not an unknown command/flag",
                )
            if args[0] == "start":
                require(
                    "codex" in p.stderr.lower() and "claude" in p.stderr.lower(),
                    "show the two supported client names",
                )
        return p.stdout

    def version():
        v = one_json(run("--version", "--json"))
        require("version" in v and "capabilities" in v, "version contract changed")
        print("Resource descriptor:", v.get("version"), str(v.get("revision", ""))[:7])

    def model_options():
        obj = one_json(run("model-options", "-", data=listing))
        require(len(obj["options"]) == 1, "partial sets or attachments leaked into options")
        choice = obj["options"][0]
        require(
            choice["model"] == parts and choice["projector"] == [names[2]], "wrong shards/projector"
        )
        require(choice["quant"] == "Q4_K_M", "wrong quantization")
        require(any(row["files"] == [names[3]] for row in obj["drafts"]), "missing draft")

    def usage(*args):
        return lambda: require("usage:" in run(*args, "--help").lower(), "help was not printed")

    def invalid(*args):
        return lambda: run(*args, code=2)

    def catalog():
        obj = one_json(run("models", "--json", "--model-dir", str(model_root)))
        require(obj["schema_version"] == 1, "models schema")
        rows = obj["models"]
        require(len(rows) == 2, "two independent sets expected")
        for row, folder in zip(rows, ("group-a", "group-b")):
            require(
                row["model"] == [folder + "/" + f for f in parts], "wrong path order or grouping"
            )
            require(row["bytes"] == 14 and row["quant"] == "Q4_K_M", "weight metadata mismatch")
            expected = ["group-a/mmproj-F16.gguf"] if folder == "group-a" else []
            require(row["projector"] == expected, "projector crossed model roots")

    def diagnostic():
        report = one_json(run("doctor", "--json"))
        require(report["schema_version"] == 1, "doctor schema")
        checks = report["checks"]
        ids = [row["id"] for row in checks]
        require(len(set(ids)) == len(ids), "duplicate check ID")
        require({"engine", "profile", "models", "service"}.issubset(ids), "missing check")
        require(
            all(
                row["status"] in ("pass", "warn") and isinstance(row["message"], str)
                for row in checks
            ),
            "invalid default diagnostic",
        )
        status = {row["id"]: row["status"] for row in checks}
        require(status["engine"] == "pass", "expected valid engine")
        require(
            all(status[k] == "warn" for k in ("profile", "models", "service")),
            "expected an empty profile, model dir and service index",
        )
        require(
            all(
                isinstance(row.get("hint"), str) and row["hint"].strip()
                for row in checks
                if row["status"] == "warn"
            ),
            "warning needs a hint",
        )

    def attach_overrides():
        for flag, value in [
            ("--context", "512"),
            ("--revision", "main"),
            ("--model-dir", str(model_root)),
        ]:
            run("chat", "--attach", "-p", "hello", flag, value, code=2)

    def no_side_effects():
        state = root / "data" / "state"
        require(
            not (state / "runs").exists()
            and not list(state.glob("policy-*.json"))
            and not (state / "runtime.lock").exists()
            and not list(root.rglob("machine.json*")),
            "read-only paths must not create launch state or profile",
        )

    cases = [
        ("B01", "version JSON", version),
        ("B02", "cli help", usage("cli")),
        ("B03", "serve help", usage("serve")),
        ("B04", "native model-options", model_options),
        ("B05", "cli: missing source", invalid("cli", "-p", "hello")),
        ("B06", "serve: missing source", invalid("serve")),
        ("B07", "model-options: invalid JSON", lambda: run("model-options", "-", data="{", code=2)),
        ("B08", "profile help", usage("profile")),
        ("B09", "diffusion help", usage("diffusion")),
    ]
    if options.stage == "v1":
        cases.extend(
            [
                ("V01", "chat help", usage("chat")),
                ("V02", "models help", usage("models")),
                ("V03", "doctor help", usage("doctor")),
                ("V04", "Codex help", usage("start", "codex")),
                ("V05", "Claude help", usage("start", "claude")),
                ("V06", "no prompt on pipe", invalid("chat")),
                ("V07", "single prompt requires source", invalid("chat", "-p", "hello")),
                (
                    "V08",
                    "attach vs local file",
                    invalid("chat", "--attach", "-p", "hello", "-m", "missing.gguf"),
                ),
                ("V09", "attach vs load options", attach_overrides),
                ("V10", "unknown client", invalid("start", "unknown-client")),
                ("V11", "models JSON", catalog),
                ("V12", "doctor JSON", diagnostic),
                (
                    "V13",
                    "missing index",
                    lambda: run("chat", "--attach", "--port", "18081", "-p", "hello", code=1),
                ),
            ]
        )
    cases.append(("B10", "no launch state", no_side_effects))
    errors = 0
    for case, label, probe in cases:
        try:
            probe()
        except (
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            OSError,
            subprocess.TimeoutExpired,
        ) as exc:
            print("FAIL", case, label, "-", exc)
            errors += 1
        else:
            print("PASS", case, label)
    print(f"{options.stage}: {len(cases) - errors}/{len(cases)} passed")
    return int(errors != 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("baseline", "v1"), required=True)
    parser.add_argument("--resources", type=Path, required=True, help="engine-resources.json")
    parser.add_argument(
        "--cli",
        type=Path,
        help="path to the CLI executable or installed wrapper (default: python -m inferssd)",
    )
    opts = parser.parse_args()
    opts.resources = opts.resources.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="inferssd-cli-contract-") as tmp:
        return contracts(opts, Path(tmp))


if __name__ == "__main__":
    raise SystemExit(main())
