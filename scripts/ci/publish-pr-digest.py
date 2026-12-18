#!/usr/bin/env python3
"""Read and publish the digest on its own branch without checking it out or moving main."""
import argparse
import os
import subprocess
import tempfile
from pathlib import Path

BRANCH = "refs/heads/pr-digest"
FILES = ("docs/pr-digest.md", "docs/pr-digest.en.md", "docs/pr-digest.zh-CN.md",
         "data/translations.json", "data/pending.json")


def git(repository, *args, data=None, env=None):
    return subprocess.run(["git", *args], cwd=repository, input=data, env=env,
                          stdout=subprocess.PIPE, check=True).stdout.decode("utf-8").strip()


def current(repository):
    if not git(repository, "ls-remote", "--heads", "origin", BRANCH):
        return ""
    git(repository, "fetch", "--no-tags", "--depth=1", "origin", BRANCH)
    previous = git(repository, "rev-parse", "FETCH_HEAD")
    tracked = git(repository, "ls-tree", "-r", "--name-only", previous).splitlines()
    if set(tracked) != set(FILES):
        raise ValueError("Refusing to replace an unrelated pr-digest branch")
    return previous


def read_state(folder, repository):
    previous = current(repository)
    saved = git(repository, "show", previous + ":data/translations.json") if previous else "{}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "base.txt").write_text(previous + "\n", encoding="ascii")
    (folder / "translations.json").write_text(saved + "\n", encoding="utf-8")


def publish(folder, repository):
    previous = current(repository)
    if previous != (folder / "base.txt").read_text(encoding="ascii").strip():
        raise ValueError("Digest changed during generation. Rebuild with the latest translations.")
    with tempfile.TemporaryDirectory() as temp:
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(temp) / "index"),
                   GIT_AUTHOR_NAME="github-actions[bot]", GIT_COMMITTER_NAME="github-actions[bot]",
                   GIT_AUTHOR_EMAIL="41898282+github-actions[bot]@users.noreply.github.com",
                   GIT_COMMITTER_EMAIL="41898282+github-actions[bot]@users.noreply.github.com")

        def run(*args, data=None):
            return git(repository, *args, env=env, data=data)

        run("read-tree", "--empty")
        for name in FILES:
            content = (folder / Path(name).name).read_bytes()
            if name.endswith(".md") and not content.startswith(b"# InferSSD "):
                raise ValueError(f"Invalid digest file: {name}")
            blob = run("hash-object", "-w", "--stdin", data=content)
            run("update-index", "--add", "--cacheinfo", f"100644,{blob},{name}")
        tree = run("write-tree")
        if previous and run("rev-parse", previous + "^{tree}") == tree:
            print("Digest is current.")
            return False
        parent = ["-p", previous] if previous else []
        commit = run("commit-tree", tree, *parent, "-m", "docs: refresh bilingual PR digest")
        # A concurrent change must fail safely. Never force, merge or push the default branch.
        run("push", "origin", f"{commit}:{BRANCH}")
        return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["read", "publish"])
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    operation = read_state if args.action == "read" else publish
    operation(args.folder, Path.cwd())
