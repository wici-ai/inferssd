#!/usr/bin/env python3
"""Require that a commit passed the release check before it is released.

The release check runs the commit on the verification devices and reports as the commit
status `release-check`. Only the status the check's own account published counts: any
writer of the repository can publish a status under any name. The newest such status
decides, whatever a different account published before or after it, and a commit without
one is refused.

Reads the commit's statuses with `gh api` (GH_TOKEN in the environment), or from --statuses,
a file of the same JSON objects, one per line or as arrays. Exit status 0 when the commit
passed, 1 when it did not, 2 when the statuses could not be read.
"""
import argparse
import json
import subprocess
import sys

CONTEXT = "release-check"


def read(repository, revision):
    """Every status of the commit, across pages."""
    done = subprocess.run(
        ["gh", "api", "--paginate", f"repos/{repository}/commits/{revision}/statuses?per_page=100",
         "--jq", ".[] | {id, context, state, created_at, creator: (.creator.id)}"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if done.returncode != 0:
        raise RuntimeError(done.stderr.strip() or f"gh api exited with {done.returncode}")
    return parse(done.stdout)


def parse(text):
    """Statuses from JSON objects, one per line or in arrays (one array a page)."""
    statuses = []
    decoder = json.JSONDecoder()
    position = 0
    while True:
        while position < len(text) and text[position].isspace():
            position += 1
        if position >= len(text):
            return statuses
        value, position = decoder.raw_decode(text, position)
        statuses.extend(value if isinstance(value, list) else [value])


def creator_id(status):
    creator = status.get("creator")
    return creator.get("id") if isinstance(creator, dict) else creator


def verdict(statuses, publisher):
    """(passed, why) from the newest `release-check` status the publisher's account set.

    GitHub compares status contexts without regard to case, so this does too. A status is newer
    by its creation time, then by its id, wherever the listing put it.
    """
    mine = [s for s in statuses
            if str(s.get("context", "")).lower() == CONTEXT and creator_id(s) == publisher]
    if not mine:
        others = sum(1 for s in statuses if str(s.get("context", "")).lower() == CONTEXT)
        return False, ("no release-check status from the release check's account"
                       + (f" ({others} from other accounts do not count)" if others else ""))
    newest = max(mine, key=lambda s: (str(s.get("created_at") or ""), s.get("id") or 0))
    state = newest.get("state")
    return state == "success", f"release-check: {state}"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--publisher-id", type=int, required=True,
                        help="the numeric id of the account the release check publishes as")
    parser.add_argument("--statuses", help="read the statuses from this file instead of GitHub")
    args = parser.parse_args(argv)
    try:
        if args.statuses:
            with open(args.statuses, encoding="utf-8") as stream:
                statuses = parse(stream.read())
        else:
            statuses = read(args.repository, args.revision)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"::error::The statuses of {args.revision} could not be read: {error}")
        return 2
    passed, why = verdict(statuses, args.publisher_id)
    if not passed:
        print(f"::error::{args.revision} has not passed the release check ({why}).")
        return 1
    print(f"{args.revision} passed the release check.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
