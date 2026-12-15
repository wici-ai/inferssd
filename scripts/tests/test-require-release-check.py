#!/usr/bin/env python3
"""Exercise the release-check requirement of the Release workflow."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location(
    "require_release_check", Path(__file__).resolve().parents[1] / "release" / "require-release-check.py")
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)

CHECK, OTHER = 1001, 2002


def status(state, creator=CHECK, at="2026-12-15T10:00:00Z", ident=1, context="release-check"):
    return {"id": ident, "context": context, "state": state, "created_at": at, "creator": creator}


class VerdictTests(unittest.TestCase):
    def passed(self, statuses):
        return gate.verdict(statuses, CHECK)[0]

    def test_a_success_from_the_check_passes(self):
        self.assertTrue(self.passed([status("success")]))
        # the listing's own shape: the creator is an object
        self.assertTrue(self.passed([dict(status("success"), creator={"id": CHECK, "login": "check"})]))

    def test_no_status_is_refused(self):
        self.assertFalse(self.passed([]))
        self.assertFalse(self.passed([status("success", context="ci")]))

    def test_states_other_than_success_are_refused(self):
        for state in ("failure", "error", "pending"):
            with self.subTest(state=state):
                self.assertFalse(self.passed([status(state)]))

    def test_another_account_cannot_pass_the_commit(self):
        self.assertFalse(self.passed([status("success", creator=OTHER)]))
        self.assertFalse(self.passed([status("success", creator=None)]))
        # a newer success from another account over the check's own failure
        self.assertFalse(self.passed([status("success", creator=OTHER, at="2026-12-15T12:00:00Z", ident=9),
                                      status("failure", at="2026-12-15T11:00:00Z", ident=5)]))

    def test_another_account_cannot_fail_the_commit_either(self):
        self.assertTrue(self.passed([status("failure", creator=OTHER, at="2026-12-15T12:00:00Z", ident=9),
                                     status("success", at="2026-12-15T11:00:00Z", ident=5)]))

    def test_the_newest_status_of_the_check_decides(self):
        older = status("success", at="2026-12-15T10:00:00Z", ident=1)
        newer = status("failure", at="2026-12-15T11:00:00Z", ident=2)
        for order in ([older, newer], [newer, older]):   # wherever the listing puts them
            with self.subTest(first=order[0]["state"]):
                self.assertFalse(self.passed(order))
        self.assertTrue(self.passed([status("failure", ident=1), status("success", ident=2)]))  # same second: by id

    def test_contexts_compare_without_case(self):
        self.assertFalse(self.passed([status("failure", context="Release-Check", at="2026-12-15T11:00:00Z", ident=2),
                                      status("success", ident=1)]))
        self.assertTrue(self.passed([status("success", context="RELEASE-CHECK")]))


class InputTests(unittest.TestCase):
    def test_statuses_parse_as_lines_and_as_pages(self):
        a, b = status("failure", ident=1), status("success", at="2026-12-15T11:00:00Z", ident=2)
        lines = "\n".join(json.dumps(s) for s in (a, b))
        pages = json.dumps([a]) + "\n" + json.dumps([b])   # a success on the second page still counts
        for text in (lines, pages):
            self.assertEqual(gate.parse(text), [a, b])
            self.assertTrue(gate.verdict(gate.parse(text), CHECK)[0])
        self.assertEqual(gate.parse("  \n"), [])

    def run_main(self, statuses, publisher=CHECK):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "statuses.json"
            path.write_text("\n".join(json.dumps(s) for s in statuses), encoding="utf-8")
            return gate.main(["--repository", "o/r", "--revision", "abc", "--publisher-id", str(publisher),
                              "--statuses", str(path)])

    def test_exit_status(self):
        self.assertEqual(self.run_main([status("success")]), 0)
        self.assertEqual(self.run_main([status("failure")]), 1)
        self.assertEqual(self.run_main([status("success")], publisher=OTHER), 1)
        self.assertEqual(gate.main(["--repository", "o/r", "--revision", "abc", "--publisher-id", "1",
                                    "--statuses", "/nonexistent/statuses.json"]), 2)


if __name__ == "__main__":
    unittest.main()
