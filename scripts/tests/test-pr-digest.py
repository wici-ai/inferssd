#!/usr/bin/env python3
"""Offline tests for a single release. Never fetch PRs, create a release or write Git refs."""
import importlib.util
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/ci/pr-digest.py"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


digest = load("digest", SCRIPT)
assets = load("release_assets", ROOT / "scripts/release/prepare-release-assets.py")
REPO = "example/repo"
BASE = "https://github.com/" + REPO
TAG = "261218.690"
TITLE = "engine: improve prefill"


def changes(*items):
    return "## What's Changed\n" + "\n".join(
        f"* {title} by @author in {BASE}/pull/{number}" for number, title in items
    ) + f"\n\n**Full Changelog**: {BASE}/compare/previous...{TAG}\n"


class DigestTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / "CHANGELOG.md").write_text(f"## {TAG} Changes\n\nRelease highlights\n", encoding="utf-8")
        self.notes = self.root / "release-notes.md"
        self.out = self.root / "out"

    def render(self, raw, copy=None):
        original = assets.release_notes(self.root, TAG, REPO, raw)
        self.notes.write_text(original, encoding="utf-8")
        digest.render(self.notes, TAG, REPO, copy or {}, self.out)
        return self.notes.read_text(encoding="utf-8")

    def test_only_the_selected_release_is_listed(self):
        text = self.render(changes((7, TITLE), (8, "docs: update the guide")),
                           {"7": {"title": TITLE, "zh": "优化预填充"},
                            "9": {"title": TITLE, "zh": "不在本版"}})
        self.assertIn("优化预填充", text)
        self.assertIn("docs: update the guide", text)
        self.assertNotIn("不在本版", text)
        self.assertNotIn("精选", text)
        self.assertNotIn("<details", text)
        for filename in [self.notes, *(self.out / f for f in digest.EDITIONS.values()), self.out / "index.html"]:
            page = filename.read_text(encoding="utf-8")
            self.assertEqual(sorted(re.findall(r"/pull/(\d+)", page)), ["7", "8"])
            self.assertNotIn("Drafts", page)
            self.assertNotIn("Sprint", page)
        self.assertNotIn("优化预填充", (self.out / "pr-digest.en.md").read_text(encoding="utf-8"))

    def test_preserve_release_sections_and_credits(self):
        raw = changes((1, TITLE), (2, TITLE)).replace("**Full", "* an unfamiliar entry\n\n**Full")
        text = self.render(raw)
        for marker in ("Release highlights", "Install or upgrade", "install.sh", "install.ps1",
                       "## Contributors", "@author", "an unfamiliar entry", "**Full Changelog**"):
            self.assertEqual(text.count(marker), 1)
        self.assertLess(text.index("Install or upgrade"), text.index("What's Changed"))
        self.assertLess(text.index("What's Changed"), text.index("## Contributors"))

    def test_stale_copy_and_empty_release(self):
        self.assertNotIn("旧标题", self.render(changes((7, TITLE)), {"7": {"title": "docs: test", "zh": "旧标题"}}))
        raw = "No pull requests."
        self.assertEqual(self.render(raw), assets.release_notes(self.root, TAG, REPO, raw))

    def test_queue_matches_squash_subjects_and_discards_duplicates(self):
        rows = digest.prepare([f"* {TITLE} (#42)", "ordinary commit", f"* {TITLE} (#42)"], {})
        self.assertEqual(digest.pending(rows), {"42": {"title": TITLE, "topic": "engine", "zh": ""}})

    def test_invalid_and_blank_copy(self):
        path = self.root / "input.json"
        path.write_text("\n", encoding="utf-8")
        self.assertEqual(digest.load_translations(path), {})
        for obj in [[], {"1": {"zh": "x"}}, {"1": {"title": "x", "zh": ""}},
                    {"1": {"title": "x", "zh": "x", "topic": "unknown"}}]:
            path.write_text(json.dumps(obj), encoding="utf-8")
            with self.assertRaises(ValueError):
                digest.load_translations(path)

    def test_blocked_title_and_later_correction(self):
        title = "docs: mention /" + "home/" + "private-fixture" + "/file"
        text = self.render(changes((17, title)), {"17": {"title": title, "zh": "不应发布"}})
        self.assertIn("Title withheld", text)
        self.assertIn("/pull/17", text)
        for path in [self.notes, *self.out.iterdir()]:
            page = path.read_text(encoding="utf-8")
            self.assertNotIn("private-fixture", page)
            self.assertNotIn("不应发布", page)
        self.assertFalse(digest.pending(digest.prepare([f"* {title} (#17)"], {})))
        self.assertIn(TITLE, self.render(changes((17, TITLE))))

    def test_escape_markup(self):
        title = "model: load <script> | [x](url)"
        md = self.render(changes((31, title)))
        self.assertIn("&lt;script&gt;", md)
        self.assertNotIn("[x](url)", md)
        self.assertIn("&lt;script&gt;", (self.out / "index.html").read_text(encoding="utf-8"))

    def test_untrusted_autolinks_keep_their_visible_text(self):
        for title in ("docs: see https://example.org/tutorial", "docs: see www.example.org",
                      "docs: contact user@example.org"):
            self.assertEqual(digest.public_title(title), title)
            text = digest.md_text(title)
            self.assertEqual(text.replace("<span>", "").replace("</span>", ""), title)
            self.assertNotRegex(text, r"https?://|www\.|user@")
            if "--gfm" in sys.argv:
                import cmarkgfm
                from cmarkgfm.cmark import Options

                rows = digest.prepare([f"* {title} (#23)"], {})
                for language in digest.EDITIONS:
                    md = digest.markdown(rows, BASE, language)
                    html = cmarkgfm.github_flavored_markdown_to_html(md, options=Options.CMARK_OPT_UNSAFE)
                    self.assertEqual(html.count("<a "), 1)
                    self.assertIn("/pull/23", html)
                    self.assertIn(title, re.sub(r"<[^>]+>", "", html))

    def test_cli_handoff_and_poster(self):
        raw = changes((42, TITLE))
        self.notes.write_text(assets.release_notes(self.root, TAG, REPO, raw), encoding="utf-8")
        copy = self.root / "copy.json"
        copy.write_text(json.dumps({"42": {"title": TITLE, "zh": "优化预填充"}}), encoding="utf-8")
        subprocess.run([sys.executable, str(SCRIPT), "--tag", TAG, "--notes", str(self.notes),
                        "--copy", str(copy), "--repository", REPO, "--out", str(self.out)], check=True)
        self.assertIn("优化预填充", self.notes.read_text(encoding="utf-8"))
        self.assertEqual({p.name for p in self.out.iterdir()}, {*digest.EDITIONS.values(), "index.html"})
        self.assertIn(TAG, (self.out / "index.html").read_text(encoding="utf-8"))
        if "--browser" in sys.argv:
            subprocess.run([sys.executable, str(SCRIPT.with_name("pr-poster.py")), str(self.out)], check=True)
            self.assertTrue((self.out / "poster.png").read_bytes().startswith(b"\x89PNG"))


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a not in ("--gfm", "--browser")])
