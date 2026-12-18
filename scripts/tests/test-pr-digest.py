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

    def test_grouped_english_and_localized_posters(self):
        second = "docs: update the guide"
        copy = {
            "highlights": [{"prs": {"7": TITLE, "8": second}, "en": "Improve prefill and its guide",
                            "zh": "优化预填充并更新文档"}],
            "performance": [{"prs": {"9": TITLE}, "en": "Reduce peak memory", "zh": "降低峰值内存"}],
        }
        raw = changes((7, TITLE), (8, second), (9, TITLE)).replace("@author in " + BASE + "/pull/9",
                                                                  "@second in " + BASE + "/pull/9")
        text = self.render(raw, copy)
        self.assertEqual(re.findall(r"^## (.*)$", text, re.M), ["Highlights", "Performance", "Contributors"])
        self.assertIn(f"- Improve prefill and its guide ([#7]({BASE}/pull/7), [#8]({BASE}/pull/8))", text)
        self.assertIn("## Performance\n\n- Reduce peak memory", text)
        self.assertEqual(text.split("## Contributors", 1)[1].strip().splitlines()[0], "@author, @second")
        self.assertNotIn("What's Changed", text)
        en = (self.out / "poster.en.html").read_text(encoding="utf-8")
        zh = (self.out / "poster.zh-CN.html").read_text(encoding="utf-8")
        self.assertIsNone(digest.HAN.search(en + text))
        self.assertIn("Reduce peak memory", en)
        self.assertNotIn("Reduce peak memory", zh)
        self.assertIn("优化预填充并更新文档", zh)
        self.assertIn("降低峰值内存", zh)
        for page in (text, en, zh):
            self.assertEqual(sorted(re.findall(r"/pull/(\d+)", page)), ["7", "8", "9"])

    def test_preserve_release_sections_and_credits(self):
        raw = changes((1, TITLE), (2, TITLE)).replace("**Full", "* an unfamiliar entry\n\n**Full")
        text = self.render(raw)
        for marker in ("Release highlights", "<summary>Install or upgrade</summary>", "install.sh",
                       "install.ps1", "## Contributors", "@author", "an unfamiliar entry", "**Full Changelog**"):
            self.assertEqual(text.count(marker), 1)
        self.assertLess(text.index("## Contributors"), text.index("Install or upgrade"))
        self.assertIn("No benchmark figures reported.", text)

    def test_stale_or_incomplete_group_drops_the_entire_claim(self):
        for other in ("docs: old title", TITLE):
            item = {"prs": {"7": TITLE, "8": other}, "en": "Combined claim", "zh": "组合摘要"}
            raw = changes((7, TITLE), (8, TITLE)) if other != TITLE else changes((7, TITLE))
            text = self.render(raw, {"performance": [item]})
            self.assertNotIn("Combined claim", text)
            self.assertIn(TITLE, text)
            self.assertEqual(text.count("/pull/8"), int(other != TITLE))
            self.assertNotIn("组合摘要", (self.out / "poster.zh-CN.html").read_text(encoding="utf-8"))

    def test_empty_release_and_custom_changelog(self):
        (self.root / "CHANGELOG.md").write_text(
            f"## {TAG} Changes\n\n### Highlights\n\nSummary\n\n### Performance\n\nTest results\n", encoding="utf-8")
        text = self.render("No pull requests.")
        self.assertIn("## Highlights\n\nSummary\n\nNo pull requests.", text)
        self.assertIn("## Performance\n\nTest results", text)
        self.assertNotIn("No benchmark", text)
        self.assertNotIn("/pull/", text)
        with self.assertRaises(ValueError):
            self.render("中文内容")

    def test_queue_matches_squash_subjects_and_discards_duplicates(self):
        path = self.root / "subjects.txt"
        path.write_text(f"{TITLE} (#42)\nordinary commit\n{TITLE} (#42)\n", encoding="utf-8")
        result = subprocess.check_output([sys.executable, str(SCRIPT), "--subjects", str(path)])
        self.assertEqual(json.loads(result), {"highlights": [{"prs": {"42": TITLE}, "en": "", "zh": ""}],
                                              "performance": []})

    def test_invalid_and_blank_copy(self):
        path = self.root / "input.json"
        path.write_text("\n", encoding="utf-8")
        self.assertEqual(digest.load_translations(path), {})
        item = {"prs": {"7": TITLE}, "en": "Improve prefill", "zh": "优化预填充"}
        for obj in [[], {"7": item}, {"highlights": item}, {"highlights": [item], "performance": [item]},
                    {"performance": [dict(item, prs={})]}, {"highlights": [dict(item, en="中文")]},
                    {"highlights": [dict(item, zh="English")]}, {"performance": [dict(item, en=" ")]}]:
            path.write_text(json.dumps(obj), encoding="utf-8")
            with self.assertRaises(ValueError):
                digest.load_translations(path)

    def test_blocked_title_and_later_correction(self):
        title = "docs: mention /" + "home/" + "private-fixture" + "/file"
        text = self.render(changes((17, title)))
        self.assertIn("Title withheld", text)
        self.assertIn("/pull/17", text)
        for path in [self.notes, *self.out.iterdir()]:
            self.assertNotIn("private-fixture", path.read_text(encoding="utf-8"))
        self.assertIn(TITLE, self.render(changes((17, TITLE))))

    def test_escape_markup(self):
        title = "model: load <script> | [x](url)"
        md = self.render(changes((31, title)))
        self.assertIn("&lt;script&gt;", md)
        self.assertNotIn("[x](url)", md)
        self.assertIn("&lt;script&gt;", (self.out / "poster.en.html").read_text(encoding="utf-8"))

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

                md = self.render(changes((23, title))).split("## Performance")[0]
                html = cmarkgfm.github_flavored_markdown_to_html(md, options=Options.CMARK_OPT_UNSAFE)
                self.assertEqual(html.count("<a "), 1)
                self.assertIn("/pull/23", html)
                self.assertIn(title, re.sub(r"<[^>]+>", "", html))

    def test_cli_handoff_and_posters(self):
        raw = changes((42, TITLE))
        self.notes.write_text(assets.release_notes(self.root, TAG, REPO, raw), encoding="utf-8")
        copy = self.root / "copy.json"
        item = {"prs": {"42": TITLE}, "en": "Improve prefill", "zh": "优化预填充"}
        copy.write_text(json.dumps({"performance": [item]}), encoding="utf-8")
        subprocess.run([sys.executable, str(SCRIPT), "--tag", TAG, "--notes", str(self.notes),
                        "--copy", str(copy), "--repository", REPO, "--out", str(self.out)], check=True)
        self.assertIn("Improve prefill", self.notes.read_text(encoding="utf-8"))
        self.assertEqual({p.name for p in self.out.iterdir()}, {"poster.en.html", "poster.zh-CN.html"})
        if "--browser" in sys.argv:
            subprocess.run([sys.executable, str(SCRIPT.with_name("pr-poster.py")), str(self.out)], check=True)
            for language in ("en", "zh-CN"):
                self.assertTrue((self.out / f"poster.{language}.png").read_bytes().startswith(b"\x89PNG"))


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a not in ("--gfm", "--browser")])
