#!/usr/bin/env python3
"""Offline regression tests for the bilingual PR digest."""
import importlib.util
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "ci" / "pr-digest.py"
SPEC = importlib.util.spec_from_file_location("digest", SCRIPT)
digest = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(digest)
SPEC = importlib.util.spec_from_file_location("publisher", SCRIPT.with_name("publish-pr-digest.py"))
publisher = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(publisher)

NOW = "2026-04-07T20:00:00+08:00"
START = "2026-03-31T16:00:00Z"
BEFORE = "2026-03-31T15:59:59Z"


def pull(n, title="engine: improve prefill", **changes):
    values = dict(number=n, title=title, state="open", draft=False, merged_at=None, updated_at=START)
    values.update(changes)
    return values


def data(*pulls):
    return dict(repository="example/repo", as_of=NOW, days=7, pulls=list(pulls))


class DigestTests(unittest.TestCase):
    def test_dates_and_states(self):
        rows, _ = digest.prepare(data(
            pull(1, state="closed", merged_at=START),
            pull(2, state="closed", merged_at=BEFORE),
            pull(3, updated_at=BEFORE),
            pull(4, draft=True),
            pull(5, state="closed"),
            pull(6, state="closed", merged_at="2026-04-07T12:01:00Z"),
        ), {})
        self.assertEqual({p["number"]: p["state"] for p in rows}, {1: "merged", 3: "open", 4: "draft"})
        self.assertEqual({p["number"] for p in rows if p["pick"]}, {1, 3})

    def test_paginate_and_strip_body(self):
        now = digest.datetime.now(digest.BEIJING).replace(microsecond=0).isoformat()
        pages = [
            [pull(n) for n in range(1, 101)],
            [pull(101, body="unrelated detail")],
            [pull(102, state="closed", merged_at=now, updated_at=now)],
        ]
        with patch.object(digest, "fetch_page", side_effect=pages) as api:
            snap = digest.snapshot("example/repo", 7)
        self.assertEqual(api.call_count, 3)
        self.assertEqual(len(snap["pulls"]), 102)
        self.assertNotIn("body", snap["pulls"][100])
        self.assertNotIn("unrelated detail", json.dumps(snap))

    def test_reviewed_text_tracks_title_and_state(self):
        pr = pull(2)
        copy = {"2": dict(title=pr["title"], topic="hardware", zh="复用缓存", en="Reuse the cache.",
                          pick="open", discussion={"zh": "如何复用？", "en": "How can we reuse it?"})}
        rows, missing = digest.prepare(data(pr), copy)
        self.assertEqual(rows[0]["en"], "Reuse the cache.")
        self.assertEqual(rows[0]["discussion"]["en"], "How can we reuse it?")
        self.assertFalse(missing)
        pr.update(state="closed", merged_at=START)
        rows, _ = digest.prepare(data(pr), copy)
        self.assertEqual(rows[0]["zh"], "复用缓存")
        self.assertEqual(rows[0]["topic"], "hardware")
        pr.update(title="bench: add a benchmark")
        rows, missing = digest.prepare(data(pr), copy)
        self.assertEqual(rows[0]["topic"], "tests")
        self.assertEqual(missing["2"]["title"], pr["title"])

    def test_render_bilingual_and_escape_markup(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)
            pr = pull(31, "model: load <script> | [x](url)")
            copy = {"31": {"title": pr["title"], "zh": "模型适配"}}
            digest.render(data(pr, pull(32, draft=True)), copy, path, "<meeting>", poster=True)
            html = (path / "index.html").read_text(encoding="utf-8")
            md = (path / "pr-digest.md").read_text(encoding="utf-8")
            self.assertIn('lang="zh-CN">模型适配', html)
            self.assertIn('lang="en">load &lt;script&gt;', html)
            self.assertIn("&lt;meeting&gt;", html)
            self.assertIn("github.com/example/repo/pull/31", md)
            self.assertIn("pull/32", md)
            self.assertNotIn("<script>", md)
            self.assertNotIn("[x](url)", md)
            self.assertIn("Drafts", md)

    def test_unpublishable_titles_never_enter_documents_artifacts_or_copy(self):
        private = "/" + "home/" + "private-fixture" + "/file"
        title = f"docs: mention {private}"
        rejected = pull(17, title, draft=True, body="not part of a snapshot")
        copy = {"17": {"title": title, "zh": "不应发布"}}
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)
            snap = data(rejected)
            digest.render(snap, copy, path, saved=copy, updates=copy, poster=True)
            for file in path.iterdir():
                text = file.read_text(encoding="utf-8")
                self.assertNotIn("private-fixture", text)
                self.assertNotIn("不应发布", text)
                self.assertNotIn("not part of a snapshot", text)
            for edition in digest.EDITIONS.values():
                text = (path / edition).read_text(encoding="utf-8")
                self.assertIn("/pull/17)", text)
                self.assertIn("标题暂不展示" if edition.endswith("zh-CN.md") else "Title withheld", text)
            for filename in ("pending.json", "translations.json"):
                self.assertEqual(json.loads((path / filename).read_text(encoding="utf-8")), {})
            rejected["title"] = "docs: clarify the install path"
            digest.render(snap, copy, path, poster=True)
            self.assertIn(rejected["title"], (path / "pr-digest.md").read_text(encoding="utf-8"))
            pending = json.loads((path / "pending.json").read_text(encoding="utf-8"))
            self.assertEqual(pending["17"]["title"], rejected["title"])

    def test_untrusted_autolinks_keep_their_visible_text(self):
        for title in ("docs: see https://example.org/tutorial", "docs: see www.example.org",
                      "docs: contact user@example.org"):
            self.assertEqual(digest.public_title(title), title)
            text = digest.md_text(title)
            self.assertNotEqual(text, title)
            self.assertEqual(text.replace("<span>", "").replace("</span>", ""), title)
            self.assertNotRegex(text, r"https?://|www\.|user@")
            if "--gfm" in sys.argv:
                import cmarkgfm
                from cmarkgfm.cmark import Options

                rows, _ = digest.prepare(data(pull(23, title)), {})
                for language in digest.EDITIONS:
                    md = digest.markdown(rows, "https://github.com/example/repo", NOW, "", language)
                    html = cmarkgfm.github_flavored_markdown_to_html(md, options=Options.CMARK_OPT_UNSAFE)
                    item = re.search(r"<li>(.*?)</li>", html, re.S).group(1)
                    self.assertEqual(item.count("<a "), 1)
                    self.assertIn("/pull/23", item)
                    self.assertIn(title, re.sub(r"<[^>]+>", "", item))

    def test_empty_report_and_duplicates(self):
        self.assertEqual(digest.prepare(data(), {}), ([], {}))
        with self.assertRaises(ValueError):
            digest.prepare(data(pull(1), pull(1)), {})
        with self.assertRaises(ValueError):
            digest.start_of_window(digest.instant(NOW), 0)
        with self.assertRaises(ValueError):
            digest.repository_name("example/repo?other")

    def test_github_shows_all_prs_independently_of_poster_picks(self):
        first = pull(7, state="closed", merged_at=START)
        data_set = data(first, pull(8, state="closed", merged_at=NOW), pull(9, draft=True), pull(10))
        copy = {"7": dict(title=first["title"], zh="预填充", pick="merged"),
                "10": dict(title=first["title"], zh="复用缓存", pick="open",
                           discussion={"zh": "如何复用？", "en": "How can we reuse it?"})}
        rows, _ = digest.prepare(data_set, copy)
        md = digest.markdown(rows, "https://github.com/example/repo", NOW, "")
        for n in (7, 8, 9, 10):
            self.assertEqual(md.count(f"/pull/{n})"), 1)
        self.assertLess(md.index("/pull/8"), md.index("/pull/7"))
        self.assertIn("复用缓存", md)
        for marker in ("如何复用", "<details>", "精选", "Highlights", "| ---"):
            self.assertNotIn(marker, md)
        for row in rows:
            row["pick"] = not row["pick"]
        self.assertEqual(md, digest.markdown(rows, "https://github.com/example/repo", NOW, ""))

    def test_merge_release_and_following_merge(self):
        first = pull(31, state="closed", merged_at=START)
        snap = data(first, pull(32, draft=True), pull(33))
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)
            digest.render(snap, {}, path)
            self.assertFalse((path / "index.html").exists())
            for filename in digest.EDITIONS.values():
                doc = (path / filename).read_text(encoding="utf-8")
                self.assertEqual(sorted(re.findall(r"/pull/(\d+)\)", doc)), ["31", "32", "33"])
                self.assertEqual(doc.count(first["title"]), 3)
                self.assertNotIn("精选", doc)
            pending = json.loads((path / "pending.json").read_text(encoding="utf-8"))
            self.assertEqual(pending["31"], {"topic": "engine", "title": first["title"], "zh": ""})
            pending["31"]["zh"] = "优化预填充"
            agent = path / "agent.json"
            agent.write_text(json.dumps({"31": pending["31"]}), encoding="utf-8")
            digest.render(snap, {}, path, updates=digest.load_translations(agent))
            self.assertFalse((path / "index.html").exists())
            self.assertNotIn("31", json.loads((path / "pending.json").read_text(encoding="utf-8")))
            saved = digest.load_translations(path / "translations.json")
            snap["pulls"].append(pull(34, state="closed", merged_at=NOW))
            digest.render(snap, {}, path, saved=saved)
            self.assertIn("优化预填充", (path / "pr-digest.zh-CN.md").read_text(encoding="utf-8"))
            self.assertNotIn("优化预填充", (path / "pr-digest.en.md").read_text(encoding="utf-8"))
            self.assertIn("34", json.loads((path / "pending.json").read_text(encoding="utf-8")))
            first["title"] = "ci: update tooling"
            digest.render(snap, {}, path, saved=saved, updates=saved)
            self.assertNotIn("优化预填充", (path / "pr-digest.md").read_text(encoding="utf-8"))
            self.assertIn("31", json.loads((path / "pending.json").read_text(encoding="utf-8")))

    def test_invalid_release_copy(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "translations.json"
            for obj in [[], {"1": {"zh": "x"}}, {"1": {"title": "x", "zh": ""}},
                        {"1": {"title": "x", "zh": {}, "topic": "unknown"}},
                        {"1": {"title": "x", "zh": "x", "pick": "merged"}}]:
                path.write_text(json.dumps(obj), encoding="utf-8")
                with self.assertRaises(ValueError):
                    digest.load_translations(path)

    def test_friday_excludes_the_next_interval(self):
        cutoff = "2026-04-10T17:30:00+08:00"
        snap = data(pull(1, merged_at="2026-04-03T09:29:59Z"),
                    pull(2, merged_at="2026-04-03T09:30:00Z"),
                    pull(3, merged_at="2026-04-10T09:29:59Z"),
                    pull(4, merged_at=cutoff))
        snap.update(weekly=True, as_of=cutoff)
        rows, _ = digest.prepare(snap, {})
        self.assertEqual([p["number"] for p in rows], [3, 2])
        snap["as_of"] = "2026-04-17T17:30:00+08:00"
        rows, _ = digest.prepare(snap, {})
        self.assertEqual([p["number"] for p in rows], [4])

    def test_expected_merge_must_be_visible(self):
        with patch.object(digest, "snapshot", return_value=data(pull(2))), patch.object(digest.time, "sleep"):
            with self.assertRaises(RuntimeError):
                digest.fetch_snapshot("example/repo", 7, False, 2)

    def test_atomic_publication_to_local_bare_repository(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            repo, remote, pages = root / "local", root / "remote.git", root / "report"
            subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            publisher.git(repo, "remote", "add", "origin", str(remote))
            snap = data(pull(42, merged_at=NOW))
            publisher.read_state(pages, repo)
            digest.render(snap, {}, pages)
            self.assertTrue(publisher.publish(pages, repo))
            with self.assertRaises(ValueError):
                publisher.publish(pages, repo)  # Outdated base.
            publisher.read_state(pages, repo)
            self.assertFalse(publisher.publish(pages, repo))
            entry = {"42": {"title": snap["pulls"][0]["title"], "zh": "优化预填充"}}
            digest.render(snap, {}, pages, updates=entry)
            self.assertTrue(publisher.publish(pages, repo))
            publisher.read_state(pages, repo)
            self.assertEqual(digest.load_translations(pages / "translations.json"), entry)
            self.assertEqual(publisher.git(remote, "for-each-ref", "--format=%(refname)"), publisher.BRANCH)
            self.assertIn("优化预填充", publisher.git(remote, "show", publisher.BRANCH + ":docs/pr-digest.md"))
            self.assertEqual(publisher.git(repo, "status", "--porcelain"), "")

    def test_copy_catalog(self):
        copy = json.loads((SCRIPT.parent / "pr-digest-copy.json").read_text(encoding="utf-8"))
        for number, item in copy.items():
            self.assertTrue(number.isdecimal() and item["zh"] and item["title"])
            self.assertIn(item["topic"], digest.TOPICS)
            self.assertIn(item.get("pick"), (None, "merged", "open"))


if __name__ == "__main__":
    unittest.main(argv=[arg for arg in sys.argv if arg != "--gfm"])
