#!/usr/bin/env python3
"""Format the selected GitHub release in English and prepare two localized posters."""
import argparse
import importlib.util
import json
import re
from html import escape
from pathlib import Path
from string import Template

HERE = Path(__file__).parent
SECTIONS = ("highlights", "performance")
HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af]")
ENTRY = re.compile(r"\* (?P<title>.+) \(#(?P<number>[1-9][0-9]*)\)")


def title_rules():
    spec = importlib.util.spec_from_file_location("pr_title", HERE / "check-pr-title.py")
    rules = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rules)
    return rules


RULES = title_rules()
SCANNER = RULES.load_scanner()


def public_title(title):
    return title if title and not RULES.problems(title, SCANNER) else ""


def md_text(value):
    # Untrusted PR titles must not create links, HTML, table cells or headings.
    text = re.sub(r"([\\|\[\]*_\x60~!])", r"\\\1", escape(" ".join(value.split())))
    # GFM autolinks URLs and email even without Markdown link syntax. Separate the
    # delimiter into its own inline node without changing the visible or copied text.
    return re.sub(r"@|:(?=//)|(?i:(?<=www)\.)", r"<span>\g<0></span>", text)


def load_translations(path):
    """One editorial bullet may cover several exact, non-overlapping PR titles."""
    if not path:
        return {}
    copy = json.loads(path.read_text(encoding="utf-8-sig").strip() or "{}")
    if not isinstance(copy, dict) or set(copy) - set(SECTIONS):
        raise ValueError("Expected highlights and performance arrays")
    seen = set()
    for section, items in copy.items():
        if not isinstance(items, list):
            raise ValueError(f"Expected a list for {section}")
        for item in items:
            if not isinstance(item, dict) or set(item) != {"prs", "en", "zh"}:
                raise ValueError("Each summary needs prs, en and zh")
            if not isinstance(item["prs"], dict) or not item["prs"]:
                raise ValueError("Expected one or more PR numbers mapped to their original titles")
            for n, title in item["prs"].items():
                if not re.fullmatch(r"[1-9][0-9]*", n) or n in seen:
                    raise ValueError("Each PR number must appear exactly once")
                if not isinstance(title, str) or not public_title(title):
                    raise ValueError(f"Invalid source title for PR #{n}")
                seen.add(n)
            for lang in ("en", "zh"):
                text = item[lang]
                if not isinstance(text, str) or not text.strip() or SCANNER.inspect(text, "summary"):
                    raise ValueError(f"Invalid {lang} summary")
            if HAN.search(item["en"]) or not re.search("[A-Za-z]", item["en"]) or not HAN.search(item["zh"]):
                raise ValueError("Use English for en and Simplified Chinese for zh")
    return copy


def entries(lines):
    """Read the prepared '* title (#N)' entries or the same shape from squash subjects."""
    titles = {}
    for line in lines:
        match = ENTRY.fullmatch(line.strip())
        if match:
            titles.setdefault(match["number"], public_title(match["title"]))
    return titles


def group(titles, copy):
    result = {name: [] for name in SECTIONS}
    used = set()
    for section in SECTIONS:
        for item in copy.get(section, []):
            # Never attribute a shared claim to only part of the original group.
            if all(titles.get(n) == title and title for n, title in item["prs"].items()):
                result[section].append(item)
                used.update(item["prs"])
    for n, title in titles.items():
        if n not in used:
            result["highlights"].append({"prs": {n: title}, "en": title or "Title withheld",
                                         "zh": f"原始标题 · {title}" if title else "标题暂不展示"})
    return result


def split_notes(raw):
    """Keep curated notes, version-pinned installation instructions and GitHub credits."""
    before, separator, changes = ("\n" + raw).rpartition("\n## What's Changed\n")
    if not separator:
        # GitHub can omit the change-list heading, especially on an empty release.
        end = "Downloaded models are preserved."
        intro, marker, changes = raw.rpartition(end)
        before = intro + marker
    intro, marker, install = before.rpartition("### Install or upgrade\n")
    if not marker:
        intro, install = before, ""
    changes, marker, footer = ("\n" + changes).partition("\n**Full Changelog**")
    changes, _, credit = changes.partition("\n## Contributors\n")
    contributors = list(dict.fromkeys(re.findall(r"@[A-Za-z0-9-]+", credit)))
    lines = changes.splitlines()
    extra = "\n".join(line for line in lines if not ENTRY.fullmatch(line.strip())).strip()
    curated = {"highlights": [], "performance": []}
    target = "highlights"
    for line in intro.splitlines():
        heading = re.fullmatch(r"#{1,4} (Highlights|Performance)", line.strip(), re.I)
        if heading:
            target = heading[1].lower()
        else:
            curated[target].append(line)
    return entries(lines), curated, extra, install.strip(), contributors, (marker + footer).strip()


def markdown(groups, base, curated, extra, install, authors, comparison):
    parts = []
    for name in SECTIONS:
        parts.append("## " + name.title())
        editorial = "\n".join(curated[name]).strip()
        if editorial:
            parts.append(editorial)
        bullets = []
        for item in groups[name]:
            refs = ", ".join(f"[#{n}]({base}/pull/{n})" for n in item["prs"])
            bullets.append(f"- {md_text(item['en']).rstrip('.')} ({refs})")
        if bullets:
            parts.append("\n".join(bullets))
        elif not editorial:
            if name == "performance":
                parts.append("No benchmark figures reported.")
            elif not extra:
                parts.append("No listed pull requests.")
        if name == "highlights" and extra:
            parts.append(extra)
    parts.extend(["## Contributors", ", ".join(authors) or "Thank you to everyone who contributed."])
    if comparison:
        parts.append(comparison)
    if install:
        parts.append("<details>\n<summary>Install or upgrade</summary>\n\n" + install + "\n\n</details>")
    body = "\n\n".join(parts) + "\n"
    if HAN.search(body):
        raise ValueError("The GitHub release must contain English copy only")
    return body


def poster_html(groups, authors, base, tag, lang):
    zh = lang == "zh-CN"
    labels = ("更新亮点", "性能表现", "贡献者") if zh else ("Highlights", "Performance", "Contributors")
    sections = []
    total = sum(len(item["prs"]) for items in groups.values() for item in items)
    for i, name in enumerate(SECTIONS):
        items = groups[name]
        if not items:
            continue
        sections.append(f'<section class="{name}"><h2>{labels[i]}</h2><ul>')
        for item in items:
            refs = " ".join(f'<a href="{base}/pull/{n}">#{n}</a>' for n in item["prs"])
            text = escape(item["zh" if zh else "en"])
            sections.append(f'<li><p>{text}</p><div>{refs}</div></li>')
        sections.append("</ul></section>")
    credits = "  ".join(escape(author) for author in authors)
    if not credits:
        credits = "感谢每一位贡献者。" if zh else "Thank you to our contributors."
    template = Template((HERE / "pr-digest.html").read_text(encoding="utf-8"))
    return template.substitute(lang=lang, tag=escape(tag), base=base, sections="\n".join(sections),
                               heading="版本更新" if zh else "Release notes",
                               count=f"已合并 {total} 项改动" if zh else f"{total} merged PR{'s' if total != 1 else ''}",
                               label=labels[2], credits=credits, link="查看完整版本说明" if zh else "View release")


def render(notes, tag, repository, translations, out):
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repository) or not re.fullmatch(r"[\w.-]+", tag):
        raise ValueError("Invalid repository or tag")
    base = "https://github.com/" + repository
    titles, curated, extra, install, authors, comparison = split_notes(notes.read_text(encoding="utf-8"))
    groups = group(titles, translations)
    body = markdown(groups, base, curated, extra, install, authors, comparison)
    out.mkdir(parents=True, exist_ok=True)
    for lang in ("en", "zh-CN"):
        page = poster_html(groups, authors, base, tag, lang)
        (out / f"poster.{lang}.html").write_text(page, encoding="utf-8")
    notes.write_text(body, encoding="utf-8")
    print(f"{len(titles)} PRs, {len(authors)} contributors, English notes and two poster editions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--notes", type=Path, help="Update the generated release notes in place")
    source.add_argument("--check-copy", type=Path, help="Validate translations before packaging")
    source.add_argument("--subjects", type=Path, help="Print a translation queue from git log --format=%%s")
    parser.add_argument("--tag")
    parser.add_argument("--repository")
    parser.add_argument("--copy", type=Path, help="Translations supplied by the manual release caller")
    parser.add_argument("--out", type=Path, default=Path("out/release-digest"))
    args = parser.parse_args()
    if args.check_copy:
        load_translations(args.check_copy)
        return
    if args.subjects:
        lines = ("* " + s for s in args.subjects.read_text(encoding="utf-8-sig").splitlines())
        items = [{"prs": {n: title}, "en": "", "zh": ""} for n, title in entries(lines).items() if title]
        print(json.dumps({"highlights": items, "performance": []}, ensure_ascii=False, indent=2))
        return
    if not args.tag or not args.repository:
        parser.error("--notes needs --tag and --repository")
    render(args.notes, args.tag, args.repository, load_translations(args.copy), args.out)


if __name__ == "__main__":
    main()
