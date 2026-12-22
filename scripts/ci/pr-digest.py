#!/usr/bin/env python3
"""Format the selected GitHub release in English and prepare the bilingual poster."""
import argparse
import importlib.util
import json
import re
from html import escape
from pathlib import Path
from string import Template

HERE = Path(__file__).parent
COLUMNS = [("模型与推理", "Models & inference"), ("应用与工程", "Apps & engineering")]
TOPICS = {
    "model": ("模型适配与文件格式", "Models & file formats"),
    "ssd": ("SSD 读写与分层缓存", "SSD I/O & tiered caching"),
    "engine": ("推理策略与长上下文", "Inference & long context"),
    "hardware": ("CPU 与 GPU 后端", "CPU & GPU backends"),
    "launch": ("安装启动与资源规划", "Setup & resource planning"),
    "server": ("对话服务与工具调用", "Chat & tools"),
    "tests": ("测试与性能评测", "Testing & benchmarks"),
    "project": ("工程维护与社区协作", "Project & community"),
}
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


def classify(title):
    areas, _, summary = title.lower().partition(":")
    first = areas.split(",")[0].strip()
    if first == "bench" or re.search(r"\b(tests?|benchmarks?|verify-local|compile check|fixtures?)\b", summary):
        return "tests"
    if first in {"repo", "ci", "docs", "build", "scripts"}:
        return "project"
    if first == "server":
        return "server"
    if re.search(r"expert[- ]cache|ram cache|prefetch|ssd (read|i/o)|\bioring\b|cache eviction", summary):
        return "ssd"
    if re.search(r"\b(kv|context|prefill|speculative|mtp|indexers?|attention)\b", summary):
        return "engine"
    if first in {"cuda", "cpu", "vulkan", "metal"}:
        return "hardware"
    if first == "model" or re.search(r"\b(gguf|tokenizer|architecture|launch profile)\b", summary):
        return "model"
    if first == "framework":
        return "launch"
    return "engine" if first in {"engine", "ggml"} else "project"


def columns():
    keys = list(TOPICS)
    return (keys[:4], keys[4:])


def pair(zh, en):
    if not zh:
        return f'<span lang="en" class="original">{escape(en)}</span>'
    return f'<span lang="zh-CN">{escape(zh)}</span> <span lang="en">{escape(en)}</span>'


def link(base, row):
    n = row["number"]
    return f'<a href="{base}/pull/{n}" target="_blank" rel="noopener">#{n}</a>'


def md_text(value):
    # Untrusted PR titles must not create links, HTML, table cells or headings.
    text = re.sub(r"([\\|\[\]*_\x60~!])", r"\\\1", escape(" ".join(value.split())))
    # GFM autolinks URLs and email even without Markdown link syntax. Separate the
    # delimiter into its own inline node without changing the visible or copied text.
    return re.sub(r"@|:(?=//)|(?i:(?<=www)\.)", r"<span>\g<0></span>", text)


def load_translations(path):
    """The poster has one entry per PR. English release bullets can group several PRs."""
    if not path:
        return {}
    copy = json.loads(path.read_text(encoding="utf-8-sig").strip() or "{}")
    if not isinstance(copy, dict) or set(copy) - {"poster", *SECTIONS}:
        raise ValueError("Expected poster, highlights and performance")
    poster = copy.get("poster", {})
    if not isinstance(poster, dict):
        raise ValueError("Expected poster entries keyed by PR number")
    for n, item in poster.items():
        if not re.fullmatch(r"[1-9][0-9]*", n) or not isinstance(item, dict):
            raise ValueError("Invalid poster entry")
        if set(item) - {"title", "topic", "en", "zh"} or not {"title", "zh"} <= item.keys():
            raise ValueError(f"Expected title and zh, optionally topic and en, for #{n}")
        if any(not isinstance(v, str) or not v.strip() for v in item.values()):
            raise ValueError(f"Empty or invalid field for #{n}")
        if item.get("topic", "project") not in TOPICS or not public_title(item["title"]):
            raise ValueError(f"Invalid topic or title for #{n}")
        if not HAN.search(item["zh"]) or SCANNER.inspect(item["zh"], "poster"):
            raise ValueError(f"Invalid Chinese poster copy for #{n}")
        if "en" in item:
            check_english(item["en"])
    seen = set()
    for section in SECTIONS:
        items = copy.get(section, [])
        if not isinstance(items, list):
            raise ValueError(f"Expected a list for {section}")
        for item in items:
            if not isinstance(item, dict) or set(item) != {"prs", "en"}:
                raise ValueError("Each English summary needs prs and en")
            if not isinstance(item["prs"], list) or not item["prs"]:
                raise ValueError("Expected a non-empty list of PR numbers")
            for n in item["prs"]:
                if not isinstance(n, str) or n not in poster or n in seen:
                    raise ValueError("Each grouped PR must match one source entry and appear only once")
                seen.add(n)
            check_english(item["en"])
    return copy


def check_english(text):
    if (not isinstance(text, str) or HAN.search(text) or not re.search("[A-Za-z]", text)
            or SCANNER.inspect(text, "English summary")):
        raise ValueError("Invalid English summary")


def entries(lines):
    """Read the prepared '* title (#N)' entries or the same shape from squash subjects."""
    titles = {}
    for line in lines:
        match = ENTRY.fullmatch(line.strip())
        if match:
            titles.setdefault(match["number"], public_title(match["title"]))
    return titles


def poster_rows(titles, poster):
    rows = []
    for n, title in titles.items():
        item = poster.get(n, {})
        if not title or item.get("title") != title:
            item = {}
        rows.append(dict(number=n, title=title, topic=item.get("topic") or classify(title),
                         en=item.get("en") or title or "Title withheld",
                         zh=item.get("zh", "") if title else "标题暂不展示"))
    return rows


def group(rows, copy):
    result = {name: [] for name in SECTIONS}
    topics = {p["number"]: p["topic"] for p in rows if p["title"] and p["zh"]}
    for section in SECTIONS:
        for item in copy.get(section, []):
            # A shared claim needs every source PR. The lead PR determines its topic.
            if all(n in topics for n in item["prs"]):
                result[section].append(dict(item, topic=topics[item["prs"][0]]))

    # With a valid selection the poster and Full Changelog carry the complete list.
    # With no usable highlights, retain individual entries outside Performance.
    if not result["highlights"]:
        measured = {n for item in result["performance"] for n in item["prs"]}
        for p in rows:
            if p["number"] not in measured:
                result["highlights"].append({"prs": [p["number"]], "en": p["en"], "topic": p["topic"]})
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


def bullet(item, base):
    refs = ", ".join(f"[#{n}]({base}/pull/{n})" for n in item["prs"])
    return f"- {md_text(item['en']).rstrip('.')} ({refs})"


def markdown(groups, base, curated, extra, install, authors, comparison):
    parts = []
    for name in SECTIONS:
        parts.append("## " + name.title())
        editorial = "\n".join(curated[name]).strip()
        if editorial:
            parts.append(editorial)
        if name == "highlights" and groups[name]:
            for topic, (_, label) in TOPICS.items():
                bullets = [bullet(item, base) for item in groups[name] if item["topic"] == topic]
                if bullets:
                    parts.extend(["### " + label, "\n".join(bullets)])
        elif groups[name]:
            parts.append("\n".join(bullet(item, base) for item in groups[name]))
        elif not editorial:
            if name == "performance":
                parts.append("No benchmark figures reported.")
            elif not extra:
                parts.append("No additional highlights." if groups["performance"] else "No listed pull requests.")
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


def poster_html(rows, base, tag):
    # Pick at most one translated example per topic for the image. HTML also offers the full list.
    featured = {}
    for p in sorted(rows, key=lambda row: not row["zh"]):
        if p["title"]:
            featured.setdefault(p["topic"], p["number"])

    def visible(group):
        return "" if any(p["number"] in featured.values() for p in group) else ' class="more"'

    parts = ['<section id="merged"><h2>' + pair("本版更新", "What's new") + '</h2><div class="columns">']
    for label, topics in zip(COLUMNS, columns()):
        col = [p for p in rows if p["topic"] in topics]
        if not col:
            continue
        parts.append(f'<article{visible(col)}><h3>{pair(*label)}</h3>')
        for key in topics:
            group = [p for p in col if p["topic"] == key]
            if not group:
                continue
            parts.append(f'<div{visible(group)}><h4>{pair(*TOPICS[key])}</h4><ul>')
            for p in group:
                text = pair(p["zh"], p["en"])
                parts.append(f'<li{visible([p])}>{link(base, p)}<div>{text}</div></li>')
            parts.append('</ul></div>')
        parts.append('</article>')
    if not rows:
        parts.append('<p>' + pair("本版没有列出的 PR。", "No listed pull requests.") + '</p>')
    parts.append('</div></section>')
    template = Template((HERE / "pr-digest.html").read_text(encoding="utf-8"))
    return template.substitute(tag=escape(tag), base=base, sections="\n".join(parts),
                               picks=len(featured), total=len(rows), mode="picks" if featured else "all")


def render(notes, tag, repository, translations, out):
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repository) or not re.fullmatch(r"[\w.-]+", tag):
        raise ValueError("Invalid repository or tag")
    base = "https://github.com/" + repository
    titles, curated, extra, install, authors, comparison = split_notes(notes.read_text(encoding="utf-8"))
    rows = poster_rows(titles, translations.get("poster", {}))
    groups = group(rows, translations)
    body = markdown(groups, base, curated, extra, install, authors, comparison)
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(poster_html(rows, base, tag), encoding="utf-8")
    notes.write_text(body, encoding="utf-8")
    print(f"{len(titles)} PRs, {len(authors)} contributors, English notes and bilingual poster")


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
        poster = {n: {"title": title, "topic": classify(title), "zh": ""}
                  for n, title in entries(lines).items() if title}
        print(json.dumps({"poster": poster, "highlights": [], "performance": []}, ensure_ascii=False, indent=2))
        return
    if not args.tag or not args.repository:
        parser.error("--notes needs --tag and --repository")
    render(args.notes, args.tag, args.repository, load_translations(args.copy), args.out)


if __name__ == "__main__":
    main()
