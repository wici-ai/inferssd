#!/usr/bin/env python3
"""Format one GitHub release from its already prepared notes, without querying live PRs."""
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


def title_rules():
    spec = importlib.util.spec_from_file_location("pr_title", HERE / "check-pr-title.py")
    rules = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rules)
    return rules


RULES = title_rules()
SCANNER = RULES.load_scanner()


def public_title(title):
    return title if title and not RULES.problems(title, SCANNER) else ""


def public_translation(entry):
    if not public_title(entry["title"]):
        return False
    # Summaries may contain Chinese. Still reject personal paths and other private data.
    return all(not SCANNER.inspect(text, "digest copy") for text in entry.values())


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
    """A release can supply plain text only. Match the exact source title before use."""
    if not path:
        return {}
    entries = json.loads(path.read_text(encoding="utf-8-sig").strip() or "{}")
    if not isinstance(entries, dict):
        raise ValueError("Expected an object keyed by PR number")
    for number, item in entries.items():
        if not re.fullmatch(r"[1-9][0-9]*", number) or not isinstance(item, dict):
            raise ValueError("Invalid PR translation entry")
        if set(item) - {"title", "zh", "en", "topic"} or not {"title", "zh"} <= item.keys():
            raise ValueError(f"Expected title and zh, optionally topic and en, for #{number}")
        if any(not isinstance(v, str) or not v.strip() for v in item.values()):
            raise ValueError(f"Empty or invalid translation for #{number}")
        if "topic" in item and item["topic"] not in TOPICS:
            raise ValueError(f"Invalid topic for #{number}")
    return entries


# prepare-release-assets.py normalizes GitHub's entries to "* title (#N)".
# The release agent can use the same shape from squash commit subjects before dispatch.
ENTRY = re.compile(r"\* (?P<title>.+) \(#(?P<number>[1-9][0-9]*)\)")
EDITIONS = {"both": "pr-digest.md", "en": "pr-digest.en.md", "zh-CN": "pr-digest.zh-CN.md"}


def prepare(lines, translations):
    rows = {}
    for line in lines:
        match = ENTRY.fullmatch(line.strip())
        if not match:
            continue
        number = match["number"]
        if number in rows:
            continue
        title = public_title(match["title"])
        item = translations.get(number, {})
        if not title or item.get("title") != title or not public_translation(item):
            item = {}
        rows[number] = dict(number=int(number), title=title, topic=item.get("topic") or classify(title),
                            en=item.get("en") or title or "Title withheld",
                            zh=item.get("zh", "") if title else "标题暂不展示")
    return list(rows.values())


def pending(rows):
    return {str(p["number"]): {"title": p["title"], "topic": p["topic"], "zh": ""}
            for p in rows if p["title"] and not p["zh"]}


def markdown(rows, base, language="both"):
    def label(zh, en):
        return {"both": f"{en} · {zh}", "en": en, "zh-CN": zh}[language]

    lines = []
    for area, topics in zip(COLUMNS, columns()):
        if not any(p["topic"] in topics for p in rows):
            continue
        lines.extend(["### " + label(*area), ""])
        for key in topics:
            group = [p for p in rows if p["topic"] == key]
            if not group:
                continue
            lines.extend([f"#### {label(*TOPICS[key])} ({len(group)})", ""])
            for p in group:
                en, zh = md_text(p["en"]), md_text(p["zh"])
                if zh and not zh.endswith(("。", "？", "！")):
                    zh += "。"
                text = en
                if zh and language != "en":
                    text = zh if language == "zh-CN" else en + "\\\n  " + zh
                n = p["number"]
                lines.extend([f"- [#{n}]({base}/pull/{n}) {text}", ""])
    return "\n".join(lines).rstrip()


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
    raw = notes.read_text(encoding="utf-8")
    # Scope replacement to GitHub's changelog. Preserve the installer instructions,
    # curated release highlights, other GitHub lines, author credits and comparison URL.
    headings = list(re.finditer(r"^## What's Changed[ \t]*$", raw, re.MULTILINE))
    prefix = raw[:headings[-1].start()] if headings else raw
    lines = raw[headings[-1].end():].splitlines() if headings else []
    stop = next((i for i, line in enumerate(lines)
                 if line.startswith(("## Contributors", "**Full Changelog**"))), len(lines))
    rows = prepare(lines[:stop], translations)
    out.mkdir(parents=True, exist_ok=True)
    for language, filename in EDITIONS.items():
        title = {"both": "Release notes · 版本更新", "en": "Release notes", "zh-CN": "版本更新"}[language]
        text = markdown(rows, base, language)
        (out / filename).write_text(f"# InferSSD {tag} · {title}\n\n{text}\n", encoding="utf-8")
    if rows:
        other = [line for line in lines[:stop] if not ENTRY.fullmatch(line.strip())]
        rest = "\n".join(other + lines[stop:]).strip()
        parts = [prefix.rstrip(), f"## What's Changed · 本版更新 ({len(rows)})", markdown(rows, base), rest]
        notes.write_text("\n\n".join(part for part in parts if part) + "\n", encoding="utf-8")
    (out / "index.html").write_text(poster_html(rows, base, tag), encoding="utf-8")
    print(f"{len(rows)} release PRs, {len(pending(rows))} without a Chinese translation")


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
        print(json.dumps(pending(prepare(lines, {})), ensure_ascii=False, indent=2))
        return
    if not args.tag or not args.repository:
        parser.error("--notes needs --tag and --repository")
    render(args.notes, args.tag, args.repository, load_translations(args.copy), args.out)


if __name__ == "__main__":
    main()
