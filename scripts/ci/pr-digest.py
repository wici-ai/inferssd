#!/usr/bin/env python3
"""Build the PR documents and optional weekly poster from GitHub or a saved snapshot."""
import argparse
import importlib.util
import json
import os
import re
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from html import escape
from pathlib import Path
from string import Template

HERE = Path(__file__).parent
BEIJING = timezone(timedelta(hours=8))
PROJECT = "wici-ai/inferssd"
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
SECTIONS = {
    "merged": ("本期成果展示", "Merged PRs"),
    "open": ("新 Sprint 重点讨论", "Open for discussion"),
    "draft": ("草稿", "Drafts"),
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


def public_snapshot(data):
    # Restrict offline input as well as live PRs. Keep the link when a title cannot be published.
    pulls = []
    for pr in data["pulls"]:
        item = {k: pr[k] for k in ("number", "state", "draft", "merged_at", "updated_at")}
        item["title"] = public_title(pr["title"])
        pulls.append(item)
    return {**{k: data[k] for k in ("repository", "days", "as_of", "weekly") if k in data},
            "pulls": pulls}


def instant(value):
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if not dt.tzinfo:
        raise ValueError("Snapshot timestamps need a time zone")
    return dt.astimezone(BEIJING)


def start_of_window(end, days):
    if not 1 <= days <= 31:
        raise ValueError("Use 1 to 31 calendar days")
    return end.replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=days - 1)


def repository_name(value):
    if not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_.-]+", value) or value.split("/")[1] in (".", ".."):
        raise ValueError("Expected an owner/repository name")
    return value


def fetch_page(repo, state, page):
    url = (f"https://api.github.com/repos/{repo}/pulls?state={state}"
           f"&sort=updated&direction=desc&per_page=100&page={page}")
    headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
    if os.environ.get("GH_TOKEN"):
        headers["Authorization"] = "Bearer " + os.environ["GH_TOKEN"]
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=30) as response:
        return json.load(response)


def snapshot(repo, days, *, weekly=False):
    end = datetime.now(BEIJING).replace(microsecond=0)
    if weekly:
        # Adjacent Friday reports meet at the scheduled cutoff even if a runner starts late.
        end = (end - timedelta(days=(end.weekday() - 4) % 7)).replace(hour=17, minute=30, second=0)
        if end > datetime.now(BEIJING):
            end -= timedelta(days=7)
    start = end - timedelta(days=7) if weekly else start_of_window(end, days)
    pulls = {}
    # Open PRs can predate the report. Closed PRs cannot be merged after their last update.
    for state in ("open", "closed"):
        page = 1
        while True:
            batch = fetch_page(repo, state, page)
            for pr in batch:
                if state == "closed" and not (pr["merged_at"] and start <= instant(pr["merged_at"]) <= end):
                    continue
                if weekly and state == "closed" and instant(pr["merged_at"]) == end:
                    continue
                item = {k: pr[k] for k in ("number", "title", "state", "draft", "merged_at", "updated_at")}
                pulls[item["number"]] = item
            if len(batch) < 100 or (state == "closed" and instant(batch[-1]["updated_at"]) < start):
                break
            page += 1
    return {"repository": repo, "days": days, "as_of": end.isoformat(),
            "weekly": weekly, "pulls": list(pulls.values())}


def fetch_snapshot(repo, days, weekly, expected):
    for delay in (0, 5, 15):
        if delay:
            time.sleep(delay)
        data = snapshot(repo, days, weekly=weekly)
        if not expected or any(p["number"] == expected and p["merged_at"] for p in data["pulls"]):
            return data
    raise RuntimeError(f"Merged PR #{expected} is not visible in this snapshot")


def window_start(data):
    end = instant(data["as_of"])
    if data.get("weekly"):
        return end - timedelta(days=7)
    return start_of_window(end, data["days"])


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


def prepare(data, copy):
    end = instant(data["as_of"])
    start = window_start(data)
    items, pending = {}, {}
    for pr in data["pulls"]:
        number = pr["number"]
        if type(number) is not int or number <= 0 or number in items:
            raise ValueError(f"Bad or duplicate PR number {number}")
        if pr.get("merged_at"):
            merged = instant(pr["merged_at"])
            if not start <= merged <= end or (data.get("weekly") and merged == end):
                continue
            state = "merged"
        elif pr["state"] == "open":
            state = "draft" if pr["draft"] else "open"
        else:
            continue
        title = public_title(pr["title"])
        if not title:
            items[number] = dict(number=number, topic="project", state=state, zh="标题暂不展示",
                                 en="Title withheld", pick=False, discussion=None, withheld=True,
                                 when=pr.get("merged_at") or pr["updated_at"])
            continue
        entry = copy.get(str(number), {})
        if entry.get("title") != title:
            entry = {}  # A retitled PR needs a fresh translation.
        topic = entry.get("topic") or classify(title)
        if topic not in TOPICS:
            raise ValueError(f"Unknown topic for #{number}")
        zh = entry.get("zh", "").strip()
        en = (entry.get("en") or title.partition(": ")[2] or title) if zh else title
        discussion = entry.get("discussion") if state == "open" else None
        if not zh:
            pending[str(number)] = {"title": title, "topic": topic, "zh": ""}
        items[number] = dict(number=number, topic=topic, state=state, zh=zh,
                             en=en, pick=state != "draft" and entry.get("pick") == state,
                             discussion=discussion,
                             when=pr.get("merged_at") or pr["updated_at"])
    rows = sorted(items.values(), key=lambda p: (instant(p["when"]), p["number"]), reverse=True)
    # Prefer bilingual entries for the public poster. Untranslated titles stay in all lists.
    # Keep the front page balanced as new PRs arrive and previously open PRs merge.
    for state in ("merged", "open"):
        group = [p for p in rows if p["state"] == state and not p.get("withheld")]
        group.sort(key=lambda p: not p["zh"])
        for col in columns():
            seen = {p["topic"] for p in group if p["pick"] and p["topic"] in col}
            for p in group:
                if len(seen) >= (4 if state == "merged" else 2):
                    break
                if p["topic"] in col and p["topic"] not in seen:
                    p["pick"] = True
                    seen.add(p["topic"])
    return rows, pending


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


def panel(state, rows, base):
    def visible(group):
        return "" if any(p["pick"] for p in group) else ' class="more"'

    parts = [f'<section id="{state}"{visible(rows)}><h2>{pair(*SECTIONS[state])}</h2>']
    if state == "open":
        parts.append('<p class="note">' + pair("以下提案供讨论，排期待定。", "Proposals only. No sprint commitments.") + '</p>')
    parts.append('<div class="columns">')
    for label, topics in zip(COLUMNS, columns()):
        col = [p for p in rows if p["topic"] in topics]
        if not col:
            continue
        parts.append(f'<article{visible(col)}><h3>{pair(*label)}</h3>')
        for topic in topics:
            group = [p for p in col if p["topic"] == topic]
            if not group:
                continue
            parts.append(f'<div{visible(group)}><h4>{pair(*TOPICS[topic])}</h4><ul>')
            for p in group:
                text = p["discussion"] or p
                parts.append(f'<li{visible([p])}>{link(base, p)}<div>{pair(text["zh"], text["en"])}</div></li>')
            parts.append('</ul></div>')
        parts.append('</article>')
    parts.append('</div></section>')
    return "".join(parts)


def md_text(value):
    # Untrusted PR titles must not create links, HTML, table cells or headings.
    text = re.sub(r"([\\|\[\]*_\x60~!])", r"\\\1", escape(" ".join(value.split())))
    # GFM autolinks URLs and email even without Markdown link syntax. Separate the
    # delimiter into its own inline node without changing the visible or copied text.
    return re.sub(r"@|:(?=//)|(?i:(?<=www)\.)", r"<span>\g<0></span>", text)


def markdown(rows, base, date, meeting, language="both"):
    """All three editions use the same rows, independently of the poster's selection."""
    def label(en, zh):
        return {"both": f"{en} · {zh}", "en": en, "zh-CN": zh}[language]

    labels = {"merged": label("Merged", "本期合并"),
              "open": label("Open", "开放中"), "draft": label("Drafts", "草稿")}
    groups = {state: [p for p in rows if p["state"] == state] for state in labels}
    lines = ["# InferSSD " + label("PR Digest", "开发进展"), "", date, ""]
    editions = {"both": "Bilingual · 中英对照", "en": "English", "zh-CN": "简体中文"}
    lines.extend([" · ".join(f"[{title}]({EDITIONS[key]})" for key, title in editions.items()
                             if key != language), ""])
    if meeting:
        lines.extend([md_text(meeting), ""])
    missing = sum(not row["zh"] for row in rows)
    if missing and language != "en":
        lines.extend([f"> {missing} 条 PR 暂列英文原题，中文摘要将在发版时补充。", ""])
    lines.extend([" / ".join(f"[{title} ({len(groups[key])})](#{key})"
                             for key, title in labels.items() if groups[key]), ""])
    if not rows:
        lines.extend([label("No matching PRs.", "当前范围内没有 PR。"), ""])
    for state, group in groups.items():
        if not group:
            continue
        lines.extend([f'<a name="{state}"></a>', "", f"## {labels[state]} ({len(group)})", ""])
        for (zh, en), topics in zip(COLUMNS, columns()):
            if not any(p["topic"] in topics for p in group):
                continue
            lines.extend(["### " + label(en, zh), ""])
            for key in topics:
                section = [p for p in group if p["topic"] == key]
                if not section:
                    continue
                zh_topic, en_topic = TOPICS[key]
                lines.extend([f"#### {label(en_topic, zh_topic)} ({len(section)})", ""])
                for p in section:
                    n = p["number"]
                    chinese = md_text(p["zh"])
                    if not chinese.endswith(("。", "？", "！")):
                        chinese += "。"
                    text = {"both": md_text(p["en"]) + "\\\n  " + chinese,
                            "en": md_text(p["en"]), "zh-CN": chinese}[language]
                    if not p["zh"]:
                        text = md_text(p["en"])
                    lines.extend([f"- [#{n}]({base}/pull/{n}) {text}", ""])
    lines.extend([f"[{label('All pull requests', '全部 PR')}]({base}/pulls?q=is%3Apr) · "
                  f"[{label('Contributing', '贡献指南')}]({base}/blob/main/AGENTS.md)", ""])
    return "\n".join(lines)


def poster_html(rows, base, date, meeting):
    picks = [p for p in rows if p["pick"]]
    content, counts = [], {}
    for state in SECTIONS:
        group = [p for p in rows if p["state"] == state]
        counts[state] = len(group)
        if group:
            content.append(panel(state, group, base))
    if not rows:
        content.append('<p>' + pair("当前范围内没有 PR。", "No matching pull requests.") + '</p>')
    template = Template((HERE / "pr-digest.html").read_text(encoding="utf-8"))
    html = template.substitute(date=date, base=base, sections="\n".join(content),
                               meeting=escape(meeting), picks=len(picks), total=len(rows),
                               mode="picks" if picks else "all", **counts)
    return html


def load_translations(path):
    """A release can supply plain text only. Match the exact source title before use."""
    if not path:
        return {}
    entries = json.loads(path.read_text(encoding="utf-8-sig"))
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


def render(data, copy, out, meeting="", *, poster=False, saved=None, updates=None):
    repo = repository_name(data["repository"])
    base = "https://github.com/" + repo
    data = public_snapshot(data)
    titles = {str(p["number"]): p["title"] for p in data["pulls"]}
    translated = {k: v for k, v in (saved or {}).items() if public_translation(v)}
    for key, item in (updates or {}).items():
        if titles.get(key) == item["title"] and public_translation(item):
            translated[key] = item
        else:
            print(f"Skipping unpublishable, absent or retitled PR #{key}")
    copy = copy.copy()
    for key, item in translated.items():
        if titles.get(key) == item["title"]:
            previous = copy.get(key, {})
            if previous.get("title") != item["title"]:
                previous = {}
            copy[key] = {**previous, **item}
    rows, pending = prepare(data, copy)
    start, end = window_start(data), instant(data["as_of"])
    # Keep Markdown byte-stable on a second sync of the same day and data.
    date = f"{start:%Y.%m.%d} — {end:%Y.%m.%d} (UTC+8)"
    out.mkdir(parents=True, exist_ok=True)
    for language, filename in EDITIONS.items():
        body = markdown(rows, base, date, meeting, language)
        (out / filename).write_text(body, encoding="utf-8")
    if poster:
        stamp = f"{start:%Y.%m.%d %H:%M} — {end:%Y.%m.%d %H:%M} (UTC+8)"
        (out / "index.html").write_text(poster_html(rows, base, stamp, meeting), encoding="utf-8")
    for name, obj in (("pending.json", pending), ("pulls.json", data), ("translations.json", translated)):
        (out / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"{len(rows)} PRs, {len(rows) - len(pending)} bilingual, {len(pending)} pending, poster={poster}")


EDITIONS = {"both": "pr-digest.md", "en": "pr-digest.en.md", "zh-CN": "pr-digest.zh-CN.md"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", default=os.environ.get("GITHUB_REPOSITORY", PROJECT))
    parser.add_argument("--days", type=int, help="Calendar days including today (default 7)")
    parser.add_argument("--input", type=Path, help="Replay a saved pulls.json offline")
    parser.add_argument("--copy", type=Path, help="Additional reviewed entries keyed by PR number")
    parser.add_argument("--meeting", default="", help="Optional bilingual meeting time and venue")
    parser.add_argument("--out", type=Path, default=Path("out/pr-digest"))
    parser.add_argument("--saved", type=Path, help="Translations from the previous publication")
    parser.add_argument("--expect-merged", type=int, help="Require this merge to appear before publishing")
    parser.add_argument("--poster", action="store_true", help="Render this snapshot as a poster too")
    parser.add_argument("--weekly", action="store_true", help="Use the latest Friday 17:30 UTC+8 interval")
    args = parser.parse_args()
    if args.weekly and (args.input or args.days not in (None, 7)):
        parser.error("--weekly fetches its own seven-day interval")
    if args.input:
        data = json.loads(args.input.read_text(encoding="utf-8"))
        if args.days is not None and args.days > data["days"]:
            parser.error("A saved snapshot cannot supply a longer reporting window")
        if args.days is not None:
            data["days"] = args.days
    else:
        data = fetch_snapshot(repository_name(args.repository), args.days if args.days is not None else 7,
                              args.weekly, args.expect_merged)
    copy = {}
    if data["repository"].lower() == PROJECT:
        copy = json.loads((HERE / "pr-digest-copy.json").read_text(encoding="utf-8"))
    if args.copy and args.copy.resolve() == (args.out / "pending.json").resolve():
        parser.error("Save reviewed copy under a new name so pending.json can be regenerated")
    render(data, copy, args.out, args.meeting, poster=args.poster,
           saved=load_translations(args.saved), updates=load_translations(args.copy))


if __name__ == "__main__":
    main()
