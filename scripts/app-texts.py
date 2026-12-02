#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Write the texts the server renders for every version of an app (engine/tools/server/inferssd/app-texts.json).

Usage: scripts/app-texts.py --macos REQUEST.json... --windows REQUEST.json... [--out FILE]

Each REQUEST.json is a request an app sent, as the server received it: {"headers": {...}, "body": {...}}. Give the
requests the published prefix caches were made from, the version of each app named in APPS below, on the system
named by the option. The User-Agent header says which app sent a request.

For each app, the table holds the descriptions of the app's own tools and of their parameters, the entries of the
JavaScript API the ChatGPT desktop app's tool exec lists, and the descriptions of the app's own skills, keyed by
name. The server gives a request of a version in the app's range those texts in place of the ones it sent
(tools/server/inferssd/app-versions.h). A text that is the same on both systems is a string, one that differs an
object with a text per system; an app without a request from one system has texts of the other only.

Before a version goes into an app's range, compare its requests with the version the texts come from: it must
describe the same features, as the model acts on what the texts say. Texts that differ from one computer or account
to the next are left out (EXCLUDED, texts that name a path of the computer and those that list the models
of the user's account), and so are the tools of MCP servers that another app adds (APPS' foreign).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "engine/tools/server/inferssd/app-texts.json"

# The apps: the User-Agent pattern whose first group is the version, the range of versions the texts are for, the
# version the requests given must come from, the kind of skill list, and the namespaces or MCP servers of other apps.
APPS = [
    {
        "name": "codex",
        "user_agent": r"^codex-tui/(\d+\.\d+\.\d+) ",
        "versions": ["0.160.0", "0.172.0"],
        "from": "0.172.0",
        "skills": "codex",
        # the ChatGPT desktop app adds these to Codex's configuration, at the app's version
        "foreign": ["mcp__node_repl", "mcp__cua_repl"],
    },
    {
        "name": "chatgpt-desktop",
        "user_agent": r"^Codex Desktop/\S+ \(.*\(Codex Desktop; (\d+\.\d+\.\d+)\)$",
        "versions": ["26.1120.41243", "26.1120.50957"],
        "from": "26.1120.50957",
        "skills": "codex",
        "foreign": [],
    },
    {
        "name": "claude-code",
        "user_agent": r"^claude-cli/(\d+\.\d+\.\d+) \(external, cli\)",
        "versions": ["2.1.328", "2.1.332"],
        "from": "2.1.332",
        "skills": "claude",
        "foreign": [],
    },
    {
        "name": "claude-desktop-code",
        "user_agent": r"^claude-cli/(\d+\.\d+\.\d+) \(external, claude-desktop-3p,",
        "versions": ["2.1.330", "2.1.331"],
        "from": "2.1.330",
        "skills": "claude",
        "foreign": [],
    },
    {
        "name": "claude-cowork",
        "user_agent": r"^claude-cli/(\d+\.\d+\.\d+) \(external, local-agent,",
        "versions": ["2.1.326", "2.1.331"],
        "from": "2.1.330",
        "skills": None,
        "foreign": [],
    },
]

# Texts that differ from one computer to the next: handoff_thread lists the hosts the ChatGPT desktop app knows there.
EXCLUDED = ["mcp__codex_app::handoff_thread", "### `mcp__codex_app__handoff_thread`"]

# Claude Code's own skills (tools/server/inferssd/app-versions.cpp, server_claude_code_skill_app_has)
CLAUDE_SKILLS = ["dataviz", "update-config", "keybindings-help", "code-review", "simplify", "fewer-permission-prompts",
                 "loop", "claude-api", "workflow-authoring", "run", "plugin-authoring", "init", "security-review"]

# The headings that start an entry of exec's JavaScript API: a tool set ("## clock") or a tool ("### `name`").
EXEC_HEADING = re.compile(r"(?m)^(?:## [A-Za-z0-9_.-]+|### `[^`\n]+`)$")


def fail(message: str) -> None:
    sys.exit("app-texts: " + message)


def pointer_token(key: str) -> str:
    return key.replace("~", "~0").replace("/", "~1")


def descriptions(schema, path: str = "") -> dict[str, str]:
    """The description strings of a JSON schema, by JSON pointer."""
    out: dict[str, str] = {}
    if isinstance(schema, dict):
        for key, value in schema.items():
            at = path + "/" + pointer_token(key)
            if key == "description" and isinstance(value, str):
                out[at] = value
            else:
                out.update(descriptions(value, at))
    elif isinstance(schema, list):
        for i, value in enumerate(schema):
            out.update(descriptions(value, path + "/" + str(i)))
    return out


def exec_entries(description: str) -> dict[str, str]:
    """exec's description in entries: "" for the text before the first heading, then each heading's, without the
    blank lines that end it."""
    starts = [0] + [m.start() for m in EXEC_HEADING.finditer(description)] + [len(description)]
    entries: dict[str, str] = {}
    for begin, end in zip(starts, starts[1:]):
        if begin == end and begin == 0:
            continue
        text = description[begin:end].rstrip("\n")
        key = "" if begin == 0 else text.split("\n", 1)[0]
        if key in entries:
            fail(f"exec lists {key} twice")
        entries[key] = text
    return entries


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for v in value:
            yield from strings(v)
    elif isinstance(value, dict):
        for v in value.values():
            yield from strings(v)


def codex_skills(body) -> dict[str, str]:
    """The skills of Codex's system skill root (skills/.system) that a skills_instructions part lists."""
    for text in strings(body.get("input", [])):
        if "<skills_instructions>" not in text:
            continue
        roots_at = text.find("### Skill roots\n")
        skills_at = text.find("### Available skills\n", roots_at)
        end = text.find("</skills_instructions>", skills_at)
        if roots_at < 0 or skills_at < 0 or end < 0:
            fail("a skills_instructions part without its lists")
        system = set()
        for line in text[roots_at:skills_at].splitlines()[1:]:
            m = re.match(r"- `(r\d+)` = `(.*)`$", line)
            if m and m.group(2).replace("\\", "/").endswith("/skills/.system"):
                system.add(m.group(1))
        skills = {}
        for line in text[skills_at:end].splitlines()[1:]:
            m = re.match(r"- ([^:]+): (.*) \(file: (r\d+)/[^)]*\)$", line)
            if m and m.group(3) in system:
                skills[m.group(1)] = m.group(2)
        return skills
    return {}


def claude_skills(body) -> dict[str, str]:
    """The skills of Claude Code's own and of the Claude desktop app's plugin that its environment lists."""
    lead = "The following skills are available for use with the Skill tool:\n\n"
    for text in strings(body.get("messages", [])):
        at = text.find(lead)
        if at < 0:
            continue
        start = at + len(lead)
        stop = min(i for i in (text.find("\n\n", start), text.find("\n</system-reminder>", start), len(text)) if i >= 0)
        skills: dict[str, list[str]] = {}
        name = None
        for line in text[start:stop].split("\n"):
            m = re.match(r"- (.+?): (.*)$", line, re.S)
            if m:
                name = m.group(1)
                own = name in CLAUDE_SKILLS or name.startswith("anthropic-skills:")
                if own:
                    skills[name] = [m.group(2)]
                else:
                    name = None
            elif name is not None:
                skills[name].append(line)
        return {k: "\n".join(v) for k, v in skills.items()}
    return {}


def tool_texts(body, app) -> dict[str, dict]:
    """The texts of a request's tools: by name ("namespace::name" in a namespace, "namespace::" for the namespace
    itself), the description and the parameters' descriptions, or exec's entries."""
    out: dict[str, dict] = {}

    def add(key: str, tool: dict, schema_key: str) -> None:
        if key in EXCLUDED or any(key.startswith(f + "__") for f in app["foreign"]):
            return
        texts: dict = {}
        if tool.get("type") == "custom" and tool.get("name") == "exec":
            texts["entries"] = {k: v for k, v in exec_entries(tool.get("description", "")).items() if k not in EXCLUDED}
        elif isinstance(tool.get("description"), str):
            texts["description"] = tool["description"]
        params = descriptions(tool.get(schema_key) or {})
        if params:
            texts["parameters"] = params
        if texts:
            out[key] = texts

    if "messages" in body and "input" not in body:
        for tool in body.get("tools", []) or []:
            if isinstance(tool, dict) and isinstance(tool.get("name"), str):
                add(tool["name"], tool, "input_schema")
        return out
    tools = list(body.get("tools", []) or [])
    if isinstance(body.get("input"), list):
        for item in body["input"]:
            if isinstance(item, dict) and item.get("type") == "additional_tools" and "content" not in item:
                tools += item.get("tools", [])
    for tool in tools:
        if not isinstance(tool, dict) or not isinstance(tool.get("name"), str):
            continue
        if tool.get("type") == "namespace":
            ns = tool["name"]
            if ns in app["foreign"]:
                continue
            if isinstance(tool.get("description"), str):
                out.setdefault(ns + "::", {"description": tool["description"]})
            for sub in tool.get("tools", []):
                if isinstance(sub, dict) and isinstance(sub.get("name"), str):
                    add(ns + "::" + sub["name"], sub, "parameters")
        else:
            add(tool["name"], tool, "parameters")
    return out


# A path of the computer's: a text with one names the user's folders, which the server maps (identifiers.h).
PATH = re.compile(r"(?:^|[\s`'\"(=])(?:/Users/|/home/|/var/folders/|[A-Za-z]:[\\/])")
# The models of the user's account, which the tools that start an agent list.
MODELS = "Available model overrides"


def merge(into: dict, key: tuple, value: str, where: str, left_out: set) -> None:
    if PATH.search(value):
        left_out.add((where, key, "names a path of the computer"))
        return
    if MODELS in value:
        left_out.add((where, key, "lists the models of the user's account"))
        return
    if key in into and into[key] != value:
        fail(f"{where}: two requests of one system describe {key} differently")
    into[key] = value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--macos", nargs="*", default=[], action="extend")
    parser.add_argument("--windows", nargs="*", default=[], action="extend")
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()

    # per app and system: flat texts keyed by a path ("tools", name, "description" | "parameters", pointer | ...)
    flat: dict[str, dict[str, dict[tuple, str]]] = {app["name"]: {"macos": {}, "windows": {}} for app in APPS}
    left_out: set = set()
    for system in ("macos", "windows"):
        for path in getattr(args, system):
            request = json.loads(Path(path).read_text(encoding="utf-8"))
            headers = {k.lower(): v for k, v in request.get("headers", {}).items()}
            agent = headers.get("user-agent", "")
            app = next((a for a in APPS if re.match(a["user_agent"], agent)), None)
            if app is None:
                fail(f"{path}: no app sends the User-Agent {agent!r}")
            version = re.match(app["user_agent"], agent).group(1)
            if version != app["from"]:
                fail(f"{path}: {app['name']} {version}, the texts come from {app['from']}")
            body = request["body"]
            texts = flat[app["name"]][system]
            where = f"{app['name']} on {system}"
            for name, t in tool_texts(body, app).items():
                if "description" in t:
                    merge(texts, ("tools", name, "description"), t["description"], where, left_out)
                for pointer, text in t.get("parameters", {}).items():
                    merge(texts, ("tools", name, "parameters", pointer), text, where, left_out)
                for entry, text in t.get("entries", {}).items():
                    merge(texts, ("tools", name, "entries", entry), text, where, left_out)
            skills = codex_skills(body) if app["skills"] == "codex" else claude_skills(body) if app["skills"] else {}
            for name, text in skills.items():
                merge(texts, ("skills", name), text, where, left_out)

    table = {"apps": []}
    for app in APPS:
        systems = flat[app["name"]]
        if not systems["macos"] and not systems["windows"]:
            continue
        entry = {"name": app["name"], "user_agent": app["user_agent"], "versions": app["versions"], "from": app["from"],
                 "tools": {}, "skills": {}}
        for key in sorted(set(systems["macos"]) | set(systems["windows"])):
            mac, win = systems["macos"].get(key), systems["windows"].get(key)
            value = mac if mac == win else {k: v for k, v in (("macos", mac), ("windows", win)) if v is not None}
            node = entry
            for part in key[:-1]:
                node = node.setdefault(part, {})
            node[key[-1]] = value
        table["apps"].append(entry)

    out = json.dumps(table, ensure_ascii=False, indent=1) + "\n"
    for where, key, why in sorted(left_out):
        print(f"app-texts: {where}: {'/'.join(key)} {why}, left out")
    Path(args.out).write_text(out, encoding="utf-8", newline="\n")
    print(f"app-texts: {args.out}, {len(out.encode())} bytes")


if __name__ == "__main__":
    main()
