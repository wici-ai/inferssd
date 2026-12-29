#!/usr/bin/env python3
"""Draw the images of README.md and docs/README.zh-CN.md into docs/assets/readme.

The model charts come from the GGUF download lists in the two files: edit the lists, keep them
largest first, and run this script without arguments. A new model family also needs an icon in
docs/assets/icons and an entry in ICONS. SYSTEMS supplies the platform labels in the
requirements table. LINKS generates the older link labels in docs/assets/readme/links.
Edit the badges, download buttons and diagram directly in docs/assets/readme/overview.
"""

import re
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[2]
ICON_DIR = ROOT / "docs/assets/icons"
OUT = ROOT / "docs/assets/readme"

# README, chart file prefix, legend
READMES = [
    ("README.md", "models/chart", ("Parameters", "Active per token")),
    ("docs/README.zh-CN.md", "models/chart-zh-CN", ("标称参数量", "每个词元激活的参数")),
]

# The icon of each model's publisher, by the letters its name starts with
ICONS = {
    "DeepSeek": "deepseek",
    "Ergo": "amazon",
    "GLM": "zai",
    "Gemma": "google",
    "Hy": "tencent",
    "Inkling": "thinkingmachines",
    "Muse": "meta",
    "NemoChonk": "mistral",
    "Qwen": "qwen",
}

# Icons with a name in 16px, like the README's own text, and the width of each name. The images
# fix the widths, so a name fits in whichever font the reader has. One image for the icon and the
# name keeps a line break from separating them.
LINKS = [  # file, icon, text
    ("links/download", "download", "Download app", 109),
    ("links/download-zh-CN", "download", "下载应用", 64),
    ("links/website", "home", "Website", 61),
    ("links/website-zh-CN", "home", "官网", 32),
    ("links/blog", "book", "Blog", 36),
    ("links/blog-zh-CN", "book", "博客", 32),
    ("links/discord", "discord", "Discord", 60),
    ("links/slack", "slack", "Slack", 42),
    ("links/license", "law", "Apache-2.0", 85),
    ("links/language", "globe", "简体中文", 64),
    ("links/language-zh-CN", "globe", "English", 58),
]
SYSTEMS = [  # file, icon, name
    ("systems/macos", "apple", "macOS", 53),
    ("systems/windows", "windows", "Windows", 65),
    ("systems/linux", "linux", "Linux", 38),
    ("systems/freebsd", "freebsd", "FreeBSD", 66),
]
PAD = 6  # on each side of a link; with the space between images, links are 16px apart

# GitHub's text, muted text and accent colors for each theme; the bar is a tint of the accent.
THEMES = {
    "light": {"text": "#1f2328", "muted": "#59636e", "total": "#c8dcf5", "active": "#0969da"},
    "dark": {"text": "#f0f6fc", "muted": "#9198a1", "total": "#30415a", "active": "#4493f8"},
}

# - **Name** (1.1T, 55B active): links; the Chinese list uses full-width punctuation.
ENTRY = re.compile(r"^- \*\*(.+?)\*\* ?[(（]([\d.]+[BT])(?:[,，] ?([^)）]+))?[)）]", re.M)

# The chart is as wide as GitHub's README column.
WIDTH, NAME, LEFT, BAR, ROW, TOP = 838, 28, 240, 454, 30, 44
FONTS = "-apple-system, BlinkMacSystemFont, Segoe UI, Noto Sans, Helvetica, Arial, sans-serif"


def billions(count: str) -> float:
    """The last parameter count in the text, so a range counts as its upper end."""
    value, unit = re.findall(r"([\d.]+)([BT])", count)[-1]
    return float(value) * (1000 if unit == "T" else 1)


def models(readme: str) -> list[tuple[str, str, str]]:
    """(name, total, active) per bar; dated releases of one model share a bar."""
    entries = ENTRY.findall(readme)
    return list(dict.fromkeys((re.sub(r"-\d{4}$", "", name), *counts) for name, *counts in entries))


def symbol(icon: str) -> str:
    svg = (ICON_DIR / f"{icon}.svg").read_text(encoding="utf-8").strip()
    return svg.replace("<svg", f'<symbol id="{icon}"', 1).replace("</svg>", "</symbol>")


def rect(x: float, y: float, width: float, height: float, fill: str) -> str:
    return f'<rect x="{x}" y="{y}" width="{width:.1f}" height="{height}" rx="2" fill="{fill}"/>'


def text(x: float, y: float, fill: str, content: str) -> str:
    return f'<text x="{x:.1f}" y="{y}" fill="{fill}">{content}</text>'


def chart(rows: list[tuple[str, str, str]], legend: tuple[str, str], color: dict[str, str]) -> str:
    scale = BAR / max(billions(total) for _, total, _ in rows)
    height = TOP + ROW * len(rows)
    icons = [ICONS[re.match("[A-Za-z]+", name)[0]] for name, _, _ in rows]
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}"'
        f' viewBox="0 0 {WIDTH} {height}" font-size="16" font-family="{FONTS}"'
        f' fill="{color["text"]}" color="{color["text"]}">',
        *(symbol(icon) for icon in dict.fromkeys(icons)),
    ]
    for x, label, key in ((LEFT, legend[0], "total"), (LEFT + 166, legend[1], "active")):
        out.append(rect(x, 10, 12, 12, color[key]))
        out.append(text(x + 18, 21.6, color["muted"], escape(label)))
    for i, (name, total, active) in enumerate(rows):
        y = TOP + i * ROW
        width = billions(total) * scale
        label = total
        out.append(f'<use href="#{icons[i]}" y="{y + 1}" width="18" height="18"/>')
        out.append(text(NAME, y + 16, color["text"], escape(name)))
        out.append(rect(LEFT, y + 2, width, 17, color["total"]))
        if active:
            out.append(rect(LEFT, y + 2, billions(active) * scale, 17, color["active"]))
            label += f'<tspan fill="{color["muted"]}"> · {escape(active)}</tspan>'
        out.append(text(LEFT + width + 8, y + 16, color["text"], label))
    return "\n".join([*out, "</svg>", ""])


def label(icon: str, name: str, length: int, pad: int, weight: int, tint: str, ink: str) -> str:
    """An icon and a name. align="absmiddle" puts the baseline of the name on that of the text."""
    width = pad + 21 + length + pad
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="20"'
        f' viewBox="0 0 {width} 20" font-size="16" font-family="{FONTS}"'
        f' fill="{tint}" color="{tint}">',
        symbol(icon),
        f'<use href="#{icon}" x="{pad}" y="0.5" width="16" height="16"/>',
        f'<text x="{pad + 21}" y="14.2" fill="{ink}" font-weight="{weight}" textLength="{length}"'
        f' lengthAdjust="spacingAndGlyphs">{name}</text>',
        "</svg>",
        "",
    ]
    return "\n".join(out)


def main() -> None:
    for theme, color in THEMES.items():
        images = {}
        for file, icon, name, length in LINKS:
            images[file] = label(icon, name, length, PAD, 600, color["active"], color["active"])
        for file, icon, name, length in SYSTEMS:
            images[file] = label(icon, name, length, 0, 400, color["muted"], color["text"])
        for file, image in images.items():
            (OUT / f"{file}-{theme}.svg").write_bytes(image.encode())
    for readme, prefix, legend in READMES:
        rows = models((ROOT / readme).read_text(encoding="utf-8"))
        for theme, color in THEMES.items():
            path = OUT / f"{prefix}-{theme}.svg"
            path.write_bytes(chart(rows, legend, color).encode())
            print(f"{path.relative_to(ROOT)}: {len(rows)} models")


if __name__ == "__main__":
    main()
