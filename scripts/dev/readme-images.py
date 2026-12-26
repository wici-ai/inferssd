#!/usr/bin/env python3
"""Draw the images of README.md and docs/README.zh-CN.md into docs/assets/readme.

The model charts come from the GGUF download lists in the two files: edit the lists, keep them
largest first, and run this script without arguments. A new model family also needs an icon in
docs/assets/icons and an entry in ICONS. The link and platform rows come from LINKS
and PLATFORMS.
"""

import re
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[2]
ICON_DIR = ROOT / "docs/assets/icons"
OUT = ROOT / "docs/assets/readme"

# README, chart file prefix, legend
READMES = [
    ("README.md", "models", ("Total parameters", "Active per token")),
    ("docs/README.zh-CN.md", "models-zh-CN", ("总参数量", "每个词元激活的参数")),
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

# The two rows under the logo: file, icon, text and note, each text with its width at 13px. The
# images fix the widths, so the rows look the same in whichever font the reader has.
LINKS = {
    "": [
        ("download", "download", ("Download app", 89)),
        ("website", "home", ("Website", 50)),
        ("blog", "book", ("Blog", 29)),
        ("discord", "discord", ("Discord", 48)),
        ("slack", "slack", ("Slack", 34)),
        ("license", "law", ("Apache-2.0", 69)),
        ("language", "globe", ("简体中文", 52)),
    ],
    "-zh-CN": [
        ("download", "download", ("下载应用", 52)),
        ("website", "home", ("官网", 26)),
        ("blog", "book", ("博客", 26)),
        ("discord", "discord", ("Discord", 48)),
        ("slack", "slack", ("Slack", 34)),
        ("license", "law", ("Apache-2.0", 69)),
        ("language", "globe", ("English", 47)),
    ],
}
PLATFORMS = [
    ("macos", "apple", ("macOS", 43), ("Metal", 32)),
    ("windows", "windows", ("Windows 10/11", 88), ("CUDA · Vulkan", 87)),
    ("linux", "linux", ("Linux", 31), ("CUDA · ROCm · Vulkan", 138)),
    ("freebsd", "freebsd", ("FreeBSD", 53), ("Vulkan", 39)),
]
ROW_WIDTH = 692  # of both rows, so that their ends line up
SPACE = 4  # between two images in the README's text

# GitHub's text, muted text and accent colors for each theme; the bar is a tint of the accent.
THEMES = {
    "light": {"text": "#1f2328", "muted": "#59636e", "total": "#c8dcf5", "active": "#0969da"},
    "dark": {"text": "#e6edf3", "muted": "#9198a1", "total": "#30415a", "active": "#4493f8"},
}

# - **Name** (1.1T, 55B active): links; the Chinese list uses full-width punctuation.
ENTRY = re.compile(r"^- \*\*(.+?)\*\* ?[(（]([\d.]+[BT])(?:[,，] ?([^)）]+))?[)）]", re.M)

# The chart is as wide as GitHub's README column.
WIDTH, NAME, LEFT, BAR, ROW, TOP = 838, 28, 216, 470, 28, 44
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


def text(x: float, y: float, fill: str, content: str, extra: str = "") -> str:
    return f'<text x="{x:.1f}" y="{y}" fill="{fill}"{extra}>{content}</text>'


def chart(rows: list[tuple[str, str, str]], legend: tuple[str, str], color: dict[str, str]) -> str:
    scale = BAR / max(billions(total) for _, total, _ in rows)
    height = TOP + ROW * len(rows)
    icons = [ICONS[re.match("[A-Za-z]+", name)[0]] for name, _, _ in rows]
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}"'
        f' viewBox="0 0 {WIDTH} {height}" font-size="14" font-family="{FONTS}"'
        f' fill="{color["text"]}" color="{color["text"]}">',
        *(symbol(icon) for icon in dict.fromkeys(icons)),
    ]
    for x, label, key in ((LEFT, legend[0], "total"), (LEFT + 142, legend[1], "active")):
        out.append(rect(x, 10, 12, 12, color[key]))
        out.append(text(x + 18, 21, color["muted"], escape(label), ' font-size="13"'))
    for i, (name, total, active) in enumerate(rows):
        y = TOP + i * ROW
        width = billions(total) * scale
        label = total
        out.append(f'<use href="#{icons[i]}" y="{y + 1}" width="18" height="18"/>')
        out.append(text(NAME, y + 15, color["text"], escape(name)))
        out.append(rect(LEFT, y + 2, width, 17, color["total"]))
        if active:
            out.append(rect(LEFT, y + 2, billions(active) * scale, 17, color["active"]))
            label += f'<tspan fill="{color["muted"]}"> · {escape(active)}</tspan>'
        out.append(text(LEFT + width + 8, y + 15, color["text"], label))
    return "\n".join([*out, "</svg>", ""])


def row(items: list, color: str, weight: int) -> dict[str, str]:
    """The image of each item, padded so that the row is ROW_WIDTH wide."""
    widths = [
        23 + sum(width for _, width in texts) + 6 * (len(texts) - 1) for _, _, *texts in items
    ]
    pad = ((ROW_WIDTH - sum(widths)) / (len(items) - 1) - SPACE) / 2
    images = {}
    for (file, icon, *texts), content in zip(items, widths):
        width = f"{content + 2 * pad:.1f}"
        out = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="22"'
            f' viewBox="0 0 {width} 22" font-size="13" font-family="{FONTS}"'
            f' font-weight="{weight}" fill="{color}" color="{color}">',
            symbol(icon),
            f'<use href="#{icon}" x="{pad:.1f}" y="3" width="16" height="16"/>',
        ]
        x = pad + 23
        for words, length in texts:
            fit = f' textLength="{length}" lengthAdjust="spacingAndGlyphs"'
            out.append(text(x, 15.5, color, words, fit))
            x += length + 6
        images[file] = "\n".join([*out, "</svg>", ""])
    return images


def main() -> None:
    for theme, color in THEMES.items():
        images = row(PLATFORMS, color["muted"], 400)
        for suffix, links in LINKS.items():
            for file, image in row(links, color["active"], 600).items():
                images[file + suffix] = image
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
