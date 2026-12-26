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

# The two rows under the logo, each text with its width. The images fix the widths, so the rows look
# the same in whichever font the reader has.
LINKS = [  # file, icon, text at 14px
    ("link-download", "download", "Download app", 96),
    ("link-download-zh-CN", "download", "下载应用", 56),
    ("link-website", "home", "Website", 53),
    ("link-website-zh-CN", "home", "官网", 28),
    ("link-blog", "book", "Blog", 31),
    ("link-blog-zh-CN", "book", "博客", 28),
    ("link-discord", "discord", "Discord", 52),
    ("link-slack", "slack", "Slack", 37),
    ("link-license", "law", "Apache-2.0", 75),
    ("link-language", "globe", "简体中文", 56),
    ("link-language-zh-CN", "globe", "English", 51),
]
PLATFORMS = [  # file, icon, name and backends at 13px
    ("platform-macos", "apple", ("macOS", 45), ("Metal", 32)),
    ("platform-windows", "windows", ("Windows", 57), ("CUDA · Vulkan", 87)),
    ("platform-linux", "linux", ("Linux", 35), ("CUDA · ROCm · Vulkan", 138)),
    ("platform-freebsd", "freebsd", ("FreeBSD", 55), ("Vulkan", 39)),
]
PAD = 6  # on each side of a link; with the space between images, links are 16px apart

# GitHub's text, muted text and accent colors for each theme; the bar is a tint of the accent.
THEMES = {
    "light": {
        "text": "#1f2328",
        "muted": "#59636e",
        "total": "#c8dcf5",
        "active": "#0969da",
        "line": "#d1d9e0",
    },
    "dark": {
        "text": "#e6edf3",
        "muted": "#9198a1",
        "total": "#30415a",
        "active": "#4493f8",
        "line": "#3d444d",
    },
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


def fit(length: int) -> str:
    return f' textLength="{length}" lengthAdjust="spacingAndGlyphs"'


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


def strip(width: int, body: list[str], color: str) -> str:
    """One image of the two rows under the logo."""
    head = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="24"'
        f' viewBox="0 0 {width} 24" font-family="{FONTS}" fill="{color}" color="{color}">'
    )
    return "\n".join([head, *body, "</svg>", ""])


def link(icon: str, name: str, length: int, color: dict[str, str]) -> str:
    accent = color["active"]
    body = [
        symbol(icon),
        f'<use href="#{icon}" x="{PAD}" y="4" width="16" height="16"/>',
        text(PAD + 22, 17, accent, name, f'{fit(length)} font-size="14" font-weight="600"'),
    ]
    return strip(PAD + 22 + length + PAD, body, accent)


def platform(
    icon: str, name: tuple, backends: tuple, first: bool, last: bool, color: dict[str, str]
) -> str:
    """A platform and its backends, with a line after it unless it is the last."""
    left = 0 if first else 8
    x = left + 22
    end = x + name[1] + 7 + backends[1]
    bold = f'{fit(name[1])} font-size="13" font-weight="600"'
    body = [
        symbol(icon),
        f'<use href="#{icon}" x="{left}" y="4" width="16" height="16"/>',
        text(x, 16.5, color["text"], name[0], bold),
        text(
            end - backends[1],
            16.5,
            color["muted"],
            backends[0],
            f'{fit(backends[1])} font-size="13"',
        ),
    ]
    if not last:
        body.append(f'<rect x="{end + 12}" y="5" width="1" height="14" fill="{color["line"]}"/>')
    return strip(end if last else end + 13, body, color["muted"])


def main() -> None:
    for theme, color in THEMES.items():
        images = {file: link(icon, name, length, color) for file, icon, name, length in LINKS}
        for i, (file, icon, name, backends) in enumerate(PLATFORMS):
            last = i == len(PLATFORMS) - 1
            images[file] = platform(icon, name, backends, i == 0, last, color)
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
