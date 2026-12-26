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
    ("download", "download", "Download app", 96),
    ("download-zh-CN", "download", "下载应用", 56),
    ("website", "home", "Website", 53),
    ("website-zh-CN", "home", "官网", 28),
    ("blog", "book", "Blog", 31),
    ("blog-zh-CN", "book", "博客", 28),
    ("discord", "discord", "Discord", 52),
    ("slack", "slack", "Slack", 37),
    ("license", "law", "Apache-2.0", 75),
    ("language", "globe", "简体中文", 56),
    ("language-zh-CN", "globe", "English", 51),
]
PLATFORMS = [  # file, icon, name at 13px, backends
    ("macos", "apple", "macOS", 45, ["Metal"]),
    ("windows", "windows", "Windows", 57, ["CUDA", "Vulkan"]),
    ("linux", "linux", "Linux", 35, ["CUDA", "ROCm", "Vulkan"]),
    ("freebsd", "freebsd", "FreeBSD", 55, ["Vulkan"]),
]
BACKENDS = {"CUDA": 31, "Metal": 27, "ROCm": 34, "Vulkan": 33}  # widths at 11px
PAD = 6  # on each side of an image; with the space between images, items are 16px apart

# GitHub's text, muted text and accent colors for each theme; the bar is a tint of the accent.
THEMES = {
    "light": {
        "text": "#1f2328",
        "muted": "#59636e",
        "total": "#c8dcf5",
        "active": "#0969da",
        "tag": "#eff1f3",
    },
    "dark": {
        "text": "#e6edf3",
        "muted": "#9198a1",
        "total": "#30415a",
        "active": "#4493f8",
        "tag": "#262c36",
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


def label(
    icon: str, name: str, length: int, size: int, ink: str, tint: str, tags: list, color: dict
) -> str:
    """An icon and a name, followed by a small tag for each backend."""
    x = PAD + 22
    out = [
        symbol(icon),
        f'<use href="#{icon}" x="{PAD}" y="4" width="16" height="16"/>',
        text(x, 12 + size * 0.35, ink, name, f'{fit(length)} font-size="{size}" font-weight="600"'),
    ]
    x += length + 3
    for tag in tags:
        out.append(
            f'<rect x="{x + 3}" y="3.5" width="{BACKENDS[tag] + 10}" height="17" rx="4"'
            f' fill="{color["tag"]}"/>'
        )
        out.append(text(x + 8, 16, color["muted"], tag, f'{fit(BACKENDS[tag])} font-size="11"'))
        x += BACKENDS[tag] + 13
    width = x - (0 if tags else 3) + PAD
    head = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="24"'
        f' viewBox="0 0 {width} 24" font-family="{FONTS}" fill="{tint}" color="{tint}">'
    )
    return "\n".join([head, *out, "</svg>", ""])


def main() -> None:
    for theme, color in THEMES.items():
        accent, ink, muted = color["active"], color["text"], color["muted"]
        images = {f: label(i, n, w, 14, accent, accent, [], color) for f, i, n, w in LINKS}
        for file, icon, name, length, tags in PLATFORMS:
            images[file] = label(icon, name, length, 13, ink, muted, tags, color)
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
