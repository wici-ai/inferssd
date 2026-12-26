#!/usr/bin/env python3
"""Draw the images of README.md and docs/README.zh-CN.md into docs/assets/readme.

The model charts come from the GGUF download lists in the two files: edit the lists, keep them
largest first, and run this script without arguments. A new model family also needs an icon in
docs/assets/icons and an entry in ICONS. The link buttons and platform labels come from LABELS.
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

# file, icon, style, label and note, each text with its width at 13px. The widths are fixed in the
# image, so a label fits its button in whichever font the reader has.
LABELS = [
    ("download", "download", "primary", ("Download app", 89), None),
    ("download-zh-CN", "download", "primary", ("下载应用", 52), None),
    ("website", "globe", "button", ("Website", 50), None),
    ("website-zh-CN", "globe", "button", ("官网", 26), None),
    ("blog", "rss", "button", ("Blog", 29), None),
    ("blog-zh-CN", "rss", "button", ("博客", 26), None),
    ("discord", "discord", "button", ("Discord", 48), None),
    ("slack", "slack", "button", ("Slack", 34), None),
    ("macos", "apple", "plain", ("macOS", 45), ("Metal", 32)),
    ("windows", "windows", "plain", ("Windows 10/11", 92), ("CUDA · Vulkan", 87)),
    ("linux", "linux", "plain", ("Linux", 35), ("CUDA · ROCm · Vulkan", 138)),
    ("freebsd", "freebsd", "plain", ("FreeBSD", 55), ("Vulkan", 39)),
]

# GitHub's text, accent and button colors for each theme; the bar is a tint of the accent.
THEMES = {
    "light": {
        "text": "#1f2328",
        "muted": "#59636e",
        "total": "#c8dcf5",
        "active": "#0969da",
        "button": "#f6f8fa",
        "border": "#d1d9e0",
        "primary": "#0969da",
    },
    "dark": {
        "text": "#e6edf3",
        "muted": "#9198a1",
        "total": "#30415a",
        "active": "#4493f8",
        "button": "#212830",
        "border": "#3d444d",
        "primary": "#1f6feb",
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


def label(icon: str, style: str, name: tuple, note: "tuple | None", color: dict[str, str]) -> str:
    """An icon and its text, in a button when it is a link."""
    pad, height = (0, 22) if style == "plain" else (12, 32)
    ink = "#ffffff" if style == "primary" else color["text"]
    middle = height / 2
    width = pad + 16 + 7 + name[1] + (6 + note[1] if note else 0) + pad
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"'
        f' viewBox="0 0 {width} {height}" font-size="13" font-family="{FONTS}"'
        f' fill="{ink}" color="{ink}">',
        symbol(icon),
    ]
    if style != "plain":
        border = color["primary" if style == "primary" else "border"]
        out.append(
            f'<rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="6"'
            f' fill="{color[style]}" stroke="{border}"/>'
        )
    out.append(f'<use href="#{icon}" x="{pad}" y="{middle - 8}" width="16" height="16"/>')
    fit = ' textLength="{}" lengthAdjust="spacingAndGlyphs"'
    x, y = pad + 23, middle + 4.5
    out.append(text(x, y, ink, name[0], fit.format(name[1]) + ' font-weight="600"'))
    if note:
        out.append(text(x + name[1] + 6, y, color["muted"], note[0], fit.format(note[1])))
    return "\n".join([*out, "</svg>", ""])


def main() -> None:
    for file, icon, style, name, note in LABELS:
        for theme, color in THEMES.items():
            (OUT / f"{file}-{theme}.svg").write_bytes(
                label(icon, style, name, note, color).encode()
            )
    for readme, prefix, legend in READMES:
        rows = models((ROOT / readme).read_text(encoding="utf-8"))
        for theme, color in THEMES.items():
            path = OUT / f"{prefix}-{theme}.svg"
            path.write_bytes(chart(rows, legend, color).encode())
            print(f"{path.relative_to(ROOT)}: {len(rows)} models")


if __name__ == "__main__":
    main()
