"""The length-accuracy chart in README.md, as one SVG per colour scheme.

    python -m experiments.plot_curve      # writes assets/curve-light.svg and assets/curve-dark.svg

Points are the full evaluations in IDEA.md: tokens saved and accuracy change against base. The
fine-tuning checkpoints E, E7 and E6 were scored merged against base from a local copy; E9 and
the RL checkpoints as LoRAs against the Hub-id base.
"""

from pathlib import Path

SFT = [("E", 50.8, -0.97), ("E7", 60.5, -2.10), ("E9", 63.2, -2.01), ("E6", 64.7, -5.59)]
RL = [("RL step 100 (submitted)", 73.3, -2.42), ("v3 step 75", 78.6, -3.50), ("v3 step 100", 80.4, -4.16)]
# label offsets in pixels (dx, dy, anchor), placed by eye after rendering
PLACE = {"E": (0, -14, "middle"), "E7": (-10, -10, "end"), "E9": (10, -10, "start"), "E6": (10, 4, "start"),
         "RL step 100 (submitted)": (0, -16, "middle"), "v3 step 75": (-10, 18, "end"), "v3 step 100": (10, 4, "start")}
# the validated reference palette (dataviz skill): slots 1 and 2, each stepped for its surface
THEMES = {
    "light": {"surface": "#fcfcfb", "text": "#0b0b0b", "muted": "#52514e", "grid": "#e4e3df", "zero": "#a8a7a2",
              "sft": "#2a78d6", "rl": "#eb6834"},
    "dark": {"surface": "#1a1a19", "text": "#f0efec", "muted": "#c3c2b7", "grid": "#33332f", "zero": "#6b6a64",
             "sft": "#3987e5", "rl": "#d95926"},
}
W, H = 760, 440
LEFT, RIGHT, TOP, BOTTOM = 64, 24, 72, 56
X0, X1, Y0, Y1 = 45, 85, -6, 1  # tokens saved (%), accuracy change (pt)


def sx(x):
    return LEFT + (x - X0) / (X1 - X0) * (W - LEFT - RIGHT)


def sy(y):
    return TOP + (Y1 - y) / (Y1 - Y0) * (H - TOP - BOTTOM)


def svg(t):
    font = 'font-family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif"'
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" {font} '
           f'role="img" aria-label="Tokens saved against accuracy change for each checkpoint">',
           f'<rect width="{W}" height="{H}" fill="{t["surface"]}"/>',
           f'<text x="{LEFT}" y="26" font-size="16" font-weight="600" fill="{t["text"]}">Shorter thinking for Qwen3-0.6B: '
           f'length against accuracy</text>',
           f'<text x="{LEFT}" y="46" font-size="12" fill="{t["muted"]}">Full evaluation, 2,759 questions × 8 samples; '
           f'each point is a checkpoint against the base model</text>']
    for x in range(50, 81, 10):  # recessive grid, then the zero line a little stronger
        out.append(f'<line x1="{sx(x):.1f}" x2="{sx(x):.1f}" y1="{TOP}" y2="{H - BOTTOM}" stroke="{t["grid"]}" stroke-width="1"/>')
        out.append(f'<text x="{sx(x):.1f}" y="{H - BOTTOM + 18}" font-size="12" fill="{t["muted"]}" text-anchor="middle">{x}%</text>')
    for y in range(-6, 1, 2):
        color = t["zero"] if y == 0 else t["grid"]
        out.append(f'<line x1="{LEFT}" x2="{W - RIGHT}" y1="{sy(y):.1f}" y2="{sy(y):.1f}" stroke="{color}" stroke-width="1"/>')
        out.append(f'<text x="{LEFT - 8}" y="{sy(y) + 4:.1f}" font-size="12" fill="{t["muted"]}" text-anchor="end">'
                   f'{str(y).replace("-", "−")}</text>')
    out.append(f'<text x="{(LEFT + W - RIGHT) / 2:.0f}" y="{H - 14}" font-size="12" fill="{t["muted"]}" text-anchor="middle">'
               f'Tokens saved against base (thinking included) →</text>')
    out.append(f'<text transform="translate(18 {(TOP + H - BOTTOM) / 2:.0f}) rotate(-90)" font-size="12" fill="{t["muted"]}" '
               f'text-anchor="middle">Accuracy change (pt)</text>')
    # legend: always present for two series; the labels name the points as well, so colour is never alone
    lx = W - RIGHT - 300
    for i, (name, key) in enumerate((("Fine-tuning (SFT)", "sft"), ("RL on top of E9", "rl"))):
        x = lx + i * 150
        out.append(f'<circle cx="{x}" cy="62" r="5" fill="{t[key]}"/>')
        out.append(f'<text x="{x + 10}" y="66" font-size="12" fill="{t["text"]}">{name}</text>')
    # how the RL checkpoints follow from E9: a muted dashed step, then the RL trajectory
    e9, rl0 = SFT[2], RL[0]
    out.append(f'<line x1="{sx(e9[1]):.1f}" y1="{sy(e9[2]):.1f}" x2="{sx(rl0[1]) - 10:.1f}" y2="{sy(rl0[2]):.1f}" '
               f'stroke="{t["muted"]}" stroke-width="1.5" stroke-dasharray="4 4"/>')
    out.append(f'<text x="{(sx(e9[1]) + sx(rl0[1])) / 2:.1f}" y="{(sy(e9[2]) + sy(rl0[2])) / 2 + 18:.1f}" font-size="11" '
               f'fill="{t["muted"]}" text-anchor="middle">+ 100 RL steps</text>')
    out.append('<polyline fill="none" stroke="{}" stroke-width="2" points="{}"/>'.format(
        t["rl"], " ".join(f"{sx(x):.1f},{sy(y):.1f}" for _, x, y in RL)))
    for points, key in ((SFT, "sft"), (RL, "rl")):
        for name, x, y in points:
            big = name.endswith("(submitted)")
            out.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="{8 if big else 6}" fill="{t[key]}" '
                       f'stroke="{t["surface"]}" stroke-width="2"/>')
            dx, dy, anchor = PLACE[name]
            weight = ' font-weight="600"' if big else ""
            out.append(f'<text x="{sx(x) + dx:.1f}" y="{sy(y) + dy:.1f}" font-size="12"{weight} fill="{t["text"] if big else t["muted"]}" '
                       f'text-anchor="{anchor}">{name}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main():
    Path("assets").mkdir(exist_ok=True)
    for name, theme in THEMES.items():
        Path(f"assets/curve-{name}.svg").write_text(svg(theme))
        print(f"wrote assets/curve-{name}.svg")


if __name__ == "__main__":
    main()
