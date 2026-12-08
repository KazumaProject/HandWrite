"""SVG/HTML stroke visualizer for auditing extracted & synthesized handwriting strokes."""

from __future__ import annotations

import html
import json
from pathlib import Path

STROKE_COLORS = [
    "#e63946",
    "#2a9d8f",
    "#264653",
    "#e9c46a",
    "#f4a261",
    "#457b9d",
    "#8338ec",
    "#ff006e",
    "#3a86ff",
    "#06d6a0",
]


def render_char_svg(
    strokes: list[list[list[float]]],
    size: int = 96,
    show_start_dots: bool = True,
) -> str:
    """Render a list of [0,1]x[0,1] strokes as an inline SVG with stroke-order colors."""
    pad = 8.0
    scale = size - 2.0 * pad
    parts = [
        f'<svg width="{size}" height="{size}" viewBox="0 0 {size} {size}" '
        f'xmlns="http://www.w3.org/2000/svg">',
        f'<rect x="1" y="1" width="{size-2}" height="{size-2}" rx="6" '
        f'fill="#ffffff" stroke="#e2e8f0"/>',
        f'<line x1="{size/2:.1f}" y1="4" x2="{size/2:.1f}" y2="{size-4}" '
        f'stroke="#f1f5f9" stroke-dasharray="3,3"/>',
        f'<line x1="4" y1="{size/2:.1f}" x2="{size-4}" y2="{size/2:.1f}" '
        f'stroke="#f1f5f9" stroke-dasharray="3,3"/>',
    ]
    for idx, stroke in enumerate(strokes):
        if not stroke:
            continue
        color = STROKE_COLORS[idx % len(STROKE_COLORS)]
        pts_str = " ".join(f"{pad + x * scale:.1f},{pad + y * scale:.1f}" for x, y in stroke)
        parts.append(
            f'<polyline points="{pts_str}" fill="none" stroke="{color}" '
            f'stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>'
        )
        if show_start_dots:
            sx = pad + stroke[0][0] * scale
            sy = pad + stroke[0][1] * scale
            parts.append(f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="2.6" fill="{color}"/>')
    parts.append("</svg>")
    return "".join(parts)


def build_gallery_html(
    strokes_json_path: str | Path,
    sample_chars: list[str],
    output_html: str | Path,
    title: str = "Sumire HandWrite — KAGE Stroke Audit Gallery",
) -> None:
    data = json.loads(Path(strokes_json_path).read_text(encoding="utf-8"))
    chars_map = data["chars"]
    cards: list[str] = []
    for ch in sample_chars:
        entry = chars_map.get(ch)
        if not entry:
            continue
        svg = render_char_svg(entry["strokes"])
        meta = f"{entry.get('glyph', '')} · {len(entry['strokes'])}画"
        cards.append(
            '<div class="card">'
            f"{svg}"
            f'<div class="label">{html.escape(ch)}</div>'
            f'<div class="meta">{html.escape(meta)}</div>'
            "</div>"
        )

    doc = f"""<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8"/>
<title>{html.escape(title)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, sans-serif; background: #f8fafc; margin: 24px; color: #0f172a; }}
  h1 {{ font-size: 20px; margin-bottom: 12px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(116px, 1fr)); gap: 12px; }}
  .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 8px; text-align: center; }}
  .label {{ font-size: 18px; font-weight: 600; margin-top: 4px; }}
  .meta {{ font-size: 11px; color: #64748b; }}
</style>
</head>
<body>
<h1>{html.escape(title)} ({len(cards)} chars)</h1>
<div class="grid">
{''.join(cards)}
</div>
</body>
</html>
"""
    out = Path(output_html)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc, encoding="utf-8")
