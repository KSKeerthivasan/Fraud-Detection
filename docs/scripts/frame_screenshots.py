"""
docs/scripts/frame_screenshots.py
Local Shotcandy/KromaStudio-style browser window framer for README screenshots.
Wraps raw PNG screenshots inside a sleek obsidian macOS-style browser chrome
with traffic light dots, rounded corners, subtle hairline border, and drop shadow.
"""

from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "docs" / "raw"
OUT_DIR = ROOT / "docs" / "assets"


def frame_screenshot(
    src_path: Path,
    dst_path: Path,
    url_label: str = "127.0.0.1:5173",
    pad: int = 44,
    bar_h: int = 42,
    radius: int = 14,
):
    img = Image.open(src_path).convert("RGBA")

    # Resize gently if ultra-wide so README assets stay crisp & lightweight
    max_w = 1440
    if img.width > max_w:
        scale = max_w / img.width
        img = img.resize((max_w, int(img.height * scale)), Image.Resampling.LANCZOS)

    win_w = img.width
    win_h = img.height + bar_h
    canvas_w = win_w + pad * 2
    canvas_h = win_h + pad * 2

    # Dark obsidian radial-like gradient backdrop
    bg = Image.new("RGBA", (canvas_w, canvas_h), (9, 9, 11, 255))
    draw_bg = ImageDraw.Draw(bg)
    draw_bg.rectangle([0, 0, canvas_w, canvas_h], fill=(12, 12, 15, 255))

    # Subtle outer drop shadow behind window
    shadow_layer = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    shadow_draw = ImageDraw.Draw(shadow_layer)
    shadow_draw.rounded_rectangle(
        [pad, pad + 8, pad + win_w, pad + win_h + 8],
        radius=radius,
        fill=(0, 0, 0, 165),
    )
    shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(22))
    bg = Image.alpha_composite(bg, shadow_layer)

    # Rounded browser window frame
    win = Image.new("RGBA", (win_w, win_h), (17, 17, 19, 255))
    draw_win = ImageDraw.Draw(win)
    # Top chrome bar
    draw_win.rectangle([0, 0, win_w, bar_h], fill=(20, 20, 23, 255))
    draw_win.line([0, bar_h - 1, win_w, bar_h - 1], fill=(39, 39, 42, 255), width=1)

    # Traffic lights
    dot_y = bar_h // 2
    for idx, color in enumerate([(239, 68, 68, 220), (245, 158, 11, 220), (34, 197, 94, 220)]):
        cx = 22 + idx * 20
        draw_win.ellipse([cx - 5, dot_y - 5, cx + 5, dot_y + 5], fill=color)

    # Address pill
    pill_w = min(380, win_w // 3)
    px1 = (win_w - pill_w) // 2
    px2 = px1 + pill_w
    draw_win.rounded_rectangle(
        [px1, 9, px2, bar_h - 9],
        radius=6,
        fill=(9, 9, 11, 255),
        outline=(39, 39, 42, 255),
        width=1,
    )
    try:
        font = ImageFont.truetype("consola.ttf", 13)
    except Exception:
        font = ImageFont.load_default()
    bbox = draw_win.textbbox((0, 0), url_label, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw_win.text(
        ((win_w - tw) // 2, (bar_h - th) // 2 - 1),
        url_label,
        fill=(139, 139, 148, 255),
        font=font,
    )

    # Paste screenshot beneath chrome bar
    win.paste(img, (0, bar_h))

    # Apply rounded mask
    mask = Image.new("L", (win_w, win_h), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, win_w - 1, win_h - 1], radius=radius, fill=255)
    bg.paste(win, (pad, pad), mask)

    # Crisp 1px hairline border around window
    draw_final = ImageDraw.Draw(bg)
    draw_final.rounded_rectangle(
        [pad, pad, pad + win_w - 1, pad + win_h - 1],
        radius=radius,
        outline=(255, 255, 255, 28),
        width=1,
    )

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    bg.convert("RGB").save(dst_path, "PNG", optimize=True)
    print(f"Framed -> {dst_path.relative_to(ROOT)} ({bg.width}x{bg.height})")


if __name__ == "__main__":
    targets = [
        ("sentinel-overview.png", "sentinel-overview-framed.png", "127.0.0.1:5173 — Overview"),
        ("sentinel-drawer.png", "sentinel-drawer-framed.png", "127.0.0.1:5173 — Live Inspector"),
        ("sentinel-metrics.png", "sentinel-metrics-framed.png", "127.0.0.1:5173 — Model Metrics"),
        ("sentinel-explainability.png", "sentinel-explainability-framed.png", "127.0.0.1:5173 — Explainability"),
    ]
    for raw_name, out_name, label in targets:
        src = RAW_DIR / raw_name
        if src.exists():
            frame_screenshot(src, OUT_DIR / out_name, url_label=label)
        else:
            print(f"Skipped missing: {src}")
