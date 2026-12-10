"""Generate a synthetic demo video with burned-in Chinese subtitles and a sign.

The backgrounds are procedural and the dialogue is original, so the clip can be shared freely.
It is used for the README screenshots and is a quick way to try QiroOCR without your own videos.

usage: python scripts/make_demo_video.py [out.mp4] [--font C:/Windows/Fonts/msyh.ttc]
Also writes <out>.reference.ass with the exact subtitle timings, for scripts/compare_ass.py.
"""
import argparse
import math
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1920, 1080, 25
DIALOGUE = [  # (start s, end s, text)
    (1.0, 3.6, "早上好，今天的天气真不错"),
    (4.0, 6.8, "我们一起去公园散步吧"),
    (7.2, 9.6, "等一下，我先把相机带上"),
    (10.4, 13.0, "这条小路通向湖边"),
    (13.4, 16.2, "听说那里的日落特别美"),
    (16.6, 19.4, "那我们就在湖边等到傍晚"),
    (20.0, 21.4, "好，出发吧"),
    (22.4, 25.2, "看，前面就是湖了"),
    (25.6, 27.4, "真安静啊"),
    (28.0, 31.0, "明天我们还来这里"),
]
SIGNS = [(18.0, 26.0, "湖畔公园")]
DURATION = 32.0


def background(t):
    """Slowly moving colour field with a few soft shapes."""
    y, x = np.mgrid[0:H:4, 0:W:4].astype(np.float32)
    r = 90 + 60 * np.sin(x / 260 + t * 0.4) + 30 * np.cos(y / 180 - t * 0.3)
    g = 110 + 50 * np.sin(y / 220 + t * 0.25) + 25 * np.sin((x + y) / 300 + t * 0.5)
    b = 140 + 70 * np.cos(x / 340 - t * 0.35) + 20 * np.sin(y / 120 + t)
    small = np.clip(np.dstack([r, g, b]), 0, 255).astype(np.uint8)
    img = Image.fromarray(small).resize((W, H), Image.BILINEAR)
    d = ImageDraw.Draw(img)
    for i in range(5):
        cx = (W * (0.15 + 0.18 * i) + 120 * math.sin(t * 0.6 + i)) % W
        cy = H * 0.35 + 140 * math.cos(t * 0.45 + i * 1.7)
        rad = 90 + 30 * math.sin(t + i)
        shade = (40 + 35 * i, 80 + 20 * i, 60 + 25 * i)
        d.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), fill=shade)
    return img


def draw_text(img, text, font, center_y, alpha=1.0, size_stroke=4):
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    box = d.textbbox((0, 0), text, font=font, stroke_width=size_stroke)
    x = (W - (box[2] - box[0])) // 2
    y = center_y - (box[3] - box[1]) // 2 - box[1]
    a = int(255 * alpha)
    d.text((x, y), text, font=font, fill=(250, 250, 250, a), stroke_width=size_stroke, stroke_fill=(15, 15, 15, a))
    img.paste(layer, (0, 0), layer)


def ass_time(s):
    return f"{int(s // 3600)}:{int(s % 3600 // 60):02d}:{s % 60:05.2f}"


def _default_font() -> str:
    candidates = [
        "C:/Windows/Fonts/msyh.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJKSC-Regular.otf",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    ]
    for path in candidates:
        if Path(path).is_file():
            return path
    return candidates[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default="demo.mp4")
    ap.add_argument("--font", default="")
    a = ap.parse_args()
    out = Path(a.out)
    font_path = a.font or _default_font()
    font = ImageFont.truetype(font_path, 64)
    sign_font = ImageFont.truetype(font_path, 54)
    container = av.open(str(out), "w")
    try:
        stream = container.add_stream("libx264", rate=FPS)
        stream.options = {"crf": "18", "preset": "medium"}
    except Exception:
        stream = container.add_stream("mpeg4", rate=FPS)
        stream.bit_rate = 12_000_000
    stream.width, stream.height, stream.pix_fmt = W, H, "yuv420p"
    for i in range(int(DURATION * FPS)):
        t = i / FPS
        img = background(t)
        for s, e, text in SIGNS:
            if s <= t < e:
                fade = min(1.0, (t - s) / 0.4, (e - t) / 0.4)
                draw_text(img, text, sign_font, 150, fade, 3)
        for s, e, text in DIALOGUE:
            if s <= t < e:
                draw_text(img, text, font, 965)
        frame = av.VideoFrame.from_image(img.convert("RGB"))
        for packet in stream.encode(frame):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()
    lines = ["[Script Info]", "ScriptType: v4.00+", f"PlayResX: {W}", f"PlayResY: {H}", "", "[Events]",
             "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"]
    lines += [f"Dialogue: 0,{ass_time(s)},{ass_time(e)},Dialogues,,0,0,0,,{t}" for s, e, t in DIALOGUE]
    lines += [f"Dialogue: 0,{ass_time(s)},{ass_time(e)},Signs,,0,0,0,,{t}" for s, e, t in SIGNS]
    out.with_suffix(".reference.ass").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{out} ({DURATION:g} s, {W}x{H} @ {FPS} fps) and {out.with_suffix('.reference.ass').name}")


if __name__ == "__main__":
    main()
