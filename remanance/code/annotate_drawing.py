# -*- coding: utf-8 -*-
"""从质量块 2 工程图裁剪立体图，并标注四个剩磁测量面。不修改原图。"""
from pathlib import Path
from math import atan2, cos, sin, pi
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT / "results" / "figures"
MEDIA.mkdir(parents=True, exist_ok=True)
source = Image.open(ROOT / "assets" / "mass2_drawing.png").convert("RGB")

# 原图坐标中的立体视图；四周留出空白便于放置引线。
crop_box = (1470, 840, 1970, 1230)
crop = source.crop(crop_box)
scale = 1.45
crop = crop.resize((round(crop.width * scale), round(crop.height * scale)), Image.Resampling.LANCZOS)

canvas = Image.new("RGB", (1400, 800), "white")
origin = (320, 135)
canvas.paste(crop, origin)
draw = ImageDraw.Draw(canvas)
font_path = Path("C:/Windows/Fonts/msyh.ttc")
font = ImageFont.truetype(str(font_path), 34)
small = ImageFont.truetype(str(font_path), 24)
accent = "#3F7D5A"
text_color = "#222222"


def target(original_x, original_y):
    return (origin[0] + (original_x - crop_box[0]) * scale,
            origin[1] + (original_y - crop_box[1]) * scale)


def callout(label, detail, box, target_xy, side):
    x, y, w, h = box
    draw.rounded_rectangle((x, y, x+w, y+h), radius=14, fill="#F4F8F5", outline=accent, width=2)
    draw.text((x+18, y+12), label, font=font, fill=text_color)
    draw.text((x+18, y+57), detail, font=small, fill="#555555")
    if side == "left":
        start = (x, y+h/2)
    elif side == "right":
        start = (x+w, y+h/2)
    elif side == "top":
        start = (x+w/2, y)
    else:
        start = (x+w/2, y+h)
    end = target_xy
    draw.line((start, end), fill=accent, width=4)
    angle = atan2(end[1]-start[1], end[0]-start[0])
    length = 16
    wing = 0.55
    p1 = (end[0]-length*cos(angle-wing), end[1]-length*sin(angle-wing))
    p2 = (end[0]-length*cos(angle+wing), end[1]-length*sin(angle+wing))
    draw.polygon((end, p1, p2), fill=accent)
    r = 5
    draw.ellipse((end[0]-r, end[1]-r, end[0]+r, end[1]+r), fill=accent)


callout("最小面", "2 × 4.8 mm", (55, 245, 245, 105), target(1588, 988), "right")
callout("最大面", "7 × 4.8 mm", (1090, 250, 250, 105), target(1720, 1010), "left")
callout("底面", "7 × 2 mm", (1090, 585, 245, 105), target(1710, 1110), "left")
callout("尖端", "宽 5 μm", (615, 10, 225, 100), target(1700, 910), "bottom")

out = MEDIA / "mass2_faces_annotated.png"
canvas.save(out, dpi=(300, 300))
print(out)
