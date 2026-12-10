"""Build the small Arabic overlay images the preview blits.

OpenCV's text drawing is ASCII-only, so the Arabic HUD lines are rendered once
here and shipped as PNGs. Pillow shapes Arabic itself through libraqm, so this
script needs nothing but Pillow; the tool needs nothing but numpy and cv2.

    pip install pillow
    python tools/make_arabic_overlays.py
"""
import os

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "assets")
FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansArabic-SemiBold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]

LINES = {
    # key: (arabic text, pixel size, colour)
    "not_in_front": ("اللعبة مش قدامك، دوس عليها من الشريط", 22, (60, 190, 255)),
    "combo": ("كومبو", 17, (235, 235, 235)),
}


def font_for(size: int):
    for path in FONT_CANDIDATES:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    raise SystemExit("no Arabic-capable font found")


def build(name, text, size, colour):
    font = font_for(size)
    probe = Image.new("RGBA", (8, 8))
    box = ImageDraw.Draw(probe).textbbox((0, 0), text, font=font, direction="rtl",
                                        language="ar")
    w, h = box[2] - box[0] + 10, box[3] - box[1] + 8
    image = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.text((5 - box[0], 4 - box[1]), text, font=font, fill=colour + (255,),
              direction="rtl", language="ar")
    path = os.path.join(OUT, f"{name}.png")
    image.save(path)
    print(f"{path}  {w}x{h}")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for name, (text, size, colour) in LINES.items():
        build(name, text, size, colour)
