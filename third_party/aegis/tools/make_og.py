"""Generate og.png (1200x630) for AEGIS; matches the site's dark house style.

Run from the repo root: python tools/make_og.py
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1200, 630
BG = (10, 10, 15)        # #0a0a0f
GLOW = (26, 26, 33)      # #1a1a21 top-center glow
INK = (231, 231, 239)    # #e7e7ef
MUTED = (138, 138, 156)  # #8a8a9c
PANEL = (19, 19, 28)     # #13131c
LINE = (35, 35, 47)      # #23232f
C1, C2, C3, C4 = (124, 196, 255), (255, 180, 84), (126, 231, 135), (180, 140, 255)

# --- radial-glow background ---
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
cx, cy = W * 0.5, -H * 0.15
d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
t = np.clip(d / (W * 0.62), 0, 1)[..., None]
bg = (np.array(GLOW) * (1 - t) + np.array(BG) * t).astype(np.uint8)
img = Image.fromarray(bg, "RGB")
dr = ImageDraw.Draw(img)

def font(path, size):
    return ImageFont.truetype(path, size)

ARIAL_B = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
ARIAL = "/System/Library/Fonts/Supplemental/Arial.ttf"
MONO = "/System/Library/Fonts/SFNSMono.ttf"

f_title = font(ARIAL_B, 78)
f_badge = font(MONO, 22)
f_sub = font(ARIAL, 27)
f_chip = font(MONO, 22)
f_url = font(MONO, 22)

M = 84  # left margin

# --- badge (letter-spaced) ---
def spaced(s, n=1):
    return (" " * n).join(list(s))
badge_main = spaced("AEGIS", 2)
dr.text((M, 76), badge_main, font=f_badge, fill=MUTED)
bx = M + dr.textlength(badge_main, font=f_badge) + 26
dr.text((bx, 76), "·   COMPUTER-VISION TURRET", font=f_badge, fill=(96, 96, 110))

# --- gradient title text (mask -> horizontal gradient) ---
lines = ["A Computer-Vision Turret,", "From First Principles"]
ty = 150
stops = [(0.0, C1), (0.4, C2), (0.7, C3), (1.0, C4)]
def grad_row(width):
    row = np.zeros((width, 3), np.float32)
    xs = np.linspace(0, 1, width)
    for i in range(len(stops) - 1):
        p0, c0 = stops[i]; p1, c1 = stops[i + 1]
        m = (xs >= p0) & (xs <= p1)
        u = (xs[m] - p0) / (p1 - p0)
        row[m] = np.array(c0) * (1 - u[:, None]) + np.array(c1) * u[:, None]
    return row
for li, line in enumerate(lines):
    lw = int(dr.textlength(line, font=f_title))
    mask = Image.new("L", (lw, 96), 0)
    ImageDraw.Draw(mask).text((0, 0), line, font=f_title, fill=255)
    strip = Image.fromarray(np.tile(grad_row(lw)[None, :, :], (96, 1, 1)).astype(np.uint8), "RGB")
    img.paste(strip, (M, ty + li * 92), mask)

# --- subtitle ---
sub = "Detection, tracking, ballistic fire-control and a code-enforced safety"
sub2 = "gate, with core algorithms hand-written from scratch, running live."
sy = ty + 2 * 92 + 18
dr.text((M, sy), sub, font=f_sub, fill=MUTED)
dr.text((M, sy + 38), sub2, font=f_sub, fill=MUTED)

# --- four accent chips ---
chips = [("Control & Safety", C1), ("Fire-Control", C2), ("Vision · CNN", C3), ("Algorithms", C4)]
chy = 540
x = M
for label, col in chips:
    r = 7
    dr.ellipse([x, chy + 7, x + 2 * r, chy + 7 + 2 * r], fill=col)
    dr.text((x + 2 * r + 12, chy), label, font=f_chip, fill=INK)
    x += 2 * r + 12 + dr.textlength(label, font=f_chip) + 40

# --- footer url (right) ---
url = "mikebertin.github.io/aegis"
uw = dr.textlength(url, font=f_url)
dr.text((W - M - uw, 84), url, font=f_url, fill=(120, 120, 134))

img.save("docs/site/og.png")
print("wrote docs/site/og.png", img.size)
