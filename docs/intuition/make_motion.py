"""Compare two scale laws in the Moore–Penrose risk counterexample.

Install Pillow with `python -m pip install Pillow`, then run
`python make_motion.py` to write motion.gif beside this file.
"""

from math import cos, isqrt, isclose, sqrt, tau
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W, H, S = 840, 420, 2
NAVY, TEXT, MUTED = "#0B192B", "#FFF6E7", "#B6CBDC"
TEAL, GOLD, CORAL = "#4FE0CC", "#FFCA65", "#FF826F"
TRACK, LINE = "#1A324A", "#365169"


@lru_cache(maxsize=None)
def font(size, face):
    first, second = {
        "r": ("segoeui.ttf", "DejaVuSans.ttf"),
        "b": ("segoeuib.ttf", "DejaVuSans-Bold.ttf"),
        "m": ("consola.ttf", "DejaVuSansMono.ttf"),
    }[face]
    try:
        return ImageFont.truetype(first, size * S)
    except OSError:
        return ImageFont.truetype(second, size * S)


def label(draw, x, y, value, size=18, color=TEXT, face="r", anchor="lm"):
    draw.text((x*S, y*S), str(value), font=font(size, face), anchor=anchor, fill=color)


def box(draw, x0, y0, x1, y1, color, radius=0):
    draw.rounded_rectangle((x0*S, y0*S, x1*S, y1*S), radius=radius*S, fill=color)


def line(draw, x0, y0, x1, y1, color=LINE, width=1):
    draw.line((x0*S, y0*S, x1*S, y1*S), fill=color, width=round(width*S))


N = 9
M = 2 * (isqrt(N) + 1)
COUNT = 112
assert M == 8

# With covariance I, a single observed coordinate has square r**k / C.
# Multiplying covariance by r = 9/8 shifts the entire index law one step.
indices = range(2*M)
r = 1 + 1/M
weights = [min(k, 2*M-k)**2 for k in indices]
total = sum(weights)
p1 = [w/total for w in weights]
p0 = p1[1:] + [0.0]
normalizer = sum(p0[k]*r**k for k in indices)
squares = [r**k/normalizer for k in indices]
overlap = sum(min(a, b) for a, b in zip(p0, p1))
affinity = sum(sqrt(a*b) for a, b in zip(p0, p1))
for law, variance in [(p0, 1), (p1, r)]:
    assert isclose(sum(law), 1)
    assert isclose(sum(q*v for q, v in zip(law, squares)), variance)
assert isclose(affinity, 1 - 3/(2*M**2 + 1))
assert isclose(overlap, 1 - M**2/total)
assert affinity**N >= 0.25


def frame(i):
    im = Image.new("RGB", (W*S, H*S), NAVY)
    d = ImageDraw.Draw(im)
    label(d, 32, 34, "How two variance models overlap", 28, TEXT, "b")
    label(d, 33, 69, "Probability of each squared coordinate value", 18, MUTED)
    line(d, 558, 98, 558, 390)
    label(d, 32, 105, "Variance  1", 19, TEAL, "b")
    label(d, 533, 105, "Precision  1", 18, TEAL, "b", "rm")
    label(d, 32, 351, "Variance  9/8", 19, GOLD, "b")
    label(d, 533, 351, "Precision  8/9", 18, GOLD, "b", "rm")
    label(d, 282, 388, "Level k  ·  each step multiplies the square by 9/8",
          17, MUTED, "r", "mm")

    # The cursor moves continuously. Statistics use the nearest actual level.
    cursor = 7.5 - 7.5*cos(tau*i/COUNT + 1.5)
    k = round(cursor)
    cx = 50 + 31*cursor
    box(d, cx-15, 123, cx+15, 331, TRACK, 10)
    for y in (209, 245):
        line(d, 33, y, 532, y)
    for j in indices:
        x = 50 + 31*j
        for sign, law, base, pale, bright in [
            (-1, p0, 209, "#268F91", TEAL), (1, p1, 245, "#BB8847", GOLD)
        ]:
            h = law[j] / max(law) * 82
            if h:
                y = base + sign*h
                box(d, x-10, min(y, base), x+10, max(y, base),
                    bright if j == k else pale, min(4, h/2))
        if j == k:
            box(d, x-13, 214, x+13, 240, TEXT, 5)
        label(d, x, 227, j, 17, NAVY if j == k else MUTED, "m", "mm")

    label(d, 584, 107, f"LEVEL  {k}", 16, MUTED, "b")
    label(d, 584, 142, "Square", 19)
    label(d, 806, 142, f"{squares[k]:.3f}", 26, TEXT, "m", "rm")
    for y, law, color, name in [(186, p0, TEAL, "At 1"), (245, p1, GOLD, "At 9/8")]:
        label(d, 584, y, name, 18, color, "b")
        label(d, 806, y, f"{law[k]:.2%}", 23, color, "m", "rm")
        box(d, 584, y+21, 806, y+29, TRACK, 4)
        if law[k]:
            box(d, 584, y+21, 584+222*law[k]/0.20, y+29, color, 4)
    line(d, 584, 299, 806, 299)
    label(d, 584, 328, "Shared probability", 18, MUTED)
    label(d, 584, 368, f"{overlap:.1%}", 33, TEXT, "b")
    label(d, 806, 371, "all levels", 16, MUTED, "r", "rm")
    return im.resize((W, H), Image.Resampling.LANCZOS)


def main():
    frames = [frame(i) for i in range(COUNT)]
    # One shared palette keeps type and grid colors stable throughout the loop.
    sample = Image.new("RGB", (W, H*4))
    for j in range(4):
        sample.paste(frames[j*COUNT//8], (0, H*j))
    palette = sample.quantize(192, dither=Image.Dither.NONE)
    images = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    images[0].save(Path(__file__).with_name("motion.gif"), save_all=True,
                   append_images=images[1:], duration=80, loop=0, disposal=1)


if __name__ == "__main__":
    main()
