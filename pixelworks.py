"""Turns generated images into pixel art from a recipe file.

A recipe lists pictures. Each is a source image taken through steps in the
order given, brought to its size, matched to a palette, and then taken
through fixes, which work on the finished pixels. README.md describes the
format.
"""

import argparse
import re
import sys
import tomllib
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

# The recipe format. It goes up when the same recipe would give other pixels.
FORMAT = 1

SIZES = ("size", "width", "height", "scale")
SHARED = {"source", "crop", "palette", "only", "without", "sampling", "steps", "fixes", *SIZES}
PICTURE = SHARED | {"out"}


class RecipeError(Exception):
    """Why a recipe cannot be followed."""


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0


def whole(value, count):
    return (
        isinstance(value, list)
        and len(value) == count
        and all(isinstance(v, int) and not isinstance(v, bool) for v in value)
    )


# Steps. Each takes the image, its value in the recipe, the other settings
# beside it, and a function giving the output size for an image.


def key(image, channel, options, _size):
    """Makes the backdrop clear: pixels whose `channel` leads both others."""
    channels = ("red", "green", "blue")
    if channel not in channels:
        raise RecipeError(f"key is one of {', '.join(channels)}, not {channel!r}")
    rgb = np.asarray(image, dtype=int)[:, :, :3]
    at = channels.index(channel)
    others = np.delete(rgb, at, axis=2).max(axis=2)
    image = image.copy()
    image.putalpha(Image.fromarray(rgb[:, :, at] < others + options.get("margin", 25)))
    return image


def trim(image, pad, _options, _size):
    """Crops to what is solid, leaving `pad` pixels: left, top, right, bottom."""
    box = image.getchannel("A").point(lambda a: 255 if a > 127 else 0).getbbox()
    if box is None:
        raise RecipeError("trim found nothing solid in the image")
    left, top, right, bottom = pad
    return image.crop((box[0] - left, box[1] - top, box[2] + right, box[3] + bottom))


def on_colour(change):
    """A step that changes the colours and leaves the transparency alone."""

    def step(image, value, options, size):
        rgb = change(image, image.convert("RGB"), value, options, size)
        rgb.putalpha(image.getchannel("A"))
        return rgb

    return step


@on_colour
def sharpen(image, rgb, percent, options, size):
    """Sharpens at the scale of the finished picture's pixels."""
    radius = image.width / size(image)[0] * options.get("radius", 0.58)
    threshold = options.get("threshold", 5)
    return rgb.filter(ImageFilter.UnsharpMask(radius, percent, threshold))


@on_colour
def colour(_image, rgb, factor, _options, _size):
    return ImageEnhance.Color(rgb).enhance(factor)


@on_colour
def brightness(_image, rgb, factor, _options, _size):
    return ImageEnhance.Brightness(rgb).enhance(factor)


@on_colour
def contrast(_image, rgb, factor, _options, _size):
    return ImageEnhance.Contrast(rgb).enhance(factor)


def flip(image, way, _options, _size):
    """Mirrors left to right, or top to bottom."""
    ways = {
        "horizontal": Image.Transpose.FLIP_LEFT_RIGHT,
        "vertical": Image.Transpose.FLIP_TOP_BOTTOM,
    }
    if way not in ways:
        raise RecipeError(f"flip is horizontal or vertical, not {way!r}")
    return image.transpose(ways[way])


# Each step, whether its value is right, and its settings with the same.
STEPS = {
    "key": (key, lambda v: isinstance(v, str), {"margin": number}),
    "trim": (trim, lambda v: whole(v, 4), {}),
    "sharpen": (sharpen, number, {"radius": number, "threshold": number}),
    "colour": (colour, number, {}),
    "brightness": (brightness, number, {}),
    "contrast": (contrast, number, {}),
    "flip": (flip, lambda v: isinstance(v, str), {}),
}


# Sampling.


def shares(source, target):
    """How much of each source pixel falls in each target pixel along one
    side, in whole units of 1/target of a source pixel."""
    s, t = np.arange(source), np.arange(target)[:, None]
    ends = np.minimum((t + 1) * source, (s + 1) * target)
    starts = np.maximum(t * source, s * target)
    return np.maximum(ends - starts, 0).astype(float)


def average(image, width, height):
    """The image averaged down: its colours, weighted by how solid each pixel
    is, and which pixels are at least half covered. Every sum is of whole
    numbers small enough for a float to hold exactly, so the result does not
    depend on the machine."""
    pixels = np.asarray(image, dtype=float)
    down, across = shares(image.height, height), shares(image.width, width).T
    alpha = pixels[:, :, 3]
    weight = (down @ alpha @ across).astype(np.int64)
    sums = [(down @ (pixels[:, :, c] * alpha) @ across).astype(np.int64) for c in range(3)]
    solid = 2 * weight >= 255 * image.width * image.height
    divisor = np.where(solid, weight, 1)
    # Rounded to the nearest, halves up.
    colours = np.stack([(2 * s + divisor) // (2 * divisor) for s in sums], axis=2)
    return colours, solid


def match(colours, palette):
    """Each colour as the nearest of the palette by distance in RGB, the
    earlier of two as near."""
    distinct, where = np.unique(colours.reshape(-1, 3), axis=0, return_inverse=True)
    palette = np.array(palette, dtype=np.int64)
    distance = ((distinct[:, None] - palette[None]) ** 2).sum(axis=2)
    return palette[distance.argmin(axis=1)][where.reshape(-1)].reshape(colours.shape)


def commonest(image, width, height, palette):
    """The image brought down to the palette colour that covers most of each
    pixel, and which pixels are at least half covered. Edges stay sharper
    than when averaged, and small details either hold or vanish."""
    pixels = np.asarray(image)
    down, across = shares(image.height, height), shares(image.width, width).T
    seen = pixels[:, :, 3] > 127
    matched = match(pixels[:, :, :3].astype(np.int64), palette)
    covered = down @ seen.astype(float) @ across
    best = np.zeros((height, width))
    colours = np.zeros((height, width, 3), np.int64)
    for one in dict.fromkeys(palette):
        cover = down @ (seen & (matched == one).all(axis=2)).astype(float) @ across
        wins = cover > best
        best, colours[wins] = np.where(wins, cover, best), one
    return colours, 2 * covered >= image.width * image.height


SAMPLINGS = ("average", "commonest")


def sample(image, width, height, palette, sampling):
    """The image at its size: pixels wholly solid or wholly clear, in the
    palette's colours when there is one."""
    if palette and sampling == "commonest":
        colours, solid = commonest(image, width, height, palette)
    else:
        colours, solid = average(image, width, height)
        if palette:
            colours = match(colours, palette)
    out = np.zeros((height, width, 4), np.uint8)
    out[:, :, :3] = np.where(solid[:, :, None], colours, 0)
    out[:, :, 3] = solid * 255
    return out


# Fixes. Each takes the finished pixels, its value in the recipe and the other
# settings beside it. A clear pixel is all zeros.


def patches(same, corners):
    """The groups of touching pixels `same` marks, as lists of places."""
    near = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if corners:
        near += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    left = set(zip(*(axis.tolist() for axis in np.nonzero(same))))
    found = []
    for start in sorted(left):
        if start not in left:
            continue
        left.remove(start)
        group = [start]
        for y, x in group:
            for down, across in near:
                place = (y + down, x + across)
                if place in left:
                    left.remove(place)
                    group.append(place)
        found.append(group)
    return found


def around(pixels, group):
    """The commonest solid colour touching `group`, or None."""
    height, width = pixels.shape[:2]
    inside, seen = set(group), Counter()
    for y, x in group:
        for place in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if place not in inside and 0 <= place[0] < height and 0 <= place[1] < width:
                if pixels[place][3]:
                    seen[tuple(pixels[place].tolist())] += 1
    return min(seen, key=lambda c: (-seen[c], c)) if seen else None


def islands(pixels):
    return patches(pixels[:, :, 3] > 0, corners=True)


def holes(pixels):
    """The clear patches that do not reach the picture's edge."""
    height, width = pixels.shape[:2]
    return [
        group
        for group in patches(pixels[:, :, 3] == 0, corners=False)
        if all(0 < y < height - 1 and 0 < x < width - 1 for y, x in group)
    ]


def specks(pixels):
    """Every patch of one colour, touching at sides or corners."""
    solid = pixels[pixels[:, :, 3] > 0]
    return [
        group
        for one in np.unique(solid, axis=0)
        for group in patches((pixels == one).all(axis=2), corners=True)
    ]


def part_of(pixels, options):
    """The part of the picture a fix may change: inside the boxes of `within`,
    when there are any, and outside those of `except`."""

    def boxed(name):
        marked = np.zeros(pixels.shape[:2], bool)
        for left, top, right, bottom in options.get(name, []):
            marked[top:bottom, left:right] = True
        return marked

    inside = boxed("within") if "within" in options else np.ones(pixels.shape[:2], bool)
    return inside & ~boxed("except")


def swap(pixels, pairs, options):
    """Changes colours for others, all at once, so two can trade places."""
    out, part = pixels.copy(), part_of(pixels, options)
    for old, new in zip(hexes(list(pairs), "swap"), hexes(list(pairs.values()), "swap")):
        found = part & (pixels == (*old, 255)).all(axis=2)
        if not found.any():
            print(f"note: swap found no #{bytes(old).hex()}", file=sys.stderr)
        out[found] = (*new, 255)
    return out


def drop_islands(pixels, limit, _options):
    """Clears loose bits of up to `limit` pixels that touch nothing."""
    out = pixels.copy()
    for group in islands(pixels):
        if len(group) <= limit:
            for place in group:
                out[place] = 0
    return out


def fill_holes(pixels, limit, _options):
    """Fills enclosed clear patches of up to `limit` pixels from around them."""
    out = pixels.copy()
    for group in holes(pixels):
        if len(group) <= limit:
            for place in group:
                out[place] = around(pixels, group)
    return out


def merge_specks(pixels, limit, options):
    """Gives patches of one colour of up to `limit` pixels the colour that
    surrounds them most. Colours in `keep` are left, such as an eye's."""
    keep = hexes(options["keep"], "keep") if "keep" in options else []
    out, part = pixels.copy(), part_of(pixels, options)
    for group in specks(pixels):
        if len(group) > limit or not all(part[place] for place in group):
            continue
        if tuple(pixels[group[0]][:3].tolist()) not in keep:
            colour_ = around(pixels, group)
            if colour_:
                for place in group:
                    out[place] = colour_
    return out


def reduce(pixels, count, _options):
    """Keeps the `count` commonest colours and gives the rest the nearest."""
    solid = pixels[:, :, 3] > 0
    colours, uses = np.unique(pixels[solid][:, :3], axis=0, return_counts=True)
    kept = colours[np.argsort(-uses, kind="stable")[:count]]
    out = pixels.copy()
    out[solid, :3] = match(pixels[solid][:, :3].astype(np.int64), kept)
    return out


def outline(pixels, value, options):
    """Draws a line one pixel wide round the outside. The picture grows by a
    pixel on each side, unless `grow` is false."""
    line = hexes([value], "outline")[0]
    out = np.pad(pixels, ((1, 1), (1, 1), (0, 0)))
    solid = out[:, :, 3] > 0
    edge = np.pad(solid, 1)
    near = edge[:-2, 1:-1] | edge[2:, 1:-1] | edge[1:-1, :-2] | edge[1:-1, 2:]
    if options.get("corners", False):
        near |= edge[:-2, :-2] | edge[:-2, 2:] | edge[2:, :-2] | edge[2:, 2:]
    out[near & ~solid] = (*line, 255)
    return out if options.get("grow", True) else out[1:-1, 1:-1]


def erase(pixels, box, _options):
    """Clears a box: left, top, right, bottom."""
    out = pixels.copy()
    out[box[1] : box[3], box[0] : box[2]] = 0
    return out


def a_box(value):
    return whole(value, 4) and 0 <= value[0] < value[2] and 0 <= value[1] < value[3]


def some_boxes(value):
    return isinstance(value, list) and bool(value) and all(map(a_box, value))


PART = {"within": some_boxes, "except": some_boxes}


def a_count(value):
    return whole([value], 1) and value >= 1


def a_switch(value):
    return isinstance(value, bool)


# Each fix, whether its value is right, and its settings with the same.
FIXES = {
    "swap": (swap, lambda v: isinstance(v, dict) and bool(v), PART),
    "drop_islands": (drop_islands, a_count, {}),
    "fill_holes": (fill_holes, a_count, {}),
    "merge_specks": (merge_specks, a_count, {"keep": lambda v: isinstance(v, list), **PART}),
    "reduce": (reduce, a_count, {}),
    "outline": (outline, lambda v: isinstance(v, str), {"grow": a_switch, "corners": a_switch}),
    "erase": (erase, a_box, {}),
}


# Recipes.


def hexes(values, name):
    if not isinstance(values, list) or not values:
        raise RecipeError(f"{name} is a list of colours such as \"#2f3a63\"")
    for value in values:
        if not isinstance(value, str) or not re.fullmatch("#[0-9a-fA-F]{6}", value):
            raise RecipeError(f"{name} has {value!r}, which is not a colour such as \"#2f3a63\"")
    return [tuple(bytes.fromhex(value[1:])) for value in values]


def read_palette(value, folder):
    """The colours of a list, or of a GIMP palette file."""
    if not isinstance(value, str):
        return hexes(value, "palette")
    lines = read(folder / value).splitlines()
    if not lines or lines[0].strip() != "GIMP Palette":
        raise RecipeError(f"{value} is not a GIMP palette (.gpl)")
    rows = [re.match(r"\s*(\d+)\s+(\d+)\s+(\d+)", line) for line in lines[1:]]
    colours = [tuple(map(int, row.groups())) for row in rows if row]
    if not colours or max(map(max, colours)) > 255:
        raise RecipeError(f"{value} holds no colours, or one above 255")
    return colours


def colours_of(picture, folder):
    if "palette" not in picture:
        if "only" in picture or "without" in picture:
            raise RecipeError("only and without choose from a palette, and it has none")
        return None
    palette = read_palette(picture["palette"], folder)
    for name in ("only", "without"):
        if name in picture:
            named = hexes(picture[name], name)
            missing = [c for c in named if c not in palette]
            if missing:
                raise RecipeError(f"{name} has #{bytes(missing[0]).hex()}, which is not in the palette")
            palette = named if name == "only" else [c for c in palette if c not in named]
    if not palette:
        raise RecipeError("no colours of the palette are left")
    return palette


def sizing(picture):
    """A function giving the output size for an image as its steps leave it."""
    given = [name for name in SIZES if name in picture]
    if not given:
        return lambda image: image.size
    if len(given) > 1:
        raise RecipeError("give one of size, width, height and scale")
    name, value = given[0], picture[given[0]]
    if not whole(value if name == "size" else [value], 2 if name == "size" else 1):
        raise RecipeError("size is [width, height]; width, height and scale are whole numbers")
    if min(value if name == "size" else [value]) < 1:
        raise RecipeError(f"{name} is at least 1")
    if name == "size":
        return lambda _image: tuple(value)
    if name == "scale":
        return lambda image: (image.width * value, image.height * value)
    if name == "width":
        return lambda image: (value, max(1, round(image.height * value / image.width)))
    return lambda image: (max(1, round(image.width * value / image.height)), value)


def paint(picture, folder):
    """The finished picture."""
    size, palette = sizing(picture), colours_of(picture, folder)
    image = open_image(folder / picture["source"])
    if "crop" in picture:
        box = picture["crop"]
        if not whole(box, 4) or not (
            0 <= box[0] < box[2] <= image.width and 0 <= box[1] < box[3] <= image.height
        ):
            raise RecipeError(
                f"crop is [left, top, right, bottom] inside the source, which is "
                f"{image.width} x {image.height}"
            )
        image = image.crop(box)
    sampling = picture.get("sampling", "average")
    if sampling not in SAMPLINGS:
        raise RecipeError(f"sampling is {' or '.join(SAMPLINGS)}, not {sampling!r}")
    for run, value, options in chosen(picture, "steps", STEPS):
        image = run(image, value, options, size)
    width, height = size(image)
    enlarged = "scale" in picture
    if enlarged:
        width, height = image.size
    if width > image.width or height > image.height:
        raise RecipeError(
            f"{width} x {height} is larger than what is left of its source, "
            f"{image.width} x {image.height}; scale enlarges pixel art"
        )
    if (width, height) != image.size and not palette:
        raise RecipeError("a picture brought down to a size needs a palette")
    pixels = sample(image, width, height, palette, sampling)
    for run, value, options in chosen(picture, "fixes", FIXES):
        pixels = run(pixels, value, options)
    if not pixels[:, :, 3].any():
        raise RecipeError("nothing solid is left in it")
    if enlarged:
        pixels = pixels.repeat(picture["scale"], axis=0).repeat(picture["scale"], axis=1)
    return Image.fromarray(pixels)


def chosen(picture, which, known):
    """The steps or fixes of a picture: what runs, its value, its settings."""
    listed = picture.get(which, [])
    if not isinstance(listed, list) or not all(isinstance(one, dict) for one in listed):
        raise RecipeError(f"{which} is a list such as [{{ flip = \"horizontal\" }}]")
    for one in listed:
        names = [name for name in one if name in known]
        if len(names) != 1:
            raise RecipeError(f"each of {which} has one of {', '.join(known)}: {one}")
        run, right, settings = known[names[0]]
        options = {name: value for name, value in one.items() if name != names[0]}
        if not right(one[names[0]]) or not all(
            name in settings and settings[name](value) for name, value in options.items()
        ):
            raise RecipeError(f"{names[0]} is not given as README.md describes: {one}")
        yield run, one[names[0]], options


def read(path):
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise RecipeError(f"cannot read {path}: {error}") from error


def pictures(path):
    """Each picture of the recipe at `path`, with the shared settings filled
    in: where it is kept, and the picture itself."""
    try:
        recipe = tomllib.loads(read(path))
    except tomllib.TOMLDecodeError as error:
        raise RecipeError(f"{path}: {error}") from error
    if recipe.get("pixelworks") != FORMAT:
        raise RecipeError(f"{path}: this version follows recipes that say pixelworks = {FORMAT}")
    listed = recipe.get("picture")
    if not isinstance(listed, list) or not listed:
        raise RecipeError(f"{path}: it lists no [[picture]]")
    unknown = recipe.keys() - SHARED - {"pixelworks", "picture"}
    if unknown:
        raise RecipeError(f"{path}: unknown setting {min(unknown)}")
    shared = {name: value for name, value in recipe.items() if name in SHARED}
    folder, seen, done = path.parent, set(), []
    for number_, own in enumerate(listed, 1):
        name = own.get("out", f"picture {number_}")
        try:
            unknown = own.keys() - PICTURE
            if unknown:
                raise RecipeError(f"unknown setting {min(unknown)}")
            # A picture's own size replaces the shared one, however it is given.
            sized = any(name in own for name in SIZES)
            picture = {k: v for k, v in shared.items() if not (sized and k in SIZES)} | own
            for needed in ("out", "source"):
                if not isinstance(picture.get(needed), str):
                    raise RecipeError(f"it has no {needed}")
            out = folder / picture["out"]
            if out.suffix.lower() != ".png":
                raise RecipeError("out is a .png file")
            if out.resolve() == (folder / picture["source"]).resolve():
                raise RecipeError("it would replace its own source")
            if out.resolve() in seen:
                raise RecipeError("two pictures have this out")
            seen.add(out.resolve())
            done.append((out, paint(picture, folder)))
        except RecipeError as error:
            raise RecipeError(f"{path}: {name}: {error}") from error
    return done


# Commands.


def build(out, picture):
    out.parent.mkdir(parents=True, exist_ok=True)
    picture.save(out)
    print(f"wrote {out} ({picture.width} x {picture.height})")
    return True


def check(out, picture):
    try:
        with Image.open(out) as opened:
            kept = opened.convert("RGBA")
    except OSError as error:
        print(f"MISSING {out}: {error}")
        return False
    if kept.size != picture.size:
        print(f"DIFFERS {out}: {kept.width} x {kept.height}, not {picture.width} x {picture.height}")
        return False
    a, b = np.asarray(kept), np.asarray(picture)
    # A clear pixel is the same whatever colour it hides.
    differ = (a != b).any(axis=2) & ((a[:, :, 3] > 0) | (b[:, :, 3] > 0))
    if differ.any():
        print(f"DIFFERS {out}: {differ.sum()} of {differ.size} pixels")
        return False
    print(f"same {out}")
    return True


def preview(done, to, scale):
    """Every picture enlarged on one sheet, left to right in rows."""
    gap, limit = 16, 1600
    places, x, y, row, wide = [], gap, gap, 0, 0
    for _, picture in done:
        big = picture.resize((picture.width * scale, picture.height * scale), Image.Resampling.NEAREST)
        if x > gap and x + big.width + gap > limit:
            x, y, row = gap, y + row + gap, 0
        places.append((big, (x, y)))
        x, row = x + big.width + gap, max(row, big.height)
        wide = max(wide, x)
    sheet = Image.new("RGBA", (wide, y + row + gap), "#808080")
    for big, place in places:
        sheet.alpha_composite(big, place)
    to.parent.mkdir(parents=True, exist_ok=True)
    sheet.convert("RGB").save(to)
    print(f"wrote {to}: {', '.join(out.name for out, _ in done)}")


def oklab(colours):
    """Colours in OKLab, where distance is close to how different they look."""
    c = np.asarray(colours, dtype=float) / 255
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    lms = np.cbrt(c @ np.array([
        [0.4122214708, 0.2119034982, 0.0883024619],
        [0.5363325363, 0.6806995451, 0.2817188376],
        [0.0514459929, 0.1073969566, 0.6299787005],
    ]))
    return lms @ np.array([
        [0.2104542553, 1.9779984951, 0.0259040371],
        [0.7936177850, -2.4285922050, 0.7827717662],
        [-0.0040720468, 0.4505937099, -0.8086757660],
    ])


def open_image(path):
    try:
        with Image.open(path) as opened:
            return opened.convert("RGBA")
    except OSError as error:
        raise RecipeError(f"cannot read {path}: {error}") from error


def make_palette(source, to, count):
    """Picks up to `count` colours of an image that look unlike each other,
    starting from the commonest, and keeps them as a GIMP palette."""
    image = open_image(source)
    image.thumbnail((256, 256), Image.Resampling.BOX)
    pixels = np.asarray(image)
    colours, uses = np.unique(pixels[pixels[:, :, 3] > 127][:, :3], axis=0, return_counts=True)
    if not len(colours):
        raise RecipeError(f"{source} has nothing solid in it")
    places, weight = oklab(colours), (1 + np.log2(uses)) ** 0.25
    distance, at, picked = np.full(len(colours), np.inf), int(uses.argmax()), []
    while len(picked) < count:
        picked.append(at)
        distance = np.minimum(distance, np.sqrt(((places - places[at]) ** 2).sum(axis=1)))
        rank = np.where(distance < 0.065, -1, distance * weight)
        at = int(rank.argmax())
        if rank[at] < 0:
            break
    picked.sort(key=lambda i: tuple(places[i]))
    rows = ["{:3} {:3} {:3} #{}".format(*map(int, colours[i]), bytes(colours[i]).hex()) for i in picked]
    to.parent.mkdir(parents=True, exist_ok=True)
    to.write_text(f"GIMP Palette\nName: {to.stem}\n#\n" + "\n".join(rows) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {to}: {len(rows)} colours")


def inspect(path, palette):
    """Says what an image is made of and what may need fixing in it."""
    image = open_image(path)
    pixels = np.asarray(image).copy()
    alpha = pixels[:, :, 3]
    print(f"{path}: {image.width} x {image.height}")
    partly = ((alpha > 0) & (alpha < 255)).sum()
    print(f"clear {(alpha == 0).sum()}, partly clear {partly}, solid {(alpha == 255).sum()} pixels")
    box = image.getchannel("A").getbbox()
    print(f"what is drawn: {list(box) if box else 'nothing'} (left, top, right, bottom)")
    colours, uses = np.unique(pixels[alpha > 0][:, :3], axis=0, return_counts=True)
    order = np.argsort(-uses, kind="stable")
    print(f"colours: {len(colours)}")
    for i in order[:32]:
        print(f"  #{bytes(colours[i]).hex()} {uses[i]}")
    if len(order) > 32:
        print(f"  and {len(order) - 32} more")
    if palette:
        known = set(read_palette(str(palette), Path()))
        strays = [bytes(c).hex() for c in colours[order] if tuple(c.tolist()) not in known]
        print("not in the palette: " + (", ".join(f"#{c}" for c in strays[:16]) or "none"))
    blocks = [np.nonzero((np.diff(pixels.astype(int), axis=axis) != 0).any(axis=(1 - axis, 2)))[0] + 1 for axis in (0, 1)]
    scale = int(np.gcd.reduce([image.width, image.height, *blocks[0], *blocks[1]]))
    if scale > 1 and len(colours) > 1:
        print(f"each pixel is {scale} x {scale}: drawn at {image.width // scale} x {image.height // scale}")
        pixels = pixels[::scale, ::scale]
    if partly or pixels.shape[0] * pixels.shape[1] > 1024 * 1024 or len(colours) > 256:
        print("not finished pixel art, so its patches are not listed")
        return
    pixels[pixels[:, :, 3] == 0] = 0
    for name, found in (
        ("loose islands besides the largest", sorted(islands(pixels), key=len)[:-1]),
        ("enclosed holes", sorted(holes(pixels), key=len)),
        ("specks of one pixel", [g for g in specks(pixels) if len(g) == 1]),
    ):
        listed = ", ".join(f"{len(g)} px at {g[0][1]},{g[0][0]}" for g in found[:12])
        print(f"{name}: {len(found)}" + (f" ({listed}{', ...' if len(found) > 12 else ''})" if found else ""))


def main(arguments=None):
    parser = argparse.ArgumentParser(prog="pixelworks", description="Turns generated images into pixel art from a recipe file.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, does in (
        ("build", "make every picture the recipes list"),
        ("check", "fail if a kept picture is not what its recipe makes"),
        ("preview", "put a recipe's pictures, enlarged, on one sheet to look at"),
    ):
        command = commands.add_parser(name, help=does)
        command.add_argument("recipes", nargs="+", type=Path, metavar="recipe.toml")
        if name == "preview":
            command.add_argument("--to", type=Path, required=True, metavar="sheet.png")
            command.add_argument("--scale", type=int, default=4, choices=range(1, 17), metavar="1-16")
    command = commands.add_parser("palette", help="pick a palette from an image")
    command.add_argument("image", type=Path)
    command.add_argument("--to", type=Path, required=True, metavar="palette.gpl")
    command.add_argument("--colours", type=int, default=24, choices=range(2, 257), metavar="2-256")
    command = commands.add_parser("inspect", help="say what an image is made of and what may need fixing")
    command.add_argument("image", type=Path)
    command.add_argument("--palette", type=Path, metavar="palette.gpl", help="name colours that are not in it")
    given = parser.parse_args(arguments)
    # A console on Windows may not hold every character of a path.
    sys.stdout.reconfigure(errors="replace")
    try:
        if given.command == "palette":
            make_palette(given.image, given.to, given.colours)
            return 0
        if given.command == "inspect":
            inspect(given.image, given.palette)
            return 0
        # Every recipe is followed whole before anything is written.
        done = [one for recipe in given.recipes for one in pictures(recipe)]
        if given.command == "preview":
            preview(done, given.to, given.scale)
            return 0
        act = build if given.command == "build" else check
        return 0 if all([act(*one) for one in done]) else 1
    except (RecipeError, OSError) as error:
        print(f"pixelworks: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
