# Pixelworks

Turns generated images into pixel art, for an AI to run from the command line. A recipe file says how each picture is made, so the same source gives the same pixels on Windows, Linux and macOS.

## Install

Needs Python 3.11 or newer.

```sh
python -m pip install git+https://github.com/cpyle0819/pixelworks
```

## Work on a picture

1. Generate the source image, on a flat green backdrop if it needs transparency. Keep it, and its prompt, beside the recipe: a prompt does not give the same image twice.
2. Pick a palette, unless the project has one: `pixelworks palette source.png --to palette.gpl --colours 24`
3. Write a recipe.
4. Look at the result enlarged: `pixelworks preview recipe.toml --to sheet.png --scale 6`
5. Find what to fix: `pixelworks inspect out.png --palette palette.gpl`. It lists the colours in use, colours outside the palette, loose islands, holes and lone pixels, with where they are.
6. Change the recipe, not the picture, and look again.
7. Write the pictures: `pixelworks build recipe.toml`
8. Commit the source, the recipe and the pictures. `pixelworks check recipe.toml` fails when a kept picture is not what its recipe makes.

`build`, `check` and `preview` take any number of recipes. They exit with 0 when all is well, 1 when a check finds a difference, and 2 when a recipe cannot be followed, in which case nothing is written.

## Recipe

```toml
pixelworks = 1                # the recipe format
palette = "palette.gpl"
steps = [
  { key = "green" },
  { trim = [0, 0, 0, 0] },
  { sharpen = 100 },
  { colour = 1.12 },
]

[[picture]]
source = "mara-source.png"
out = "mara.png"
height = 96

[[picture]]
source = "mara-source.png"
out = "mara-red-coat.png"
height = 96
fixes = [{ swap = { "#2f3a63" = "#8a3a2a", "#33548a" = "#b84a28" } }]
```

Paths are from the recipe's folder. Every setting but `out` can stand at the top for all the pictures, and a picture's own replaces it. Boxes are `[left, top, right, bottom]` in pixels.

| Setting | What it does |
|---|---|
| `source` | The image to start from |
| `out` | The `.png` to write |
| `crop` | The box of the source to use |
| `palette` | A GIMP palette file, or a list such as `["#100d20", "#ffc257"]`. Without one, colours are kept, and the picture cannot be made smaller |
| `only`, `without` | The palette's colours to use, or to leave out |
| `size`, `width`, `height` | The finished size, `[width, height]`, or one side with the other in proportion |
| `scale` | Enlarges finished pixel art by a whole number |
| `sampling` | How each pixel is chosen: `"average"` (the default) blends what it covers; `"commonest"` takes the palette colour that covers most of it, which is crisper and loses thin details |

### Steps

Steps change the source before it is brought to its size, in the order listed.

| Step | What it does |
|---|---|
| `{ key = "green", margin = 25 }` | Clears a `green`, `blue` or `red` backdrop. A lower `margin` clears more |
| `{ trim = [0, 0, 0, 0] }` | Crops to what is solid, leaving this many pixels at the left, top, right and bottom |
| `{ sharpen = 100, radius = 0.58, threshold = 5 }` | Sharpens by a percentage. `radius` is in finished pixels |
| `{ colour = 1.12 }` | Strengthens colour; below 1 weakens it |
| `{ brightness = 1.1 }`, `{ contrast = 1.1 }` | The same for light and contrast |
| `{ flip = "horizontal" }` | Mirrors, `horizontal` or `vertical` |

### Fixes

Fixes change the finished pixels, in the order listed. They work before `scale`.

| Fix | What it does |
|---|---|
| `{ swap = { "#old" = "#new" } }` | Changes colours, all at once |
| `{ merge_specks = 1, keep = ["#ffffff"] }` | Gives patches of one colour, up to this many pixels, the colour around them. `keep` leaves patches of these colours alone |
| `{ drop_islands = 3 }` | Clears loose bits of up to this many pixels |
| `{ fill_holes = 2 }` | Fills enclosed clear patches of up to this many pixels |
| `{ reduce = 12 }` | Keeps this many of the commonest colours and gives the rest the nearest |
| `{ outline = "#100d20", corners = false, grow = true }` | Draws a one-pixel line round the outside. The picture grows by a pixel on each side, unless `grow` is false |
| `{ erase = [0, 0, 4, 4] }` | Clears a box |

`swap` and `merge_specks` also take `within` and `except`, each a list of boxes, to say which part of the picture they may change. Skin and cloth often share colours, so a coat needs `within` round the coat. An eye is often one pixel, so `merge_specks` on a person needs `except` round the face.

```toml
fixes = [{ merge_specks = 1, except = [[20, 4, 36, 22]] }]
```

## Tests

```sh
python -m pip install -e .
python -m unittest discover -s tests
```
