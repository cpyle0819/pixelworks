import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

import pixelworks

HERE = Path(__file__).parent
R, G, B, K = (255, 0, 0), (0, 255, 0), (0, 0, 255), (0, 0, 0)
LETTERS = {"r": (*R, 255), "g": (*G, 255), "b": (*B, 255), "k": (*K, 255), ".": (0, 0, 0, 0)}


def drawn(*rows):
    return np.array([[LETTERS[c] for c in row] for row in rows], np.uint8)


def rows(pixels):
    names = {value: letter for letter, value in LETTERS.items()}
    return ["".join(names[tuple(p)] for p in row) for row in np.asarray(pixels).tolist()]


class Recipes(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def run_it(self, *arguments):
        out, err = io.TextIOWrapper(io.BytesIO()), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = pixelworks.main([str(a) for a in arguments])
            out.seek(0)
        return code, out.read() + err.getvalue()

    def recipe(self, text):
        path = self.folder / "recipe.toml"
        path.write_text("pixelworks = 1\n" + text, encoding="utf-8")
        return path

    def source(self, *lines):
        Image.fromarray(drawn(*lines)).save(self.folder / "in.png")

    def made(self, settings, *lines):
        self.source(*lines)
        path = self.recipe(f'[[picture]]\nout = "out.png"\nsource = "in.png"\n{settings}\n')
        code, said = self.run_it("build", path)
        self.assertEqual(code, 0, said)
        return rows(Image.open(self.folder / "out.png"))

    def refused(self, settings):
        self.source("rrrr", "rrrr")
        path = self.recipe(f'[[picture]]\nout = "out.png"\nsource = "in.png"\n{settings}\n')
        code, said = self.run_it("build", path)
        self.assertEqual(code, 2, said)
        self.assertFalse((self.folder / "out.png").exists())
        return said

    def test_sampling_gives_what_the_version_6_engine_gave(self):
        palette = "#100d20 #2f3a63 #b84a28 #e6b48c #ffc257 #6b536e #3d572c #a0818e".split()
        source = Image.open(HERE / "engine-source.png")
        got = pixelworks.sample(source, 40, 31, pixelworks.hexes(palette, ""), "average")
        np.testing.assert_array_equal(got, np.asarray(Image.open(HERE / "engine-expected.png")))

    def test_every_step_gives_the_same_pixels_on_every_system(self):
        kept = HERE / "steps.toml"
        code, said = self.run_it("check", kept)
        self.assertEqual(code, 0, said)

    def test_steps_shape_the_source(self):
        half = 'palette = ["#ff0000", "#0000ff"]\nwidth = 2\n'
        self.assertEqual(self.made(half + 'steps = [{ key = "green" }, { trim = [0, 0, 0, 0] }]',
                                   "gggggg", "grrbbg", "grrbbg", "gggggg"), ["rb"])
        self.assertEqual(self.made('steps = [{ flip = "horizontal" }]', "rb"), ["br"])
        self.assertEqual(self.made("crop = [1, 0, 2, 1]", "rb"), ["b"])

    def test_the_commonest_colour_can_win_over_the_average(self):
        whole = 'palette = ["#ff0000", "#0000ff", "#000000"]\nsize = [1, 1]\n'
        self.assertEqual(self.made(whole + 'sampling = "commonest"', "rrb", "rrb", "kkb"), ["r"])

    def test_pixel_art_is_enlarged_whole(self):
        self.assertEqual(self.made("scale = 2", "rb"), ["rrbb", "rrbb"])

    def test_fixes(self):
        for fix, before, after in [
            ('swap = { "#ff0000" = "#0000ff", "#0000ff" = "#ff0000" }', ["rb."], ["br."]),
            ('swap = { "#ff0000" = "#0000ff" }, within = [[0, 0, 1, 1]]', ["rr"], ["br"]),
            ('swap = { "#ff0000" = "#0000ff" }, except = [[0, 0, 1, 1]]', ["rr"], ["rb"]),
            ("merge_specks = 1, except = [[1, 1, 2, 2]]", ["rrr", "rbr", "rrr"], ["rrr", "rbr", "rrr"]),
            ("drop_islands = 1", ["rr..r", "rr..."], ["rr...", "rr..."]),
            ("fill_holes = 1", ["rrr", "r.r", "rrr", ".r."], ["rrr", "rrr", "rrr", ".r."]),
            ("merge_specks = 1", ["rrr", "rbr", "rrr"], ["rrr", "rrr", "rrr"]),
            ('merge_specks = 1, keep = ["#0000ff"]', ["rrr", "rbr", "rrr"], ["rrr", "rbr", "rrr"]),
            ("reduce = 1", ["rrb"], ["rrr"]),
            ('outline = "#000000"', ["r"], [".k.", "krk", ".k."]),
            ('outline = "#000000", corners = true', ["r"], ["kkk", "krk", "kkk"]),
            ('outline = "#000000", grow = false', ["r.", ".."], ["rk", "k."]),
            ("erase = [0, 0, 1, 1]", ["rb"], [".b"]),
        ]:
            with self.subTest(fix):
                self.assertEqual(self.made(f"fixes = [{{ {fix} }}]", *before), after)

    def test_a_picture_replaces_what_is_shared(self):
        self.source("rrbb", "rrbb")
        path = self.recipe(
            'source = "in.png"\npalette = ["#ff0000", "#0000ff"]\nwidth = 2\n'
            '[[picture]]\nout = "a.png"\n[[picture]]\nout = "b.png"\nsize = [4, 1]\n'
        )
        code, said = self.run_it("build", path)
        self.assertEqual(code, 0, said)
        self.assertEqual(rows(Image.open(self.folder / "a.png")), ["rb"])
        self.assertEqual(rows(Image.open(self.folder / "b.png")), ["rrbb"])

    def test_a_kept_picture_is_checked_against_its_recipe(self):
        self.made("", "rb")
        path = self.folder / "recipe.toml"
        self.assertEqual(self.run_it("check", path)[0], 0)
        Image.fromarray(drawn("rr")).save(self.folder / "out.png")
        code, said = self.run_it("check", path)
        self.assertEqual((code, "1 of 2 pixels" in said), (1, True), said)
        (self.folder / "out.png").unlink()
        self.assertEqual(self.run_it("check", path)[0], 1)

    def test_what_cannot_be_followed_is_refused_and_nothing_written(self):
        for settings, why in [
            ("colour = 2", "unknown setting colour"),
            ("width = 2", "needs a palette"),
            ('palette = ["#ff0000"]\nwidth = 9', "larger than"),
            ("crop = [0, 0, 9, 9]", "inside the source"),
            ("width = 2\nheight = 1", "give one of"),
            ("steps = [{ blur = 2 }]", "each of steps"),
            ('steps = [{ flip = "horizontal", by = 2 }]', "not given as"),
            ("fixes = [{ reduce = 0 }]", "not given as"),
            ("fixes = [{ erase = [0, 0, 4, 2] }]", "nothing solid"),
            ('palette = ["#ff0000"]\nonly = ["#00ff00"]', "not in the palette"),
        ]:
            with self.subTest(settings):
                self.assertIn(why, self.refused(settings))
        self.source("r")
        old = self.folder / "recipe.toml"
        old.write_text("pixelworks = 99\n", encoding="utf-8")
        self.assertEqual(self.run_it("build", old)[0], 2)

    def test_an_image_is_described_and_a_palette_picked(self):
        self.made("scale = 3", "rrr.b", "r.r..", "rrr..", "....r")
        code, said = self.run_it("inspect", self.folder / "out.png")
        self.assertEqual(code, 0)
        for line in ("drawn at 5 x 4", "besides the largest: 2", "enclosed holes: 1 (1 px at 1,1)"):
            self.assertIn(line, said)
        kept = self.folder / "p.gpl"
        self.assertEqual(self.run_it("palette", self.folder / "in.png", "--to", kept)[0], 0)
        self.assertEqual(sorted(pixelworks.read_palette("p.gpl", self.folder)), [B, R])

    def test_a_sheet_shows_every_picture(self):
        self.made("", "rb")
        sheet = self.folder / "sheet.png"
        code, said = self.run_it("preview", self.folder / "recipe.toml", "--to", sheet, "--scale", 8)
        self.assertEqual(code, 0, said)
        self.assertEqual(Image.open(sheet).getpixel((17, 17)), R)


if __name__ == "__main__":
    unittest.main()
