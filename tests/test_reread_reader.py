"""The text-line reader's picture preparation and decoding (no model needed)."""

import numpy as np

from pdf_mcp import reread_reader as rr


def _picture(h: int, w: int) -> np.ndarray:
    rng = np.random.default_rng(7)
    return rng.integers(0, 256, (h, w, 3), dtype=np.uint8)


class TestResize:
    def test_same_size_is_identity(self):
        a = _picture(9, 14)
        assert np.array_equal(rr.resize_bilinear(a, 14, 9), a.astype("float32"))

    def test_flat_picture_stays_flat(self):
        a = np.full((20, 50, 3), 131, np.uint8)
        out = rr.resize_bilinear(a, 77, 48)
        assert out.shape == (48, 77, 3)
        assert np.all(out == 131)

    def test_halving_averages_neighbours(self):
        a = np.zeros((2, 4, 3), np.uint8)
        a[:, 1::2] = 200
        out = rr.resize_bilinear(a, 2, 1)
        assert np.all(out == 100)


class TestPrepare:
    def test_short_line_is_padded_to_the_minimum_width(self):
        x = rr.prepare(_picture(48, 96))
        assert x.shape == (1, 3, 48, 320)
        assert x.dtype == np.float32
        assert np.all(x[0, :, :, 96:] == 0)
        assert np.any(x[0, :, :, :96] != 0)

    def test_long_line_keeps_its_ratio(self):
        x = rr.prepare(_picture(40, 600))
        assert x.shape == (1, 3, 48, 720)

    def test_values_are_scaled_to_minus_one_to_one(self):
        white = np.full((48, 400, 3), 255, np.uint8)
        black = np.zeros((48, 400, 3), np.uint8)
        assert np.all(rr.prepare(white) == 1)
        assert np.all(rr.prepare(black) == -1)

    def test_channels_are_swapped_to_bgr(self):
        red = np.zeros((48, 400, 3), np.uint8)
        red[:, :, 0] = 255
        x = rr.prepare(red)
        assert np.all(x[0, 2] == 1)
        assert np.all(x[0, 0] == -1)

    def test_tiny_picture_is_enlarged_first(self):
        # 10 x 64 becomes 32 x 192 (short side 30, both rounded to 32s)
        assert rr._enlarge_small(_picture(10, 64)).shape == (32, 192, 3)
        assert rr.prepare(_picture(10, 64)).shape == (1, 3, 48, 320)

    def test_picture_at_the_limit_is_left_alone(self):
        a = _picture(30, 64)
        assert rr._enlarge_small(a) is a


class TestDecode:
    CHARS = ["", "1", "2", ".", " "]

    def _probs(self, path: list[int], p: float = 0.9) -> np.ndarray:
        out = np.full((len(path), len(self.CHARS)), (1 - p) / 4, "float32")
        for step, k in enumerate(path):
            out[step, k] = p
        return out

    def test_collapses_repeats_and_blanks(self):
        text, conf = rr.decode(self._probs([1, 1, 0, 1, 3, 3, 2, 0]), self.CHARS)
        assert text == "11.2"
        assert conf is not None and abs(conf - 0.9) < 1e-6

    def test_confidence_is_the_weakest_character(self):
        probs = self._probs([1, 0, 2])
        probs[2] = [0.1, 0.1, 0.6, 0.1, 0.1]
        _, conf = rr.decode(probs, self.CHARS)
        assert conf is not None and abs(conf - 0.6) < 1e-6

    def test_nothing_read(self):
        assert rr.decode(self._probs([0, 0, 0]), self.CHARS) == (None, None)
        assert rr.decode(self._probs([4, 0, 4]), self.CHARS) == (None, None)

    def test_outer_spaces_are_trimmed(self):
        assert rr.decode(self._probs([4, 1, 4, 2, 4]), self.CHARS)[0] == "1 2"


def test_charset_adds_blank_and_space():
    assert rr.charset({"character": "a\nb\nc"}) == ["", "a", "b", "c", " "]


class _FakeSession:
    def __init__(self, probs: np.ndarray) -> None:
        self.probs = probs
        self.seen: np.ndarray | None = None

    def run(self, _outputs, feeds):
        self.seen = next(iter(feeds.values()))
        return [self.probs[None]]


def _reader(probs: np.ndarray) -> tuple[rr.Reader, _FakeSession]:
    reader = rr.Reader.__new__(rr.Reader)
    session = _FakeSession(probs)
    reader._session = session
    reader._input = "x"
    reader._chars = TestDecode.CHARS
    return reader, session


class TestReader:
    def test_reads_an_array(self):
        probs = TestDecode()._probs([1, 0, 2])
        reader, session = _reader(probs)
        assert reader.read(_picture(40, 200))[0] == "12"
        assert session.seen is not None and session.seen.shape == (1, 3, 48, 320)

    def test_reads_a_pil_image(self):
        from PIL import Image

        reader, _ = _reader(TestDecode()._probs([2, 0, 1]))
        grey = Image.fromarray(np.full((40, 200), 255, np.uint8))
        assert reader.read(grey)[0] == "21"

    def test_empty_picture_reads_nothing(self):
        reader, session = _reader(TestDecode()._probs([1]))
        assert reader.read(np.zeros((0, 10, 3), np.uint8)) == (None, None)
        assert session.seen is None
