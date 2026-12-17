"""A very small grayscale canvas that can save a PNG file.

Part of a toy illustration on synthetic data. It is used only when matplotlib
is not installed, so the demo still writes its figure. Standard library only.
"""

import struct
import zlib

# A 5 by 7 pixel font. Each glyph has 7 rows of 5 bits, written in hex.
# Lower case letters are drawn as capitals.
_GLYPHS = {
    "0": "0E 11 13 15 19 11 0E",
    "1": "04 0C 04 04 04 04 0E",
    "2": "0E 11 01 02 04 08 1F",
    "3": "1F 02 04 02 01 11 0E",
    "4": "02 06 0A 12 1F 02 02",
    "5": "1F 10 1E 01 01 11 0E",
    "6": "06 08 10 1E 11 11 0E",
    "7": "1F 01 02 04 08 08 08",
    "8": "0E 11 11 0E 11 11 0E",
    "9": "0E 11 11 0F 01 02 0C",
    "A": "0E 11 11 1F 11 11 11",
    "B": "1E 11 11 1E 11 11 1E",
    "C": "0E 11 10 10 10 11 0E",
    "D": "1C 12 11 11 11 12 1C",
    "E": "1F 10 10 1E 10 10 1F",
    "F": "1F 10 10 1E 10 10 10",
    "G": "0E 11 10 17 11 11 0F",
    "H": "11 11 11 1F 11 11 11",
    "I": "0E 04 04 04 04 04 0E",
    "J": "07 02 02 02 02 12 0C",
    "K": "11 12 14 18 14 12 11",
    "L": "10 10 10 10 10 10 1F",
    "M": "11 1B 15 15 11 11 11",
    "N": "11 11 19 15 13 11 11",
    "O": "0E 11 11 11 11 11 0E",
    "P": "1E 11 11 1E 10 10 10",
    "Q": "0E 11 11 11 15 12 0D",
    "R": "1E 11 11 1E 14 12 11",
    "S": "0F 10 10 0E 01 01 1E",
    "T": "1F 04 04 04 04 04 04",
    "U": "11 11 11 11 11 11 0E",
    "V": "11 11 11 11 11 0A 04",
    "W": "11 11 11 15 15 15 0A",
    "X": "11 11 0A 04 0A 11 11",
    "Y": "11 11 11 0A 04 04 04",
    "Z": "1F 01 02 04 08 10 1F",
    ".": "00 00 00 00 00 0C 0C",
    ",": "00 00 00 00 0C 04 08",
    "(": "02 04 08 08 08 04 02",
    ")": "08 04 02 02 02 04 08",
}
FONT = {k: [int(h, 16) for h in v.split()] for k, v in _GLYPHS.items()}


class Canvas:
    """White grayscale image with lines, markers and text."""

    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.pixels = bytearray([255]) * (width * height)

    def dot(self, x, y, shade=0):
        """Set one pixel and ignore anything outside the image."""
        if 0 <= x < self.width and 0 <= y < self.height:
            self.pixels[y * self.width + x] = shade

    def line(self, x0, y0, x1, y1, shade=0, thick=2, dash=None):
        """Straight line. The dash is (pixels on, pixels off), doubled."""
        steps = max(abs(x1 - x0), abs(y1 - y0), 1)
        for k in range(steps + 1):
            if dash is not None:
                on, off = 2 * dash[0], 2 * dash[1]
                if k % (on + off) >= on:
                    continue
            x = int(round(x0 + (x1 - x0) * k / float(steps)))
            y = int(round(y0 + (y1 - y0) * k / float(steps)))
            for dx in range(thick):
                for dy in range(thick):
                    self.dot(x + dx, y + dy, shade)

    def marker(self, x, y, kind, shade=0):
        """Filled marker, about 11 pixels wide."""
        for dx in range(-6, 7):
            for dy in range(-6, 7):
                if kind == "circle":
                    inside = dx * dx + dy * dy <= 27
                elif kind == "square":
                    inside = max(abs(dx), abs(dy)) <= 4
                elif kind == "triangle":
                    inside = -5 <= dy <= 5 and abs(dx) <= (dy + 5) / 2.0
                else:  # diamond
                    inside = abs(dx) + abs(dy) <= 6
                if inside:
                    self.dot(x + dx, y + dy, shade)

    @staticmethod
    def text_width(message, scale=2):
        """Width in pixels. Each character takes 6 font columns."""
        return 6 * scale * len(message)

    def text(self, x, y, message, scale=2, vertical=False):
        """Draw text from its top left corner.

        Vertical text starts at (x, y) and reads from bottom to top.
        """
        for i, char in enumerate(message.upper()):
            rows = FONT.get(char)
            if rows is None:  # a space, or a character not in the font
                continue
            for v in range(7 * scale):
                for u in range(5 * scale):
                    if not (rows[v // scale] >> (4 - u // scale)) & 1:
                        continue
                    along = 6 * scale * i + u
                    if vertical:
                        self.dot(x + v, y - along)
                    else:
                        self.dot(x + along, y + v)

    def text_centered(self, x, y, message, scale=2):
        """Draw text with its middle at column x."""
        self.text(x - self.text_width(message, scale) // 2, y, message, scale)

    def save(self, path):
        """Write an 8 bit grayscale PNG."""

        def chunk(tag, data):
            """Length, tag, data and checksum, as the PNG format asks."""
            check = zlib.crc32(tag + data) & 0xFFFFFFFF
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", check)

        raw = bytearray()
        for y in range(self.height):
            raw.append(0)  # filter type 0 for this row
            raw += self.pixels[y * self.width : (y + 1) * self.width]
        header = struct.pack(">IIBBBBB", self.width, self.height, 8, 0, 0, 0, 0)
        with open(path, "wb") as handle:
            handle.write(b"\x89PNG\r\n\x1a\n")
            handle.write(chunk(b"IHDR", header))
            handle.write(chunk(b"IDAT", zlib.compress(bytes(raw), 9)))
            handle.write(chunk(b"IEND", b""))
