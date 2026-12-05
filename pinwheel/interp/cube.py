"""Cube pieces shared by the interpretability scripts: sticker token positions, the state from the prompt text, the
pieces and each first-two-layers stage's target pieces."""

from pinwheel import cube

# the two pieces each stage places: Cross-1/2 two white edges, F2L-n a corner and its edge
TARGETS = {"Cross-1": [{"W", "G"}, {"W", "R"}], "Cross-2": [{"W", "B"}, {"W", "O"}],
           "F2L-1": [{"W", "G", "R"}, {"G", "R"}], "F2L-2": [{"W", "G", "O"}, {"G", "O"}],
           "F2L-3": [{"W", "B", "O"}, {"B", "O"}], "F2L-4": [{"W", "B", "R"}, {"B", "R"}]}


PIECES = list(cube.EDGE_SLOTS) + list(cube.CORNER_SLOTS)


def pos(k):
    """Token index of sticker k (face k // 9) in the prompt."""
    return 4 + 12 * (k // 9) + k % 9


def state(item):
    """The 54 stickers from the prompt text."""
    return "".join(line.split(":")[1].replace(" ", "") for line in item["context"].splitlines())


def where(st, colours):
    """Sticker indices of the piece with these colours."""
    return next(p for p in PIECES if {st[k] for k in p} == colours)
