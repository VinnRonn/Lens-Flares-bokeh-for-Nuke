"""Print selected RND-008/009 NumPy reference pixels for flare_test.cpp."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "rnd" / "RND-001-highlight-extraction"))
from flare import Diffraction, Ghost, Streak, render_diffraction_cpu, render_ghosts_cpu

ghost = render_ghosts_cpu(
    (5, 7), (9.25, 1.5), (8, -4, 2),
    [Ghost(-0.5, 2.5, (0.5, 1, 2), 0.25),
     Ghost(0.25, 1.5, (1, 0.5, 1), 0.5)],
)
diffraction = render_diffraction_cpu(
    (5, 7), (-1.25, 2.5), (8, -4, 2),
    diffraction=Diffraction(5, 11, 5, 1.5, 0.4),
    streak=Streak(-8, 6, 1, 0.2, 1.5, (0.2, 0.5, 1)),
)
for name, image in (("ghost", ghost), ("diffraction", diffraction)):
    for y, x in ((2, 1), (2, 4), (0, 0)):
        print(name, y, x, image[y, x].tolist())
