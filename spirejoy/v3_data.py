"""V3 data and splits. No reuse of V2's locked test set."""

import random
from pathlib import Path

D = Path("runs/v3")
D.mkdir(exist_ok=True, parents=True)
DEV = tuple(random.Random(3702).sample(range(23000000, 24000000), 16))
TEST = tuple(random.Random(3712).sample(range(24000000, 25000000), 32))
