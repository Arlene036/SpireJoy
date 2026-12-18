"""A pre-evaluation stress test when learning cancels the calibrated graph shift."""

from g15_fit import CONFIG, main

ADDED = {"boost": (2, 5.0), "boostW": (0, 5.0)}

if __name__ == "__main__":
    CONFIG.update(ADDED)
    main(list(ADDED))
