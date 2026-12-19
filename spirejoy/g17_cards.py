"""Direct-prior sensitivity on observed menus. Increasing the weight keeps the actor frozen."""

from pathlib import Path

from g16_lifecycle import card_margins
from g17_run import FOLDER, ROLES, TEST, relation, write

if __name__ == "__main__":
    w = relation("guide")["lambda"]
    stats = {role: card_margins(role, FOLDER / "guide", TEST, w) for role in ROLES}
    write(Path("results/graph17-cards.json"), stats)
