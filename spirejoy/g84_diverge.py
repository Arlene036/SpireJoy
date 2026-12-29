"""Find the first sampled draft disagreement under inference-only graph switches."""

from pathlib import Path

from effect_rules import load_vocab
from g26_eval import HEROES, encode
from g83_diverge import summarize
from g84_eval import file, read
from v8_collect import digest


def main():
    vocab = load_vocab()
    actors = ("full", "off", "boost")
    data = {k: read(k) for k in actors}
    result = {
        "code": digest(Path(__file__)),
        "files": {k: digest(file(k)) for k in actors},
        "heroes": {
            h: {
                k: summarize(zip(data["full"][h], data[k][h], strict=True), m, vocab)
                for k, m in (("off", 0), ("boost", 4))
            }
            for h in HEROES
        },
    }
    Path("results/graph84-diverge.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    main()
