"""Compile a simulator-only public-state prior over directed neighborhoods."""

import json
import shutil
import subprocess
from pathlib import Path

from effect_rules import load_vocab
from joy15_probe import replace
from joy16_observe import BUILD as PREV
from v9_collect import digest

ROOT = Path("runs/graph")
BUILD = ROOT / "build"
BIN = BUILD / "target/release/examples/graph"
GRAPH = Path("knowledge/graph.json")
PRIOR = Path("knowledge/prior.rs")


def links():
    graph = json.loads(GRAPH.read_text())
    vocab = load_vocab()
    sources = {}
    targets = {}
    mapped = {}
    for node in graph["nodes"]:
        names = [
            (v, k)
            for v, (t, k) in vocab.items()
            if t == "card" and k.removesuffix("_CARD") == node["id"]
        ]
        if len(names) == 1:
            mapped[node["id"]] = names[0]
    for node in graph["nodes"]:
        if node["id"] not in mapped or node["coop"]:
            continue
        v, key = mapped[node["id"]]
        if node["rarity"] in ("Rare", "Uncommon", "Common"):
            targets[str(v)] = key
        if node["rarity"] in ("Token", "Basic"):
            continue
        sources[key] = [
            [mapped[c][1] for c in g["targets"] if c in mapped] for g in node["groups"]
        ]
    return {
        "sources": sources,
        "targets": targets,
        "mapped": len(mapped),
        "version": graph["build"],
    }


def build():
    ex = BUILD / "examples"
    ex.mkdir(parents=True, exist_ok=True)
    if not (ROOT / "engine").exists():
        (ROOT / "engine").symlink_to("../joy16/engine")
    for name in ("Cargo.toml", "Cargo.lock"):
        shutil.copyfile(PREV / name, BUILD / name)
    (ex / "links.json").write_text(json.dumps(links(), sort_keys=True))
    src = (PREV / "examples/origin.rs").read_text()
    src = replace(
        src,
        [
            (
                "let mut picks = vec![];",
                "let mut picks = vec![]; let mut kg=prior::Prior::new();",
            ),
            ('"picks":picks,', '"kg":kg.rows,"picks":picks,'),
            (
                "let (row, z, h) = self.policy(&d, &path.env, &mut path.cache);",
                """let (row, mut z, h) = self.policy(&d, &path.env, &mut path.cache);
      if !row.is_combat || d.dtype == dt::CARD_REWARD {
        kg.observe(path.env.rm().run_state.master_deck.iter().map(|x|(x.uid.get(),x.card_id.to_python_name().to_string())).collect());
      }
      if d.dtype==dt::CARD_REWARD {
        let l=&self.build.header().layout;
        let offers:Vec<_>=row.cls_tok.iter().zip(&row.cls_kind).map(|(&i,&k)|(k,row.cat[i as usize * l.n_cat+l.main_col])).collect();
        kg.apply(writer.count,&offers,&mut z);
        if mode=="cal" {for x in &mut z{*x/=1.5;}}
      }""",
            ),
            (
                'let save_moves = mode == "moves";',
                'let save_moves = mode == "moves" || mode=="trace-cal";',
            ),
        ],
    )
    path = ex / "graph.rs"
    path.write_text(src + "\nmod prior {\n" + PRIOR.read_text() + "\n}\n")
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", path], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--offline",
            "--locked",
            "--example",
            "graph",
            "-j",
            "6",
        ],
        cwd=BUILD,
        check=True,
    )
    print(digest(BIN))


# Keep the training executable pinned. A second observer only relaxes an
# assertion when neither end of an environment step belongs to a scored fight.
CHECKED = BIN.with_name("checked")


def build_checked():
    src = (BUILD / "examples/graph.rs").read_text()
    changed = replace(
        src,
        [
            (
                'assert!(!began, "multiple combat starts in a step");',
                'assert!(!began || (previous.is_none() && self.current.is_none()), "ambiguous boss boundary");',
            )
        ],
    )
    path = BUILD / "examples/checked.rs"
    path.write_text(changed)
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", path], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--offline",
            "--locked",
            "--example",
            "checked",
            "-j",
            "3",
        ],
        cwd=BUILD,
        check=True,
    )
    print(digest(CHECKED))


if __name__ == "__main__":
    build()
    build_checked()
