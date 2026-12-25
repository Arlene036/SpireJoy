"""Add certified battle exits and preserve observed deck history through menu forks."""

import subprocess

from g26_build import BUILD, SOURCE

TARGET = SOURCE.with_name("scratch27.rs")
BIN = BUILD / "target/release/examples/scratch27"


def patch(text):
    def change(a, b):
        nonlocal text
        if text.count(a) != 1:
            raise ValueError(f"stale runner: {a}")
        text = text.replace(a, b)

    change(
        "        // A10 can end",
        """        if let Some(i) = previous {
            if self.current != Some(i) {
                // A forward transition out of this combat, not a death or a cap.
                let cleared = match &step {
                    Step::Decision(_) => true,
                    Step::Terminal(t) => t.won,
                };
                self.fights.get_mut(&i).unwrap()["cleared"] = json!(cleared);
            }
        }
        // A10 can end""",
    )
    # A cloned environment also needs the graph chronology, including transforms.
    change("struct Root {", "struct Root {\n    order: Vec<(u32, String, usize)>,")
    change(
        "struct PathState {",
        "struct PathState {\n    order: Vec<(u32, String, usize)>,",
    )
    change(
        "let mut kg = prior::Prior::new();",
        "let mut kg = prior::Prior::new();\n        kg.order = path.order;",
    )
    change(
        "        order: Vec<(u32, String, usize)>,",
        "        pub(super) order: Vec<(u32, String, usize)>,",
    )
    change(
        "env: path.env.clone(),",
        "order: kg.order.clone(),\n                                    env: path.env.clone(),",
    )
    change(
        "env: r.env.clone(),",
        "order: r.order.clone(),\n                    env: r.env.clone(),",
    )
    change(
        "let path = PathState {\n        env,",
        "let path = PathState {\n        order: vec![],\n        env,",
    )
    change('states: if matches!(mode, "train" | "sweep")', 'states: if mode == "train"')
    # Fork continuations generate reward targets only, never off-policy learner rows.
    change(
        "for (act, r) in roots {", "writer.rows = None;\n    for (act, r) in roots {"
    )
    change("[18usize, 36usize]", "[12usize, 20usize]")
    return text


def build():
    TARGET.write_text(patch(SOURCE.read_text()))
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", TARGET], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--locked",
            "--offline",
            "--release",
            "--example",
            "scratch27",
            "-j",
            "2",
        ],
        cwd=BUILD,
        check=True,
    )


if __name__ == "__main__":
    build()
