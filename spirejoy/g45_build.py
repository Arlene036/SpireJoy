"""Take a uniform sample per encounter. Include extra decisions in elite and boss fights."""

import subprocess

from g39_build import WORK, one
from g44_build import patch as forks
from g44_runner import patch as router

BIN = WORK / "target/release/examples/lesson45"


def patch(src):
    src = forks(router(src))
    src = one(
        src,
        """        self.seen += 1;
        let k=3;""",
        """        if self.entries.last().is_none_or(|r| r.fight!=view.fight) {
            self.seen=0;
        }
        self.seen += 1;
        let k=if matches!(path.history.fights[&view.fight]["room"].as_str(),Some("elite"|"boss")){3}else{1};""",
    )
    src = one(
        src,
        "self.entries.swap_remove(slot);",
        "self.entries.swap_remove(self.entries.len()-k+slot);",
    )
    src = one(
        src,
        "let which=if d.dtype==dt::COMBAT_CHOICE { &mut choices }else{ &mut panel };",
        "if d.dtype!=dt::COMBAT_CHOICE {let which=&mut panel;",
    )
    src = one(
        src,
        "which.consider(&path, view, writer.count, &z, c);",
        "which.consider(&path,view,writer.count,&z,c);}",
    )
    return src


def build():
    example = WORK / "examples/lesson45.rs"
    example.write_text(patch(example.with_name("scratch39.rs").read_text()))
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--example",
            "lesson45",
            "--release",
            "--offline",
            "--locked",
            "-j",
            "3",
        ],
        cwd=WORK,
        check=True,
    )


if __name__ == "__main__":
    build()
