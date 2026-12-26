"""Sample uniformly within boss encounters under the unchanged paired46 policy."""

import subprocess

from g39_build import WORK, one
from g45_build import patch as lesson
from g45_runner import EXT

BIN = WORK / "target/release/examples/boss47"


def patch(src):
    src = lesson(src)
    src = one(
        src,
        "        (row, z, h)",
        """        let mut z=z;
        if d.dtype==1 {turn45(&row,&mut z);}
        (row,z,h)""",
    )
    src = one(
        src,
        "            let delta: Vec<_> = z.iter()",
        """            super::draft45(_row,&raw,&x,z);
            let delta: Vec<_> = z.iter()""",
    )
    src = one(
        src,
        'let k=if matches!(path.history.fights[&view.fight]["room"].as_str(),Some("elite"|"boss")){3}else{1};',
        """if view.room!="boss" {return;}
        let k=10;""",
    )
    return src + EXT


if __name__ == "__main__":
    path = WORK / "examples/boss47.rs"
    path.write_text(patch(path.with_name("scratch39.rs").read_text()))
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--example",
            "boss47",
            "--release",
            "--offline",
            "--locked",
            "-j",
            "3",
        ],
        cwd=WORK,
        check=True,
    )
