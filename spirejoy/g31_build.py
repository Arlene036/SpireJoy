"""Add paired continuation checks to the local training simulator. Inference is unchanged."""

import subprocess

from g30_build import BUILD
from g30_build import TARGET as SOURCE

TARGET = SOURCE.with_name("scratch31.rs")
BIN = BUILD / "target/release/examples/scratch31"


def patch(src):
    # Factor out the already checked factual continuation and replay it from
    # two additional policy streams for states whose clear indicators disagree.
    i = src.index("                for a in 0..r.probabilities.len() {")
    j = src.index("                    let mut env = r.env.clone();", i)
    k = src.index("                    let b = &log.fights[&r.fight];", j)
    body = src[j:k].replace("let mut rng = r.stream;", "")
    src = (
        src[:i]
        + """
                let rollout = |a:usize, mut rng:u64| {
    """
        + body
        + """
                    log
                };
    """
        + src[i:j]
        + """
                    let log=rollout(a,r.stream);
    """
        + src[k:]
    )
    old = "json!([r.index, r.fight, r.turn, r.before, r.action, variants])"
    if src.count(old) != 1:
        raise ValueError("unexpected combat emitter")
    return src.replace(
        old,
        """
                let mut extra=vec![];
                if std::env::var_os("SPIRE_REPEAT31").is_some()
                    && variants.iter().any(|v|v[1]!=variants[0][1]){
                    // Preserve the original game RNG, vary only the policy stream.
                    // The extra RNG is local to this state, independent of action index.
                    let mut random = r.stream ^ 0xb3a37b41abcade17;
                    for _ in 0..2{
                        let common=next(&mut random);
                        let clears:Vec<bool>=(0..variants.len()).map(|a|{
                            let log=rollout(a,common);
                            log.fights[&r.fight]["cleared"].as_bool().unwrap()
                        }).collect();
                        extra.push(clears);
                    }
                }
                json!([r.index, r.fight, r.turn, r.before, r.action, variants, extra])
    """,
    )


def build():
    TARGET.write_text(patch(SOURCE.read_text()))
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", TARGET], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--example",
            "scratch31",
            "--locked",
            "--offline",
            "--release",
            "-j",
            "3",
        ],
        cwd=BUILD,
        check=True,
    )


if __name__ == "__main__":
    build()
