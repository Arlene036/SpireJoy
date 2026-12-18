"""Dry-run the no-intervention arm only. Leave the release observer and actors intact."""

import argparse
import json
import statistics
import subprocess
from pathlib import Path

from horizon_collect import WORK
from joy14_eval import PANELS, actors, folder
from v9_collect import ROLES, digest, read

ROOT = Path("runs/joy15-review")
SRC = WORK / "examples/mesh_observer.rs"
PROBE = WORK / "target/release/examples/joy15_null"
PIN = "44003cb7f91a5e438016fd3749ba62ac20aa6d6929aa2796babadc01fb5ad497"

# Private ordered piles are compared in memory only. Policy observations stay unchanged.
CHECK = r"""
struct Snapshot {
    env: E2eEnv,
    cache: TokCache,
    action: usize,
    chained: bool,
    steps: Vec<Value>,
    exit: Value,
}
fn signature(env: &E2eEnv, c: usize, z: &[f32]) -> Value {
    let p=&env.rm().combat.as_ref().unwrap().player;
    let ids = [&p.hand[..], &p.draw[..], &p.discard[..], &p.play[..], &p.exhaust[..]]
        .map(|zone|zone.iter().map(|uid|uid.get()).collect::<Vec<_>>());
    json!([c, z.iter().map(|x|x.to_bits()).collect::<Vec<_>>(), ids])
}
fn endpoint(step:&Step)->Value {
    match step {
        Step::Terminal(t)=>json!(["terminal", t.outcome,t.floor]),
        Step::Decision(d)=>json!(["decision", d.dtype,d.floor,d.combat.as_ref().map(|v|v.fight)]),
    }
}
impl Actor {
    fn verify_null(&self, i:usize, snapshot:Snapshot, original:&Value) {
        let started = std::time::Instant::now();
        let mut env=snapshot.env.clone();
        let mut cache=snapshot.cache.clone();
        // Discard events before the new fight's begin marker. A transition
        // can also finish the preceding fight in this same driver step.
        let mut history=History::default();
        let mut step=history.advance(&mut env,Some(snapshot.action));
        let mut n=0;
        while history.current == Some(i) {
            let Step::Decision(d)=&step else {panic!("unexpected terminal")};
            let (_,z,_)=self.policy(d,&env,&mut cache);
            let c=argmax(&z);
            assert!(signature(&env,c,&z)==snapshot.steps[n],"different logit, action or pile");
            n+=1;
            step=history.advance(&mut env,Some(c));
        }
        assert!(n>0 && n==snapshot.steps.len());
        assert_eq!(endpoint(&step),snapshot.exit);
        assert!(history.fights.get(&i)==Some(original),"different boss events");
        eprintln!("{}",json!({"id":i,"steps":n,"chained":snapshot.chained,
            "events":original["events"].as_array().unwrap().len(),
            "ms":started.elapsed().as_secs_f64()*1000.}));
    }
}
"""
CAPTURE = r"""
                    let prior=path.history.current;
                    let backup=(d.act==3).then(||(path.env.clone(),path.cache.clone()));
                    if let Some(i)=prior {
                        saved.get_mut(&i).unwrap().steps.push(signature(&path.env,c,&z));
                    }
                    step = path.history.advance(&mut path.env, Some(c));
                    if prior != path.history.current {
                        if let Some(i)=prior {
                            saved.get_mut(&i).unwrap().exit=endpoint(&step);
                        }
                        if let Some(i)=path.history.current {
                            let (env,cache)=backup.unwrap();
                            assert!(saved.insert(i,Snapshot{env,cache,action:c,chained:prior.is_some(),
                                steps:vec![],exit:Value::Null}).is_none());
                        }
                    }
"""
VERIFY = r"""
                    assert_eq!(saved.len(),path.history.fights.len());
                    for (i,snap) in saved {
                        self.verify_null(i,snap,&path.history.fights[&i]);
                    }
                    writer.finish(path.first.is_none())?;
"""


def build():
    if digest(SRC) != PIN:
        raise ValueError("pinned observer source required")
    code = SRC.read_text()
    for before, after in [
        ("writer.put(row, z, &h, &d, c)?;", "writer.put(row, z.clone(), &h, &d, c)?;"),
        ("struct PathState {", CHECK + "\nstruct PathState {"),
        (
            "let mut schedule =",
            'assert_eq!(mode,"eval"); let mut saved=BTreeMap::<usize, Snapshot>::new(); let mut schedule =',
        ),
        ("step = path.history.advance(&mut path.env, Some(c));", CAPTURE),
        ("writer.finish(path.first.is_none())?;", VERIFY),
    ]:
        if code.count(before) != 1:
            raise ValueError("unexpected observer")
        code = code.replace(before, after)
    example = WORK / "examples/joy15_null.rs"
    example.write_text(code)
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", example], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--offline",
            "--locked",
            "--release",
            "--example",
            "joy15_null",
            "-j",
            "2",
        ],
        cwd=WORK,
        check=True,
    )


def run(count):
    files = actors("joy14")
    base = folder("dev", "joy14")
    if list(map(digest, files)) != json.loads((base / "config.json").read_text())[2:5]:
        raise ValueError("different policy")
    records = {}
    for role in ROLES:
        records[role] = []
        for s in PANELS["dev"]:
            (g,) = read(base / f"{role}-{s}.gz")
            if not g["won"]:
                continue
            result = subprocess.run(
                [
                    PROBE,
                    *files[:2],
                    role,
                    str(s),
                    "trace-eval",
                    "-",
                    "--draft",
                    files[-1],
                ],
                check=False,
                capture_output=True,
            )
            if result.returncode:
                raise RuntimeError(result.stderr.decode()[-1600:])
            if json.loads(result.stdout) != g:
                raise ValueError("factual arm changed")
            checks = [json.loads(line) for line in result.stderr.splitlines()]
            if len(checks) != 2 or {str(x["id"]) for x in checks} != set(g["bosses"]):
                raise ValueError("missing fight")
            records[role].append(checks)
            print(
                role, len(records[role]), [round(b["ms"]) for b in checks], flush=True
            )
            if len(records[role]) == count:
                break
        if len(records[role]) != count:
            raise ValueError("insufficient completed controls")
    return records


def summarize(records):
    out = {}
    for role, games in records.items():
        fights = [b for pair in games for b in pair]
        out[role] = {
            "games": len(games),
            "fights": len(fights),
            "steps": sum(b["steps"] for b in fights),
            "events": sum(b["events"] for b in fights),
            "chained": sum(b["chained"] for b in fights),
            "mean_ms": round(statistics.mean(b["ms"] for b in fights), 1),
            "median_ms": round(statistics.median(b["ms"] for b in fights), 1),
        }
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--games", type=int, default=4)
    args = ap.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    if args.build:
        build()
    if args.games > 0:
        records = run(args.games)
        (ROOT / "null.json").write_text(json.dumps(records, indent=2) + "\n")
        print(summarize(records))
