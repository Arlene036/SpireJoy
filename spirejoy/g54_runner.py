"""Training-only deterministic prefix replay. Public one/two-turn planning in evaluation."""

import subprocess

from g39_build import WORK, one
from g53_runner import patch as parent

BIN = WORK / "target/release/examples/horizon54"


def patch(src):
    s = parent(src)
    s = one(
        s,
        "fn try51(",
        r"""
thread_local!{
    static DISCOUNT54:std::cell::Cell<i32>=const{std::cell::Cell::new(0)};
    static SALT54:std::cell::Cell<u64>=const{std::cell::Cell::new(0)};
}
fn try51(""",
    )
    s = one(
        s,
        "    let start=w.round;",
        """    let mut start=w.round;
    let extra=DISCOUNT54.get();
    let mut first=None;""",
    )
    s = one(
        s,
        "        if w.round!=start{break 0;}",
        r"""
        if w.round!=start{
            if extra==0 || first.is_some(){break 0;}
            let r=OUT50.with(|c|c.get());
            first=Some(10*r.hits+cfg[2]*r.blocks+cfg[3]*r.kills-cfg[4]*r.spent);
            start=w.round;
            count=0;
        }""",
    )
    s = one(
        s,
        "    10*r.hits+cfg[2]*r.blocks+cfg[3]*r.kills-cfg[4]*r.spent+",
        "    let value=10*r.hits+cfg[2]*r.blocks+cfg[3]*r.kills-cfg[4]*r.spent+",
    )
    s = one(
        s,
        "match end{1=>cfg[5],0=>0,-1=>-1100,_=>-2500}",
        r"""match end{1=>cfg[5],0=>0,-1=>-1100,_=>-2500};
    match first{Some(q)=>q+(value-q)*extra/100, None=>value}""",
    )
    s = one(
        s,
        "let seed=0x19e06b048e5ead7u64.wrapping_add(idx as u64);",
        "let seed=0x19e06b048e5ead7u64.wrapping_add(idx as u64)^SALT54.get();",
    )
    s = one(
        s,
        "        let mut probes51=vec![];",
        r"""
        let mut probes51=vec![];
        let min54:u8=std::env::var("SPIRE_FROM54").map_or(1,|s|s.parse().unwrap());
        let schedule54:Vec<(usize,u64,i32)>=std::env::var("SPIRE_SCHEDULE54").map_or_else(|_|vec![],|s|serde_json::from_str(&s).unwrap());
        let mut gates54=vec![];
        let mut last54=(0,None);
        let mut cursor54=0;
        let trace54=std::env::var_os("SPIRE_TRAIL54").is_some();
        let mut trace=vec![];
        if path.first.is_none(){
            SALT54.set(0);
            DISCOUNT54.set(std::env::var("SPIRE_EXTRA54").map_or(0,|s|s.parse().unwrap()));
            assert!((0..=100).contains(&DISCOUNT54.get()));
        }
""",
    )
    s = one(
        s,
        "                    if retries > 0 {",
        r"""
                    let key54=(d.act,d.combat.as_ref().map(|v|v.fight));
                    if key54!=last54{
                        last54=key54;
                        gates54.push(json!([writer.count,d.act,d.floor,key54.1,d.combat.as_ref().map(|v|v.room)]));
                    }
                    if path.first.is_none() && cursor54<schedule54.len() && writer.count==schedule54[cursor54].0 {
                        let (_,salt,extra)=schedule54[cursor54];
                        assert!((0..=100).contains(&extra));
                        let mut x=salt;
                        if x!=0{
                            path.rng=next(&mut x);
                            SALT54.set(next(&mut x));
                        }
                        DISCOUNT54.set(extra);
                        cursor54+=1;
                    }
                    if retries > 0 {""",
    )
    s = one(
        s,
        '                    result["probes51"]=json!(probes51);',
        r"""
                    if path.first.is_none(){assert_eq!(cursor54,schedule54.len());}
                    result["gates54"]=json!(gates54);
                    result["trace54"]=json!(trace);
                    result["probes51"]=json!(probes51);""",
    )
    s = one(
        s,
        "                    if types53.contains(&d.dtype) && z.len()>1 && path.first.is_none(){",
        r"""
                    if trace54{trace.push(json!([d.dtype,c,z.len()]));}
                    if d.act>=min54 && types53.contains(&d.dtype) && z.len()>1 && path.first.is_none(){""",
    )
    # Restore all probe seeds before each forced continuation. Vary search and sampling together.
    s = one(
        s,
        "    for (act, r) in roots {",
        r"""
    let salt54=SALT54.get();
    for (act, r) in roots {""",
    )
    s = one(
        s,
        "                writer.count = r.index+1;",
        r"""
                SALT54.set(if rep==0 {salt54} else {salt54^stream});
                writer.count = r.index+1;""",
    )
    return s


if __name__ == "__main__":
    p = WORK / "examples/horizon54.rs"
    p.write_text(patch(p.with_name("scratch39.rs").read_text()))
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "horizon54",
            "--locked",
            "--offline",
            "-j",
            "4",
        ],
        cwd=WORK,
        check=True,
    )
