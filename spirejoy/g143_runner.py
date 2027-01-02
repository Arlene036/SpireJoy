"""Carry the selected projected ending alongside the clipped line score."""

import subprocess

from g39_build import WORK, one
from g142_runner import patch as previous

BIN = WORK / "target/release/examples/roll143"


def patch(source):
    s = one(previous(source), "ablation142,46|47|48", "ablation142,46|47|48|49")
    # Record the ending of the winning candidate, never that of the last trial.
    for func in ("try51", "backup101", "multi70"):
        start = s.index("fn " + func + "(")
        end = s.index(")->", start)
        s = s[:end] + ", status143:&mut i32" + s[end:]
    s = one(s, "(score,if deep && end==0", "*status143=end; (score,if deep && end==0")
    a, b = s.index("fn backup101("), s.index("fn contest101(")
    u = (
        s[a:b]
        .replace("let legal=", "*status143=-2; let mut trial143=-2; let legal=")
        .replace("cfg,0,0);", "cfg,0,0,&mut trial143);")
        .replace(
            "best=q;state=next_state;", "best=q;state=next_state;*status143=trial143;"
        )
    )
    s = s[:a] + u + s[b:]
    for old, new in [
        (
            "(change,next_state)=backup101(&w,cfg,&mut stream,width);",
            "(change,next_state)=backup101(&w,cfg,&mut stream,width,status143);",
        ),
        (
            "backup101(&w,cfg,&mut stream,width),",
            "backup101(&w,cfg,&mut stream,width,&mut -2),",
        ),
        (
            "backup101(&w,cfg,&mut stream,1);",
            "backup101(&w,cfg,&mut stream,1,&mut -2);",
        ),
        ("try51(&w,&first,rng,cfg,0,0);", "try51(&w,&first,rng,cfg,0,0,&mut -2);"),
        (
            "let bonus=multi70(state,cfg,seed);",
            "let bonus=multi70(state,cfg,seed,&mut -2);",
        ),
    ]:
        s = one(s, old, new)
    s = s.replace(
        "backup101(&w,cfg,&mut stream,2);", "backup101(&w,cfg,&mut stream,2,&mut -2);"
    )
    a, b = s.index("fn table51("), s.index("fn probe51(")
    u = (
        s[a:b]
        .replace(
            "->Vec<Vec<i32>>{",
            "->(Vec<Vec<i32>>,Vec<Vec<i32>>){let mut labels143=vec![];",
        )
        .replace(
            "let mut after=vec!",
            "let mut ends143=vec![-2;actions.len()];let mut after=vec!",
        )
        .replace(
            "let (score,result)=try51(&w,a,seed,cfg,slot as u64,salt);",
            "let mut trial143=-2; let (score,result)=try51(&w,a,seed,cfg,slot as u64,salt,&mut trial143);",
        )
        .replace("*dst=result;", "*dst=result;ends143[j]=trial143;")
        .replace(
            "after.into_iter().map(|s|if cfg[6]<30{continue68(s,cfg,seed)}else{multi70(s,cfg,seed)})",
            "after.into_iter().zip(&mut ends143).map(|(s,end)|if cfg[6]<30{continue68(s,cfg,seed)}else{multi70(s,cfg,seed,end)})",
        )
        .replace("values.push(best);", "labels143.push(ends143);values.push(best);")
        .replace("    values\n}", "    (values,labels143)\n}")
    )
    s = s[:a] + u + s[b:]
    for old, new in [
        ("->(usize,Vec<Vec<i32>>){", "->(usize,Vec<Vec<i32>>,Vec<Vec<i32>>){"),
        ("let scores=table51", "let (scores,ends143)=table51"),
        (
            "assert_eq!(scores,table51",
            "assert_eq!((scores.clone(),ends143.clone()),table51",
        ),
        ("(best.1,scores)", "(best.1,scores,ends143)"),
        ("let (i,s)=probe51", "let (i,s,_)=probe51"),
        (
            "let (_,s)=probe51(&path.env,&d,&z,writer.count,&probe92,check51);",
            """let (_,mut s,ends143)=probe51(&path.env,&d,&z,writer.count,&probe92,check51);
        let log143=if matches!(ablation142,46|49){json!([s,ends143])}else{json!(null)};
        if ablation142==49 {
            for (world,status) in s.iter_mut().zip(&ends143){
                if status.contains(&-2){continue}
                for (v,t) in world.iter_mut().zip(status){*v+=72*t;}
                let peak=*world.iter().max().unwrap();
                for v in world{*v=(*v-peak).max(-108);}
            }
        }""",
        ),
        ("d.act,s,null,null]", "d.act,s,log143,null]"),
    ]:
        s = one(s, old, new)
    return s


if __name__ == "__main__":
    dst = WORK / "examples/roll143.rs"
    dst.write_text(patch(dst.with_name("scratch39.rs").read_text()))
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "roll143",
            "--locked",
            "--offline",
            "-j",
            "2",
        ],
        cwd=WORK,
        check=True,
    )
