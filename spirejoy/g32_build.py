"""Branch an elite or boss before its first decision. Preserve the natural game."""

import subprocess

from g30_build import BUILD
from g30_build import TARGET as SOURCE

TARGET = SOURCE.with_name("scratch32.rs")
BIN = BUILD / "target/release/examples/scratch32"


def patch(src):
    def change(a, b):
        nonlocal src
        if src.count(a) != 1:
            raise ValueError(a)
        src = src.replace(a, b)

    change(
        "impl Actor {\n    fn simulate(",
        """
impl Actor {
    fn practice(&self,path:&PathState,first:&Decision,mut rng:u64,writer:&mut Writer,greedy:bool)->io::Result<Value>{
        let fight=first.combat.as_ref().unwrap().fight;
        let mut env=path.env.clone();
        let mut cache=path.cache.clone();
        let prefix=path.history.fights[&fight].clone();
        let mut log=History{current:Some(fight),fights:BTreeMap::from([(fight,prefix)])};
        let start=writer.count;
        let mut d=first.clone();
        loop{
            let (row,z,h)=self.policy(&d,&env,&mut cache);
            assert!(row.is_combat && d.dtype!=dt::CARD_REWARD);
            let action=if greedy{argmax(&z)}else{draw(&z,&mut rng)};
            writer.put(row,z,&h,&d,action)?;
            let step=log.advance(&mut env,Some(action));
            if let Step::Terminal(t)=&step{
                assert!(matches!(t.outcome,"won"|"lost"|"capped"),"{:?}",t.error);
            }
            if log.current!=Some(fight){break;}
            let Step::Decision(next)=step else { panic!("invalid continuation") };
            d=*next;
        }
        let b=&log.fights[&fight];
        let end=writer.count;
        let force:Vec<_>=(start..end).collect();
        writer.finish(true,&force)?;
        Ok(json!([start,end,b["cleared"],b["events"],b["observed"]]))
    }

    fn simulate(""",
    )
    change(
        "let mut visits = [0usize; 3];",
        """
        let reps=if path.first.is_none(){std::env::var("SPIRE_REHEARSE").map_or(0,|v|v.parse::<usize>().unwrap())}else{0};
        let audit=std::env::var_os("SPIRE_VERIFY32").is_some();
        let mut extra_writer=Writer{
            rows:if reps==0 {None} else {std::env::var("SPIRE_SIDE32").ok().map(|p|File::create(p).map(io::BufWriter::new)).transpose()?},
            states:None,pending:vec![],count:0,menu_only:false,rng:path.rng ^ 0x4cdf89b,
        };
        let mut batches=BTreeMap::new();
        let mut visits = [0usize; 3];""",
    )
    change(
        "let (row, mut z, h) = self.policy(&d, &path.env, &mut path.cache);",
        """
        if reps>0 {
            if let Some(view)=&d.combat {
                if matches!(view.room,"elite"|"boss") && !batches.contains_key(&view.fight) {
                    let mut shuffle=path.rng ^ 0xb477d211;
                    let mut trials=vec![];
                    for i in 0..reps {
                        let stream=if i==0 {path.rng} else {next(&mut shuffle)};
                        let t=self.practice(&path,&d,stream,&mut extra_writer,audit && i==1)?;
                        trials.push(t);
                    }
                    batches.insert(view.fight,trials);
                }
            }
        }
        let (row, mut z, h) = self.policy(&d, &path.env, &mut path.cache);""",
    )
    change(
        "let outcomes = panel.settle(self, &path.history);",
        """if let Some(w)=&mut extra_writer.rows{w.flush()?;}
        let outcomes = panel.settle(self, &path.history);""",
    )
    change('"combat_panel":outcomes,', '"combat_panel":outcomes,"practice":batches,')
    return src


def build():
    TARGET.write_text(patch(SOURCE.read_text()))
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", TARGET], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--example",
            "scratch32",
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
