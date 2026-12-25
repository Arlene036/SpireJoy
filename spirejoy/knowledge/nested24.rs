    assert_eq!(mode, "cal");
    let plan: Value = serde_json::from_str(&std::env::var("SPIRE_NEST").unwrap()).unwrap();
    if let Some(mut f) = writer.rows.take() {
        f.flush()?;
    }
    writer.rows = Some(io::BufWriter::new(File::create(format!("{}.tail",args[6]))?));
    GREEDY_BUILD.set(true);
    for (_,r) in roots {
        for a in 0..r.n {
            let key=format!("{}-{}",r.index,a);
            let selected: Vec<usize> = serde_json::from_value(plan[&key].clone()).unwrap();
            assert!(selected.is_empty() || selected.len()==2);
            let start=writer.count;
            CAPTURE.set([selected.first().map_or(usize::MAX,|i|start+i),selected.last().map_or(usize::MAX,|i|start+i)]);
            let mut second=BTreeMap::new();
            let mut run=actor.simulate(resume24(&r,a),"fixed",&mut writer,&mut second)?;
            run["fork"]=json!([r.index,r.act,9,a,r.n]);
            writeln!(out,"{run}")?;
            assert_eq!(second.len(),selected.iter().collect::<std::collections::BTreeSet<_>>().len());
            CAPTURE.set([usize::MAX;2]);
            for (index,nested) in second {
                for b in 0..nested.n {
                    let mut branch=actor.simulate(resume24(&nested,b),"fixed",&mut writer,&mut BTreeMap::new())?;
                    branch["fork"]=json!([r.index,a,index-start,b,nested.n]);
                    writeln!(out,"{branch}")?;
                }
            }
        }
    }
    writer.rows.as_mut().unwrap().flush()?;
    out.flush()
}

fn resume24(r:&Root, choice:usize)->PathState {
    PathState {order:r.order.clone(), env:r.env.clone(),cache:r.cache.clone(),history:r.history.clone(),first:Some(choice),rng:r.resume}
}
