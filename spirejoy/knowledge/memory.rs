// Recover typed groups from frozen projections once at process startup.
// Only token names, vocabulary indices, eligibility, and learned Q/K are stored.
pub fn decode_memory() -> serde_json::Value {
    use serde_json::{json, Value};
    let mut data: Value = serde_json::from_str(include_str!("memory.json")).unwrap();
    let q: Vec<[[f32; 32]; 5]> = serde_json::from_value(data["q"].take()).unwrap();
    let k: Vec<[f32; 32]> = serde_json::from_value(data["k"].take()).unwrap();
    let names: Vec<String> = serde_json::from_value(data["names"].take()).unwrap();
    let vids: Vec<usize> = serde_json::from_value(data["vids"].take()).unwrap();
    let eligible: Vec<bool> = serde_json::from_value(data["eligible"].take()).unwrap();
    let sources = data["nsource"].as_u64().unwrap() as usize;
    assert_eq!(q.len(), names.len());
    assert_eq!(k.len(), names.len());
    let mut out = json!({"sources": {}, "targets": {}});
    for (i, name) in names.iter().enumerate() {
        if eligible[i] {
            out["targets"][vids[i].to_string()] = json!(name);
        }
        if i >= sources {
            continue;
        }
        let mut groups = vec![];
        for query in &q[i] {
            let mut group = vec![];
            for (key, target) in k.iter().zip(&names) {
                let dot: f32 = query.iter().zip(key).map(|(a, b)| a * b).sum();
                if dot > 0. {
                    group.push(target);
                }
            }
            if !group.is_empty() {
                groups.push(group);
            }
        }
        out["sources"][name] = json!(groups);
    }
    out
}
