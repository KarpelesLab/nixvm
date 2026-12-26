//! What a workflow file says is to run: which events start it, its jobs in
//! the order their `needs:` allow, and the combinations of a job's matrix.

use std::path::{Path, PathBuf};

use super::value::Value;
use super::yaml;

/// A workflow file, read.
#[derive(Debug, Clone)]
pub struct Workflow {
    pub path: PathBuf,
    /// Its `name:`, or its file's name.
    pub name: String,
    pub doc: Value,
}

impl Workflow {
    /// Read the workflow file at `path`.
    ///
    /// # Errors
    /// A file that can't be read, isn't YAML or has no `jobs:`.
    pub fn load(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let doc = yaml::parse(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        if !matches!(doc.get("jobs"), Some(Value::Map(_))) {
            return Err(format!("{}: no `jobs:`", path.display()));
        }
        let name = doc.get("name").map_or_else(
            || {
                path.file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default()
            },
            Value::text,
        );
        Ok(Self {
            path: path.to_owned(),
            name,
            doc,
        })
    }

    /// The jobs, in the file's order.
    #[must_use]
    pub fn jobs(&self) -> &[(String, Value)] {
        self.doc.get("jobs").map_or(&[], Value::entries)
    }

    #[must_use]
    pub fn job(&self, id: &str) -> Option<&Value> {
        self.doc.get("jobs").and_then(|j| j.get(id))
    }

    /// Whether `on:` names `event` (as a string, in a list, or as a key).
    /// Branch, tag and path filters are not looked at.
    #[must_use]
    pub fn triggered_by(&self, event: &str) -> bool {
        match self.doc.get("on") {
            Some(Value::Str(s)) => s == event,
            Some(Value::Seq(items)) => items.iter().any(|i| i.as_str() == Some(event)),
            Some(Value::Map(m)) => m.iter().any(|(k, _)| k == event),
            _ => false,
        }
    }

    /// The events `on:` names.
    #[must_use]
    pub fn events(&self) -> Vec<String> {
        match self.doc.get("on") {
            Some(Value::Str(s)) => vec![s.clone()],
            Some(Value::Seq(items)) => items.iter().map(Value::text).collect(),
            Some(Value::Map(m)) => m.iter().map(|(k, _)| k.clone()).collect(),
            _ => Vec::new(),
        }
    }

    /// The jobs to run, each after the ones it needs: all of them, or
    /// `selected` and what they need.
    ///
    /// # Errors
    /// A job that isn't there, a `needs:` naming none, a cycle.
    pub fn order(&self, selected: &[String]) -> Result<Vec<String>, String> {
        let jobs = self.jobs();
        let mut out: Vec<String> = Vec::new();
        let roots: Vec<String> = if selected.is_empty() {
            jobs.iter().map(|(id, _)| id.clone()).collect()
        } else {
            selected.to_vec()
        };
        fn visit(
            wf: &Workflow,
            id: &str,
            trail: &mut Vec<String>,
            out: &mut Vec<String>,
        ) -> Result<(), String> {
            if out.iter().any(|o| o == id) {
                return Ok(());
            }
            if trail.iter().any(|t| t == id) {
                return Err(format!(
                    "jobs need each other in a cycle: {} → {id}",
                    trail.join(" → ")
                ));
            }
            let job = wf
                .job(id)
                .ok_or_else(|| format!("{}: no job `{id}`", wf.path.display()))?;
            trail.push(id.to_owned());
            for n in needs(job) {
                visit(wf, &n, trail, out)?;
            }
            trail.pop();
            out.push(id.to_owned());
            Ok(())
        }
        for id in &roots {
            visit(self, id, &mut Vec::new(), &mut out)?;
        }
        Ok(out)
    }
}

/// The jobs `job` needs (`needs:` as a string or a list).
#[must_use]
pub fn needs(job: &Value) -> Vec<String> {
    match job.get("needs") {
        Some(Value::Str(s)) => vec![s.clone()],
        Some(Value::Seq(items)) => items.iter().map(Value::text).collect(),
        _ => Vec::new(),
    }
}

/// The workflow files of the repository at `repo`
/// (`.github/workflows/*.yml` and `*.yaml`), sorted.
#[must_use]
pub fn discover(repo: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(repo.join(".github/workflows"))
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file() && matches!(p.extension().and_then(|e| e.to_str()), Some("yml" | "yaml"))
        })
        .collect();
    files.sort();
    files
}

/// The combinations of a `strategy.matrix` (expressions in it evaluated
/// already): the product of its lists, less `exclude`, with `include`
/// applied. A job with no matrix has one combination, null.
///
/// # Errors
/// A matrix that is not a map.
pub fn combinations(matrix: &Value) -> Result<Vec<Value>, String> {
    let entries = match matrix {
        Value::Null => return Ok(vec![Value::Null]),
        Value::Map(m) => m,
        _ => return Err("strategy.matrix is not a map".into()),
    };
    let list = |v: &Value| -> Vec<Value> {
        match v {
            Value::Seq(items) => items.clone(),
            Value::Null => Vec::new(),
            v => vec![v.clone()],
        }
    };
    let keys: Vec<&(String, Value)> = entries
        .iter()
        .filter(|(k, _)| k != "include" && k != "exclude")
        .collect();
    let mut combos: Vec<Vec<(String, Value)>> = if keys.is_empty() {
        Vec::new()
    } else {
        vec![Vec::new()]
    };
    for (key, values) in &keys {
        let values = list(values);
        combos = combos
            .into_iter()
            .flat_map(|c| {
                values.iter().map(move |v| {
                    let mut c = c.clone();
                    c.push((key.clone(), v.clone()));
                    c
                })
            })
            .collect();
    }
    let matches = |combo: &[(String, Value)], pattern: &Value| {
        pattern
            .entries()
            .iter()
            .all(|(k, v)| combo.iter().any(|(ck, cv)| ck == k && cv == v))
    };
    for ex in matrix.get("exclude").map(list).unwrap_or_default() {
        combos.retain(|c| !matches(c, &ex));
    }
    // An `include` entry extends every combination it does not contradict
    // in a key of the matrix proper, and is one of its own if there is none.
    let originals = combos.clone();
    let mut extra: Vec<Vec<(String, Value)>> = Vec::new();
    for inc in matrix.get("include").map(list).unwrap_or_default() {
        let mut used = false;
        for (combo, original) in combos.iter_mut().zip(&originals) {
            let fits = inc.entries().iter().all(|(k, v)| {
                original
                    .iter()
                    .find(|(ok, _)| ok == k)
                    .is_none_or(|(_, ov)| ov == v)
            });
            if fits {
                used = true;
                for (k, v) in inc.entries() {
                    match combo.iter_mut().find(|(ck, _)| ck == k) {
                        Some(e) => e.1 = v.clone(),
                        None => combo.push((k.clone(), v.clone())),
                    }
                }
            }
        }
        if !used {
            extra.push(inc.entries().to_vec());
        }
    }
    combos.extend(extra);
    Ok(combos.into_iter().map(Value::Map).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn combos(src: &str) -> Vec<String> {
        combinations(&yaml::parse(src).unwrap())
            .unwrap()
            .iter()
            .map(|c| {
                c.entries()
                    .iter()
                    .map(|(k, v)| format!("{k}={}", v.text()))
                    .collect::<Vec<_>>()
                    .join(",")
            })
            .collect()
    }

    #[test]
    fn a_matrix_is_the_product_of_its_lists() {
        assert_eq!(
            combos("os: [a, b]\nn: [1, 2]\n"),
            ["os=a,n=1", "os=a,n=2", "os=b,n=1", "os=b,n=2"]
        );
        assert_eq!(combinations(&Value::Null).unwrap(), [Value::Null]);
    }

    #[test]
    fn exclude_removes_and_include_extends_or_adds() {
        assert_eq!(
            combos(
                "os: [a, b]\nn: [1, 2]\nexclude:\n  - {os: b, n: 2}\ninclude:\n  - {os: a, extra: x}\n  - {color: green}\n  - {os: c, n: 9}\n"
            ),
            [
                "os=a,n=1,extra=x,color=green",
                "os=a,n=2,extra=x,color=green",
                "os=b,n=1,color=green",
                "os=c,n=9"
            ]
        );
        assert_eq!(combos("include:\n  - {a: 1}\n  - {a: 2}\n"), ["a=1", "a=2"]);
    }

    #[test]
    fn jobs_come_after_what_they_need() {
        let doc = yaml::parse(
            "on: [push, pull_request]\njobs:\n  c: {needs: [a, b]}\n  b: {needs: a}\n  a: {}\n  d: {}\n",
        )
        .unwrap();
        let wf = Workflow {
            path: "w.yml".into(),
            name: "w".into(),
            doc,
        };
        assert_eq!(wf.order(&[]).unwrap(), ["a", "b", "c", "d"]);
        assert_eq!(wf.order(&["b".into()]).unwrap(), ["a", "b"]);
        assert!(wf.order(&["zz".into()]).is_err());
        assert!(wf.triggered_by("push") && !wf.triggered_by("release"));
        let cyc = Workflow {
            doc: yaml::parse("jobs:\n  a: {needs: b}\n  b: {needs: a}\n").unwrap(),
            ..wf
        };
        assert!(cyc.order(&[]).unwrap_err().contains("cycle"));
    }
}
