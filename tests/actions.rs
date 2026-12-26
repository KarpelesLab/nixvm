//! End-to-end: `nixvm actions` runs a workflow's jobs in VMs started from
//! the official Alpine image — steps and what they hand each other, a
//! matrix, `needs:`, a composite action of the repository, `hashFiles`.
//!
//! These pull an image, so they're skipped unless `NIXVM_OCI_TESTS=1`:
//!
//! ```text
//! NIXVM_OCI_TESTS=1 cargo test --features actions --test actions -- --nocapture
//! ```
#![cfg(all(feature = "actions", unix))]

use nixvm::actions::{Options, Status, run};

fn enabled() -> bool {
    let on = std::env::var_os("NIXVM_OCI_TESTS").is_some_and(|v| v == "1");
    if !on {
        eprintln!("NIXVM_OCI_TESTS not set; skipping the workflow tests");
    }
    on
}

/// The official Alpine image, from Google's mirror of Docker Hub.
fn alpine() -> String {
    let digest = nixvm::image::ALPINE.split('@').nth(1).unwrap();
    format!("mirror.gcr.io/library/alpine@{digest}")
}

/// A directory with `files` in it, removed when dropped.
struct Repo(std::path::PathBuf);

impl Repo {
    fn new(name: &str, files: &[(&str, &str)]) -> Self {
        let dir = std::env::temp_dir().join(format!("actions-test-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        for (path, text) in files {
            let file = dir.join(path);
            std::fs::create_dir_all(file.parent().unwrap()).unwrap();
            std::fs::write(file, text).unwrap();
        }
        Self(dir)
    }

    /// Run its workflows; the jobs' names and results, and the log.
    fn run(&self, change: impl FnOnce(&mut Options)) -> (Vec<(String, Status)>, String) {
        let mut opts = Options::new(&self.0);
        opts.image = Some(alpine());
        opts.network = Some(nixvm::Network::None);
        change(&mut opts);
        let mut log = Vec::new();
        let reports = run(&opts, &mut log).expect("run");
        let log = String::from_utf8_lossy(&log).into_owned();
        eprintln!("{log}");
        (
            reports.into_iter().map(|r| (r.job, r.status)).collect(),
            log,
        )
    }
}

impl Drop for Repo {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

const STEPS: &str = r#"
name: Steps
on: push
env:
  GREETING: hello
jobs:
  build:
    runs-on: ubuntu-latest
    outputs:
      version: ${{ steps.ver.outputs.version }}
    steps:
      - uses: actions/checkout@v4
      - run: cat data/file.txt
      - id: ver
        run: |
          echo "version=1.2.3" >> "$GITHUB_OUTPUT"
          echo "multi<<EOF" >> "$GITHUB_OUTPUT"
          echo "two" >> "$GITHUB_OUTPUT"
          echo "lines" >> "$GITHUB_OUTPUT"
          echo "EOF" >> "$GITHUB_OUTPUT"
          echo "EXTRA=from-file" >> "$GITHUB_ENV"
          mkdir -p "$RUNNER_TEMP/bin" && printf '#!/bin/sh\necho tool-ran\n' > "$RUNNER_TEMP/bin/mytool"
          chmod +x "$RUNNER_TEMP/bin/mytool"
          echo "$RUNNER_TEMP/bin" >> "$GITHUB_PATH"
          echo "::add-mask::sekrit"
      - name: Next step
        env:
          STEP: ${{ steps.ver.outputs.version }}-${{ env.GREETING }}-${{ secrets.TOKEN }}
        run: |
          echo "step=$STEP extra=$EXTRA"
          mytool
          echo "the password is sekrit"
          echo "multi=${{ join(fromJSON(toJSON(steps.ver.outputs.multi)), '') }}"
          echo "hash=${{ hashFiles('data/*.txt') }} none=${{ hashFiles('nope/**') }}."
      - name: Tolerated
        continue-on-error: true
        run: exit 3
      - name: Passed over
        if: github.event_name == 'release'
        run: echo not-this-one
      - name: In a directory
        working-directory: data
        shell: sh
        run: pwd
  test:
    needs: build
    runs-on: ubuntu-latest
    strategy:
      fail-fast: false
      matrix:
        n: [1, 2]
        include:
          - n: 2
            extra: more
    steps:
      - run: echo "n=${{ matrix.n }} extra=${{ matrix.extra }} v=${{ needs.build.outputs.version }}"
      - if: matrix.n == 2
        run: exit 1
      - if: failure()
        run: echo after-failure
      - if: always()
        run: echo "always-${{ job.status }}"
  after:
    needs: test
    runs-on: ubuntu-latest
    steps:
      - name: Not run
        run: echo never
  mac:
    runs-on: macos-latest
    steps:
      - name: Not run
        run: echo never
"#;

#[test]
fn steps_hand_each_other_outputs_and_jobs_follow_their_needs() {
    nixvm::env::Env::from_process().install();
    if !enabled() {
        return;
    }
    let repo = Repo::new(
        "steps",
        &[
            (".github/workflows/ci.yml", STEPS),
            ("data/file.txt", "file-content\n"),
        ],
    );
    let (jobs, log) = repo.run(|o| o.secrets.push(("TOKEN".into(), "t0ken".into())));
    assert_eq!(
        jobs,
        [
            ("build".to_owned(), Status::Success),
            ("test (1)".to_owned(), Status::Success),
            ("test (2, more)".to_owned(), Status::Failure),
            ("after".to_owned(), Status::Skipped),
            ("mac".to_owned(), Status::Skipped),
        ],
        "{log}"
    );
    for want in [
        "| file-content",
        "| step=1.2.3-hello-*** extra=from-file",
        "| tool-ran",
        "| the password is ***",
        "| multi=two\n",
        "    | lines",
        " none=.",
        "FAILED: exit code 3",
        "continue-on-error",
        "Passed over: skipped",
        "/data",
        "| n=1 extra= v=1.2.3",
        "| n=2 extra=more v=1.2.3",
        "| after-failure",
        "| always-success",
        "| always-failure",
    ] {
        assert!(log.contains(want), "no {want:?} in:\n{log}");
    }
    assert!(!log.contains("t0ken") && !log.contains("not-this-one") && !log.contains("never"));
    // A SHA-256 over the one file's digest.
    let hash = log
        .split("hash=")
        .nth(1)
        .unwrap()
        .split(' ')
        .next()
        .unwrap();
    assert_eq!(hash.len(), 64, "{log}");
}

const COMPOSITE: &str = r#"
on: push
jobs:
  only:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - id: greet
        uses: ./.github/actions/greet
        with:
          who: world
      - run: echo "got=${{ steps.greet.outputs.text }}"
      - uses: ./.github/actions/greet
        with:
          who: fail
      - name: After the failure
        run: echo unreached
  other:
    runs-on: ubuntu-latest
    steps:
      - run: echo other-job
"#;

const GREET: &str = r#"
name: Greet
inputs:
  who:
    required: true
  greeting:
    default: Hello
outputs:
  text:
    value: ${{ steps.say.outputs.text }}
runs:
  using: composite
  steps:
    - id: say
      shell: sh
      run: |
        echo "text=${{ inputs.greeting }}, ${{ inputs.who }}" >> "$GITHUB_OUTPUT"
        test -f "${{ github.action_path }}/action.yml" && echo action-path-ok
    - if: inputs.who == 'fail'
      shell: sh
      run: exit 7
"#;

#[test]
fn a_composite_action_of_the_repository_runs_its_steps() {
    nixvm::env::Env::from_process().install();
    if !enabled() {
        return;
    }
    let repo = Repo::new(
        "composite",
        &[
            (".github/workflows/ci.yml", COMPOSITE),
            (".github/actions/greet/action.yml", GREET),
        ],
    );
    let (jobs, log) = repo.run(|o| o.jobs = vec!["only".into()]);
    assert_eq!(jobs, [("only".to_owned(), Status::Failure)], "{log}");
    for want in [
        "      | action-path-ok",
        "| got=Hello, world",
        "FAILED: exit code 7",
    ] {
        assert!(log.contains(want), "no {want:?} in:\n{log}");
    }
    assert!(
        !log.contains("unreached") && !log.contains("other-job"),
        "{log}"
    );
}
