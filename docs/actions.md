# GitHub Actions workflows, locally

`nixvm actions` runs the workflows of a repository on your machine: each job
in a VM of its own, started from an OCI image and gone when the job is over.
There is no Docker daemon and nothing is asked of GitHub but the actions a
step `uses:`. nixvm reads the workflow files itself, evaluates their
`${{ }}` expressions, and runs the steps as processes of the job's VM.

Build with the `actions` feature (it brings `oci` and `fetch`):

```sh
cargo build --release --features actions
cd my-project
nixvm actions --list            # the workflows, their jobs
nixvm actions                   # every workflow that runs on `push`
nixvm actions ci -j test        # job `test` of ci.yml, and the jobs it needs
nixvm actions -e workflow_dispatch --input level=debug release.yml
```

The log is the steps' output, a line for each step and job, and a count at
the end. The exit status is a failure if a job failed.

```text
workflow CI (./.github/workflows/ci.yml)
job test (1.80) (image ghcr.io/catthehacker/ubuntu:act-latest)
  * actions/checkout@v4
    ok (0.2s)
  * Run cargo test
    | running 12 tests
    ...
    ok (41.3s)
job test (1.80): success (44.0s)
1 job(s): 1 succeeded, 0 failed, 0 skipped
```

## Options

| Option | |
|---|---|
| `WORKFLOW...` | Workflow files, or names in `.github/workflows` (`ci.yml`, `ci`). Without any: every workflow whose `on:` names the event. |
| `-l`, `--list` | List the workflows and jobs; run nothing. |
| `-j`, `--job ID` | Run this job and the jobs it `needs:`. Repeatable. |
| `-e`, `--event NAME` | The event (`push` unless said). Branch, tag and path filters of `on:` are not looked at. |
| `--event-file FILE` | The event's payload (JSON): `github.event`, and the file `GITHUB_EVENT_PATH` names. |
| `-C`, `--repo DIR` | The repository; the current directory unless said. |
| `-P LABEL=IMAGE` | The image a `runs-on:` label starts. Repeatable. |
| `--image IMAGE` | One image for every Linux job, whatever its `runs-on:` label. |
| `-s`, `--secret NAME[=VALUE]` | A secret (`secrets.NAME`); without a value, taken from nixvm's environment. Masked in the log. |
| `--var NAME=VALUE` | A configuration variable (`vars.NAME`). |
| `--env NAME=VALUE` | An environment variable for every job. |
| `--input NAME=VALUE` | An input (`inputs.NAME`); the others have the defaults `on.<event>.inputs` declares. |
| `--matrix KEY=VALUE` | Only the matrix combinations with this value. |
| `--no-network`, `--allow-host NAME` | What jobs can reach. **Jobs reach the host's network unless told otherwise** (a build with no network is rarely one), unlike `nixvm run`; see [network](network.md) for `--allow-host`. |
| `--cpus N`, `--mem SIZE` | Each job's VM. Four CPUs unless said (fewer on a host with fewer), as a hosted runner has. |
| `--pull missing\|always\|never` | As `nixvm run --pull` for the images; `always` also downloads the actions again. |
| `--scratch DIR` | Where jobs' working directories are made, and removed; the temporary directory unless said. On the repository's filesystem, the checkout's source is hard links instead of copies. |

## Images

A job runs in the image of its `container:`, else the one `-P` gives its
`runs-on:` label, else the one `--image` names, else this one:

| `runs-on:` | Image |
|---|---|
| `ubuntu-latest` | `ghcr.io/catthehacker/ubuntu:act-latest` |
| `ubuntu-24.04`, `ubuntu-22.04`, `ubuntu-20.04` | `ghcr.io/catthehacker/ubuntu:act-24.04`, … |

These are the images [act](https://github.com/nektos/act) uses: a small
Ubuntu with node, git and the usual build tools, not GitHub's full runner
image (tens of gigabytes). A tool a workflow expects from the hosted runner
may be missing: install it in a step, or name an image that has it
(`-P ubuntu-latest=my/image`). Any image with `/bin/sh` will do; steps that
`uses:` a JavaScript action need `node` in it, and remote actions `tar`.

A job whose `runs-on:` is macOS or Windows is skipped. Another label with no
image is an error that says which `-P` to give.

## What a job gets, and what is left of it

* **A VM of its own**, with the image's files under a writable layer. It is
  stopped when the job ends; nothing it installed or changed survives.
* **A working directory** (`/home/runner/work`, with the workspace, the
  runner's temporary directory and the actions in it): a directory made
  under `--scratch` for the job and removed after it. The host reads and
  writes nothing in it while the job runs. Scripts, the files
  `GITHUB_OUTPUT` and `GITHUB_ENV` name, an action's `action.yml`: all go in
  and come out through processes of the guest, so a symlink a step plants
  there leads nowhere on the host.
* **The repository, read-only**, which `actions/checkout` copies into the
  workspace: the files git tracks and those it neither tracks nor ignores,
  *as they are in your working tree* (uncommitted changes included), and
  `.git`. Ignored files (build output, a local `.env`) are not shown to the
  job. The copy the job works on is its own: **a job never changes your
  working tree.**
* **Secrets** only as given with `-s`. `secrets.GITHUB_TOKEN` and
  `github.token` are empty unless you pass one.

`NIXVM_ACTIONS=true` is set for every step, for a workflow that wants to know
(`if: ${{ !env.NIXVM_ACTIONS }}`).

## What is read of a workflow

* `on:` (which events), `env:`, `defaults.run`, `jobs`.
* Jobs: `needs:` (jobs run one after another, each after the ones it needs,
  with `needs.<id>.result` and `.outputs`), `if:`, `runs-on:`, `container:`
  (its `image` and `env`), `strategy.matrix` with `include`, `exclude` and
  `fail-fast`, `env:`, `outputs:`, `timeout-minutes`, `continue-on-error`.
* Steps: `run:` with `shell:` (`bash`, `sh`, `python`, `pwsh`, or a command
  line with `{0}`) and `working-directory:`, `uses:` with `with:`, `id:`,
  `name:`, `if:`, `env:`, `continue-on-error`, `timeout-minutes`.
* Expressions: the contexts `github`, `env`, `vars`, `secrets`, `inputs`,
  `matrix`, `strategy`, `needs`, `steps`, `job`, `runner`; the operators; the
  functions `contains`, `startsWith`, `endsWith`, `format`, `join`, `toJSON`,
  `fromJSON`, `hashFiles`, `success`, `failure`, `always`, `cancelled`.
* Workflow commands on a step's output (`::set-output`, `::save-state`,
  `::add-mask`, `::group`, `::error`, `::warning`, `::notice`,
  `::stop-commands`) and the files `GITHUB_OUTPUT`, `GITHUB_ENV`,
  `GITHUB_PATH` and `GITHUB_STATE`.

### Actions (`uses:`)

| | |
|---|---|
| `actions/checkout` | Built in: copies the repository's working tree (above). `path:` is honoured; `ref:` and another `repository:` are not. |
| `owner/repo[/path]@ref` | Downloaded from github.com as a tarball (kept under `~/.nixvm/actions`), unpacked in the guest. JavaScript actions (`using: node*`) run with the image's `node`, with their `pre:` and `post:`; composite actions run their steps. Public repositories only. |
| `./path` | An action of the repository, from the workspace (after a checkout). |
| `actions/cache`, `actions/upload-artifact`, `actions/download-artifact`, `actions/upload-pages-artifact`, `actions/deploy-pages` | Passed over with a notice: they only talk to GitHub's own services. A step that reads `steps.<id>.outputs.cache-hit` sees it empty. |

## Not covered

* `services:`, Docker container actions (`using: docker`, `docker://…`) and
  jobs that call a reusable workflow (`jobs.<id>.uses`): the job or step
  fails saying so.
* Jobs run one at a time, a matrix's combinations too (`max-parallel` is 1).
* `on:` filters (branches, paths), `concurrency:`, `permissions:`,
  `environment:` are not looked at.
* The GitHub services behind a hosted run: the cache, artifacts, OIDC
  tokens, the job summary page (`GITHUB_STEP_SUMMARY` is a file nobody
  reads).
* YAML: tags and several documents in a file.

## From a program

```rust
use nixvm::actions::{Options, Status, run};

let mut options = Options::new("/home/me/project");
options.jobs = vec!["test".into()];
options.network = Some(nixvm::Network::None);
let reports = run(&options, &mut std::io::stdout())?;
let ok = reports.iter().all(|r| r.status != Status::Failure);
# Ok::<(), String>(())
```
