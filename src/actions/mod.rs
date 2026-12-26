//! Run a repository's GitHub Actions workflows locally (`nixvm actions`).
//!
//! nixvm reads the workflow files itself ([`yaml`], [`workflow`]),
//! evaluates their `${{ }}` expressions ([`expr`]) and runs each job in a
//! disposable VM started from an OCI image ([`run`]): the job's steps are
//! processes of that VM, and nothing of it is left when the job is over.
//! No Docker, no GitHub: see `docs/actions.md` for what is and is not
//! covered.
//!
//! ```no_run
//! use nixvm::actions::{Options, run};
//!
//! let mut options = Options::new(".");
//! options.jobs = vec!["test".into()];
//! let reports = run(&options, &mut std::io::stdout())?;
//! # Ok::<(), String>(())
//! ```

pub mod commands;
pub mod expr;
mod guest;
mod run;
mod source;
pub mod value;
pub mod workflow;
pub mod yaml;

pub use run::{JobReport, Options, Status, list, run};
pub use value::Value;
