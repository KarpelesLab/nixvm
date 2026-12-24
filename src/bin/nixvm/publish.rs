//! `nixvm run -p`: ports of the guest published on the host (see
//! docs/publish.md). The option's parsing is `nixvm::sandbox::Publish`'s.

use std::process::ExitCode;

use nixvm::Sandbox;
use nixvm::sandbox::{Publish, SandboxBuilder};

/// `-p`/`--publish`'s value, one more port published by `builder`.
pub(super) fn option(
    builder: SandboxBuilder,
    value: Option<&String>,
) -> Result<SandboxBuilder, ExitCode> {
    let Some(value) = value else {
        eprintln!("nixvm: --publish needs [host_ip:][host_port:]guest_port");
        return Err(ExitCode::FAILURE);
    };
    match value.parse::<Publish>() {
        Ok(port) => Ok(builder.publish(port)),
        Err(e) => {
            eprintln!("nixvm: --publish {e}");
            Err(ExitCode::FAILURE)
        }
    }
}

/// Bind `sandbox`'s published ports before anything of the guest runs, and
/// say on stderr where each listens (the port the system chose, when it
/// did): one line each, `nixvm: published 127.0.0.1:8080 -> 80/tcp`.
pub(super) fn open(sandbox: &Sandbox) -> Result<(), ExitCode> {
    match sandbox.publish_ports() {
        Ok(ports) => {
            for port in ports {
                eprintln!("nixvm: published {port}");
            }
            Ok(())
        }
        Err(e) => {
            eprintln!("nixvm: {e}");
            Err(ExitCode::FAILURE)
        }
    }
}
