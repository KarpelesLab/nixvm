//! The VNC listener of `--vnc`: owned by the original CLI process, which
//! keeps it (as the supervisor) across live updates, and changed at run
//! time by the control socket's `vnc status|enable|disable|password|
//! disconnect` commands. A worker relays those to its supervisor.

/// Where a listener goes when given no address and none was used before.
#[cfg(feature = "vnc")]
pub(super) const DEFAULT_ADDR: &str = "127.0.0.1:5900";

/// What new viewers must give.
#[cfg(feature = "vnc")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Auth {
    /// Not chosen: a TCP listener gets a random password, a Unix socket
    /// (its owner's only) none.
    Unset,
    /// No authentication, explicitly (`--vnc-no-password`, `vnc password
    /// none`): every local user can connect to a TCP listener.
    None,
    Password(String),
}

/// What [`start`] did.
#[cfg(feature = "vnc")]
pub(super) struct Started {
    /// Where it listens.
    pub addr: String,
    /// The password it made up, with [`Auth::Unset`] on TCP.
    pub generated: Option<String>,
    /// A TCP listener with no password at all.
    pub open: bool,
}

#[cfg(feature = "vnc")]
mod imp {
    use super::{Auth, DEFAULT_ADDR, Started};
    use nixvm::console::Console;
    use nixvm::vnc;
    use std::fmt::Write as _;
    use std::sync::Mutex;

    struct State {
        /// The console to serve; `None` without a screen.
        console: Option<Console>,
        /// The last address listened on.
        addr: Option<String>,
        auth: Auth,
        server: Option<vnc::Server>,
        /// Whether the server listens on TCP (else a Unix socket).
        tcp: bool,
    }

    static STATE: Mutex<Option<State>> = Mutex::new(None);

    /// Keep `console` (if it has a screen) for the run's listener.
    pub(in super::super) fn install(console: Option<Console>, auth: Auth) {
        *STATE.lock().unwrap() = Some(State {
            console: console.filter(|c| c.screen.is_some()),
            addr: None,
            auth,
            server: None,
            tcp: false,
        });
    }

    /// Whether a listener can be controlled: [`install`]ed with a screen.
    pub(in super::super) fn available() -> bool {
        STATE
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|s| s.console.is_some())
    }

    /// Stop listening (at the end of the run: a Unix socket's path goes).
    pub(in super::super) fn shutdown() {
        let server = STATE.lock().unwrap().as_mut().and_then(|s| s.server.take());
        drop(server);
    }

    fn not_installed() -> String {
        "no VNC listener to control here".to_owned()
    }

    /// Listen on `addr` (else the last address, else 127.0.0.1:5900), with
    /// the same rules as `--vnc`: an address other machines can reach needs
    /// a password, and a TCP one without a password chosen gets a random one.
    pub(in super::super) fn start(addr: Option<&str>) -> Result<Started, String> {
        let mut lock = STATE.lock().unwrap();
        let state = lock.as_mut().ok_or_else(not_installed)?;
        start_locked(state, addr)
    }

    fn start_locked(state: &mut State, addr: Option<&str>) -> Result<Started, String> {
        if let Some(server) = &state.server {
            return Err(format!(
                "VNC is already listening on {}: disable it first",
                server.addr()
            ));
        }
        let addr = addr
            .map(str::to_owned)
            .or_else(|| state.addr.clone())
            .unwrap_or_else(|| DEFAULT_ADDR.to_owned());
        if !vnc::is_local(&addr) && !matches!(state.auth, Auth::Password(_)) {
            return Err(format!(
                "{addr} can be reached from other machines: set a VNC password \
                 (or listen on 127.0.0.1 or a Unix socket)"
            ));
        }
        let console = state
            .console
            .clone()
            .ok_or("the VM has no screen: start it with --display WxH, --kms WxH or --vnc")?;
        let listener =
            vnc::Listener::bind(&addr).map_err(|e| format!("can't listen on {addr}: {e}"))?;
        let tcp = matches!(listener, vnc::Listener::Tcp(_));
        // Every local user can reach a loopback port: without a password of
        // its own, a TCP listener gets one. A Unix socket is its owner's
        // only (mode 0600, peer UID checked) and needs none.
        let generated = (tcp && state.auth == Auth::Unset).then(one_time_password);
        if let Some(pw) = &generated {
            state.auth = Auth::Password(pw.clone());
        }
        let password = match &state.auth {
            Auth::Password(pw) => Some(pw.clone()),
            Auth::Unset | Auth::None => None,
        };
        let open = tcp && password.is_none();
        let opts = vnc::Options {
            password,
            ..vnc::Options::default()
        };
        let server = vnc::serve(console, listener, opts).map_err(|e| e.to_string())?;
        let addr = server.addr().to_owned();
        state.addr = Some(addr.clone());
        state.tcp = tcp;
        state.server = Some(server);
        Ok(Started {
            addr,
            generated,
            open,
        })
    }

    /// `vnc ARGS...` from the control socket.
    pub(in super::super) fn command(args: &[&str], params: &[&str]) -> Result<String, String> {
        let mut lock = STATE.lock().unwrap();
        let state = lock.as_mut().ok_or_else(not_installed)?;
        if !params.is_empty() && args != ["password", "set"] {
            return Err("unexpected arguments".to_owned());
        }
        match args {
            ["status"] => {
                let yes = |b| if b { "yes" } else { "no" };
                let auth = match (&state.server, &state.auth) {
                    (Some(s), _) if s.has_password() => "password",
                    (Some(_), _) | (None, Auth::None) => "none",
                    (None, Auth::Password(_)) => "password",
                    (None, Auth::Unset) => "unset",
                };
                let addr = state.server.as_ref().map_or_else(
                    || {
                        state
                            .addr
                            .clone()
                            .unwrap_or_else(|| DEFAULT_ADDR.to_owned())
                    },
                    |s| s.addr().to_owned(),
                );
                Ok(format!(
                    "listening {}\naddress {addr}\nauth {auth}\nviewers {}\ncontrol {}\n",
                    yes(state.server.is_some()),
                    state.server.as_ref().map_or(0, vnc::Server::clients),
                    yes(state.console.is_some()),
                ))
            }
            ["enable"] | ["enable", _] => {
                let started = start_locked(state, args.get(1).copied())?;
                let mut reply = format!("listening yes\naddress {}\n", started.addr);
                if let Some(pw) = started.generated {
                    let _ = writeln!(reply, "password {pw}");
                }
                if started.open {
                    let _ = writeln!(reply, "warning {}", open_warning());
                }
                Ok(reply)
            }
            ["disable"] => {
                let server = state.server.take();
                drop(lock);
                drop(server);
                Ok("listening no\n".to_owned())
            }
            ["disconnect"] => {
                if let Some(server) = &state.server {
                    server.disconnect();
                }
                Ok(String::new())
            }
            ["password", "set"] => {
                let [pw] = params else {
                    return Err("vnc password set takes the password as its parameter".into());
                };
                let pw = pw.trim_end_matches(['\r', '\n']);
                if pw.is_empty() {
                    return Err(
                        "an empty VNC password: use `vnc password none` for none".to_owned()
                    );
                }
                set(state, Auth::Password(pw.to_owned()));
                Ok(if pw.len() > 8 {
                    "warning VNC passwords are 8 bytes; the rest is ignored\n".to_owned()
                } else {
                    String::new()
                })
            }
            ["password", "generate"] => {
                let pw = one_time_password();
                set(state, Auth::Password(pw.clone()));
                Ok(format!("password {pw}\n"))
            }
            ["password", "none"] => {
                if let Some(server) = &state.server
                    && !vnc::is_local(server.addr())
                {
                    return Err(format!(
                        "{} can be reached from other machines: it keeps a password",
                        server.addr()
                    ));
                }
                set(state, Auth::None);
                Ok(if state.server.is_some() && state.tcp {
                    format!("warning {}\n", open_warning())
                } else {
                    String::new()
                })
            }
            _ => Err(
                "expected vnc status | enable [ADDR] | disable | disconnect | \
                 password set|none|generate"
                    .to_owned(),
            ),
        }
    }

    fn set(state: &mut State, auth: Auth) {
        if let Some(server) = &state.server {
            server.set_password(match &auth {
                Auth::Password(pw) => Some(pw.clone()),
                Auth::Unset | Auth::None => None,
            });
        }
        state.auth = auth;
    }

    pub(in super::super) fn open_warning() -> &'static str {
        "VNC has no password: any local user can connect and use the VM's screen, \
         keyboard and pointer"
    }

    /// A random 8-character VNC password (VNC uses no more), from the
    /// OS's generator.
    pub(in super::super) fn one_time_password() -> String {
        const ALPHABET: &[u8] = b"abcdefghijkmnopqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789";
        let mut pw = String::with_capacity(8);
        while pw.len() < 8 {
            let mut b = [0u8; 16];
            nixvm::entropy::fill(&mut b);
            // Only bytes below a multiple of the alphabet's size: no bias.
            let limit = 256 - 256 % ALPHABET.len();
            for &x in b.iter().filter(|&&x| usize::from(x) < limit) {
                if pw.len() < 8 {
                    pw.push(char::from(ALPHABET[usize::from(x) % ALPHABET.len()]));
                }
            }
        }
        pw
    }
}

#[cfg(feature = "vnc")]
pub(super) use imp::*;

#[cfg(not(feature = "vnc"))]
mod imp {
    pub(in super::super) fn available() -> bool {
        false
    }

    pub(in super::super) fn command(_: &[&str], _: &[&str]) -> Result<String, String> {
        Err("this nixvm was built without the `vnc` feature".to_owned())
    }
}

#[cfg(not(feature = "vnc"))]
pub(super) use imp::*;
