//! X11 apps on the built-in display, through the guest's own Xwayland:
//! rootless, each X window its own `wl_surface`, with nixvm's compositor as
//! the Wayland side and nixvm's window manager ([`super::xwm`]) as the X
//! side — the way wlroots, weston and kwin host Xwayland.
//!
//! nixvm makes the X display's socket (`/tmp/.X11-unix/X0`) itself, so
//! clients can connect from the moment the guest starts, and two socket
//! pairs: Xwayland's connection to the compositor (`WAYLAND_SOCKET`) and the
//! window manager's connection to Xwayland (`-wm`). PID 1 starts with the
//! three open ([`FD_LISTEN`], [`FD_WM`], [`FD_WAYLAND`]) under a shell that
//! starts Xwayland on them in the background and then `exec`s the guest's
//! command with them closed ([`wrap_command`]): Xwayland is a guest process
//! like any other, the command's child.
//!
//! This module is the compositor's half: `xwayland_shell_v1` (only offered
//! to Xwayland's own connection), which ties an X window to its surface by
//! a serial both sides hear of, and how such a surface takes its place in
//! the scene — where its X window is, managed windows stacked with the
//! Wayland toplevels, override-redirect ones (menus, tooltips) above them
//! like popups.

use std::collections::HashMap;

use super::server::{Compositor, Data, Iface, Role, SurfRef};
use super::wire::{self, Args, ProtoError};

/// The descriptor PID 1 gets the X display's listening socket on.
pub const FD_LISTEN: i32 = 3;
/// The window manager's connection to Xwayland (Xwayland's `-wm`).
pub const FD_WM: i32 = 4;
/// Xwayland's connection to the compositor (its `WAYLAND_SOCKET`).
pub const FD_WAYLAND: i32 = 5;

/// The X display nixvm serves, and its socket.
pub const DISPLAY: &str = ":0";
pub const SOCKET: &str = "/tmp/.X11-unix/X0";

/// `argv` (the guest's command) run under a shell that first starts
/// Xwayland (the program at `xwayland`) in the background on the
/// descriptors nixvm made, then `exec`s `argv` without them. Xwayland's own
/// output goes to the guest's stderr only with `log`.
#[must_use]
pub fn wrap_command(xwayland: &str, argv: Vec<String>, log: bool) -> Vec<String> {
    let quiet = if log { "" } else { " >/dev/null 2>&1" };
    let script = format!(
        "WAYLAND_SOCKET={FD_WAYLAND} {xwayland} {DISPLAY} -rootless -noreset -nolisten tcp \
         -listenfd {FD_LISTEN} -wm {FD_WM} </dev/null{quiet} & \
         exec \"$@\" {FD_LISTEN}<&- {FD_WM}<&- {FD_WAYLAND}<&-"
    );
    let mut out = vec![
        "/bin/sh".to_string(),
        "-c".to_string(),
        script,
        "sh".to_string(),
    ];
    out.extend(argv);
    out
}

/// Where an X window is, as the window manager last heard.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct XView {
    pub x: i32,
    pub y: i32,
    /// Mapped on the X side.
    pub mapped: bool,
    /// Shown above the toplevels, at its own position (override-redirect,
    /// or a menu or tooltip).
    pub popup: bool,
}

/// The compositor's knowledge of Xwayland's windows.
#[derive(Debug, Default)]
pub struct XwlState {
    /// Xwayland's connection (the only one offered `xwayland_shell_v1`).
    pub client: Option<u32>,
    /// X windows, by id.
    pub views: HashMap<u32, XView>,
    /// The surface each X window is shown in.
    pub surfaces: HashMap<u32, SurfRef>,
    /// Surface serials Xwayland set, not yet matched with a window.
    pub serials: HashMap<u64, SurfRef>,
}

fn bad_op(obj: u32) -> ProtoError {
    ProtoError::new(obj, wire::ERR_INVALID_METHOD, "bad opcode")
}

impl Compositor {
    /// Whether client `cid` is Xwayland.
    pub(super) fn is_xwayland(&self, cid: u32) -> bool {
        self.xwl.client == Some(cid)
    }

    pub(super) fn req_xwayland_shell(
        &mut self,
        cid: u32,
        obj: u32,
        op: u16,
        a: &mut Args,
    ) -> Result<(), ProtoError> {
        match op {
            0 => {
                self.destroy(cid, obj);
            }
            1 => {
                let id = a.uint()?;
                let sid = a.uint()?;
                self.expect(cid, sid, Iface::Surface)?;
                if !matches!(
                    self.surface((cid, sid)).map(|s| &s.role),
                    Some(Role::None | Role::Xwl(_))
                ) {
                    return Err(ProtoError::new(obj, 0, "surface already has a role"));
                }
                self.create(cid, id, Iface::XwaylandSurface, 1, Data::Surface(sid))?;
            }
            _ => return Err(bad_op(obj)),
        }
        Ok(())
    }

    pub(super) fn req_xwayland_surface(
        &mut self,
        cid: u32,
        obj: u32,
        op: u16,
        a: &mut Args,
    ) -> Result<(), ProtoError> {
        let sid = self.target(cid, obj)?;
        match op {
            0 => {
                let lo = a.uint()?;
                let hi = a.uint()?;
                let serial = u64::from(hi) << 32 | u64::from(lo);
                if self.xwl.serials.len() < 4096 {
                    self.xwl.serials.insert(serial, (cid, sid));
                }
            }
            1 => {
                self.destroy(cid, obj);
            }
            _ => return Err(bad_op(obj)),
        }
        Ok(())
    }

    /// Show X window `xid` in surface `s` (Xwayland's), once the window
    /// manager matched the two.
    pub(super) fn xwl_bind(&mut self, s: SurfRef, xid: u32) {
        if !self.is_xwayland(s.0) {
            return;
        }
        let Some(surf) = self.surface_mut(s) else {
            return;
        };
        match surf.role {
            Role::None => surf.role = Role::Xwl(xid),
            Role::Xwl(old) if old == xid => {}
            _ => return,
        }
        if let Some(old) = self.xwl.surfaces.insert(xid, s)
            && old != s
        {
            self.unmap(old);
        }
        self.xwl_refresh(xid);
    }

    /// The surface X window `xid` shows in, if it has one now.
    pub(super) fn xwl_surface(&self, xid: u32) -> Option<SurfRef> {
        let s = *self.xwl.surfaces.get(&xid)?;
        matches!(self.surface(s).map(|x| &x.role), Some(Role::Xwl(w)) if *w == xid).then_some(s)
    }

    /// The X window surface `s` shows, if it is one.
    pub(super) fn xwl_window(&self, s: SurfRef) -> Option<u32> {
        match self.surface(s)?.role {
            Role::Xwl(xid) => Some(xid),
            _ => None,
        }
    }

    /// The window manager's news about X window `xid`.
    pub(super) fn xwl_update(&mut self, xid: u32, view: XView) {
        let old = self.xwl.views.insert(xid, view);
        if old == Some(view) {
            return;
        }
        if old.is_some_and(|o| (o.x, o.y) != (view.x, view.y)) {
            self.scene_dirty = true;
        }
        if old.is_some_and(|o| o.popup != view.popup)
            && let Some(s) = self.xwl_surface(xid)
        {
            // Moves between the toplevels and the popups.
            self.unmap(s);
        }
        self.xwl_refresh(xid);
    }

    /// X window `xid` is gone.
    pub(super) fn xwl_forget(&mut self, xid: u32) {
        self.xwl.views.remove(&xid);
        if let Some(s) = self.xwl_surface(xid) {
            self.unmap(s);
        }
        self.xwl.surfaces.remove(&xid);
    }

    /// Put X window `xid`'s surface in the scene, or take it out, as its
    /// window's state and its buffer say.
    pub(super) fn xwl_refresh(&mut self, xid: u32) {
        let Some(s) = self.xwl_surface(xid) else {
            return;
        };
        let view = self.xwl.views.get(&xid).copied().unwrap_or_default();
        let show = view.mapped && self.surface(s).is_some_and(|x| x.has_buffer);
        let shown = self.stack.contains(&s) || self.popups.contains(&s);
        if show && !shown {
            if view.popup {
                self.popups.push(s);
            } else {
                self.stack.push(s);
            }
            self.scene_dirty = true;
            self.update_focus();
            self.update_pointer();
        } else if !show && shown {
            self.unmap(s);
        }
    }

    /// Raise X window `xid` to the top of the toplevels (and the keyboard).
    pub(super) fn xwl_raise(&mut self, xid: u32) {
        let Some(s) = self.xwl_surface(xid) else {
            return;
        };
        if let Some(i) = self.stack.iter().position(|&x| x == s)
            && i + 1 != self.stack.len()
        {
            let s = self.stack.remove(i);
            self.stack.push(s);
            self.scene_dirty = true;
            self.update_focus();
        }
    }

    /// Surface `s` is going away: forget it shows an X window.
    pub(super) fn xwl_surface_gone(&mut self, s: SurfRef) {
        if let Some(xid) = self.xwl_window(s)
            && self.xwl.surfaces.get(&xid) == Some(&s)
        {
            self.xwl.surfaces.remove(&xid);
        }
        self.xwl.serials.retain(|_, v| *v != s);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_command_runs_after_xwayland_without_its_descriptors() {
        let argv = wrap_command(
            "/usr/bin/Xwayland",
            vec!["xterm".into(), "-e".into()],
            false,
        );
        assert_eq!(&argv[..2], &["/bin/sh", "-c"]);
        assert!(argv[2].starts_with("WAYLAND_SOCKET=5 /usr/bin/Xwayland :0 -rootless"));
        assert!(argv[2].contains("-listenfd 3 -wm 4"));
        assert!(argv[2].ends_with("exec \"$@\" 3<&- 4<&- 5<&-"));
        assert_eq!(&argv[3..], &["sh", "xterm", "-e"]);
    }
}
