//! Console inspection and direct input. Live display and sound use RFB.

use std::io::Write;

use crate::console::{Input, PixelFormat};

use super::{Controller, Data};

pub(super) fn command(ctl: &Controller, args: &[&str], params: &[&str]) -> Result<String, String> {
    let c = ctl.console().ok_or("no console attached")?;
    let code = |s: &str| s.parse::<u32>().map_err(|_| "invalid input code");
    let coord = |s: &str| {
        s.parse::<f64>()
            .ok()
            .filter(|n| n.is_finite())
            .ok_or("invalid coordinate")
    };
    let down = |s: &str| match s {
        "down" => Ok(true),
        "up" => Ok(false),
        _ => Err("expected down or up"),
    };
    let ev = match args {
        [] | ["status"] => {
            let (w, h) = c.screen.as_ref().map_or((0, 0), |s| s.size());
            return Ok(format!(
                "width {w}\nheight {h}\ninput {}\nclipboard {}\naudio-out {}\naudio-in {}\n",
                c.controls.is_some(),
                c.clipboard.is_some(),
                c.audio_out.is_some(),
                c.audio_in.is_some()
            ));
        }
        ["resize", w, h] => {
            let (width, height) = (code(w)?, code(h)?);
            if !(1..=8192).contains(&width) || !(1..=8192).contains(&height) {
                return Err("screen dimensions must be in 1..8192".into());
            }
            c.screen
                .ok_or("no screen attached")?
                .request_size(width, height);
            return Ok(String::new());
        }
        ["clipboard", "set"] if params.len() == 1 => {
            c.clipboard.ok_or("no clipboard attached")?.set(params[0]);
            return Ok(String::new());
        }
        ["clipboard"] | ["clipboard", "get"] => {
            return Ok(c
                .clipboard
                .ok_or("no clipboard attached")?
                .get()
                .unwrap_or_default());
        }
        ["key", key, state] => Input::Key {
            code: code(key)?,
            pressed: down(state)?,
        },
        ["button", btn, state] => Input::PointerButton {
            button: code(btn)?,
            pressed: down(state)?,
        },
        ["move", x, y] => Input::PointerMove {
            x: coord(x)?,
            y: coord(y)?,
        },
        ["leave"] => Input::PointerLeave,
        ["scroll", x, y] => Input::Scroll {
            dx: coord(x)?,
            dy: coord(y)?,
        },
        _ => return Err("unknown console command".into()),
    };
    c.controls.ok_or("no input attached")?.input(ev);
    Ok(String::new())
}

/// Return a binary PPM image, copying pixels out before doing any I/O so
/// a slow reader cannot tie up the display lock.
pub(super) fn frame(ctl: &Controller, mut out: Data) -> Result<(), String> {
    let screen = ctl
        .console()
        .and_then(|c| c.screen)
        .ok_or("no screen attached")?;
    let mut image = Vec::new();
    screen.frame(u64::MAX, &mut |f| {
        let width = f.width as usize;
        if width == 0 || f.height == 0 || (f.stride as usize) < width * 4 {
            return;
        }
        let header = format!("P6\n{} {}\n255\n", f.width, f.height);
        image.extend_from_slice(header.as_bytes());
        for y in 0..f.height as usize {
            let start = y * f.stride as usize;
            let Some(row) = f.data.get(start..start + width * 4) else {
                image.clear();
                return;
            };
            for p in row.as_chunks::<4>().0 {
                match f.format {
                    PixelFormat::Rgba8888 => image.extend_from_slice(&p[..3]),
                    PixelFormat::Bgrx8888 => image.extend_from_slice(&[p[2], p[1], p[0]]),
                }
            }
        }
    });
    if image.is_empty() {
        return Err("no screen image available".into());
    }
    out.write_all(&image).map_err(|e| e.to_string())
}
