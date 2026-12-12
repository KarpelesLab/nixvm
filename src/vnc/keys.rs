//! What a VNC viewer's keys are as Linux input: X keysyms (what plain RFB
//! key events carry) on a US layout, and the XT scancodes QEMU's extended
//! key events carry.

/// `KEY_LEFTSHIFT`.
pub const KEY_LEFTSHIFT: u32 = 42;
/// `KEY_RIGHTSHIFT`.
pub const KEY_RIGHTSHIFT: u32 = 54;

/// The US-layout key typing ASCII `c`, and whether it takes Shift.
fn ascii(c: u8) -> Option<(u32, bool)> {
    const ROW: &[(u8, u8, u32)] = &[
        (b'1', b'!', 2),
        (b'2', b'@', 3),
        (b'3', b'#', 4),
        (b'4', b'$', 5),
        (b'5', b'%', 6),
        (b'6', b'^', 7),
        (b'7', b'&', 8),
        (b'8', b'*', 9),
        (b'9', b'(', 10),
        (b'0', b')', 11),
        (b'-', b'_', 12),
        (b'=', b'+', 13),
        (b'[', b'{', 26),
        (b']', b'}', 27),
        (b';', b':', 39),
        (b'\'', b'"', 40),
        (b'`', b'~', 41),
        (b'\\', b'|', 43),
        (b',', b'<', 51),
        (b'.', b'>', 52),
        (b'/', b'?', 53),
        (b' ', b' ', 57),
    ];
    // KEY_A.. in QWERTY order.
    const LETTERS: [u32; 26] = [
        30, 48, 46, 32, 18, 33, 34, 35, 23, 36, 37, 38, 50, 49, 24, 25, 16, 19, 31, 20, 22, 47, 17,
        45, 21, 44,
    ];
    if c.is_ascii_lowercase() {
        return Some((LETTERS[usize::from(c - b'a')], false));
    }
    if c.is_ascii_uppercase() {
        return Some((LETTERS[usize::from(c - b'A')], true));
    }
    ROW.iter().find_map(|&(plain, shifted, code)| {
        if c == plain {
            Some((code, false))
        } else if c == shifted {
            Some((code, true))
        } else {
            None
        }
    })
}

/// The Linux key for X keysym `sym` on a US layout, and whether the
/// character needs Shift held (`Some`), or the key means the same either
/// way (`None`: function keys, modifiers, the keypad). `None` overall for
/// keysyms with no key (or that nixvm drops, like Caps Lock: the viewer
/// already applied it to the keysyms it sends).
#[must_use]
pub fn keysym(sym: u32) -> Option<(u32, Option<bool>)> {
    // Unicode keysyms (0x0100_0000 + code point) in the ASCII range.
    let sym = if (0x0100_0020..0x0100_007f).contains(&sym) {
        sym - 0x0100_0000
    } else {
        sym
    };
    if (0x20..0x7f).contains(&sym) {
        #[allow(clippy::cast_possible_truncation)]
        return ascii(sym as u8).map(|(k, s)| (k, Some(s)));
    }
    let code = match sym {
        0xff08 => 14,                            // BackSpace
        0xff09 => 15,                            // Tab
        0xfe20 => return Some((15, Some(true))), // ISO_Left_Tab
        0xff0d => 28,                            // Return
        0xff1b => 1,                             // Escape
        0xffff => 111,                           // Delete
        0xff50 => 102,                           // Home
        0xff51 => 105,                           // Left
        0xff52 => 103,                           // Up
        0xff53 => 106,                           // Right
        0xff54 => 108,                           // Down
        0xff55 => 104,                           // Prior
        0xff56 => 109,                           // Next
        0xff57 => 107,                           // End
        0xff63 => 110,                           // Insert
        0xff61 => 99,                            // Print
        0xff13 => 119,                           // Pause
        0xff14 => 70,                            // Scroll_Lock
        0xff7f => 69,                            // Num_Lock
        0xff67 => 127,                           // Menu
        0xffbe..=0xffc7 => 59 + (sym - 0xffbe),  // F1..F10
        0xffc8 => 87,                            // F11
        0xffc9 => 88,                            // F12
        0xffe1 => KEY_LEFTSHIFT,
        0xffe2 => KEY_RIGHTSHIFT,
        0xffe3 => 29,           // Control_L
        0xffe4 => 97,           // Control_R
        0xffe7 | 0xffeb => 125, // Meta_L, Super_L
        0xffe8 | 0xffec => 126, // Meta_R, Super_R
        0xffe9 => 56,           // Alt_L
        0xffea | 0xfe03 => 100, // Alt_R, ISO_Level3_Shift (AltGr)
        0xff8d => 96,           // KP_Enter
        0xffaa => 55,           // KP_Multiply
        0xffab => 78,           // KP_Add
        0xffad => 74,           // KP_Subtract
        0xffae | 0xff9f => 83,  // KP_Decimal, KP_Delete
        0xffaf => 98,           // KP_Divide
        0xffbd => 117,          // KP_Equal
        0xffb0 | 0xff9e => 82,  // KP_0, KP_Insert
        0xffb1 | 0xff9c => 79,  // KP_1, KP_End
        0xffb2 | 0xff99 => 80,  // KP_2, KP_Down
        0xffb3 | 0xff9b => 81,  // KP_3, KP_Next
        0xffb4 | 0xff96 => 75,  // KP_4, KP_Left
        0xffb5 | 0xff9d => 76,  // KP_5, KP_Begin
        0xffb6 | 0xff98 => 77,  // KP_6, KP_Right
        0xffb7 | 0xff95 => 71,  // KP_7, KP_Home
        0xffb8 | 0xff97 => 72,  // KP_8, KP_Up
        0xffb9 | 0xff9a => 73,  // KP_9, KP_Prior
        _ => return None,
    };
    Some((code, None))
}

/// Whether Linux key `code` is a Shift.
#[must_use]
pub fn is_shift(code: u32) -> bool {
    code == KEY_LEFTSHIFT || code == KEY_RIGHTSHIFT
}

/// The Linux key for an XT (set 1) scancode in QEMU's numbering, as QEMU's
/// extended key events carry it: the `0xe0`-prefixed keys have bit 7 set.
#[must_use]
pub fn scancode(code: u32) -> Option<u32> {
    Some(match code {
        // Below 0x59 the set-1 scancode is the Linux key code.
        0x01..=0x58 => code,
        0x70 => 93,  // KATAKANAHIRAGANA
        0x73 => 89,  // RO
        0x79 => 92,  // HENKAN
        0x7b => 94,  // MUHENKAN
        0x7d => 124, // YEN
        0x9c => 96,  // KP_ENTER
        0x9d => 97,  // RIGHTCTRL
        0xb5 => 98,  // KPSLASH
        0xb7 => 99,  // SYSRQ
        0xb8 => 100, // RIGHTALT
        0xc6 => 119, // PAUSE (QEMU numbering)
        0xc7 => 102, // HOME
        0xc8 => 103, // UP
        0xc9 => 104, // PAGEUP
        0xcb => 105, // LEFT
        0xcd => 106, // RIGHT
        0xcf => 107, // END
        0xd0 => 108, // DOWN
        0xd1 => 109, // PAGEDOWN
        0xd2 => 110, // INSERT
        0xd3 => 111, // DELETE
        0xdb => 125, // LEFTMETA
        0xdc => 126, // RIGHTMETA
        0xdd => 127, // COMPOSE
        0xa0 => 113, // MUTE
        0xae => 114, // VOLUMEDOWN
        0xb0 => 115, // VOLUMEUP
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn us_layout() {
        assert_eq!(keysym(u32::from(b'a')), Some((30, Some(false))));
        assert_eq!(keysym(u32::from(b'A')), Some((30, Some(true))));
        assert_eq!(keysym(u32::from(b'!')), Some((2, Some(true))));
        assert_eq!(keysym(u32::from(b'/')), Some((53, Some(false))));
        assert_eq!(keysym(0x0100_0041), Some((30, Some(true))));
        assert_eq!(keysym(0xff0d), Some((28, None)));
        assert_eq!(keysym(0xffc9), Some((88, None)));
        assert_eq!(keysym(0xffbe), Some((59, None)));
        assert_eq!(keysym(0xffe5), None, "Caps Lock is dropped");
        assert_eq!(scancode(0x1e), Some(30));
        assert_eq!(scancode(0xc8), Some(103));
    }
}
