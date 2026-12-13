//! Keep the guest's line discipline in charge of echo, control characters
//! and newlines during an interactive attachment. Restore stdin on return.

use std::io;

#[cfg(nixvm_linux)]
const IOCTLS: (u32, u32) = (0x5401, 0x5402); // TCGETS, TCSETS
#[cfg(target_os = "macos")]
const IOCTLS: (u32, u32) = (0x4048_7413, 0x8048_7414); // TIOCGETA, TIOCSETA

pub(super) struct Raw([u8; 72]);

impl Raw {
    fn ioctl(buf: &mut [u8; 72], request: u32) -> io::Result<()> {
        let fd = oscall::io::stdin().ok_or_else(|| io::Error::other("no stdin"))?;
        // SAFETY: both requests use the target's termios (36 bytes on
        // Linux, 72 on macOS), copied into or from this live buffer.
        unsafe { oscall::io::unix::ioctl(fd, request.into(), buf.as_mut_ptr().cast()) }?;
        Ok(())
    }

    pub(super) fn enter() -> io::Result<Self> {
        let mut term = [0; 72];
        Self::ioctl(&mut term, IOCTLS.0)?;
        let original = Self(term);
        // Ignore all input and output translations. Clear ISIG, ICANON,
        // ECHO, ECHONL and IEXTEN and read one character at a time.
        #[cfg(nixvm_linux)]
        let (offset, flags, min, time) = (12, 0x804b_u32, 23, 22);
        #[cfg(target_os = "macos")]
        let (offset, flags, min, time) = (24, 0x598_u32, 48, 49);
        term[..offset / 3 * 2].fill(0);
        let local = &mut term[offset..offset + 4];
        let old = u32::from_le_bytes(local[..].try_into().unwrap());
        local.copy_from_slice(&(old & !flags).to_le_bytes());
        term[min] = 1;
        term[time] = 0;
        Self::ioctl(&mut term, IOCTLS.1)?;
        Ok(original)
    }
}

impl Drop for Raw {
    fn drop(&mut self) {
        let _ = Self::ioctl(&mut self.0, IOCTLS.1);
    }
}
