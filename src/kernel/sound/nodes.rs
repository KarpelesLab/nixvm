//! What attaching the card puts in the guest's filesystem: `/dev/snd`,
//! `/proc/asound`, the sysfs entries libudev reads (`/sys/class/sound`
//! under a platform device, `/sys/dev/char/116:*`), and udev's database as
//! `udevd` would have left it, so alsa-lib, PulseAudio and PipeWire find
//! the card.

use std::fmt::Write as _;
use std::sync::Arc;

use super::pcm::{CAPTURE, PLAYBACK};
use super::{
    CAPTURE_MINOR, CARD_ID, CARD_LONGNAME, CARD_NAME, CONTROL_MINOR, DRIVER, PLAYBACK_MINOR,
    SOUND_MAJOR, Sound, TIMER_MINOR, makedev,
};
use crate::fs::devnodes::DevNode;
use crate::kernel::Kernel;

fn text(s: &str) -> DevNode {
    DevNode::text(s)
}

/// `/proc/asound/card0/pcm0X/sub0/hw_params`.
fn hw_params(sound: &Sound, dir: usize) -> Vec<u8> {
    const ACCESS: [&str; 5] = [
        "MMAP_INTERLEAVED",
        "MMAP_NONINTERLEAVED",
        "MMAP_COMPLEX",
        "RW_INTERLEAVED",
        "RW_NONINTERLEAVED",
    ];
    let st = sound.0.st.lock().unwrap();
    let Some(rt) = &st.streams[dir].rt else {
        return b"closed\n".to_vec();
    };
    let format = match rt.format {
        super::params::FORMAT_S8 => "S8",
        super::params::FORMAT_U8 => "U8",
        super::params::FORMAT_S16_LE => "S16_LE",
        super::params::FORMAT_S24_LE => "S24_LE",
        super::params::FORMAT_S32_LE => "S32_LE",
        super::params::FORMAT_FLOAT_LE => "FLOAT_LE",
        _ => "S24_3LE",
    };
    format!(
        "access: {}\nformat: {format}\nsubformat: STD\nchannels: {}\nrate: {} ({}/1)\n\
         period_size: {}\nbuffer_size: {}\n",
        ACCESS.get(rt.access as usize).unwrap_or(&"?"),
        rt.channels,
        rt.rate,
        rt.rate,
        rt.period_size,
        rt.buffer_size,
    )
    .into_bytes()
}

/// `/proc/asound/card0/pcm0X/sub0/status`.
fn status(sound: &Sound, dir: usize) -> Vec<u8> {
    const STATES: [&str; 9] = [
        "OPEN",
        "SETUP",
        "PREPARED",
        "RUNNING",
        "XRUN",
        "DRAINING",
        "PAUSED",
        "SUSPENDED",
        "DISCONNECTED",
    ];
    let st = sound.0.st.lock().unwrap();
    let s = &st.streams[dir];
    let Some(rt) = &s.rt else {
        return b"closed\n".to_vec();
    };
    let mut out = format!(
        "state: {}\nowner_pid   : 0\n",
        STATES.get(s.state as usize).unwrap_or(&"?")
    );
    let _ = write!(
        out,
        "avail       : {}\nhw_ptr      : {}\nappl_ptr    : {}\n",
        rt.avail(dir),
        rt.wrap(rt.hw_ptr),
        rt.wrap(rt.appl_ptr)
    );
    out.into_bytes()
}

impl Kernel {
    /// `udev`: leave udev's database for the card too (files, which a
    /// machine restored from a snapshot already has).
    pub(super) fn sound_nodes(&self, sound: &Sound, udev: bool) {
        let devs = [
            ("controlC0", CONTROL_MINOR),
            ("pcmC0D0p", PLAYBACK_MINOR),
            ("pcmC0D0c", CAPTURE_MINOR),
        ];
        let mut dev_snd: Vec<(String, DevNode)> = devs
            .iter()
            .map(|&(n, minor)| (n.to_string(), DevNode::Char(makedev(SOUND_MAJOR, minor))))
            .collect();
        dev_snd.push((
            "by-path/platform-nixvm-sound".into(),
            DevNode::link("../controlC0"),
        ));
        dev_snd.push((
            "timer".into(),
            DevNode::Char(makedev(SOUND_MAJOR, TIMER_MINOR)),
        ));
        let virtual_sound = vec![
            (
                "timer/dev".to_string(),
                text(&format!("{SOUND_MAJOR}:{TIMER_MINOR}\n")),
            ),
            (
                "timer/uevent".into(),
                text(&format!(
                    "MAJOR={SOUND_MAJOR}\nMINOR={TIMER_MINOR}\nDEVNAME=snd/timer\n"
                )),
            ),
            (
                "timer/subsystem".into(),
                DevNode::link("../../../../class/sound"),
            ),
        ];
        let mut platform: Vec<(String, DevNode)> = vec![
            (
                "driver".into(),
                DevNode::link("../../../bus/platform/drivers/nixvm"),
            ),
            ("subsystem".into(), DevNode::link("../../../bus/platform")),
            (
                "uevent".into(),
                text("DRIVER=nixvm\nMODALIAS=platform:nixvm-sound\n"),
            ),
            ("modalias".into(), text("platform:nixvm-sound\n")),
            ("sound/card0/id".into(), text(&format!("{CARD_ID}\n"))),
            ("sound/card0/number".into(), text("0\n")),
            ("sound/card0/uevent".into(), text("")),
            (
                "sound/card0/subsystem".into(),
                DevNode::link("../../../../../class/sound"),
            ),
            (
                "sound/card0/device".into(),
                DevNode::link("../../../nixvm-sound"),
            ),
        ];
        let mut class_sound = vec![(
            "card0".to_string(),
            DevNode::link("../../devices/platform/nixvm-sound/sound/card0"),
        )];
        let mut dev_char = vec![(
            format!("{SOUND_MAJOR}:{TIMER_MINOR}"),
            DevNode::link("../../devices/virtual/sound/timer"),
        )];
        class_sound.push((
            "timer".into(),
            DevNode::link("../../devices/virtual/sound/timer"),
        ));
        for (name, minor) in devs {
            let at = format!("sound/card0/{name}");
            platform.extend([
                (
                    format!("{at}/dev"),
                    text(&format!("{SOUND_MAJOR}:{minor}\n")),
                ),
                (
                    format!("{at}/uevent"),
                    text(&format!(
                        "MAJOR={SOUND_MAJOR}\nMINOR={minor}\nDEVNAME=snd/{name}\n"
                    )),
                ),
                (
                    format!("{at}/subsystem"),
                    DevNode::link("../../../../../../class/sound"),
                ),
                (format!("{at}/device"), DevNode::link("../../card0")),
            ]);
            if name.starts_with("pcm") {
                platform.push((format!("{at}/pcm_class"), text("generic\n")));
            }
            class_sound.push((
                name.to_string(),
                DevNode::link(format!("../../devices/platform/nixvm-sound/{at}")),
            ));
            dev_char.push((
                format!("{SOUND_MAJOR}:{minor}"),
                DevNode::link(format!("../../devices/platform/nixvm-sound/{at}")),
            ));
        }
        let platform = platform
            .into_iter()
            .map(|(p, n)| (format!("nixvm-sound/{p}"), n))
            .collect();
        let bus = vec![
            (
                "devices/nixvm-sound".to_string(),
                DevNode::link("../../../devices/platform/nixvm-sound"),
            ),
            ("drivers/nixvm/bind".to_string(), DevNode::File(Vec::new())),
        ];
        let pcm_info = |dir: usize| {
            let stream = if dir == PLAYBACK {
                "PLAYBACK"
            } else {
                "CAPTURE"
            };
            text(&format!(
                "card: 0\ndevice: 0\nsubdevice: 0\nstream: {stream}\nid: nixvm PCM\n\
                 name: nixvm PCM\nsubname: subdevice #0\nclass: 0\nsubclass: 0\n\
                 subdevices_count: 1\nsubdevices_avail: 1\n"
            ))
        };
        let mut asound = vec![
            (
                "version".to_string(),
                text("Advanced Linux Sound Architecture Driver Version k6.12.0.\n"),
            ),
            (
                "cards".into(),
                text(&format!(
                    " 0 [{CARD_ID:<15}]: {DRIVER} - {CARD_NAME}\n                      {CARD_LONGNAME}\n"
                )),
            ),
            (
                "devices".into(),
                text(&format!(
                    "{CONTROL_MINOR:3}: [ 0]   : control\n\
                     {PLAYBACK_MINOR:3}: [ 0- 0]: digital audio playback\n\
                     {CAPTURE_MINOR:3}: [ 0- 0]: digital audio capture\n\
                     {TIMER_MINOR:3}:        : timer\n"
                )),
            ),
            (
                "pcm".into(),
                text("00-00: nixvm PCM : nixvm PCM : playback 1 : capture 1\n"),
            ),
            (CARD_ID.into(), DevNode::link("card0")),
            ("card0/id".into(), text(&format!("{CARD_ID}\n"))),
        ];
        for (dir, d) in [(PLAYBACK, "pcm0p"), (CAPTURE, "pcm0c")] {
            asound.push((format!("card0/{d}/info"), pcm_info(dir)));
            asound.push((format!("card0/{d}/sub0/info"), pcm_info(dir)));
            let s = sound.clone();
            asound.push((
                format!("card0/{d}/sub0/hw_params"),
                DevNode::Dynamic(Arc::new(move || hw_params(&s, dir))),
            ));
            let s = sound.clone();
            asound.push((
                format!("card0/{d}/sub0/status"),
                DevNode::Dynamic(Arc::new(move || status(&s, dir))),
            ));
        }
        for (point, n) in [
            ("/dev/snd", dev_snd),
            ("/sys/dev/char", dev_char),
            ("/sys/devices/platform", platform),
            ("/sys/devices/virtual/sound", virtual_sound),
            ("/sys/class/sound", class_sound),
            ("/sys/bus/platform", bus),
            ("/proc/asound", asound),
        ] {
            self.add_dev_nodes(point, n);
        }
        if !udev {
            return;
        }
        // udev's database, as udevd leaves it for a sound card.
        let db = |props: &[&str]| {
            let mut s = String::from("I:1000000\n");
            for p in props {
                let _ = writeln!(s, "E:{p}");
            }
            s.push_str("G:seat\nG:uaccess\nQ:seat\nQ:uaccess\nV:1\n");
            s
        };
        let path = [
            "ID_PATH=platform-nixvm-sound",
            "ID_PATH_TAG=platform-nixvm-sound",
        ];
        let card_db = db(&[
            path[0],
            path[1],
            "ID_ID=platform-nixvm-sound",
            "SOUND_INITIALIZED=1",
            "SOUND_FORM_FACTOR=internal",
            "TAGS=:seat:uaccess:",
            "CURRENT_TAGS=:seat:uaccess:",
        ]);
        let dev_db = db(&[
            path[0],
            path[1],
            "TAGS=:seat:uaccess:",
            "CURRENT_TAGS=:seat:uaccess:",
        ]);
        let mut files = vec![("/run/udev/data/+sound:card0".to_string(), card_db)];
        for minor in [CONTROL_MINOR, PLAYBACK_MINOR, CAPTURE_MINOR, TIMER_MINOR] {
            files.push((
                format!("/run/udev/data/c{SOUND_MAJOR}:{minor}"),
                dev_db.clone(),
            ));
        }
        files.push(("/run/udev/control".into(), String::new()));
        let mut vfs = self.vfs.lock().unwrap();
        vfs.enter(0, "/");
        for dir in ["/run", "/run/udev", "/run/udev/data"] {
            if vfs.stat(dir).is_none() {
                let _ = vfs.mkdir(dir, 0o755);
            }
        }
        for (path, data) in files {
            if vfs.stat(&path).is_none() && vfs.create(&path, 0o644).is_ok() {
                let _ = vfs.write_at(&path, 0, data.as_bytes());
            }
        }
    }
}
