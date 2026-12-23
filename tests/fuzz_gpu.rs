//! Fuzzes the virtual GPU (feature `gpu`) with what a guest's Mesa sends
//! it: the device a guest drives through `/dev/dri/renderD128`
//! ([`nixvm::gpu::GpuDevice`]: resources, transfers and virgl command
//! buffers, on the recording backend, so no GL is needed), and the shaders
//! in those buffers (TGSI text, [`nixvm::gpu::tgsi::parse`], translated to
//! GLSL by [`nixvm::gpu::glsl::link`]). The guest is the adversary: the
//! renderer runs in the host process, and a command buffer is whatever the
//! guest wrote.
//!
//! One fuzzer so far:
//!
//! - `gpu_tgsi`: shader text made by a grammar (every register file,
//!   declarations with ranges, arrays and semantics, immediates,
//!   instructions with indirect and two-dimensional operands, control flow
//!   that may not balance) and then changed as bytes, through the parser
//!   and the translator under several sets of draw-time options.
//!
//! ```text
//! cargo test --features gpu --test fuzz_gpu -- --nocapture
//! NIXVM_FUZZ_SECS=300 cargo test --features gpu --test fuzz_gpu gpu_tgsi -- --nocapture
//! ```
//!
//! The knobs are `tests/fuzz_syscalls.rs`'s. Not covered: a real GL (the
//! EGL and WebGL2 backends and what a host driver makes of the calls), and
//! the state cache in front of one (`gpu::cache`, which the recording
//! backend isn't given).
#![cfg(all(target_os = "linux", target_arch = "x86_64", feature = "gpu"))]

mod fuzz_common;

use fuzz_common::{Rng, check_bytes, drive, mutate};
use nixvm::gpu::{glsl, tgsi};

#[global_allocator]
static ALLOC: fuzz_common::CapAlloc = fuzz_common::CapAlloc;

// ---- TGSI -----------------------------------------------------------------------------

const FILES: [&str; 14] = [
    "CONST", "IN", "OUT", "TEMP", "SAMP", "ADDR", "IMM", "SV", "SVIEW", "IMAGE", "BUFFER",
    "MEMORY", "HWATOMIC", "NULL",
];

const SEMANTICS: [&str; 28] = [
    "POSITION",
    "COLOR",
    "BCOLOR",
    "FOG",
    "PSIZE",
    "GENERIC",
    "FACE",
    "CLIPDIST",
    "CLIPVERTEX",
    "TEXCOORD",
    "PCOORD",
    "INSTANCEID",
    "VERTEXID",
    "VERTEXID_NOBASE",
    "BASEVERTEX",
    "BASEINSTANCE",
    "DRAWID",
    "PRIM_ID",
    "STENCIL",
    "SAMPLEMASK",
    "LAYER",
    "VIEWPORT_INDEX",
    "PATCH",
    "TESSCOORD",
    "SAMPLEID",
    "SAMPLEPOS",
    "INVOCATIONID",
    "EDGEFLAG",
];

const TARGETS: [&str; 19] = [
    "BUFFER",
    "1D",
    "2D",
    "3D",
    "CUBE",
    "RECT",
    "SHADOW1D",
    "SHADOW2D",
    "SHADOWRECT",
    "1D_ARRAY",
    "2D_ARRAY",
    "SHADOW1D_ARRAY",
    "SHADOW2D_ARRAY",
    "SHADOWCUBE",
    "2D_MSAA",
    "2D_ARRAY_MSAA",
    "CUBEARRAY",
    "SHADOWCUBEARRAY",
    "UNKNOWN",
];

const OPS: [&str; 104] = [
    "MOV", "ADD", "MUL", "MAD", "DP2", "DP3", "DP4", "MIN", "MAX", "SLT", "SGE", "SEQ", "SGT",
    "SLE", "SNE", "FSLT", "FSGE", "FSEQ", "FSNE", "LRP", "FRC", "FLR", "ROUND", "TRUNC", "CEIL",
    "EX2", "LG2", "POW", "COS", "SIN", "RSQ", "SQRT", "RCP", "DIV", "MOD", "CMP", "UCMP", "F2I",
    "F2U", "I2F", "U2F", "IABS", "INEG", "ISSG", "SSG", "SHL", "ISHR", "USHR", "AND", "OR", "XOR",
    "NOT", "UADD", "UMUL", "UMAD", "UDIV", "UMOD", "IDIV", "IMAX", "IMIN", "UMAX", "UMIN", "ISGE",
    "ISLT", "USEQ", "USGE", "USLT", "USNE", "TEX", "TXB", "TXL", "TXP", "TXF", "TXD", "TXQ", "DDX",
    "DDY", "DDX_FINE", "DDY_FINE", "ARL", "UARL", "KILL", "KILL_IF", "IF", "UIF", "ELSE", "ENDIF",
    "BGNLOOP", "ENDLOOP", "BRK", "CONT", "RET", "END", "NOP", "LDEXP", "FMA", "SAMPLE", "STORE",
    "LOAD", "EMIT", "SWITCH", "CASE", "BGNSUB", "FOO",
];

/// An index: small, as a shader's are, or one that isn't.
fn idx(rng: &mut Rng) -> String {
    match rng.below(24) {
        0 => (rng.interesting() as i64).to_string(),
        1 => format!("0x{:x}", rng.interesting() as u32),
        2 => format!("-{}", rng.below(5)),
        3 => rng.below(4096).to_string(),
        4 => rng.below(40).to_string(),
        _ => rng.below(6).to_string(),
    }
}

fn swizzle(rng: &mut Rng) -> String {
    if rng.chance(2, 5) {
        return String::new();
    }
    let n = if rng.chance(1, 16) {
        rng.below(9)
    } else {
        rng.pick(&[1u64, 4, 4, 4])
    };
    let mut s = String::from(".");
    for _ in 0..n {
        s.push(rng.pick(&['x', 'y', 'z', 'w', 'x', 'y', 'z', 'w', 'q']));
    }
    s
}

fn reg(rng: &mut Rng, file: &str) -> String {
    let one = |rng: &mut Rng| {
        if rng.chance(1, 8) {
            let f = rng.pick(&["ADDR", "TEMP", "CONST", "IN"]);
            let off = match rng.below(4) {
                0 => String::new(),
                1 => format!("-{}", rng.below(4)),
                _ => format!("+{}", idx(rng)),
            };
            format!(
                "[{f}[{}].{}{off}]",
                idx(rng),
                rng.pick(&['x', 'y', 'z', 'w', 'q'])
            )
        } else {
            format!("[{}]", idx(rng))
        }
    };
    let mut s = String::from(file);
    s.push_str(&one(rng));
    if rng.chance(1, 5) || (file == "CONST" && rng.chance(1, 2)) {
        s.push_str(&one(rng));
    }
    if rng.chance(1, 20) {
        s.push_str(&format!("({})", idx(rng)));
    }
    s
}

fn src(rng: &mut Rng) -> String {
    let file = rng.pick(&[
        "CONST", "IN", "TEMP", "TEMP", "IMM", "SV", "SAMP", "OUT", "ADDR", "SVIEW", "BUFFER",
    ]);
    let r = format!("{}{}", reg(rng, file), swizzle(rng));
    match rng.below(10) {
        0 => format!("-{r}"),
        1 => format!("|{r}|"),
        2 => format!("-|{r}|"),
        _ => r,
    }
}

fn dst(rng: &mut Rng) -> String {
    let file = rng.pick(&["TEMP", "TEMP", "OUT", "OUT", "ADDR", "CONST", "IN", "NULL"]);
    let mask = match rng.below(5) {
        0 => String::new(),
        1 => String::from(".xyzw"),
        _ => {
            let mut m = String::from(".");
            for c in ['x', 'y', 'z', 'w'] {
                if rng.flip() {
                    m.push(c);
                }
            }
            m
        }
    };
    format!("{}{mask}", reg(rng, file))
}

const OPS1: [&str; 22] = [
    "MOV", "FRC", "FLR", "ROUND", "TRUNC", "CEIL", "EX2", "LG2", "COS", "SIN", "RSQ", "SQRT",
    "RCP", "F2I", "F2U", "I2F", "U2F", "IABS", "INEG", "ISSG", "SSG", "NOT",
];
const OPS2: [&str; 42] = [
    "ADD", "MUL", "DP2", "DP3", "DP4", "MIN", "MAX", "SLT", "SGE", "SEQ", "SGT", "SLE", "SNE",
    "FSLT", "FSGE", "FSEQ", "FSNE", "POW", "DIV", "MOD", "SHL", "ISHR", "USHR", "AND", "OR", "XOR",
    "UADD", "UMUL", "UDIV", "UMOD", "IDIV", "IMAX", "IMIN", "UMAX", "UMIN", "ISGE", "ISLT", "USEQ",
    "USGE", "USLT", "USNE", "LDEXP",
];
const OPS3: [&str; 6] = ["MAD", "LRP", "CMP", "UCMP", "UMAD", "FMA"];

/// A shader of `stage` ("VERT" or "FRAG") as Mesa writes them: every
/// register declared before it is used, every instruction with the
/// operands it takes, control flow that balances. Most of these translate.
fn sane(rng: &mut Rng, stage: &str) -> String {
    let vs = stage == "VERT";
    let (nin, ntemp, nconst) = (rng.range(1, 4), rng.range(1, 6), rng.range(1, 8));
    let nsamp = rng.below(3);
    let ubo = rng.chance(1, 4);
    let addr = rng.chance(1, 4);
    let mut s = format!("{stage}\n");
    if !vs && rng.chance(1, 3) {
        s.push_str("PROPERTY FS_COLOR0_WRITES_ALL_CBUFS 1\n");
    }
    let mut outs = 1;
    if vs {
        s.push_str(&format!("DCL IN[0..{}]\n", nin - 1));
        s.push_str("DCL OUT[0], POSITION\n");
        for i in 0..rng.below(4) {
            let sem = match rng.below(6) {
                0 => "COLOR".to_string(),
                1 => "PSIZE".to_string(),
                2 => "FOG".to_string(),
                3 => format!("CLIPDIST[{}]", rng.below(2)),
                4 => "BCOLOR".to_string(),
                _ => format!("GENERIC[{i}]"),
            };
            s.push_str(&format!("DCL OUT[{outs}], {sem}\n"));
            outs += 1;
        }
        if rng.chance(1, 4) {
            let sv = rng.pick(&["VERTEXID", "INSTANCEID", "BASEVERTEX", "VERTEXID_NOBASE"]);
            s.push_str(&format!("DCL SV[0], {sv}\n"));
        }
    } else {
        for i in 0..nin {
            let (sem, interp) = match rng.below(8) {
                0 => ("COLOR".to_string(), "COLOR"),
                1 => ("POSITION".to_string(), "LINEAR"),
                2 => ("FACE".to_string(), "CONSTANT"),
                3 => ("PCOORD".to_string(), "LINEAR"),
                4 => ("FOG".to_string(), "PERSPECTIVE"),
                _ => (
                    format!("GENERIC[{i}]"),
                    rng.pick(&["PERSPECTIVE", "LINEAR", "CONSTANT"]),
                ),
            };
            let loc = rng.pick(&["", "", ", CENTROID", ", SAMPLE"]);
            s.push_str(&format!("DCL IN[{i}], {sem}, {interp}{loc}\n"));
        }
        s.push_str("DCL OUT[0], COLOR\n");
        if rng.chance(1, 4) {
            let sem = rng.pick(&["COLOR[1]", "POSITION", "STENCIL", "SAMPLEMASK"]);
            s.push_str(&format!("DCL OUT[1], {sem}\n"));
            outs = 2;
        }
    }
    if nsamp > 0 {
        s.push_str(&format!("DCL SAMP[0..{}]\n", nsamp - 1));
        for i in 0..nsamp {
            if rng.chance(2, 3) {
                let t = rng.pick(&[
                    "2D", "2D", "CUBE", "3D", "2D_ARRAY", "SHADOW2D", "BUFFER", "RECT",
                ]);
                let r = rng.pick(&["FLOAT", "FLOAT", "UINT", "SINT"]);
                s.push_str(&format!("DCL SVIEW[{i}], {t}, {r}\n"));
            }
        }
    }
    s.push_str(&format!("DCL CONST[0][0..{}]\n", nconst - 1));
    if ubo {
        s.push_str("DCL CONST[1][0..3]\n");
    }
    if rng.chance(1, 5) {
        s.push_str(&format!("DCL TEMP[0..{}], ARRAY(1), LOCAL\n", ntemp - 1));
    } else {
        s.push_str(&format!("DCL TEMP[0..{}], LOCAL\n", ntemp - 1));
    }
    if addr {
        s.push_str("DCL ADDR[0]\n");
    }
    let nimm = rng.range(1, 3);
    for i in 0..nimm {
        let ty = rng.pick(&["FLT32", "FLT32", "UINT32", "INT32"]);
        let w: Vec<String> = (0..4)
            .map(|_| format!("0x{:08x}", rng.next() as u32))
            .collect();
        s.push_str(&format!("IMM[{i}] {ty} {{{}}}\n", w.join(", ")));
    }
    let src = |rng: &mut Rng| {
        let r = match rng.below(12) {
            0..=2 => format!("IN[{}]", rng.below(nin)),
            3..=5 => format!("TEMP[{}]", rng.below(ntemp)),
            6 | 7 => format!("CONST[0][{}]", rng.below(nconst)),
            8 if ubo => format!("CONST[1][{}]", rng.below(4)),
            9 if addr => format!("CONST[0][ADDR[0].x+{}]", rng.below(nconst)),
            10 if vs => format!("OUT[{}]", rng.below(outs)),
            _ => format!("IMM[{}]", rng.below(nimm)),
        };
        let mut sw = String::new();
        if rng.flip() {
            sw.push('.');
            for _ in 0..rng.pick(&[1, 4, 4]) {
                sw.push(rng.pick(&['x', 'y', 'z', 'w']));
            }
        }
        let r = format!("{r}{sw}");
        match rng.below(12) {
            0 => format!("-{r}"),
            1 => format!("|{r}|"),
            _ => r,
        }
    };
    let dst = |rng: &mut Rng| {
        let r = if rng.chance(1, 3) {
            format!("OUT[{}]", rng.below(outs))
        } else {
            format!("TEMP[{}]", rng.below(ntemp))
        };
        let m = rng.pick(&["", "", ".xyzw", ".x", ".xy", ".xyz", ".w", ".yz"]);
        format!("{r}{m}")
    };
    let mut n = 0;
    let mut open: Vec<&str> = Vec::new();
    let mut line = |s: &mut String, text: String| {
        s.push_str(&format!("  {n}: {text}\n"));
        n += 1;
    };
    for _ in 0..rng.range(1, 14) {
        match rng.below(24) {
            0..=5 => {
                let op = rng.pick(&OPS1);
                let sat = rng.pick(&["", "", "", "_SAT"]);
                line(&mut s, format!("{op}{sat} {}, {}", dst(rng), src(rng)));
            }
            6..=12 => {
                let op = rng.pick(&OPS2);
                line(
                    &mut s,
                    format!("{op} {}, {}, {}", dst(rng), src(rng), src(rng)),
                );
            }
            13 | 14 => {
                let op = rng.pick(&OPS3);
                let (d, a, b, c) = (dst(rng), src(rng), src(rng), src(rng));
                line(&mut s, format!("{op} {d}, {a}, {b}, {c}"));
            }
            15 | 16 if nsamp > 0 => {
                let op = rng.pick(&["TEX", "TEX", "TXB", "TXL", "TXP", "TXF", "TXQ", "TXD"]);
                let t = rng.pick(&[
                    "2D", "2D", "CUBE", "3D", "2D_ARRAY", "SHADOW2D", "BUFFER", "RECT",
                ]);
                let samp = format!("SAMP[{}]", rng.below(nsamp));
                let d = dst(rng);
                let text = if op == "TXD" {
                    format!(
                        "{op} {d}, {}, {}, {}, {samp}, {t}",
                        src(rng),
                        src(rng),
                        src(rng)
                    )
                } else {
                    format!("{op} {d}, {}, {samp}, {t}", src(rng))
                };
                line(&mut s, text);
            }
            17 if addr => {
                let op = rng.pick(&["ARL", "UARL"]);
                line(&mut s, format!("{op} ADDR[0].x, {}", src(rng)));
            }
            18 if open.len() < 3 => {
                let op = rng.pick(&["IF", "UIF"]);
                line(&mut s, format!("{op} {}", src(rng)));
                open.push("ENDIF");
            }
            19 if open.len() < 3 => {
                line(&mut s, "BGNLOOP".into());
                if rng.chance(3, 4) {
                    line(&mut s, "BRK".into());
                }
                open.push("ENDLOOP");
            }
            20 if open.last() == Some(&"ENDIF") && rng.flip() => line(&mut s, "ELSE".into()),
            20 | 21 if !open.is_empty() => {
                let end = open.pop().unwrap();
                line(&mut s, end.into());
            }
            22 if !vs => {
                if rng.flip() {
                    line(&mut s, "KILL".into());
                } else {
                    line(&mut s, format!("KILL_IF {}", src(rng)));
                }
            }
            23 if !vs => {
                let op = rng.pick(&["DDX", "DDY", "DDX_FINE", "DDY_FINE"]);
                line(&mut s, format!("{op} {}, {}", dst(rng), src(rng)));
            }
            _ => line(&mut s, format!("MOV {}, {}", dst(rng), src(rng))),
        }
    }
    while let Some(end) = open.pop() {
        line(&mut s, end.into());
    }
    line(&mut s, "END".into());
    s
}

/// A shader of `stage` ("VERT", "FRAG", …): one that hangs together two
/// times out of three, else one made of anything.
fn shader(rng: &mut Rng, stage: &str) -> String {
    if (stage == "VERT" || stage == "FRAG") && rng.chance(2, 3) {
        let mut s = sane(rng, stage);
        // One index of it, somewhere else.
        if rng.chance(1, 5)
            && let Some(at) = s
                .match_indices('[')
                .map(|(i, _)| i)
                .nth(rng.below(12) as usize)
        {
            let end = at + s[at..].find([']', '.', '+']).unwrap_or(1);
            s.replace_range(at + 1..end, &idx(rng));
        }
        return s;
    }
    wild(rng, stage)
}

/// A shader of `stage` with the right words in the right places and
/// nothing else right about it.
fn wild(rng: &mut Rng, stage: &str) -> String {
    let mut s = format!("{stage}\n");
    for _ in 0..rng.below(4) {
        let p = rng.pick(&[
            "FS_COLOR0_WRITES_ALL_CBUFS",
            "NUM_CLIPDIST_ENABLED",
            "NUM_CULLDIST_ENABLED",
            "FS_COORD_ORIGIN",
            "FS_COORD_PIXEL_CENTER",
            "VS_WINDOW_SPACE_POSITION",
            "NEXT_SHADER",
            "FS_DEPTH_LAYOUT",
            "X",
        ]);
        s.push_str(&format!("PROPERTY {p} {}\n", idx(rng)));
    }
    for _ in 0..rng.below(10) {
        let file = rng.pick(&FILES);
        let mut d = format!("DCL {file}");
        if rng.chance(1, 20) {
            d.push_str("[]");
        }
        let range = |rng: &mut Rng| {
            if rng.chance(1, 4) {
                format!("[{}..{}]", idx(rng), idx(rng))
            } else {
                format!("[{}]", idx(rng))
            }
        };
        d.push_str(&range(rng));
        if file == "CONST" && rng.chance(2, 3) || rng.chance(1, 12) {
            d.push_str(&range(rng));
        }
        if rng.chance(1, 8) {
            d.push_str(&swizzle(rng));
        }
        for _ in 0..rng.below(4) {
            d.push_str(", ");
            match rng.below(10) {
                0 => d.push_str(&format!("ARRAY({})", idx(rng))),
                1 => d.push_str(rng.pick(&["LOCAL", "INVARIANT", "WR", "GLOBAL"])),
                2 => d.push_str(rng.pick(&["CONSTANT", "LINEAR", "PERSPECTIVE", "COLOR"])),
                3 => d.push_str(rng.pick(&["CENTER", "CENTROID", "SAMPLE"])),
                4 => {
                    d.push_str(rng.pick(&TARGETS));
                    d.push_str(", ");
                    d.push_str(rng.pick(&["FLOAT", "UINT", "SINT", "UNORM", "SNORM", "X"]));
                }
                5 => d.push_str("STREAM(0, 0, 0, 0)"),
                _ => {
                    d.push_str(rng.pick(&SEMANTICS));
                    if rng.chance(2, 3) {
                        d.push_str(&format!("[{}]", idx(rng)));
                    }
                }
            }
        }
        s.push_str(&d);
        s.push('\n');
    }
    for _ in 0..rng.below(4) {
        let ty = rng.pick(&["FLT32", "UINT32", "INT32", "FLT64"]);
        let mut words = Vec::new();
        for _ in 0..rng.pick(&[4u64, 4, 4, 1, 5, 0]) {
            words.push(match rng.below(6) {
                0 => String::from("1.5"),
                1 => rng.pick(&["nan", "inf", "-0", "1e99", "x"]).to_string(),
                2 => (rng.interesting() as i64).to_string(),
                _ => format!("0x{:08x}", rng.next() as u32),
            });
        }
        s.push_str(&format!(
            "IMM[{}] {ty} {{{}}}\n",
            idx(rng),
            words.join(", ")
        ));
    }
    let lines = rng.below(14);
    for n in 0..lines {
        let op = rng.pick(&OPS);
        let (ndst, _) = tgsi::arity(op);
        let mut line = format!("  {n}: {op}");
        match rng.below(12) {
            0 => line.push_str("_SAT"),
            1 => line.push_str("_PRECISE"),
            _ => {}
        }
        let mut ops: Vec<String> = Vec::new();
        for _ in 0..ndst {
            ops.push(dst(rng));
        }
        let nsrc = match op {
            "END" | "ELSE" | "ENDIF" | "BGNLOOP" | "ENDLOOP" | "BRK" | "CONT" | "RET" | "NOP"
            | "KILL" => u64::from(rng.chance(1, 16)),
            "MOV" | "FRC" | "FLR" | "IF" | "UIF" | "KILL_IF" | "ARL" | "UARL" | "F2I" | "I2F" => 1,
            "MAD" | "LRP" | "CMP" | "UCMP" | "UMAD" | "FMA" | "TXD" => 3,
            _ => rng.range(1, 3),
        };
        let nsrc = if rng.chance(1, 12) {
            rng.below(6)
        } else {
            nsrc
        };
        for _ in 0..nsrc {
            ops.push(src(rng));
        }
        if op.starts_with("TX") || op == "TEX" || rng.chance(1, 30) {
            ops.push(rng.pick(&TARGETS).to_string());
            for _ in 0..rng.below(3) {
                if rng.chance(1, 3) {
                    ops.push(src(rng));
                }
            }
        }
        if !ops.is_empty() {
            line.push(' ');
            line.push_str(&ops.join(", "));
        }
        s.push_str(&line);
        s.push('\n');
    }
    if rng.chance(7, 8) {
        s.push_str(&format!("  {lines}: END\n"));
    }
    s
}

/// A vertex and a fragment shader that go together: what a draw links.
const VS: &str = "VERT
DCL IN[0]
DCL IN[1]
DCL OUT[0], POSITION
DCL OUT[1], GENERIC[0]
  0: MOV OUT[0], IN[0]
  1: MOV OUT[1], IN[1]
  2: END
";
const FS: &str = "FRAG
DCL IN[0], GENERIC[0], PERSPECTIVE
DCL OUT[0], COLOR
DCL CONST[0][0]
  0: MUL OUT[0], IN[0], CONST[0][0]
  1: END
";

/// The draw-time options a program is linked under, from 16 bytes.
fn options(b: &[u8; 16]) -> glsl::Options {
    let w = |i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
    let mut o = glsl::Options {
        uint_inputs: w(0),
        sint_inputs: w(4),
        flatshade: b[8] & 1 != 0,
        nr_cbufs: u32::from(b[9]),
        uint_cbufs: u32::from(b[10]),
        sint_cbufs: u32::from(b[11]),
        tbo: [u32::from(b[12]), u32::from(b[13])],
        bgra_inputs: u32::from(b[14]),
        dual_src: b[8] & 2 != 0,
        depth_clamp: b[8] & 4 != 0,
        clip_planes: b[15],
        xfb: b[8] & 8 != 0,
        ..glsl::Options::default()
    };
    if b[8] & 16 != 0 {
        o.nr_cbufs = w(8);
    }
    for (i, s) in o.swizzle.iter_mut().flatten().enumerate() {
        if b[i % 16] & 0x40 != 0 {
            *s = 0x8000 | u16::from(b[(i + 1) % 16]) << 4 | u16::from(b[i % 16]);
        }
    }
    o
}

/// What `gpu_tgsi` gives an input to: the text up to a line of `---` is a
/// vertex shader (or any other stage, which must be refused), the rest a
/// fragment shader; the last 16 bytes choose the options.
pub fn gpu_tgsi_target(input: &[u8]) {
    let (text, opts) = match input.split_last_chunk::<16>() {
        Some((t, o)) => (t, options(o)),
        None => (input, glsl::Options::default()),
    };
    let text = String::from_utf8_lossy(text);
    let (a, b) = text.split_once("\n---\n").unwrap_or((&text, FS));
    let (vs, fs) = (tgsi::parse(a), tgsi::parse(b));
    for sh in [&vs, &fs].into_iter().flatten() {
        let _ = sh.prop("FS_COLOR0_WRITES_ALL_CBUFS");
        for d in &sh.decls {
            let _ = sh.decl(d.file, d.first);
        }
    }
    let so: Vec<glsl::StreamOutput> = input
        .iter()
        .take(4)
        .map(|&x| glsl::StreamOutput {
            reg: u32::from(x & 7),
            start: u32::from(x >> 3 & 3),
            count: u32::from(x >> 5 & 7),
            buffer: u32::from(x >> 1 & 7),
            dst_offset: u32::from(x),
        })
        .collect();
    let fixed_vs = tgsi::parse(VS).unwrap();
    let fixed_fs = tgsi::parse(FS).unwrap();
    let pairs = [
        (vs.as_ref().ok(), fs.as_ref().ok()),
        (vs.as_ref().ok(), Some(&fixed_fs)),
        (Some(&fixed_vs), fs.as_ref().ok()),
        (Some(&fixed_vs), vs.as_ref().ok()),
    ];
    for (v, f) in pairs {
        if let (Some(v), Some(f)) = (v, f) {
            if let Ok(p) = glsl::link(v, f, &opts, &so) {
                assert!(p.vs.len() + p.fs.len() < 64 << 20, "a program of that size");
            }
            let _ = glsl::link(v, f, &glsl::Options::default(), &[]);
        }
    }
}

fn tgsi_input(rng: &mut Rng) -> Vec<u8> {
    let mut text = match rng.below(8) {
        0 => {
            let stage = rng.pick(&["GEOM", "COMP", "TESS_CTRL", "TESS_EVAL", "X"]);
            shader(rng, stage)
        }
        1 => shader(rng, "FRAG"),
        2 => format!("{VS}\n---\n{}", shader(rng, "FRAG")),
        3 => shader(rng, "VERT"),
        _ => format!("{}\n---\n{}", shader(rng, "VERT"), shader(rng, "FRAG")),
    }
    .into_bytes();
    if rng.chance(1, 3) {
        mutate(rng, &mut text);
    }
    let opts = if rng.chance(1, 2) {
        vec![0; 16]
    } else {
        rng.bytes(16)
    };
    text.extend_from_slice(&opts);
    text
}

#[test]
fn gpu_tgsi() {
    fuzz_common::on_small_stack(512, || {
        drive("gpu_tgsi", 6000, |seed| {
            let mut rng = Rng::new(seed);
            let input = tgsi_input(&mut rng);
            check_bytes("gpu_tgsi", seed, &input, &gpu_tgsi_target).map(|()| 1)
        });
    });
}

/// The generator makes what it is meant to: shaders that parse and link.
#[test]
fn the_shaders_made_link() {
    let (mut parsed, mut linked, mut total) = (0, 0, 0);
    for seed in 0..400 {
        let mut rng = Rng::new(seed);
        for (stage, other) in [("VERT", FS), ("FRAG", VS)] {
            total += 1;
            let text = shader(&mut rng, stage);
            let Ok(sh) = tgsi::parse(&text) else {
                continue;
            };
            parsed += 1;
            let other = tgsi::parse(other).unwrap();
            let (v, f) = if stage == "VERT" {
                (&sh, &other)
            } else {
                (&other, &sh)
            };
            if glsl::link(v, f, &glsl::Options::default(), &[]).is_ok() {
                linked += 1;
            }
        }
    }
    eprintln!("fuzz gpu: of {total} shaders made, {parsed} parse and {linked} link");
    assert!(parsed * 2 >= total, "{parsed} of {total} shaders parse");
    assert!(linked * 3 >= total, "{linked} of {total} shaders link");
}

// ---- what the fuzzers found -----------------------------------------------------------
//
// One test for each finding: the input that made the host hang, panic or
// allocate without bound, which it must now refuse or take.

/// `STREAM(` was read until its `)` by words and commas: a byte that is
/// neither was never passed, and the parse (which the renderer runs with
/// the device locked) never ended.
#[test]
fn a_stream_declaration_with_a_stray_byte_is_refused() {
    let _armed = fuzz_common::arm("gpu", || "the STREAM declaration".into());
    assert!(tgsi::parse("VERT\nDCL OUT[0], STREAM(0, 0, 0, \x01)\n").is_err());
    assert!(tgsi::parse("VERT\nDCL OUT[0], STREAM(0, 0, 0,\x100)\n").is_err());
    // What Mesa writes still parses.
    tgsi::parse("GEOM\nDCL OUT[0], POSITION, STREAM(0, 0, 0, 0)\n").unwrap();
}

/// A declaration is written out register by register: one of four billion
/// registers was four billion lines of GLSL, a range that ran backwards
/// underflowed, and an index of 2^32 - 1 overflowed where one was added.
#[test]
fn a_declaration_of_more_registers_than_tgsi_has_is_refused() {
    let _armed = fuzz_common::arm("gpu", || "the declarations".into());
    for decl in [
        "DCL TEMP[0..4294967295]",
        "DCL OUT[0..4294967295]",
        "DCL CONST[0][0..4294967295]",
        "DCL TEMP[3..0], ARRAY(1)",
        "DCL TEMP[-1]",
        "DCL OUT[0], COLOR[4294967295]",
        "DCL TEMP[0], ARRAY(4294967296)",
    ] {
        let text = format!("FRAG\n{decl}\n  0: END\n");
        assert!(tgsi::parse(&text).is_err(), "{decl}");
    }
    assert!(tgsi::parse("VERT\n  0: MOV OUT[4294967296], IN[0]\n").is_err());
    // Each within TGSI's 16 bits, and too many together.
    let mut text = String::from("VERT\nDCL OUT[0], POSITION\n");
    for _ in 0..64 {
        text.push_str("DCL TEMP[0..32767]\n");
    }
    text.push_str("  0: END\n");
    let vs = tgsi::parse(&text).unwrap();
    let fs = tgsi::parse(FS).unwrap();
    let e = glsl::link(&vs, &fs, &glsl::Options::default(), &[]).unwrap_err();
    assert!(e.contains("registers"), "{e}");
}

/// The draw's state is a bit a register: a vertex input past the 31st, or
/// a 33rd colour buffer, shifted a 32-bit mask out of range.
#[test]
fn a_register_past_the_31st_has_no_bit_in_the_draw_state() {
    let vs =
        tgsi::parse("VERT\nDCL IN[40]\nDCL OUT[0], POSITION\n  0: MOV OUT[0], IN[40]\n  1: END\n")
            .unwrap();
    let fs = tgsi::parse(
        "FRAG\nPROPERTY FS_COLOR0_WRITES_ALL_CBUFS 1\nDCL OUT[0], COLOR\n\
         DCL OUT[1], COLOR[40]\n  0: END\n",
    )
    .unwrap();
    let opts = glsl::Options {
        uint_inputs: !0,
        sint_cbufs: !0,
        nr_cbufs: u32::MAX,
        ..glsl::Options::default()
    };
    let _armed = fuzz_common::arm("gpu", || "the link".into());
    let p = glsl::link(&vs, &fs, &opts, &[]).unwrap();
    // Eight colour buffers, which is all Gallium has, whatever was asked.
    assert!(
        p.fs.contains("nx_out7") && !p.fs.contains("nx_out8"),
        "{}",
        p.fs
    );
}
