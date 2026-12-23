//! Fuzzes the virtual GPU (feature `gpu`) with what a guest's Mesa sends
//! it: the device a guest drives through `/dev/dri/renderD128`
//! ([`nixvm::gpu::GpuDevice`]: resources, transfers and virgl command
//! buffers, on the recording backend, so no GL is needed), and the shaders
//! in those buffers (TGSI text, [`nixvm::gpu::tgsi::parse`], translated to
//! GLSL by [`nixvm::gpu::glsl::link`]). The guest is the adversary: the
//! renderer runs in the host process, and a command buffer is whatever the
//! guest wrote.
//!
//! Three fuzzers:
//!
//! - `gpu_tgsi`: shader text made by a grammar (every register file,
//!   declarations with ranges, arrays and semantics, immediates,
//!   instructions with indirect and two-dimensional operands, control flow
//!   that may not balance) and then changed as bytes, through the parser
//!   and the translator under several sets of draw-time options;
//! - `gpu_stream`: a device given resources of any description, transfers
//!   with boxes, offsets and strides that lie, and command buffers of every
//!   command the decoder knows with fields of the right kind in the right
//!   place (handles, resource ids, counts, floats) or anything at all,
//!   around a scene that draws, so that the draw paths are reached;
//! - `gpu_ioctls`: the same through the kernel, as ioctls of a scripted
//!   guest on the render node (`tests/fuzz_common/devgen.rs`).
//!
//! ```text
//! cargo test --features gpu --test fuzz_gpu -- --nocapture
//! NIXVM_FUZZ_SECS=300 cargo test --features gpu --test fuzz_gpu gpu_stream -- --nocapture
//! ```
//!
//! The knobs are `tests/fuzz_syscalls.rs`'s. Not covered: a real GL (the
//! EGL and WebGL2 backends and what a host driver makes of the calls), and
//! the state cache in front of one (`gpu::cache`, which the recording
//! backend isn't given).
#![cfg(all(target_os = "linux", target_arch = "x86_64", feature = "gpu"))]

mod fuzz_common;

use std::sync::Arc;

use fuzz_common::{Rng, check_bytes, check_steps, drive, mutate};
use nixvm::gpu::backend::Recorder;
use nixvm::gpu::cache::StateCache;
use nixvm::gpu::{Box3, GpuDevice, MemBacking, ResourceDesc, Transfer, glsl, tgsi, virgl};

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

// ---- the device -----------------------------------------------------------------------

/// One thing a guest does with the device. The resources and contexts are
/// named by the order they were made in (the device's ids are its own).
#[derive(Clone, Debug)]
pub enum Act {
    /// `create_resource`, on a backing of so many bytes.
    Resource(ResourceDesc, usize),
    Ref(u32),
    Unref(u32),
    Transfer(Transfer),
    Context,
    DestroyContext(u32),
    /// `submit` to a context.
    Submit(u32, Vec<u32>),
    /// `read_texture` of a rectangle into so many bytes.
    Read(u32, (u32, u32, u32, u32), usize),
    Capset(u32, u32),
    /// The compositor's look at a resource's host texture.
    Texture(u32),
}

fn show(acts: &[Act]) -> String {
    let mut s = String::from("    run(&[\n");
    for a in acts {
        let line = match a {
            Act::Submit(ctx, words) => {
                let w: Vec<String> = words.iter().map(|w| format!("{w:#x}")).collect();
                format!("Act::Submit({ctx}, vec![{}])", w.join(", "))
            }
            other => format!("Act::{other:?}"),
        };
        s.push_str(&format!("        {line},\n"));
    }
    s.push_str("    ]);");
    s
}

/// Give `acts` to a fresh device on the recording backend, behind the
/// state cache a real GL is driven through for every other case.
pub fn run(acts: &[Act]) {
    let cached = acts.len() % 2 == 1;
    let dev = if cached {
        GpuDevice::new(
            Box::new(StateCache::new(Box::new(Recorder::new(false)))),
            false,
        )
    } else {
        GpuDevice::new(Box::new(Recorder::new(false)), false)
    };
    let mut resources: Vec<u32> = Vec::new();
    let mut contexts: Vec<u32> = vec![dev.create_context()];
    // A name of the guest's: the id it was given, or the number itself.
    let res = |resources: &[u32], n: u32| resources.get(n as usize).copied().unwrap_or(n);
    for act in acts {
        match act {
            Act::Resource(desc, bytes) => {
                // A buffer may be as large as the capset says (256 MiB,
                // and a gigabyte of them): the device holds a copy, which
                // is by design and more than a case may allocate at once.
                if desc.target == 0 && desc.width > 64 << 20 {
                    continue;
                }
                if let Ok(id) = dev.create_resource(*desc, MemBacking::new(*bytes)) {
                    resources.push(id);
                    let _ = dev.resource_desc(id);
                }
            }
            Act::Ref(n) => dev.ref_resource(res(&resources, *n)),
            Act::Unref(n) => dev.unref_resource(res(&resources, *n)),
            Act::Transfer(t) => {
                let t = Transfer {
                    res: res(&resources, t.res),
                    ..*t
                };
                let _ = dev.transfer(&t);
            }
            Act::Context => contexts.push(dev.create_context()),
            Act::DestroyContext(n) => {
                dev.destroy_context(contexts.get(*n as usize).copied().unwrap_or(*n));
            }
            Act::Submit(n, words) => {
                let ctx = contexts.get(*n as usize).copied().unwrap_or(*n);
                // The guest's names for resources are the device's ids,
                // which count from 1 in the order they were made: the
                // generator's are those.
                let _ = dev.submit(ctx, words);
            }
            Act::Read(n, rect, bytes) => {
                let mut out = vec![0u8; *bytes];
                let _ = dev.read_texture(res(&resources, *n), *rect, &mut out);
            }
            Act::Capset(set, version) => {
                if let Some(c) = dev.capset(*set, *version) {
                    assert!(c.len() < 1 << 20);
                }
            }
            Act::Texture(n) => {
                let id = res(&resources, *n);
                dev.with_gl(|_, lookup| {
                    let _ = lookup(id);
                });
            }
        }
    }
    let _ = dev.backend_name();
    // Dropped in the order a guest's exit does: contexts, then resources.
    for c in contexts {
        dev.destroy_context(c);
    }
    for r in resources {
        dev.unref_resource(r);
    }
}

/// The text of a shader as the words of a command.
fn words(text: &[u8]) -> Vec<u32> {
    let mut b = text.to_vec();
    b.push(0);
    while b.len() % 4 != 0 {
        b.push(0);
    }
    b.chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// What a generated buffer is made with: the names in use.
struct Names {
    /// Resources made so far (ids count from 1).
    resources: u32,
}

const FLOATS: [f32; 12] = [
    0.0,
    1.0,
    -1.0,
    0.5,
    32.0,
    -32.0,
    4096.0,
    1e30,
    -1e30,
    f32::NAN,
    f32::INFINITY,
    f32::MIN_POSITIVE,
];

impl Names {
    /// A field of kind `k`: `h` a handle, `r` a resource, `s` a small
    /// number, `i` any number worth trying, `f` a float, `b` bits, `z`
    /// zero, `t` a shader stage, `m` a format.
    fn field(&self, rng: &mut Rng, k: u8) -> u32 {
        if rng.chance(1, 24) {
            return rng.interesting() as u32;
        }
        match k {
            b'h' => rng.range(1, 24) as u32,
            b'r' => rng.range(0, u64::from(self.resources) + 1) as u32,
            b's' => rng.below(8) as u32,
            b'i' => match rng.below(4) {
                0 => rng.interesting() as u32,
                1 => rng.below(4097) as u32,
                _ => rng.below(65) as u32,
            },
            b'f' => rng.pick(&FLOATS).to_bits(),
            b'b' => rng.next() as u32,
            b't' => rng.below(3) as u32,
            b'm' => rng.pick(&[1u32, 2, 3, 28, 29, 30, 31, 64, 67, 134, 16, 18, 142, 200, 0]),
            _ => 0,
        }
    }

    fn cmd(&self, rng: &mut Rng, cmd: u32, obj: u32, shape: &str) -> Vec<u32> {
        let mut p: Vec<u32> = shape.bytes().map(|k| self.field(rng, k)).collect();
        match rng.below(24) {
            0 => p.truncate(rng.below(p.len() as u64 + 1) as usize),
            1 => {
                for _ in 0..rng.range(1, 40) {
                    p.push(self.field(rng, b'i'));
                }
            }
            _ => {}
        }
        let len = if rng.chance(1, 40) {
            rng.interesting() as u32 & 0xffff
        } else {
            p.len() as u32
        };
        let mut v = vec![virgl::cmd0(cmd, obj, len)];
        v.extend(p);
        v
    }

    fn shader(&self, rng: &mut Rng, handle: u32, stage: u32, text: &[u8]) -> Vec<u32> {
        let t = words(text);
        let offlen = match rng.below(16) {
            0 => rng.interesting() as u32,
            1 => 0x8000_0000 | rng.below(64) as u32,
            2 => text.len() as u32 * 2,
            _ => text.len() as u32 + 1,
        };
        let nso = match rng.below(12) {
            0 => rng.interesting() as u32,
            1 => rng.range(1, 6) as u32,
            _ => 0,
        };
        let mut p = vec![handle, stage, offlen, 0, nso];
        if nso > 0 && nso < 64 {
            for _ in 0..4 {
                p.push(self.field(rng, b'i'));
            }
            for _ in 0..nso {
                p.push(self.field(rng, b'b'));
                p.push(0);
            }
        }
        p.extend(t);
        let mut v = vec![virgl::cmd0(
            virgl::CREATE_OBJECT,
            virgl::OBJ_SHADER,
            p.len() as u32,
        )];
        v.extend(p);
        v
    }

    /// One command, well formed more often than not.
    fn any(&self, rng: &mut Rng) -> Vec<u32> {
        use virgl::*;
        match rng.below(40) {
            0 => self.cmd(rng, CREATE_OBJECT, OBJ_BLEND, "hbbbbbbbbbb"),
            1 => self.cmd(rng, CREATE_OBJECT, OBJ_RASTERIZER, "hbfzbfff"),
            2 => self.cmd(rng, CREATE_OBJECT, OBJ_DSA, "hbbbf"),
            3 => {
                let stage = self.field(rng, b't');
                let text = if rng.chance(1, 3) {
                    let mut t = shader(rng, if stage == 0 { "VERT" } else { "FRAG" }).into_bytes();
                    if rng.chance(1, 4) {
                        mutate(rng, &mut t);
                    }
                    t
                } else if stage == 0 {
                    VS.as_bytes().to_vec()
                } else {
                    FS.as_bytes().to_vec()
                };
                let handle = self.field(rng, b'h');
                self.shader(rng, handle, stage, &text)
            }
            4 => {
                let n = rng.below(6) as usize;
                let shape = format!("h{}", "iisi".repeat(n)).replace("iisi", "iism");
                self.cmd(rng, CREATE_OBJECT, OBJ_VERTEX_ELEMENTS, &shape)
            }
            5 => self.cmd(rng, CREATE_OBJECT, OBJ_SAMPLER_VIEW, "hrmibb"),
            6 => self.cmd(rng, CREATE_OBJECT, OBJ_SAMPLER_STATE, "hbfff"),
            7 => self.cmd(rng, CREATE_OBJECT, OBJ_SURFACE, "hrmsi"),
            8 => self.cmd(rng, CREATE_OBJECT, OBJ_QUERY, "hsir"),
            9 => self.cmd(rng, CREATE_OBJECT, OBJ_STREAMOUT_TARGET, "hrii"),
            10 => {
                let obj = rng.below(14) as u32;
                self.cmd(rng, CREATE_OBJECT, obj, "hbbbb")
            }
            11 => {
                let obj = rng.below(12) as u32;
                self.cmd(rng, BIND_OBJECT, obj, "h")
            }
            12 => {
                let obj = rng.below(12) as u32;
                self.cmd(rng, DESTROY_OBJECT, obj, "h")
            }
            13 => self.cmd(rng, SET_VIEWPORT_STATE, 0, "zffffff"),
            14 => {
                let n = rng.below(9) as usize;
                let mut v = self.cmd(
                    rng,
                    SET_FRAMEBUFFER_STATE,
                    0,
                    &format!("zh{}", "h".repeat(n)),
                );
                if v.len() > 1 && !rng.chance(1, 16) {
                    v[1] = n as u32;
                }
                v
            }
            15 => {
                let n = rng.below(5) as usize;
                self.cmd(rng, SET_VERTEX_BUFFERS, 0, &"iir".repeat(n))
            }
            16 => self.cmd(rng, SET_INDEX_BUFFER, 0, "rsi"),
            17 => self.cmd(rng, CLEAR, 0, "sffffbbb"),
            18 | 19 => self.cmd(rng, DRAW_VBO, 0, "iisssiisiiiz"),
            20 => {
                let n = rng.below(40) as usize;
                self.cmd(
                    rng,
                    RESOURCE_INLINE_WRITE,
                    0,
                    &format!("rszzziiiiii{}", "b".repeat(n)),
                )
            }
            21 => {
                let n = rng.below(6) as usize;
                self.cmd(rng, SET_SAMPLER_VIEWS, 0, &format!("ts{}", "h".repeat(n)))
            }
            22 => {
                let n = rng.below(6) as usize;
                self.cmd(rng, BIND_SAMPLER_STATES, 0, &format!("ts{}", "h".repeat(n)))
            }
            23 => {
                let n = rng.below(20) as usize;
                self.cmd(rng, SET_CONSTANT_BUFFER, 0, &format!("tz{}", "f".repeat(n)))
            }
            24 => self.cmd(rng, SET_UNIFORM_BUFFER, 0, "tsiir"),
            25 => self.cmd(rng, SET_STENCIL_REF, 0, "b"),
            26 => self.cmd(rng, SET_BLEND_COLOR, 0, "ffff"),
            27 => self.cmd(rng, SET_SCISSOR_STATE, 0, "zbb"),
            28 => self.cmd(rng, RESOURCE_COPY_REGION, 0, "rsiiirsiiiiii"),
            29 => self.cmd(rng, BLIT, 0, "bbbrsmiiiiisrsmiiiiis"),
            30 => {
                let cmd = rng.pick(&[BEGIN_QUERY, END_QUERY, GET_QUERY_RESULT]);
                self.cmd(rng, cmd, 0, "hs")
            }
            31 => {
                let n = rng.below(5) as usize;
                self.cmd(
                    rng,
                    SET_STREAMOUT_TARGETS,
                    0,
                    &format!("b{}", "h".repeat(n)),
                )
            }
            32 => {
                let cmd = rng.pick(&[SET_SUB_CTX, CREATE_SUB_CTX, DESTROY_SUB_CTX]);
                self.cmd(rng, cmd, 0, "s")
            }
            33 | 34 => self.cmd(rng, BIND_SHADER, 0, "ht"),
            35 => self.cmd(rng, SET_CLIP_STATE, 0, &"f".repeat(32)),
            36 => {
                let cmd = rng.pick(&[
                    NOP,
                    SET_POLYGON_STIPPLE,
                    SET_SAMPLE_MASK,
                    SET_MIN_SAMPLES,
                    SET_TESS_STATE,
                    SET_RENDER_CONDITION,
                    SEND_STRING_MARKER,
                    LINK_SHADER,
                    TEXTURE_BARRIER,
                    GET_MEMORY_INFO,
                ]);
                self.cmd(rng, cmd, 0, "bbbb")
            }
            _ => {
                let (cmd, obj) = (rng.below(64) as u32, rng.below(14) as u32);
                self.cmd(rng, cmd, obj, "hrsi")
            }
        }
    }

    /// A scene that draws a triangle into resource `rt` from vertex buffer
    /// `vb` (ids), which the commands after it then find set up.
    fn scene(rt: u32, vb: u32) -> Vec<u32> {
        use virgl::*;
        let mut c = Vec::new();
        for (handle, stage, text) in [(10, 0, VS), (11, 1, FS)] {
            let t = words(text.as_bytes());
            c.extend([
                cmd0(CREATE_OBJECT, OBJ_SHADER, 5 + t.len() as u32),
                handle,
                stage,
                text.len() as u32 + 1,
                0,
                0,
            ]);
            c.extend(t);
        }
        c.extend([cmd0(CREATE_OBJECT, OBJ_SURFACE, 5), 20, rt, 1, 0, 0]);
        c.extend([cmd0(SET_FRAMEBUFFER_STATE, 0, 3), 1, 0, 20]);
        c.extend([
            cmd0(CREATE_OBJECT, OBJ_VERTEX_ELEMENTS, 9),
            1,
            0,
            0,
            0,
            31,
            16,
            0,
            0,
            31,
        ]);
        c.extend([cmd0(BIND_OBJECT, OBJ_VERTEX_ELEMENTS, 1), 1]);
        c.extend([cmd0(SET_VERTEX_BUFFERS, 0, 3), 32, 0, vb]);
        c.extend([cmd0(BIND_SHADER, 0, 2), 10, 0]);
        c.extend([cmd0(BIND_SHADER, 0, 2), 11, 1]);
        c.extend([cmd0(SET_CONSTANT_BUFFER, 0, 6), 1, 0]);
        c.extend([1.0f32, 1.0, 1.0, 1.0].map(f32::to_bits));
        c.extend([cmd0(SET_VIEWPORT_STATE, 0, 7), 0]);
        c.extend([32.0f32, -32.0, 0.5, 32.0, 32.0, 0.5].map(f32::to_bits));
        c.extend([cmd0(CLEAR, 0, 8), 4, 0, 0, 0, 0x3f80_0000, 0, 0, 0]);
        c.extend([cmd0(DRAW_VBO, 0, 12), 0, 3, 4, 0, 1, 0, 0, 0, 0, 0, !0, 0]);
        c
    }
}

fn desc(rng: &mut Rng) -> ResourceDesc {
    let small = |rng: &mut Rng| match rng.below(12) {
        0 => rng.interesting() as u32,
        1 => rng.pick(&[4096u32, 4097, 256, 257, 0]),
        _ => rng.range(1, 64) as u32,
    };
    let buffer = rng.chance(1, 3);
    ResourceDesc {
        target: if buffer {
            0
        } else if rng.chance(1, 12) {
            rng.interesting() as u32
        } else {
            rng.range(1, 9) as u32
        },
        format: if buffer {
            64
        } else if rng.chance(1, 6) {
            rng.below(400) as u32
        } else {
            rng.pick(&[1u32, 2, 3, 28, 29, 30, 31, 67, 134, 16, 18, 142])
        },
        bind: rng.pick(&[1u32, 2, 8, 16, 32, 64, 0x4000, 0x8000, 0x1_0000, 0]),
        width: small(rng),
        height: small(rng),
        depth: if rng.chance(1, 4) { small(rng) } else { 1 },
        array_size: if rng.chance(1, 4) { small(rng) } else { 1 },
        last_level: if rng.chance(1, 5) { small(rng) } else { 0 },
        nr_samples: if rng.chance(1, 6) { small(rng) } else { 0 },
        flags: if rng.chance(1, 8) {
            rng.next() as u32
        } else {
            0
        },
    }
}

fn boxed(rng: &mut Rng) -> Box3 {
    let n = |rng: &mut Rng, lo: u64| match rng.below(10) {
        0 => rng.interesting() as u32,
        _ => rng.range(lo, 64) as u32,
    };
    Box3 {
        x: if rng.chance(1, 3) { n(rng, 0) } else { 0 },
        y: if rng.chance(1, 3) { n(rng, 0) } else { 0 },
        z: if rng.chance(1, 6) { n(rng, 0) } else { 0 },
        w: n(rng, 1),
        h: n(rng, 1),
        d: if rng.chance(1, 6) { n(rng, 0) } else { 1 },
    }
}

/// A case: what a guest might do with the device, in order.
pub fn acts(rng: &mut Rng) -> Vec<Act> {
    let mut acts = Vec::new();
    let mut names = Names { resources: 0 };
    // The scene's render target and vertex buffer, most of the time.
    let scene = rng.chance(3, 4);
    if scene {
        acts.push(Act::Resource(
            ResourceDesc {
                target: 2,
                format: rng.pick(&[1u32, 1, 67, 2, 142, 16]),
                bind: 2,
                width: 64,
                height: 64,
                depth: 1,
                array_size: 1,
                nr_samples: rng.pick(&[0u32, 0, 0, 4]),
                ..ResourceDesc::default()
            },
            64 * 64 * 4,
        ));
        acts.push(Act::Resource(
            ResourceDesc {
                target: 0,
                format: 64,
                bind: 16,
                width: 96,
                height: 1,
                depth: 1,
                array_size: 1,
                ..ResourceDesc::default()
            },
            96,
        ));
        names.resources = 2;
        acts.push(Act::Submit(0, Names::scene(1, 2)));
    }
    for _ in 0..rng.range(1, 24) {
        match rng.below(20) {
            0..=3 => {
                let d = desc(rng);
                let bytes = match rng.below(6) {
                    0 => 0,
                    1 => rng.below(1 << 16) as usize,
                    _ => (d.width as usize)
                        .saturating_mul(d.height.max(1) as usize)
                        .saturating_mul(4)
                        .min(1 << 16),
                };
                acts.push(Act::Resource(d, bytes));
                names.resources += 1;
            }
            4 => acts.push(Act::Ref(names.field(rng, b'r'))),
            5 => acts.push(Act::Unref(names.field(rng, b'r'))),
            6..=8 => acts.push(Act::Transfer(Transfer {
                res: names.field(rng, b'r'),
                level: if rng.chance(1, 5) {
                    names.field(rng, b'i')
                } else {
                    0
                },
                bx: boxed(rng),
                offset: if rng.chance(1, 4) {
                    rng.interesting()
                } else {
                    0
                },
                stride: if rng.chance(1, 4) {
                    names.field(rng, b'i')
                } else {
                    0
                },
                layer_stride: if rng.chance(1, 6) {
                    names.field(rng, b'i')
                } else {
                    0
                },
                to_host: rng.flip(),
            })),
            9 => acts.push(Act::Context),
            10 => acts.push(Act::DestroyContext(rng.below(4) as u32)),
            11 => acts.push(Act::Read(
                names.field(rng, b'r'),
                (
                    names.field(rng, b'i'),
                    names.field(rng, b'i'),
                    names.field(rng, b'i'),
                    names.field(rng, b'i'),
                ),
                rng.pick(&[0usize, 4, 4096, 64 * 64 * 4, 1 << 16]),
            )),
            12 => acts.push(Act::Capset(
                rng.pick(&[1u32, 2, 0, 3, 0xffff_ffff]),
                names.field(rng, b's'),
            )),
            13 => acts.push(Act::Texture(names.field(rng, b'r'))),
            _ => {
                let mut cmds = Vec::new();
                for _ in 0..rng.range(1, 12) {
                    cmds.extend(names.any(rng));
                }
                if scene && rng.chance(1, 3) {
                    // The draw again, over whatever state that left.
                    cmds.extend([virgl::cmd0(virgl::DRAW_VBO, 0, 12), 0, 3, 4]);
                    cmds.extend([0, 1, 0, 0, 0, 0, 0, !0, 0]);
                }
                let ctx = if rng.chance(1, 8) {
                    rng.below(4) as u32
                } else {
                    0
                };
                acts.push(Act::Submit(ctx, cmds));
            }
        }
    }
    acts
}

/// What `gpu_stream` gives a case to, from bytes: the generator's choices.
pub fn gpu_stream_target(input: &[u8]) {
    let mut rng = Rng::from_bytes(input);
    run(&acts(&mut rng));
}

#[test]
fn gpu_stream() {
    fuzz_common::on_small_stack(512, || {
        drive("gpu_stream", 3000, |seed| {
            let mut rng = Rng::new(seed);
            let acts = acts(&mut rng);
            let n = acts.len() as u64;
            check_steps("gpu_stream", seed, &acts, &run, show).map(|()| n)
        });
    });
}

/// The generators make what they are meant to: shaders that parse and
/// link, and scenes that reach the backend's draw.
#[test]
fn the_shaders_and_scenes_made_are_drawn() {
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

    let rec = Recorder::new(false);
    let calls = Arc::clone(&rec.calls);
    let dev = GpuDevice::new(Box::new(rec), false);
    let ctx = dev.create_context();
    let rt = dev
        .create_resource(
            ResourceDesc {
                target: 2,
                format: 1,
                bind: 2,
                width: 64,
                height: 64,
                depth: 1,
                array_size: 1,
                ..ResourceDesc::default()
            },
            MemBacking::new(64 * 64 * 4),
        )
        .unwrap();
    let vb = dev
        .create_resource(
            ResourceDesc {
                target: 0,
                format: 64,
                bind: 16,
                width: 96,
                height: 1,
                depth: 1,
                array_size: 1,
                ..ResourceDesc::default()
            },
            MemBacking::new(96),
        )
        .unwrap();
    assert_eq!((rt, vb), (1, 2), "the ids the generator's scenes name");
    dev.submit(ctx, &Names::scene(rt, vb)).unwrap();
    let calls = calls.lock().unwrap();
    assert!(
        calls
            .iter()
            .any(|c| c.starts_with("draw_arrays(4, 0, 3, 1)")),
        "{calls:#?}"
    );
}

// ---- what the fuzzers found -----------------------------------------------------------
//
// One test for each finding: the input that made the host hang, panic or
// allocate without bound, which it must now refuse or take.

/// A 64 x 64 colour texture: resource 1 of a case.
const TEXTURE: Act = Act::Resource(
    ResourceDesc {
        target: 2,
        format: 1,
        bind: 2,
        width: 64,
        height: 64,
        depth: 1,
        array_size: 1,
        last_level: 0,
        nr_samples: 0,
        flags: 0,
    },
    64 * 64 * 4,
);

/// A 96-byte buffer: resource 2 after [`TEXTURE`].
const BUFFER: Act = Act::Resource(
    ResourceDesc {
        target: 0,
        format: 64,
        bind: 16,
        width: 96,
        height: 1,
        depth: 1,
        array_size: 1,
        last_level: 0,
        nr_samples: 0,
        flags: 0,
    },
    96,
);

/// Run `acts` under the watchdog and the allocation cap.
fn ran(acts: &[Act]) {
    let shown = acts.to_vec();
    let _armed = fuzz_common::arm("gpu", move || show(&shown));
    run(acts);
}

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

/// A blit's boxes are the guest's: their far edges were added up without a
/// check, and a depth of 2^32 - 1 was as many blits.
#[test]
fn a_blit_of_four_billion_layers_blits_the_ones_there_are() {
    use virgl::*;
    ran(&[
        TEXTURE,
        Act::Submit(
            0,
            vec![
                cmd0(BLIT, 0, 21),
                0xf,
                0,
                0,
                1, // to resource 1,
                0, // level 0,
                1,
                0x7fff_ffff, // at x, y, z
                0,
                0xffff_ffff,
                0x7fff_ffff, // of w, h, d
                1,
                0xffff_ffff,
                1, // from resource 1
                0,
                1,
                0x7fff_ffff,
                0,
                0xffff_ffff,
                0x7fff_ffff,
                1,
                0xffff_ffff,
            ],
        ),
        Act::Submit(
            0,
            vec![
                cmd0(RESOURCE_COPY_REGION, 0, 13),
                1,
                0,
                0xffff_ffff,
                0xffff_ffff,
                0xffff_ffff,
                1,
                0,
                0xffff_fff0,
                0xffff_fff0,
                0xffff_fff0,
                0x20,
                0x20,
                0xffff_ffff,
            ],
        ),
        // Between buffers, where the end of the bytes wrapped.
        BUFFER,
        Act::Submit(
            0,
            vec![
                cmd0(RESOURCE_COPY_REGION, 0, 13),
                2,
                0,
                0xffff_ffff,
                0,
                0,
                2,
                0,
                0xffff_fff0,
                0,
                0,
                0x20,
                1,
                1,
            ],
        ),
    ]);
}

/// A transfer's box, offset and strides are the ioctl's arguments: the
/// box's far edges and the offset of its last row wrapped.
#[test]
fn a_transfer_whose_box_or_offset_wraps_is_einval() {
    let dev = GpuDevice::new(Box::new(Recorder::new(false)), false);
    let Act::Resource(desc, bytes) = TEXTURE else {
        unreachable!()
    };
    let res = dev.create_resource(desc, MemBacking::new(bytes)).unwrap();
    let t = Transfer {
        res,
        level: 0,
        bx: Box3 {
            x: 0,
            y: 0,
            z: 0,
            w: 16,
            h: 16,
            d: 1,
        },
        offset: 0,
        stride: 0,
        layer_stride: 0,
        to_host: true,
    };
    dev.transfer(&t).unwrap();
    let _armed = fuzz_common::arm("gpu", || "the transfers".into());
    for bad in [
        Transfer {
            bx: Box3 {
                x: 0xffff_fff8,
                ..t.bx
            },
            ..t
        },
        Transfer {
            bx: Box3 {
                y: 1,
                h: u32::MAX,
                ..t.bx
            },
            ..t
        },
        Transfer {
            bx: Box3 {
                z: u32::MAX,
                d: 2,
                ..t.bx
            },
            ..t
        },
        Transfer {
            offset: u64::MAX - 255,
            ..t
        },
        Transfer {
            offset: u64::MAX - 255,
            to_host: false,
            ..t
        },
    ] {
        assert_eq!(dev.transfer(&bad), Err(22), "{bad:?}");
    }
    // A stride of the guest's, however large, with an offset that fits.
    dev.transfer(&Transfer {
        stride: u32::MAX,
        layer_stride: u32::MAX,
        ..t
    })
    .unwrap();
    // The display's read of a rectangle that isn't in the texture.
    let mut out = vec![0u8; 16];
    assert_eq!(
        dev.read_texture(res, (696, 4032, 4_014_142_217, 1_379_788_306), &mut out),
        Err(22)
    );
}

/// The decoder kept as many colour buffers, vertex elements and stream
/// output targets as a command named: the draw's state has a bit for each
/// of 32, and Gallium has 8, 32 and 4 of them.
#[test]
fn more_buffers_than_gallium_has_are_not_kept() {
    use virgl::*;
    let mut fb = vec![cmd0(SET_FRAMEBUFFER_STATE, 0, 42), 40, 0];
    fb.extend([20; 40]);
    let mut ve = vec![cmd0(CREATE_OBJECT, OBJ_VERTEX_ELEMENTS, 1 + 4 * 40), 1];
    for _ in 0..40 {
        ve.extend([0, 0, 0, 31]);
    }
    ve.extend([cmd0(BIND_OBJECT, OBJ_VERTEX_ELEMENTS, 1), 1]);
    let mut so = vec![cmd0(SET_STREAMOUT_TARGETS, 0, 41), 0];
    so.extend([7; 40]);
    let draw = vec![cmd0(DRAW_VBO, 0, 12), 0, 3, 4, 0, 1, 0, 0, 0, 0, 0, !0, 0];
    ran(&[
        TEXTURE,
        BUFFER,
        Act::Submit(0, Names::scene(1, 2)),
        Act::Submit(0, so),
        Act::Submit(0, ve),
        Act::Submit(0, draw.clone()),
        Act::Submit(0, fb),
        Act::Submit(0, draw),
    ]);
}

/// A draw's count is the guest's: with stream output bound, the capture
/// made a list of that many vertices before asking whether it could hold
/// them, and the span of an indexed draw from index 0 to 2^32 - 1 wrapped.
#[test]
fn a_captured_draw_of_four_billion_vertices_captures_nothing() {
    use virgl::*;
    let vs = "VERT\nDCL IN[0]\nDCL OUT[0], POSITION\n  0: MOV OUT[0], IN[0]\n  1: END\n";
    let t = words(vs.as_bytes());
    let mut c = vec![
        cmd0(CREATE_OBJECT, OBJ_SHADER, 5 + 4 + 2 + t.len() as u32),
        10,
        0,
        vs.len() as u32 + 1,
        0,
        1, // one stream output:
        4, // 4 dwords a vertex in buffer 0,
        0,
        0,
        0,
        4 << 10, // which is register 0's four components
        0,
    ];
    c.extend(t);
    c.extend([cmd0(BIND_SHADER, 0, 2), 10, 0]);
    c.extend([cmd0(CREATE_OBJECT, OBJ_STREAMOUT_TARGET, 4), 7, 2, 0, 96]);
    c.extend([cmd0(SET_STREAMOUT_TARGETS, 0, 2), 0, 7]);
    c.extend([cmd0(DRAW_VBO, 0, 12), 1, u32::MAX, 0, 0, u32::MAX]);
    c.extend([0, 0, 0, 0, 0, !0, 0]);
    // Indexed, by a buffer whose bytes are indices 0 and 255...
    c.extend([cmd0(SET_INDEX_BUFFER, 0, 3), 2, 4, 0]);
    c.extend([cmd0(DRAW_VBO, 0, 12), 0, 8, 0, 1, u32::MAX]);
    c.extend([0, 0, 0, 0, 0, !0, 0]);
    ran(&[
        TEXTURE,
        BUFFER,
        Act::Submit(0, Names::scene(1, 2)),
        // (2^32 - 1 as the buffer's first index.)
        Act::Submit(
            0,
            vec![
                cmd0(RESOURCE_INLINE_WRITE, 0, 13),
                2,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                8,
                1,
                1,
                0xffff_ffff,
                0,
            ],
        ),
        Act::Submit(0, c),
    ]);
}

/// Buffers were counted against a gigabyte and textures against nothing:
/// each of these is 17 GiB of texels on the host's GPU, and a guest could
/// have as many as it liked.
#[test]
fn textures_are_counted_against_a_budget() {
    let dev = GpuDevice::new(Box::new(Recorder::new(false)), false);
    let Act::Resource(small, bytes) = TEXTURE else {
        unreachable!()
    };
    let huge = ResourceDesc {
        target: 5, // a 2D array
        width: 4096,
        height: 4096,
        array_size: 256,
        last_level: 12,
        ..small
    };
    assert_eq!(dev.create_resource(huge, MemBacking::new(0)), Err(22));
    // 64 MiB each: a 2 GiB budget holds 32 of them and no more, until one
    // is given back.
    let big = ResourceDesc {
        width: 4096,
        height: 4096,
        ..small
    };
    let mut made = Vec::new();
    while let Ok(id) = dev.create_resource(big, MemBacking::new(0)) {
        made.push(id);
        assert!(made.len() <= 32, "a 33rd texture of 64 MiB");
    }
    assert_eq!(made.len(), 32);
    dev.unref_resource(made[0]);
    dev.create_resource(big, MemBacking::new(0)).unwrap();
    dev.create_resource(small, MemBacking::new(bytes))
        .unwrap_err();
}
