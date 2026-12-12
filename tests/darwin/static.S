// A static Darwin program (LC_UNIXTHREAD, no dyld) for tests/darwin.rs:
// write(2) a line, check that a failing open(2) sets the carry flag with
// ENOENT in x0, and exit 0 — or 1 when the error convention is wrong.

.text
.globl _start
.p2align 2
_start:
    ldr     x9, [sp]                // argc, right at sp (no mach_header)
    cmp     x9, #1
    b.ne    fail

    mov     x0, #1
    adr     x1, msg
    mov     x2, #13                 // the message's length
    mov     x16, #4                 // write
    svc     #0x80
    b.cs    fail
    cmp     x0, #13                 // the message's length
    b.ne    fail

    adr     x0, missing
    mov     x1, #0
    mov     x16, #5                 // open
    svc     #0x80
    b.cc    fail                    // must fail...
    cmp     x0, #2                  // ...with ENOENT
    b.ne    fail

    mov     x0, #0
    mov     x16, #1                 // exit
    svc     #0x80

fail:
    mov     x0, #1
    mov     x16, #1
    svc     #0x80

msg:
    .ascii  "static hello\n"
msg_end:
missing:
    .asciz  "/no/such/file"
