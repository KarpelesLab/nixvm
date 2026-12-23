// A static x86-64 Darwin program (LC_UNIXTHREAD, no dyld) for
// tests/darwin/x86.rs: write(2) a line, check that a failing open(2) sets
// the carry flag with ENOENT in rax and that a call that works clears it,
// and exit 0 — or 1 when the convention is wrong.
//
// A BSD call is `syscall` with 0x2000000 | number in eax, its arguments in
// rdi, rsi, rdx, r10, r8, r9. (Labels are assembler-local: the test takes
// the section's bytes as they are, with no relocations.)

.text
.globl _start
_start:
    movq    (%rsp), %rax            // argc, right at rsp (no mach_header)
    cmpq    $1, %rax
    jne     Lfail

    stc                             // a call that works clears the carry
    movl    $0x2000004, %eax        // write
    movl    $1, %edi
    leaq    Lmsg(%rip), %rsi
    movl    $13, %edx               // the message's length
    syscall
    jc      Lfail
    cmpq    $13, %rax
    jne     Lfail

    movl    $0x2000005, %eax        // open
    leaq    Lmissing(%rip), %rdi
    xorl    %esi, %esi
    syscall
    jnc     Lfail                   // must fail...
    cmpq    $2, %rax                // ...with ENOENT
    jne     Lfail

    movl    $0x2000001, %eax        // exit
    xorl    %edi, %edi
    syscall

Lfail:
    movl    $0x2000001, %eax
    movl    $1, %edi
    syscall

Lmsg:
    .ascii  "static hello\n"
Lmissing:
    .asciz  "/no/such/file"
