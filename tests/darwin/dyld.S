// A stand-in for /usr/lib/dyld, for tests/darwin.rs: it checks the startup
// contract the kernel gives the dynamic linker (sp -> the program's
// mach_header, argc, argv, envp, apple) and calls the program's LC_MAIN
// entry as main(argc, argv, envp, apple), then exits with its result. It
// binds nothing: the programs it runs call the kernel themselves.
//
// Position-independent and self-contained; tests/darwin.rs wraps its
// __text in an MH_DYLINKER image with an LC_UNIXTHREAD.

.text
.globl _start
.p2align 2
_start:
    mov     x28, sp
    ldr     x19, [x28]              // mach_header of the program
    ldr     x20, [x28, #8]          // argc
    add     x21, x28, #16           // argv
    add     x22, x21, x20, lsl #3
    add     x22, x22, #8            // envp
    mov     x23, x22
1:  ldr     x9, [x23], #8           // skip envp to its NULL
    cbnz    x9, 1b                  // x23 = apple

    // The header must be a 64-bit Mach-O one.
    ldr     w9, [x19]
    movz    w10, #0xfacf
    movk    w10, #0xfeed, lsl #16
    cmp     w9, w10
    b.ne    bad

    // Find LC_MAIN (0x80000028) among its load commands.
    ldr     w11, [x19, #16]         // ncmds
    add     x12, x19, #32           // the first command
    movz    w10, #0x0028
    movk    w10, #0x8000, lsl #16
2:  cbz     w11, bad
    ldr     w9, [x12]
    cmp     w9, w10
    b.eq    3f
    ldr     w9, [x12, #4]           // cmdsize
    add     x12, x12, x9
    sub     w11, w11, #1
    b       2b
3:  ldr     x9, [x12, #8]           // entryoff
    add     x9, x19, x9

    and     x10, x28, #-16
    mov     sp, x10
    mov     x0, x20
    mov     x1, x21
    mov     x2, x22
    mov     x3, x23
    blr     x9
    mov     x16, #1                 // exit(main's result)
    svc     #0x80

bad:
    mov     x0, #99
    mov     x16, #1
    svc     #0x80
