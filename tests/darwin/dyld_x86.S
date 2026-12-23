// A stand-in for /usr/lib/dyld on x86-64, for tests/darwin/x86.rs: it
// checks the startup contract the kernel gives the dynamic linker (rsp ->
// the program's mach_header, argc, argv, envp, apple) and calls the
// program's LC_MAIN entry as main(argc, argv, envp, apple), then exits with
// its result. It binds nothing: the programs it runs call the kernel
// themselves.
//
// Position-independent and self-contained; the test wraps its __text in an
// MH_DYLINKER image with an LC_UNIXTHREAD (x86_THREAD_STATE64).

.text
.globl _start
_start:
    movq    %rsp, %rbx              // the startup frame
    movq    (%rbx), %r12            // mach_header of the program
    movq    8(%rbx), %r13           // argc
    leaq    16(%rbx), %r14          // argv
    leaq    8(%r14,%r13,8), %r15    // envp
    movq    %r15, %rbp
1:  movq    (%rbp), %rax            // skip envp to its NULL
    addq    $8, %rbp
    testq   %rax, %rax
    jnz     1b                      // rbp = apple

    // The header must be a 64-bit Mach-O one.
    cmpl    $0xfeedfacf, (%r12)
    jne     Lbad

    // Find LC_MAIN (0x80000028) among its load commands.
    movl    16(%r12), %ecx          // ncmds
    leaq    32(%r12), %rdx          // the first command
2:  testl   %ecx, %ecx
    jz      Lbad
    cmpl    $0x80000028, (%rdx)
    je      3f
    movl    4(%rdx), %eax           // cmdsize
    addq    %rax, %rdx
    decl    %ecx
    jmp     2b
3:  movq    8(%rdx), %rax           // entryoff
    addq    %r12, %rax

    andq    $-16, %rsp
    movq    %r13, %rdi
    movq    %r14, %rsi
    movq    %r15, %rdx
    movq    %rbp, %rcx
    callq   *%rax
    movl    %eax, %edi
    movl    $0x2000001, %eax        // exit(main's result)
    syscall

Lbad:
    movl    $99, %edi
    movl    $0x2000001, %eax
    syscall
