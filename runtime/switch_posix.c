// Tasks' stacks on POSIX systems, and switching between them (see task.c).
//
// A stack is memory mapped for it: HORNET_TASK_STACK bytes (1 MB unless set, as in `HORNET_TASK_STACK=8M`),
// reserved but given pages only as they are used, below which 64 KB is protected, so that running off
// its end faults (stack_posix.c tells that apart). A frame larger than that touches each of its pages
// as it grows (the compiled code's prologue), so it can't step past. A stack a task is done with is
// kept for the next (up to 1024), its pages but the top's given back.
//
// To switch, the registers C expects kept across a call are pushed on the stack being left, which
// keeps its stack pointer; the stack switched to is popped back from its own. A new stack is set up
// so that the first switch to it returns into hornet__task_start.
#define _DEFAULT_SOURCE  // (MAP_ANONYMOUS and madvise, with glibc)
#include "internal.h"

#ifndef _WIN32
#include <sys/mman.h>

#define HORNET_GUARD ((size_t)64 * 1024)
#define HORNET_KEPT_STACKS 1024
#define HORNET_RESIDENT_TOP ((size_t)16 * 1024)  // what a kept stack keeps of its pages

void hornet__switch(uintptr_t *save_sp, uintptr_t to_sp);

#ifdef __APPLE__
#define HORNET_SYMBOL(name) "_" #name
#else
#define HORNET_SYMBOL(name) #name
#endif

#if defined(__x86_64__)
// rbp, rbx, r12-r15: what the System V ABI has a callee keep.
#define HORNET_SWITCH_FRAME 6
__asm__(
    ".text\n"
    ".globl " HORNET_SYMBOL(hornet__switch) "\n"
    ".p2align 4\n"
    HORNET_SYMBOL(hornet__switch) ":\n"
    "    pushq %rbp\n    pushq %rbx\n    pushq %r12\n    pushq %r13\n    pushq %r14\n    pushq %r15\n"
    "    movq %rsp, (%rdi)\n"
    "    movq %rsi, %rsp\n"
    "    popq %r15\n    popq %r14\n    popq %r13\n    popq %r12\n    popq %rbx\n    popq %rbp\n"
    "    ret\n");
#elif defined(__aarch64__)
// x19-x28, the frame pointer and the link register, d8-d15: what the AArch64 ABI has a callee keep, in
// 176 bytes (a multiple of 16), the link register at 88.
#define HORNET_SWITCH_FRAME 22
__asm__(
    ".text\n"
    ".globl " HORNET_SYMBOL(hornet__switch) "\n"
    ".p2align 2\n"
    HORNET_SYMBOL(hornet__switch) ":\n"
    "    sub sp, sp, #176\n"
    "    stp x19, x20, [sp, #0]\n    stp x21, x22, [sp, #16]\n    stp x23, x24, [sp, #32]\n"
    "    stp x25, x26, [sp, #48]\n    stp x27, x28, [sp, #64]\n    stp x29, x30, [sp, #80]\n"
    "    stp d8, d9, [sp, #96]\n    stp d10, d11, [sp, #112]\n    stp d12, d13, [sp, #128]\n"
    "    stp d14, d15, [sp, #144]\n"
    "    mov x9, sp\n    str x9, [x0]\n"
    "    mov sp, x1\n"
    "    ldp x19, x20, [sp, #0]\n    ldp x21, x22, [sp, #16]\n    ldp x23, x24, [sp, #32]\n"
    "    ldp x25, x26, [sp, #48]\n    ldp x27, x28, [sp, #64]\n    ldp x29, x30, [sp, #80]\n"
    "    ldp d8, d9, [sp, #96]\n    ldp d10, d11, [sp, #112]\n    ldp d12, d13, [sp, #128]\n"
    "    ldp d14, d15, [sp, #144]\n"
    "    add sp, sp, #176\n"
    "    ret\n");
#endif

static size_t hornet_stack_size;  // a stack's usable bytes, a multiple of the page size
static void *hornet_kept[HORNET_KEPT_STACKS];  // stacks done with, each the mapping's start
static int hornet_kept_count;

void hornet__stacks_start(struct hornet_task *main_task) {
    (void)main_task;
    size_t page = (size_t)sysconf(_SC_PAGESIZE);
    hornet_stack_size = (hornet__task_stack_size() + page - 1) / page * page;
}

int hornet__stack_new(struct hornet_task *task) {
    size_t mapped = HORNET_GUARD + hornet_stack_size;
    char *mapping = hornet_kept_count > 0 ? hornet_kept[--hornet_kept_count] : NULL;
    if (mapping == NULL) {
        mapping = mmap(NULL, mapped, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (mapping == MAP_FAILED) {
            return 0;
        }
        if (mprotect(mapping, HORNET_GUARD, PROT_NONE) != 0) {
            munmap(mapping, mapped);
            return 0;
        }
    }
    task->stack_low = (uintptr_t)mapping;
    task->stack_high = (uintptr_t)mapping + mapped;
    // What the switch pops (all zero), then where its `ret` goes; then where hornet__task_start would
    // return to, if it did (and its frame chain's end). So it starts as a call would leave it.
    uintptr_t *top = (uintptr_t *)task->stack_high;
    uintptr_t *sp = top - HORNET_SWITCH_FRAME - 2;
    memset(sp, 0, (size_t)(HORNET_SWITCH_FRAME + 2) * sizeof *sp);
#if defined(__x86_64__)
    top[-2] = (uintptr_t)hornet__task_start;
#else
    sp += 2;  // (none on AArch64: the link register is in the frame, and the start's frame is 16-aligned)
    sp[11] = (uintptr_t)hornet__task_start;
#endif
    task->saved_sp = (uintptr_t)sp;
    return 1;
}

void hornet__stack_free(struct hornet_task *task) {
    char *mapping = (char *)task->stack_low;
    size_t mapped = HORNET_GUARD + hornet_stack_size;
    if (hornet_kept_count == HORNET_KEPT_STACKS) {
        munmap(mapping, mapped);
        return;
    }
    // The pages it touched, but for those at the top (which every task uses), back to the system.
#ifdef __APPLE__
    madvise(mapping + HORNET_GUARD, hornet_stack_size - HORNET_RESIDENT_TOP, MADV_FREE);
#else
    madvise(mapping + HORNET_GUARD, hornet_stack_size - HORNET_RESIDENT_TOP, MADV_DONTNEED);
#endif
    hornet_kept[hornet_kept_count++] = mapping;
}

void hornet__switch_to(struct hornet_task *from, struct hornet_task *to) {
    hornet__switch(&from->saved_sp, to->saved_sp);
}
#endif
