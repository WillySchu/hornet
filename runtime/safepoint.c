// Safepoints: where the compiled code checks whether the runtime asks the running task to stop (the
// checks are placed by optimize/safepoints.py, in a program that can spawn). A check reads
// hornet_preempt and, if it is set, calls hornet__safepoint_stub, which keeps every register: so the
// check moves nothing in the code around it, and a collection there finds what the registers held on
// the stack. A loop's check then reads hornet_cancelled, and returns if the task is to.
//
// The timer thread sets hornet_preempt when the running task has had a turn of 10 ms or more, and the
// task yields to the others ready. Under HORNET_SCHED_SEED or HORNET_SCHED_STRESS there is no timer:
// the flag stays set, and safepoints count out turns instead, so that a seed gives one order of events,
// the same each run: a turn of 512 to 1535 safepoints (hornet__random's), or under stress, of one or
// more, ending at each safepoint as a coin falls.
//
// HORNET_SAFEPOINT_STRESS=N keeps the flag set, so that every check calls in, and collects at every Nth:
// to show a register the stub doesn't keep, or one the collector doesn't find. HORNET_SIGNAL_STORM=N (POSIX)
// interrupts the program's threads every N microseconds with a signal that does nothing, so that every
// system call that can be is interrupted (EINTR) now and then: each must go on as if it hadn't been.
#include "internal.h"
#ifdef _WIN32
#include <windows.h>
#else
#include <pthread.h>
#include <signal.h>
#include <time.h>
#endif

// (A line of its own: read by every check, written seldom.)
_Alignas(64) _Atomic uint8_t hornet_preempt;
_Atomic uint8_t hornet_cancelled;
_Atomic uint64_t hornet__switches;
_Atomic uint8_t hornet__look_due;
static int64_t hornet_stress_every, hornet_stress_count;
static int64_t hornet_turn_left;  // (under a seed: safepoints to go in this turn)
static uint64_t hornet_turn_switches;  // (and the switches when it began)

#ifndef _WIN32
static void hornet_ignore(int signal) {
    (void)signal;
}
#endif

__attribute__((constructor)) static void hornet_safepoint_settings(void) {
    const char *stress = getenv("HORNET_SAFEPOINT_STRESS");
    hornet_stress_every = stress != NULL ? strtoll(stress, NULL, 10) : 0;
    if (hornet_stress_every > 0) {
        atomic_store_explicit(&hornet_preempt, 1, memory_order_relaxed);
    }
#ifndef _WIN32
    const char *storm = getenv("HORNET_SIGNAL_STORM");
    long every = storm != NULL ? strtol(storm, NULL, 10) : 0;
    if (every > 0) {
        struct sigaction action;
        memset(&action, 0, sizeof action);
        action.sa_handler = hornet_ignore;  // (no SA_RESTART: calls are interrupted)
        sigemptyset(&action.sa_mask);
        sigaction(SIGALRM, &action, NULL);
        struct itimerval interval = {{every / 1000000, every % 1000000}, {every / 1000000, every % 1000000}};
        setitimer(ITIMER_REAL, &interval, NULL);
    }
#endif
}

void hornet__safepoint(void);
void hornet__safepoint(void) {
    if (hornet_stress_every > 0 && ++hornet_stress_count % hornet_stress_every == 0) {
        hornet__gc_collect();
    }
    if (HORNET_INTERRUPTED()) {
        return;  // (a loop's check returns)
    }
    if (hornet__sched_mode == 0) {
        if (hornet_stress_every <= 0) {
            atomic_store_explicit(&hornet_preempt, 0, memory_order_relaxed);
        }
        hornet__yield();
        return;
    }
    if (hornet__sched_mode == 2) {
        if (hornet__random() % 2 == 0) {
            atomic_store_explicit(&hornet__look_due, 1, memory_order_relaxed);
            hornet__yield();
        }
        return;
    }
    uint64_t switches = atomic_load_explicit(&hornet__switches, memory_order_relaxed);
    if (switches != hornet_turn_switches || hornet_turn_left <= 0) {  // (a new turn)
        hornet_turn_switches = switches;
        hornet_turn_left = 512 + (int64_t)(hornet__random() % 1024);
    }
    if (--hornet_turn_left == 0) {
        atomic_store_explicit(&hornet__look_due, 1, memory_order_relaxed);
        hornet__yield();
    }
}

// The timer: every 10 ms, if the thread hasn't switched tasks since the last time, the running task's
// turn is up. (It touches nothing but the two counters, and never the heap.)
#define HORNET_TURN_MS 10

static void hornet_tick(uint64_t *seen) {
    atomic_store_explicit(&hornet__look_due, 1, memory_order_relaxed);
    uint64_t now = atomic_load_explicit(&hornet__switches, memory_order_relaxed);
    if (now == *seen) {
        atomic_store_explicit(&hornet_preempt, 1, memory_order_relaxed);
    }
    *seen = now;
}

#ifdef _WIN32
#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x2
#endif
static DWORD WINAPI hornet_timer(LPVOID unused) {
    (void)unused;
    HANDLE timer = CreateWaitableTimerExW(NULL, NULL, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
    uint64_t seen = 0;
    for (;;) {
        LARGE_INTEGER due = {.QuadPart = -(LONGLONG)HORNET_TURN_MS * 10000};  // (in 100 ns, from now)
        if (timer != NULL && SetWaitableTimer(timer, &due, 0, NULL, NULL, FALSE)) {
            WaitForSingleObject(timer, INFINITE);
        } else {
            Sleep(HORNET_TURN_MS);
        }
        hornet_tick(&seen);
    }
    return 0;
}

void hornet__timer_start(void) {
    HANDLE thread = CreateThread(NULL, 64 * 1024, hornet_timer, NULL, STACK_SIZE_PARAM_IS_A_RESERVATION, NULL);
    if (thread != NULL) {
        CloseHandle(thread);
    }
}
#else
static void *hornet_timer(void *unused) {
    (void)unused;
    sigset_t all;  // (signals are the program's thread's to take)
    sigfillset(&all);
    pthread_sigmask(SIG_BLOCK, &all, NULL);
    struct timespec next;
    clock_gettime(CLOCK_MONOTONIC, &next);
    uint64_t seen = 0;
    for (;;) {
        next.tv_nsec += HORNET_TURN_MS * 1000000L;
        if (next.tv_nsec >= 1000000000L) {
            next.tv_nsec -= 1000000000L;
            next.tv_sec++;
        }
#ifdef __APPLE__
        struct timespec now, left;
        clock_gettime(CLOCK_MONOTONIC, &now);
        left.tv_sec = next.tv_sec - now.tv_sec;
        left.tv_nsec = next.tv_nsec - now.tv_nsec;
        if (left.tv_nsec < 0) {
            left.tv_nsec += 1000000000L;
            left.tv_sec--;
        }
        if (left.tv_sec >= 0) {
            while (nanosleep(&left, &left) != 0 && errno == EINTR) {
            }
        }
#else
        while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &next, NULL) == EINTR) {
        }
#endif
        hornet_tick(&seen);
    }
    return NULL;
}

void hornet__timer_start(void) {
    pthread_attr_t attributes;
    pthread_t thread;
    if (pthread_attr_init(&attributes) != 0) {
        return;
    }
    pthread_attr_setdetachstate(&attributes, PTHREAD_CREATE_DETACHED);
    pthread_attr_setstacksize(&attributes, 64 * 1024);
    pthread_create(&thread, &attributes, hornet_timer, NULL);  // (without it, no task is preempted)
    pthread_attr_destroy(&attributes);
}
#endif

#ifdef __APPLE__
#define HORNET_SYMBOL(name) "_" #name
#else
#define HORNET_SYMBOL(name) #name
#endif
// What each step does to the stack, for an unwinder walking up from a fault in what the stub calls
// (stack_posix.c's and stack_windows.c's, naming the function a stack overflow was in): DWARF's call
// frame information elsewhere, Windows' own unwind codes there.
#ifdef _WIN32
#define HORNET_CFI(text) ""
#define HORNET_SEH(text) "    " text "\n"
#else
#define HORNET_CFI(text) "    " text "\n"
#define HORNET_SEH(text) ""
#endif

// hornet__safepoint_stub: hornet__safepoint, keeping the registers C may change. (The others C keeps
// itself. The flags needn't be kept: the check has just set them, and nothing reads them after it.)
#if defined(__x86_64__)
// Called with %rsp 16-byte aligned, as at any call in the compiled code: nine pushes realign it, and
// 32 bytes more are Windows' shadow space (unneeded elsewhere, and harmless).
__asm__(
    ".text\n"
    ".globl " HORNET_SYMBOL(hornet__safepoint_stub) "\n"
    HORNET_SEH(".seh_proc " HORNET_SYMBOL(hornet__safepoint_stub))
    HORNET_SYMBOL(hornet__safepoint_stub) ":\n"
    HORNET_CFI(".cfi_startproc")
    "    pushq %rax\n" HORNET_CFI(".cfi_adjust_cfa_offset 8") HORNET_SEH(".seh_pushreg %rax")
    "    pushq %rcx\n" HORNET_CFI(".cfi_adjust_cfa_offset 8") HORNET_SEH(".seh_pushreg %rcx")
    "    pushq %rdx\n" HORNET_CFI(".cfi_adjust_cfa_offset 8") HORNET_SEH(".seh_pushreg %rdx")
    "    pushq %rsi\n" HORNET_CFI(".cfi_adjust_cfa_offset 8") HORNET_SEH(".seh_pushreg %rsi")
    "    pushq %rdi\n" HORNET_CFI(".cfi_adjust_cfa_offset 8") HORNET_SEH(".seh_pushreg %rdi")
    "    pushq %r8\n" HORNET_CFI(".cfi_adjust_cfa_offset 8") HORNET_SEH(".seh_pushreg %r8")
    "    pushq %r9\n" HORNET_CFI(".cfi_adjust_cfa_offset 8") HORNET_SEH(".seh_pushreg %r9")
    "    pushq %r10\n" HORNET_CFI(".cfi_adjust_cfa_offset 8") HORNET_SEH(".seh_pushreg %r10")
    "    pushq %r11\n" HORNET_CFI(".cfi_adjust_cfa_offset 8") HORNET_SEH(".seh_pushreg %r11")
    "    subq $32, %rsp\n" HORNET_CFI(".cfi_adjust_cfa_offset 32") HORNET_SEH(".seh_stackalloc 32")
    HORNET_SEH(".seh_endprologue")
    "    call " HORNET_SYMBOL(hornet__safepoint) "\n"
    "    addq $32, %rsp\n" HORNET_CFI(".cfi_adjust_cfa_offset -32")
    "    popq %r11\n" HORNET_CFI(".cfi_adjust_cfa_offset -8")
    "    popq %r10\n" HORNET_CFI(".cfi_adjust_cfa_offset -8")
    "    popq %r9\n" HORNET_CFI(".cfi_adjust_cfa_offset -8")
    "    popq %r8\n" HORNET_CFI(".cfi_adjust_cfa_offset -8")
    "    popq %rdi\n" HORNET_CFI(".cfi_adjust_cfa_offset -8")
    "    popq %rsi\n" HORNET_CFI(".cfi_adjust_cfa_offset -8")
    "    popq %rdx\n" HORNET_CFI(".cfi_adjust_cfa_offset -8")
    "    popq %rcx\n" HORNET_CFI(".cfi_adjust_cfa_offset -8")
    "    popq %rax\n" HORNET_CFI(".cfi_adjust_cfa_offset -8")
    "    ret\n"
    HORNET_CFI(".cfi_endproc")
    HORNET_SEH(".seh_endproc"));
#elif defined(__aarch64__)
// x0-x17 and the link register (x18 is the platform's on macOS, and C doesn't change it).
__asm__(
    ".text\n"
    ".globl " HORNET_SYMBOL(hornet__safepoint_stub) "\n"
    ".p2align 2\n"
    HORNET_SYMBOL(hornet__safepoint_stub) ":\n"
    HORNET_CFI(".cfi_startproc")
    "    sub sp, sp, #160\n"
    HORNET_CFI(".cfi_def_cfa_offset 160")
    "    stp x0, x1, [sp, #0]\n    stp x2, x3, [sp, #16]\n    stp x4, x5, [sp, #32]\n"
    "    stp x6, x7, [sp, #48]\n    stp x8, x9, [sp, #64]\n    stp x10, x11, [sp, #80]\n"
    "    stp x12, x13, [sp, #96]\n    stp x14, x15, [sp, #112]\n    stp x16, x17, [sp, #128]\n"
    "    str x30, [sp, #144]\n"
    HORNET_CFI(".cfi_offset x30, -16")
    "    bl " HORNET_SYMBOL(hornet__safepoint) "\n"
    "    ldp x0, x1, [sp, #0]\n    ldp x2, x3, [sp, #16]\n    ldp x4, x5, [sp, #32]\n"
    "    ldp x6, x7, [sp, #48]\n    ldp x8, x9, [sp, #64]\n    ldp x10, x11, [sp, #80]\n"
    "    ldp x12, x13, [sp, #96]\n    ldp x14, x15, [sp, #112]\n    ldp x16, x17, [sp, #128]\n"
    "    ldr x30, [sp, #144]\n"
    "    add sp, sp, #160\n"
    HORNET_CFI(".cfi_def_cfa_offset 0")
    "    ret\n"
    HORNET_CFI(".cfi_endproc"));
#endif
