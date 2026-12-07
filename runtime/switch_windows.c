// Tasks' stacks on Windows, and switching between them (see task.c): each task is a fiber, whose stack
// Windows keeps as it does a thread's (HORNET_TASK_STACK bytes reserved, 1 MB unless set, as in
// `HORNET_TASK_STACK=8M`; a guard page below what is in use; a large frame probes its pages), and
// SwitchToFiber switches. Its registers are pushed first, onto the stack it leaves, so that the
// collector finds there what they held.
#include "internal.h"

#ifdef _WIN32
static SIZE_T hornet_stack_size;

void hornet__stacks_start(struct hornet_task *main_task) {
    hornet_stack_size = hornet__task_stack_size();
    main_task->context = ConvertThreadToFiberEx(NULL, FIBER_FLAG_FLOAT_SWITCH);
    if (main_task->context == NULL) {
        fflush(stdout);
        fputs("panic: tasks can't be started: the thread didn't become a fiber", stderr);
        hornet__panic_end();
    }
}

// A fiber's start: where its stack is, and room kept back on it to report its overflow (as there is on
// the thread's: stack_windows.c), then the task.
static void CALLBACK hornet_fiber_start(void *task) {
    ULONG_PTR low, high;
    GetCurrentThreadStackLimits(&low, &high);
    ((struct hornet_task *)task)->stack_low = (uintptr_t)low;
    ((struct hornet_task *)task)->stack_high = (uintptr_t)high;
    ULONG kept_back = 64 * 1024;
    SetThreadStackGuarantee(&kept_back);
    hornet__task_start();
}

// Fibers whose tasks are done, for the next: switched to, one goes on in hornet__task_start with the
// task it is then for.
#define HORNET_KEPT_FIBERS 1024
static struct {
    void *fiber;
    uintptr_t saved_sp, stack_low, stack_high;
} hornet_kept[HORNET_KEPT_FIBERS];
static int hornet_kept_count;

int hornet__stack_new(struct hornet_task *task) {
    if (hornet_kept_count > 0) {
        hornet_kept_count--;
        task->context = hornet_kept[hornet_kept_count].fiber;
        task->saved_sp = hornet_kept[hornet_kept_count].saved_sp;
        task->stack_low = hornet_kept[hornet_kept_count].stack_low;
        task->stack_high = hornet_kept[hornet_kept_count].stack_high;
        return 1;
    }
    task->context = CreateFiberEx(64 * 1024, hornet_stack_size, FIBER_FLAG_FLOAT_SWITCH, hornet_fiber_start, task);
    return task->context != NULL;
}

void hornet__stack_free(struct hornet_task *task) {
    if (hornet_kept_count == HORNET_KEPT_FIBERS) {
        DeleteFiber(task->context);
        return;
    }
    hornet_kept[hornet_kept_count].fiber = task->context;
    hornet_kept[hornet_kept_count].saved_sp = task->saved_sp;
    hornet_kept[hornet_kept_count].stack_low = task->stack_low;
    hornet_kept[hornet_kept_count].stack_high = task->stack_high;
    hornet_kept_count++;
}

// (Its frame is below its caller's, where the registers were put.)
__attribute__((noinline)) static void hornet_switch_fiber(struct hornet_task *from, struct hornet_task *to) {
    volatile uintptr_t here = 0;
    from->saved_sp = (uintptr_t)&here;
    SwitchToFiber(to->context);
}

void hornet__switch_to(struct hornet_task *from, struct hornet_task *to) {
    __builtin_unwind_init();
    hornet_switch_fiber(from, to);
}
#endif
