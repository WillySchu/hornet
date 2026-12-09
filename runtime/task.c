// Tasks: `spawn`, `wait`, `cancel`, and groups. One thread runs them all, a task at a time: the running task
// goes on until it waits for one that isn't done, or its turn is up at a safepoint (safepoint.c), and
// then the one that has been ready longest runs, where it left off. A task's stack is its own
// (switch_posix.c, switch_windows.c).
//
// A cancelled task returns at its next check, running its `defer`s (with the checks off while it does:
// its shield); one parked is readied for it, its routine returning at once. Each switch sets
// hornet_cancelled, which the checks read, for the task switched to.
//
// Nothing of this runs until the first spawn: then main becomes a task, on the thread's own stack.
//
// A task's record is on the heap, held by the variable the program keeps it in, by its group, and
// while it isn't done by the table of live tasks here (which the collector is told of, with each
// waiting task's stack). A group holds its tasks in a list: a group with a result type holds them all,
// for their results; one without holds each only until it is done.
#include "internal.h"

struct hornet_group {
    struct hornet_task **tasks;  // on the heap
    int64_t count, capacity;
    int64_t typed;  // whether it has a result type, and so keeps its tasks when they are done
    int64_t cancelled;  // and whether it was: a task spawned into it is too
};

int hornet__sched_mode;
static int64_t hornet_ready_count;

static struct hornet_task *hornet_running;  // NULL until the first spawn
static struct hornet_task *hornet_main;
static struct hornet_task *hornet_ready_first, *hornet_ready_last;
static struct hornet_task *hornet_finished;  // a task just done: its stack is freed once it is off it
static struct hornet_task **hornet_live;  // every task not done, main's included (C memory)
static int64_t hornet_live_count, hornet_live_capacity;

size_t hornet__task_stack_size(void) {
    const char *setting = getenv("HORNET_TASK_STACK");
    if (setting == NULL) {
        return (size_t)1 << 20;
    }
    char *end;
    unsigned long long value = strtoull(setting, &end, 10), unit = 1;
    if (*end == 'K' || *end == 'k') {
        unit = 1024;
    } else if (*end == 'M' || *end == 'm') {
        unit = 1024 * 1024;
    } else if (*end == 'G' || *end == 'g') {
        unit = 1024 * 1024 * 1024;
    }
    end += unit != 1;
    if (end == setting || *end != '\0' || value > ((unsigned long long)1 << 40) / unit || value * unit < 16 * 1024) {
        fflush(stdout);
        fprintf(stderr, "panic: HORNET_TASK_STACK is a task's stack size, at least 16K, as in 1M or 65536: got '%s'",
                setting);
        hornet__panic_end();
    }
    return (size_t)(value * unit);
}

static void hornet_add_live(struct hornet_task *task) {
    if (hornet_live_count == hornet_live_capacity) {
        int64_t capacity = hornet_live_capacity ? 2 * hornet_live_capacity : 64;
        struct hornet_task **grown = realloc(hornet_live, (size_t)capacity * sizeof *grown);
        if (grown == NULL) {
            hornet__out_of_memory(capacity, (int64_t)sizeof *grown);
        }
        hornet_live = grown;
        hornet_live_capacity = capacity;
    }
    task->live_index = (int32_t)hornet_live_count;
    hornet_live[hornet_live_count++] = task;
}

static void hornet_remove_live(struct hornet_task *task) {
    struct hornet_task *last = hornet_live[--hornet_live_count];
    hornet_live[task->live_index] = last;
    last->live_index = task->live_index;
    hornet_live[hornet_live_count] = NULL;
}

static void hornet_ready(struct hornet_task *task) {
    task->state = HORNET_TASK_READY;
    task->run_next = NULL;
    if (hornet_ready_last == NULL) {
        hornet_ready_first = task;
    } else {
        hornet_ready_last->run_next = task;
    }
    hornet_ready_last = task;
    hornet_ready_count++;
}

// The task to run next, out of the queue: the first, or under HORNET_SCHED_STRESS any, at random.
static inline __attribute__((always_inline)) struct hornet_task *hornet_take_ready(void) {
    struct hornet_task *before = NULL, *next = hornet_ready_first;
    if (hornet__sched_mode == 2 && next != NULL) {
        for (uint64_t skip = hornet__random() % (uint64_t)hornet_ready_count; skip > 0; skip--) {
            before = next;
            next = next->run_next;
        }
    }
    if (next == NULL) {
        return NULL;
    }
    if (before == NULL) {
        hornet_ready_first = next->run_next;
    } else {
        before->run_next = next->run_next;
    }
    if (hornet_ready_last == next) {
        hornet_ready_last = before;
    }
    hornet_ready_count--;
    return next;
}

static inline int hornet_interrupted(const struct hornet_task *task) {
    return task->cancelled && task->shield == 0;
}

static void hornet_release_finished(void) {
    if (hornet_finished != NULL) {
        hornet__stack_free(hornet_finished);
        hornet_finished = NULL;
    }
}

// "main", or "the task spawned at file:line:col".
static void hornet_name_task(const struct hornet_task *task) {
    if (task->where == NULL) {
        fputs("main", stderr);
    } else {
        fprintf(stderr, "the task spawned at %s", task->where);
    }
}

// Nothing is ready, and so nothing ever will be: each task that isn't done, and what it waits for.
static __attribute__((noinline, cold)) void hornet_all_blocked(void) {
    static const char *const doing[] = {"", "sending", "receiving", "in the select", "sleeping", "reading",
                                        "writing", "accepting", "connecting", "calling"};
    static const char *const channel[] = {"", " on the channel made at ", " from the channel made at ", "", "",
                                          "", "", "", "", ""};
    fflush(stdout);
    fputs("panic: all tasks are blocked\n", stderr);
    for (int64_t i = 0; i < hornet_live_count; i++) {
        const struct hornet_task *task = hornet_live[i];
        fputs("  ", stderr);
        hornet_name_task(task);
        if (task->blocked == 0 && task->waiting_for != NULL) {
            fputs(", waiting for ", stderr);
            hornet_name_task(task->waiting_for);
        } else if (task->blocked != 0) {
            fprintf(stderr, ", %s", doing[task->blocked]);
            if (task->blocked_at[0] != '\0') {
                fprintf(stderr, " at %s", task->blocked_at);
            }
            const char *made = task->blocked <= HORNET_BLOCKED_SELECTING ? hornet__waiter_made(task->waiter) : NULL;
            if (made != NULL && made[0] != '\0') {
                fprintf(stderr, "%s%s", channel[task->blocked], made);
            }
        }
        fputc('\n', stderr);
    }
    fflush(stderr);
    abort();
}

// hornet_cancelled for the running task; and a cancelled loop's safepoint taken at once.
static inline __attribute__((always_inline)) void hornet_flag_running(void) {
    int interrupted = hornet_interrupted(hornet_running);
    atomic_store_explicit(&hornet_cancelled, (uint8_t)interrupted, memory_order_relaxed);
    if (interrupted) {
        atomic_store_explicit(&hornet_preempt, 1, memory_order_relaxed);
    }
}

// The running task stops (it is parked, done, or yields): the task ready longest goes on. With none ready,
// the thread waits for a socket, a timer, or a job to ready one; if none ever will, every task is blocked.
// While tasks are ready, it looks for those each tick of the timer (or, without it, at each turn's end).
static __attribute__((noinline)) struct hornet_task *hornet_wait_for_ready(void) {
    struct hornet_task *next;
    while ((next = hornet_take_ready()) == NULL) {
        if (!hornet__wait_for_work()) {
            hornet_all_blocked();
        }
    }
    return next;
}

static void hornet_run_next(void) {
    if (atomic_load_explicit(&hornet__look_due, memory_order_relaxed)) {
        atomic_store_explicit(&hornet__look_due, 0, memory_order_relaxed);
        hornet__look_for_work();
    }
    struct hornet_task *next = hornet_take_ready();
    if (next == NULL) {
        next = hornet_wait_for_ready();
    }
    struct hornet_task *from = hornet_running;
    hornet_running = next;
    next->state = HORNET_TASK_RUNNING;
    if (next != from) {
        uint64_t switches = atomic_load_explicit(&hornet__switches, memory_order_relaxed);
        atomic_store_explicit(&hornet__switches, switches + 1, memory_order_relaxed);
        hornet_flag_running();
        hornet__switch_to(from, next);
    }
    hornet_release_finished();  // (back on this task's stack, after another's ended)
}

static void hornet_start_tasks(void) {
    struct hornet_task *main_task = hornet__heap_alloc((int64_t)sizeof *main_task, 1, 1);
    main_task->state = HORNET_TASK_RUNNING;
    main_task->stack_high = hornet__thread_stack_top();
    hornet__stacks_start(main_task);
    hornet_add_live(main_task);
    hornet_main = hornet_running = main_task;
    const char *stress = getenv("HORNET_SCHED_STRESS");
    hornet__sched_mode = stress != NULL && *stress != '\0' && strcmp(stress, "0") != 0 ? 2
                         : getenv("HORNET_SCHED_SEED") != NULL                         ? 1
                                                                                      : 0;
    if (hornet__sched_mode == 0) {
        hornet__timer_start();
    } else {
        atomic_store_explicit(&hornet_preempt, 1, memory_order_relaxed);  // (every safepoint decides)
    }
    hornet__poller_start();
}

int hornet__tasks_started(void) {
    return hornet_running != NULL;
}

char *hornet__error_buffer(void) {
    static _Thread_local char helper_error[HORNET_ERROR_SIZE];
    static char main_error[HORNET_ERROR_SIZE];
    if (hornet__on_helper) {
        return helper_error;
    }
    struct hornet_task *task = hornet_running;
    if (task == NULL || task == hornet_main) {
        return main_error;
    }
    if (task->error == NULL) {
        task->error = calloc(1, HORNET_ERROR_SIZE);
        if (task->error == NULL) {
            hornet__out_of_memory(1, HORNET_ERROR_SIZE);
        }
    }
    return task->error;
}

static void hornet_group_add(struct hornet_group *group, struct hornet_task *task) {
    if (group->count == group->capacity) {
        int64_t capacity = group->capacity ? 2 * group->capacity : 8;
        struct hornet_task **grown = hornet__heap_alloc(capacity * (int64_t)sizeof *grown, 1, 1);
        if (group->count > 0) {
            memcpy(grown, group->tasks, (size_t)group->count * sizeof *grown);
        }
        group->tasks = grown;
        group->capacity = capacity;
    }
    task->group = group;
    task->group_index = (int32_t)group->count;
    group->tasks[group->count++] = task;
}

// For chan.c; this file's own calls inline it.
void hornet__ready(struct hornet_task *task) {
    hornet_ready(task);
}

struct hornet_task *hornet__running_task(void) {
    if (hornet_running == NULL) {
        hornet_start_tasks();
    }
    return hornet_running;
}

void hornet__park(int blocked, const char *at, void *waiter) {
    struct hornet_task *self = hornet__running_task();
    self->blocked = (uint8_t)blocked;
    self->blocked_at = at;
    self->waiter = waiter;
    self->state = HORNET_TASK_PARKED;
    hornet_run_next();
    self->blocked = 0;
    self->blocked_at = NULL;  // (waiting_for, too)
    self->waiter = NULL;
}

void hornet__yield(void) {
    if (hornet_running == NULL || hornet_ready_first == NULL) {
        return;
    }
    hornet_ready(hornet_running);
    hornet_run_next();
}

int64_t hornet_time_ms(void);
int64_t hornet_monotonic_ms(void);

uint64_t hornet__random(void) {
    static uint64_t state;
    if (state == 0) {
        const char *seed = getenv("HORNET_SCHED_SEED");
        state = seed != NULL ? strtoull(seed, NULL, 10)
                             : (uint64_t)hornet_time_ms() ^ (uint64_t)hornet_monotonic_ms() << 24 ^ (uintptr_t)&state;
        state = state * 0x9e3779b97f4a7c15u + 0x2545f4914f6cdd1du;  // (no seed leaves it 0)
        state |= 1;
    }
    state ^= state >> 12;  // xorshift64*
    state ^= state << 25;
    state ^= state >> 27;
    return state * 0x2545f4914f6cdd1du;
}

// A spawn: a new task, ready to call `entry` with `block`, in `group` (NULL: none). The spawner goes
// on; the task runs when the spawner, or another, waits.
void *hornet_spawn(void (*entry)(void *), void *block, struct hornet_group *group, const char *where) {
    if (hornet_running == NULL) {
        hornet_start_tasks();
    }
    struct hornet_task *task = hornet__heap_alloc((int64_t)sizeof *task, 1, 1);
    task->entry = entry;
    task->block = block;
    task->where = where;
    task->cancelled = group != NULL && group->cancelled;  // (if so, its function gives the zero value at once)
    if (!hornet__stack_new(task)) {
        fflush(stdout);
        fprintf(stderr, "%s: panic: no memory for a new task's stack (%lld tasks are not done)", where,
                (long long)hornet_live_count);
        hornet__panic_end();
    }
    hornet_add_live(task);
    if (group != NULL) {
        hornet_group_add(group, task);
    }
    hornet_ready(task);
    return task;
}

// Where every task begins: it calls its function, then is done. (A stack taken up again, as a fiber is,
// goes on here with the task it is now for: the one running.)
void hornet__task_start(void) {
    for (;;) {
        hornet_release_finished();
        struct hornet_task *self = hornet_running;
        self->entry(self->block);
        self->state = HORNET_TASK_DONE;
        if (self->error != NULL) {
            free(self->error);
            self->error = NULL;
        }
        for (struct hornet_task *waiter = self->waiters; waiter != NULL;) {
            struct hornet_task *next = waiter->wait_next;
            waiter->wait_next = NULL;
            hornet_ready(waiter);
            waiter = next;
        }
        self->waiters = NULL;
        struct hornet_group *group = self->group;
        if (group != NULL && !group->typed) {  // (one with no result type keeps only the tasks not done)
            struct hornet_task *last = group->tasks[--group->count];
            group->tasks[self->group_index] = last;
            last->group_index = self->group_index;
            group->tasks[group->count] = NULL;
        }
        hornet_remove_live(self);
        hornet_finished = self;
        hornet_run_next();
    }
}

// `wait(t)`, and leaving the block `t` is declared in: once the task is done, its block (where its
// result is).
// (Cancelled, it returns at once, and the compiled code returns.)
void *hornet_join(struct hornet_task *task) {
    if (task->state != HORNET_TASK_DONE && !HORNET_INTERRUPTED()) {
        struct hornet_task *self = hornet_running;
        self->wait_next = task->waiters;
        task->waiters = self;
        self->waiting_for = task;
        self->state = HORNET_TASK_PARKED;
        hornet_run_next();
        self->waiting_for = NULL;
    }
    return task->block;
}

// A cancel of `task`, parked: out of whatever it waits in, and ready (but for a system call that has begun:
// it waits for that).
static void hornet_interrupt(struct hornet_task *task) {
    switch (task->blocked) {
        case 0:
            break;  // (a join)
        case HORNET_BLOCKED_SENDING:
        case HORNET_BLOCKED_RECEIVING:
        case HORNET_BLOCKED_SELECTING:
            hornet__chan_interrupt(task->waiter);  // (which readies it)
            return;
        case HORNET_BLOCKED_SLEEPING:
            hornet__timer_remove(task->waiter);
            hornet_ready(task);
            return;
        case HORNET_BLOCKED_CALLING:
            hornet__pool_interrupt(task->waiter);
            return;
        default:
            hornet__net_interrupt(task->waiter);
            return;
    }
    struct hornet_task **link = task->waiting_for != NULL ? &task->waiting_for->waiters : NULL;
    while (link != NULL && *link != task) {
        link = &(*link)->wait_next;
    }
    if (link != NULL) {
        *link = task->wait_next;
    }
    task->wait_next = NULL;
    task->waiting_for = NULL;
    hornet_ready(task);
}

// `cancel(t)`: unless it is done, it returns at its next check, and a parked task (but one running its
// `defer`s) is readied for it.
void hornet_cancel(struct hornet_task *task) {
    if (task->state == HORNET_TASK_DONE || task->cancelled) {
        return;
    }
    task->cancelled = 1;
    if (task == hornet_running) {
        hornet_flag_running();
    } else if (task->state == HORNET_TASK_PARKED && task->shield == 0) {
        hornet_interrupt(task);
    }
}

// `cancel(g)`: each of its tasks not done, and each spawned into it from now on.
void hornet_group_cancel(struct hornet_group *group) {
    group->cancelled = 1;
    for (int64_t i = 0; i < group->count; i++) {
        hornet_cancel(group->tasks[i]);
    }
}

// The running task goes into (1) or comes out of (-1) a way out for a cancelled task: while it is in one,
// its checks are off.
void hornet__shield(int64_t by) {
    if (hornet_running != NULL) {
        hornet_running->shield += (int32_t)by;
        hornet_flag_running();
    }
}

// A group's declaration: a new one, empty; `typed` if it has a result type.
void *hornet_group_new(int64_t typed) {
    struct hornet_group *group = hornet__heap_alloc((int64_t)sizeof *group, 1, 1);
    group->typed = typed;
    return group;
}

// `wait(g)` of a group with no result type, and leaving the block `g` is declared in: once each task
// spawned into it is done (those spawned while waiting too).
void hornet_group_join(struct hornet_group *group) {
    if (group->typed) {
        for (int64_t i = 0; i < group->count; i++) {
            if (group->tasks[i]->state != HORNET_TASK_DONE && (hornet_join(group->tasks[i]), HORNET_INTERRUPTED())) {
                return;
            }
        }
        return;
    }
    while (group->count > 0) {
        hornet_join(group->tasks[0]);  // (which, done, is no longer in the list)
        if (HORNET_INTERRUPTED()) {
            return;
        }
    }
}

// `wait(g)` of a `group[T]`: once each of its tasks is done, their results (`size` bytes each, which
// may hold pointers if `holds_pointers`) in the order they were spawned, as a new slice at `result`.
void hornet_group_wait(struct hornet_group *group, int64_t size, int64_t holds_pointers, struct hornet_slice *result) {
    hornet_group_join(group);
    int64_t count = HORNET_INTERRUPTED() ? 0 : group->count;
    char *items = count > 0 && size > 0 ? hornet__alloc_items(count, size, (int)holds_pointers) : NULL;
    for (int64_t i = 0; i < count && items != NULL; i++) {
        memcpy(items + i * size, group->tasks[i]->block, (size_t)size);
    }
    result->ptr = items;
    result->len = count;
    result->cap = count;
}

int hornet__running_stack(uintptr_t *low, uintptr_t *high) {
    if (hornet_running == NULL || hornet_running == hornet_main) {
        return 0;
    }
    *low = hornet_running->stack_low;
    *high = hornet_running->stack_high;
    return 1;
}

const char *hornet__running_task_where(void) {
    return hornet_running == NULL ? NULL : hornet_running->where;
}

void hornet__mark_tasks(void (*mark)(uintptr_t low, uintptr_t high)) {
    hornet__mark_timers(mark);  // (a channel `after` sends on: there may be one before any task)
    hornet__mark_stops(mark);
    if (hornet_running == NULL) {
        return;
    }
    mark((uintptr_t)hornet_live, (uintptr_t)(hornet_live + hornet_live_count));
    mark((uintptr_t)&hornet_running, (uintptr_t)(&hornet_running + 1));
    mark((uintptr_t)&hornet_finished, (uintptr_t)(&hornet_finished + 1));
    for (int64_t i = 0; i < hornet_live_count; i++) {
        const struct hornet_task *task = hornet_live[i];
        if (task != hornet_running && task->saved_sp != 0) {  // (a fiber not yet run has nothing on its stack)
            mark(task->saved_sp, task->stack_high);
        }
    }
}
