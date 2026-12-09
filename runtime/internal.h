// Declarations the runtime's files share, and what each includes first. Not for the compiled code:
// what it calls is each file's own `hornet_` functions. A name here that is a function's starts with
// `hornet__`, which a program's own functions, and the C functions it declares `extern`, don't.
#ifndef HORNET_INTERNAL_H
#define HORNET_INTERNAL_H

// What the system's headers are asked for beyond standard C: POSIX with its extensions (signal
// stacks), and on macOS the system's own (a thread's stack).
#ifndef _WIN32
#define _XOPEN_SOURCE 700
#define _DARWIN_C_SOURCE
#endif

#include <errno.h>
#include <fcntl.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#ifdef _WIN32
#include <winsock2.h>  // (before windows.h, which would otherwise bring in the older winsock.h)
#include <ws2tcpip.h>
#include <io.h>
// Files are opened binary: Hornet's I/O is bytes (see start.c).
#define HORNET_O_BINARY _O_BINARY
#else
#include <netdb.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/types.h>
#include <sys/wait.h>
#define HORNET_O_BINARY 0
#endif

#include "hornet_typedesc_tags.h"

// ---- The start of a program (start.c).

// Ready to catch a stack overflow (stack_posix.c, stack_windows.c).
void hornet__catch_stack_overflow(void);

// ---- A stack overflow (stack.c).

// The first part of what is said: before the function is looked for, so that it is said whatever
// becomes of the looking.
#define HORNET_STACK_OVERFLOW "panic: stack overflow"

// The program's function that `address` is in, or NULL.
const char *hornet__function_at(const char *address);

// The rest of what is said: " in 'function'" (if there is one to name), what a panic in a task says of
// it, and the newline. Its length. (Nothing here allocates.)
size_t hornet__stack_overflow_rest(char *text, size_t room, const char *function);

// ---- Tasks (task.c), and their stacks (switch_posix.c, switch_windows.c).
//
// Every task runs on the one thread, on a stack of its own, until it waits: then another that is
// ready runs. `main` is a task too, from the first spawn, on the thread's own stack.

enum { HORNET_TASK_READY, HORNET_TASK_RUNNING, HORNET_TASK_PARKED, HORNET_TASK_DONE };

struct hornet_group;
struct hornet_waiter;

// A task's record: on the heap, so that it lives while anything refers to it (its task, its group,
// a variable of the program's).
struct hornet_task {
    void *context;            // its fiber (Windows)
    uintptr_t saved_sp;       // while it isn't running: its stack pointer (Windows: below the registers it keeps)
    uintptr_t stack_low;      // its stack's lowest address, guard included (POSIX); 0 for main's
    uintptr_t stack_high;     // and the top, above its first frame (Windows: known once it has run)
    void (*entry)(void *);    // the function it starts in, given `block`
    void *block;              // what the spawn left it: room for the result, then the arguments
    const char *where;        // the spawn's `file:line:col`; NULL for main
    struct hornet_group *group;
    struct hornet_task *waiters;      // tasks waiting for it to be done, linked by wait_next
    struct hornet_task *wait_next;
    struct hornet_task *run_next;     // the next ready task, while it is ready
    union {
        struct hornet_task *waiting_for;  // while it is parked: the task, or the group's task, it waits for
        const char *blocked_at;           // or, while `blocked` on a channel, where (`file:line:col`, or '')
    };
    void *waiter;             // and what it waits as (a channel's waiter, a select's first; a timer, ...)
    char *error;              // why its last system call failed (C memory, made at the first; NULL for main)
    int32_t live_index;       // where it is in the table of live tasks
    int32_t group_index;      // and in its group's list
    uint8_t state;
    uint8_t blocked;          // what it waits on, other than a task (HORNET_BLOCKED_...), or 0
    uint8_t cancelled;        // it is to return, at its next check (not while `shield` is above 0)
    int32_t shield;           // how many of its ways out for a cancelled task it is in (running `defer`s)
};

// Run `hornet__task_start` when it is first switched to: false if there is no memory for its stack.
int hornet__stack_new(struct hornet_task *task);
// Its stack, once the task is done and is off it.
void hornet__stack_free(struct hornet_task *task);
// How large a task's stack is: HORNET_TASK_STACK's bytes (with K, M, or G after the number: so many of
// those), or 1 MB.
size_t hornet__task_stack_size(void);
// Main becoming a task, at the first spawn.
void hornet__stacks_start(struct hornet_task *main_task);
// Stop running `from` and go on with `to`, where it left off: until something switches back to `from`.
void hornet__switch_to(struct hornet_task *from, struct hornet_task *to);
// Where a task begins, on its own stack.
void hornet__task_start(void);

enum {
    HORNET_BLOCKED_SENDING = 1, HORNET_BLOCKED_RECEIVING, HORNET_BLOCKED_SELECTING,  // (chan.c)
    HORNET_BLOCKED_SLEEPING,  // (events.c)
    HORNET_BLOCKED_READING, HORNET_BLOCKED_WRITING, HORNET_BLOCKED_ACCEPTING, HORNET_BLOCKED_CONNECTING,  // (net.c)
    HORNET_BLOCKED_CALLING,  // a system call on a helper thread (pool.c)
};
// The running task (main's record, before the first spawn: the tasks start).
struct hornet_task *hornet__running_task(void);
// Whether there are tasks yet (the first spawn, or the first wait).
int hornet__tasks_started(void);
// The running task waits, `blocked` (HORNET_BLOCKED_...) at `at`, as `waiter`, until something readies
// it (a cancel too: see hornet_interrupt in task.c).
void hornet__park(int blocked, const char *at, void *waiter);
// `task` will go on, after the tasks ready before it.
void hornet__ready(struct hornet_task *task);
// The next of a sequence of numbers that look random: from HORNET_SCHED_SEED, if it is set, else
// different each run.
uint64_t hornet__random(void);
// Where the channel `waiter` waits on was made, for the deadlock report (NULL: a select's).
const char *hornet__waiter_made(const struct hornet_waiter *waiter);
// A cancel of the task parked as `waiter`: out of its queues, and ready, its routine returning at once.
void hornet__chan_interrupt(struct hornet_waiter *waiter);
// Whether the running task is to return at its next check: hornet_cancelled, which the compiled code
// reads (set on each switch, and by hornet__shield).
extern _Atomic uint8_t hornet_cancelled;
#define HORNET_INTERRUPTED() atomic_load_explicit(&hornet_cancelled, memory_order_relaxed)
// The flag the safepoints read, set by the timer (safepoint.c) when the running task has had its turn.
extern _Atomic uint8_t hornet_preempt;
// How many times the thread has switched tasks (the timer's measure of a turn).
extern _Atomic uint64_t hornet__switches;
// The running task goes to the back of the queue, if any other is ready.
void hornet__yield(void);
// How tasks are run: 0 by turns of the timer; 1 as HORNET_SCHED_SEED decides, the same each run;
// 2 (HORNET_SCHED_STRESS) in an order at random as well, yielding at every other safepoint.
extern int hornet__sched_mode;
// The timer thread, started at the first spawn when hornet__sched_mode is 0.
void hornet__timer_start(void);
// Set each tick of the timer (and at a seeded turn's end): the worker looks for I/O come ready.
extern _Atomic uint8_t hornet__look_due;

// ---- Waiting for the world (events.c, poll_posix.c, poll_windows.c, pool.c).
//
// A task waiting on a socket, a timer, or a system call on a helper thread parks; the worker, with
// nothing ready, waits for one of those to ready something.

// A deadline, in a heap of them: `fire` runs (on the worker) when hornet_monotonic_ms() reaches it.
struct hornet_timer {
    int64_t deadline;
    int64_t index;  // in the heap
    void (*fire)(struct hornet_timer *timer);
    void *keep;  // what the collector keeps while it is pending (a channel), or NULL
};
void hornet__timer_add(struct hornet_timer *timer);
void hornet__timer_remove(struct hornet_timer *timer);  // (if it is in the heap)
// The worker, with nothing ready: wait for something to be (a socket, a timer, a job). False if nothing
// ever will.
int hornet__wait_for_work(void);
// A look, not waiting: tasks that sockets, timers, or jobs ready.
void hornet__look_for_work(void);
void hornet__mark_timers(void (*mark)(uintptr_t low, uintptr_t high));
int64_t hornet_monotonic_ms(void);

// The poller: epoll (Linux) or kqueue (macOS); on Windows, only an event the helpers set.
void hornet__poller_start(void);
// Whether it has started: sockets made after that don't block, and parks instead.
extern int hornet__poller_on;
// Watch descriptor `fd` (for `cookie`) once, for reading and/or writing.
void hornet__poller_arm(int fd, int64_t cookie, int reading, int writing);
// Wait up to `timeout_ms` (-1: for ever) for what has come ready, and hand it on (hornet__net_ready).
void hornet__poller_wait(int64_t timeout_ms);
// From any thread: the worker's wait ends.
void hornet__poller_wake(void);
// The poller watches the stop signals' pipe too (POSIX; stop.c's hornet__signal_fd), if both are there.
void hornet__poller_watch_signals(void);
int hornet__signal_fd(void);
// Stop signals (stop.c): whether a program wants them (then a task may yet be readied by one), those that
// have come passed on, and the channel kept.
int hornet__stops_wanted(void);
void hornet__deliver_signals(void);
void hornet__mark_stops(void (*mark)(uintptr_t low, uintptr_t high));
// A new channel (chan.c); and a value sent on one only if it can go at once: whether it did.
void *hornet_chan_new(int64_t capacity, int64_t size, int64_t holds_pointers, const unsigned char *deep,
                      const char *made);
int hornet__chan_offer(void *chan, const void *value);
// The socket that `cookie` (net.c's) is came ready.
void hornet__net_ready(int64_t cookie, int readable, int writable);
// How many tasks wait on sockets; and a cancel of one of them (its waiter).
int64_t hornet__net_waiting(void);
void hornet__net_interrupt(void *waiter);

// A job for a helper thread: `run` (which never touches the Hornet heap) works on `data`, on the waiting
// task's stack. The task waits for it; with no tasks, it runs at once, on the thread itself.
#define HORNET_ERROR_SIZE 200
struct hornet_job {
    void (*run)(struct hornet_job *job);
    void *data;
    int64_t result;
    struct hornet_task *task;
    struct hornet_job *next;
    int state;  // queued, running, done, dropped (cancelled before it ran)
    void *thread;  // (Windows) the helper's, while it runs
    char error[HORNET_ERROR_SIZE];  // why it failed, if it did (from the helper's error text)
};
// Run `job`: 0 if it was dropped, its task having been cancelled before it ran.
int hornet__pool_run(struct hornet_job *job);
// How many jobs are queued or running; the tasks whose jobs are done readied; and a cancel of a job's task.
int64_t hornet__pool_busy(void);
void hornet__pool_finished(void);
void hornet__pool_interrupt(void *job);
// Whether this thread is a helper (whose error text is its own).
extern _Thread_local int hornet__on_helper;

// Where the running task's (or a helper's) error text goes: HORNET_ERROR_SIZE bytes.
char *hornet__error_buffer(void);

// The running task's stack: false while main is running (or before the first spawn).
int hornet__running_stack(uintptr_t *low, uintptr_t *high);
// The top of main's stack, while it runs: above every frame of the program's (heap.c).
uintptr_t hornet__thread_stack_top(void);
// For the collector: `mark` each range that may hold a pointer to the heap that is the runtime's to
// know of: the other tasks' stacks, and its tables of tasks.
void hornet__mark_tasks(void (*mark)(uintptr_t low, uintptr_t high));

// Where the running task was spawned, or NULL in main: a panic says so after its message, as
// ` (in a task spawned at file:line:col)`.
const char *hornet__running_task_where(void);
// The end of a panic, after its message: that, a newline, and abort().
void hornet__panic_end(void);
// `where: panic: message` (`len` bytes of it; no `where: ` if it is ''), and the end.
void hornet_panic_at(const char *where, const char *msg, int64_t len);

// ---- Memory (memory.c).
//
// Memory a program's values are kept in comes in two kinds: what may hold a pointer, and what is
// known to hold none (`_atomic`: bytes, numbers). The runtime's own scratch memory, which no value
// is ever kept in, is a third, and is freed when it is done with.

void *hornet_alloc(int64_t size);
void *hornet_alloc_atomic(int64_t size);
void *hornet_alloc_zeroed(int64_t count, int64_t size);
void *hornet_alloc_zeroed_atomic(int64_t count, int64_t size);

// `count` items of `size` bytes, uninitialized; as hornet_alloc if they may hold a pointer, else as
// hornet_alloc_atomic.
void *hornet__alloc_items(int64_t count, int64_t size, int holds_pointers);

// Grow memory from hornet_alloc_atomic to `size` bytes, keeping what it held: a str being built.
void *hornet__realloc_atomic(void *ptr, int64_t size);

// `panic: out of memory (allocating N bytes)`, or `N x M bytes` when `size` isn't negative. No
// allocation: this is no time for it.
void hornet__out_of_memory(int64_t count, int64_t size);

// ---- The heap (heap.c), where the program's values are.

// `size` bytes (not negative). All zero if it may hold pointers or `zeroed`, else uninitialized.
void *hornet__heap_alloc(int64_t size, int holds_pointers, int zeroed);

// The object an address is in.
struct hornet_heap_object {
    char *start;
    int64_t size;  // a small object's slot's, which may be more than was asked for
    int holds_pointers;
};

// Whether `address` is in an object on the heap (anywhere in it), and if so which.
int hornet__heap_find(uintptr_t address, struct hornet_heap_object *found);

// Free what nothing reaches from the stack and the registers. (The heap runs it as it needs to.)
void hornet__gc_collect(void);

struct hornet_heap_stats {
    int64_t collections;
    int64_t pages;        // the heap's 64 KB pages in use now
    int64_t empty_pages;  // and those kept empty, for reuse
    int64_t live_bytes;   // in objects (their slots) that the last collection kept
    int64_t freed_bytes;  // by every collection so far
};
void hornet__heap_stats(struct hornet_heap_stats *stats);

// The room an object of `size` bytes is given: its size class, or `size` itself if it is large.
int64_t hornet__heap_slot_size(int64_t size);

// The runtime's own scratch memory.
void *hornet__scratch_alloc(int64_t size);
void *hornet__scratch_realloc(void *ptr, int64_t size);
void hornet__scratch_free(void *ptr);

// Where a sum's payload is: after its 4-byte tag, at 8 (typesys.py's SUM_PAYLOAD_OFFSET).
#define HORNET_SUM_PAYLOAD_OFFSET 8

// A dict's header, which every copy of the dict points to (typesys.py's DICT_HEADER_SIZE and its
// fields). The compiled code writes the bucket layout when it makes the dict: the runtime goes by it.
struct hornet_dict {
    void *buckets;
    int64_t count, tombstones, capacity;
    int64_t key_offset, value_offset;  // where in a bucket, after its state byte, the key and value are
    int64_t stride;  // how far apart buckets are
    int64_t holds_pointers;  // whether a bucket may hold one (in its key or value): how to allocate them
};
_Static_assert(sizeof(struct hornet_dict) == 64 && offsetof(struct hornet_dict, key_offset) == 32,
               "a dict's header is as typesys.py has it");

// Bucket state byte. Tombstones keep probe chains intact after deletion.
#define HORNET_DICT_BUCKET_EMPTY 0
#define HORNET_DICT_BUCKET_OCCUPIED 1
#define HORNET_DICT_BUCKET_TOMBSTONE 2

// Growable byte buffer for print.
struct hornet_buf {
    char *ptr;
    int64_t len;
    int64_t cap;
    int64_t scratch;  // 0: the bytes become a str (from hornet_alloc_atomic); 1: the runtime's scratch memory
};

// Ensure `additional` spare bytes, growing by doubling (as the buffer's kind of memory).
void hornet__buf_ensure(struct hornet_buf *buf, int64_t additional);

static inline void hornet_buf_append_bytes(struct hornet_buf *buf, const char *data, int64_t count) {
    hornet__buf_ensure(buf, count);
    memcpy(buf->ptr + buf->len, data, (size_t)count);
    buf->len += count;
}

static inline void hornet_buf_append_byte(struct hornet_buf *buf, char byte_value) {
    hornet_buf_append_bytes(buf, &byte_value, 1);
}

static inline void hornet_buf_append_cstr(struct hornet_buf *buf, const char *s) {
    hornet_buf_append_bytes(buf, s, (int64_t)strlen(s));
}

// A slice's header, as the compiled code keeps one.
struct hornet_slice {
    void *ptr;
    int64_t len;
    int64_t cap;
};

// Reads of what a value holds, wherever it is. (Hornet lays values out as C would, aligned; these
// don't depend on it.)
static inline int32_t read_i32(const void *addr) {
    int32_t value;
    memcpy(&value, addr, sizeof(value));
    return value;
}

static inline int64_t read_i64(const void *addr) {
    int64_t value;
    memcpy(&value, addr, sizeof(value));
    return value;
}

static inline void *read_ptr(const void *addr) {
    void *value;
    memcpy(&value, addr, sizeof(value));
    return value;
}

// `index`-th 8-byte word of a type descriptor.
static inline uint64_t read_desc_word(const unsigned char *desc, int64_t index) {
    uint64_t value;
    memcpy(&value, desc + index * 8, sizeof(value));
    return value;
}

// ---- Deep copies (deep_copy.c).

// The value at `value`, a bit copy of one of type `desc`, made its own: each slice, dict, and pointer's
// target in it copied, for another task.
void hornet_deep_copy(void *value, const unsigned char *desc);

// ---- Formatting (format.c).

// Format the value at value_addr per type_desc (type_desc[0] is the kind tag).
void hornet__stringify(void *value_addr, const unsigned char *type_desc, int quote_strings, struct hornet_buf *buf);

void hornet_print(void *value_addr, const unsigned char *type_desc);

int64_t hornet_write_fd(int64_t fd, const char *ptr, int64_t len);

// ---- The system's errors (system.c).
//
// The calls differ between POSIX and Windows, and so do their errors: errno there, GetLastError()
// here. hornet_system_error says why the most recent call that noted one failed, either way.

#ifdef _WIN32
void hornet__system_failed_with(DWORD code);
#else
void hornet__system_failed_with(int code);
#endif

// The most recent call's own error.
void hornet__system_failed(void);
// errno's, from the C library (both).
void hornet__errno_failed(void);
// The running task's error text, copied to the heap.
const char *hornet_system_error(void);
// `len` bytes of C memory (malloc's) made the program's: copied to the heap, and freed (io.c).
char *hornet_take(char *from, int64_t len);

#endif
