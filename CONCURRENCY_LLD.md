# Hornet Concurrency Phase 1: Low-Level Design

Oct 17, 2026 · @user

## Overview

Phase 1 lands in six steps, each usable and tested on all three targets before the next starts: tasks, channels, cancellation with preemption, the send rule, I/O on Linux and macOS, then Windows I/O and stop signals. One worker thread runs every task; the collector stays single-threaded.

Decisions carried in:

- **Language:** `spawn f(x) [in g]`, `task[T]`, `task`, `group[T]`, `group`, `chan[T]`, `select`, `closed`; builtins `send`, `recv`, `close`, `wait`, `cancel`. Scope types never escape their block. Channels allocate eagerly.
- **Cancellation:** cooperative, by early return after any call that can park; `defer`s run; while running them the checks are off. `wait` on a cancelled task gives T's zero value.
- **Send rule:** spawn arguments and sent values cross by copy (deep where they hold slices, dicts or pointers); `str` bytes and channels are shared; spawning a method with a pointer receiver is an error.
- **Stacks:** 1 MB reserved per task (`HORNET_TASK_STACK`), 64 KB guard, probes for frames of 64 KB or more; about 32,000 tasks on default Linux.
- **Preemption:** compiled checks (prototyped), one global flag, a timer thread, safepoints double as cancellation points.
- **I/O:** operations that park, not readiness; Windows sockets through the blocking-call pool for now.

Conventions:

| Item | Name |
| --- | --- |
| New runtime files | `runtime/task.c` (records, scheduler), `runtime/switch.c` (stacks, switch), `runtime/chan.c`, `runtime/poll_posix.c`, `runtime/pool.c`, `runtime/deep_copy.c`; `safepoint.c` grows the timer |
| New compiler module | `ir/tasks.py` (spawn entries, joins, cancellation checks) |
| Runtime internals | `hornet__` prefix, declared in `internal.h` |
| Settings | `HORNET_TASK_STACK`, `HORNET_SCHED_SEED`, `HORNET_SAFEPOINT_STRESS` (kept), `HORNET_SAFEPOINTS` (removed in step 3) |
| Test tier | `pytest --sched-stress`, alongside `--gc-stress` |

## Step 1: Tasks, stacks and switching

Programs can `spawn`, `wait` and use groups, on real task stacks; a task switches only when it waits, so order is deterministic until step 3. Programs that never spawn are unchanged: the scheduler starts at the first `spawn`.

### Language and semantic checks

- Keywords `spawn`, `task`, `group`; types `task[T]`, `task`, `group[T]`, `group` parse like `dict[K]V`. The lexer, `hfmt`'s lexer and parser, and the TextMate and Vim files follow.
- `spawn f(args)` and `spawn x.m(args)`: the operand is a call to a Hornet function or method by grammar, as `defer`'s is. Refused: builtins, `extern`s, a method with a pointer receiver.
- ` spawn ...  ` alone is a statement; `task[T] t = spawn f(x)` is the only other form. `spawn f(x) in g` is a statement; `g` is a `group[T]` whose T is f's result, or an untyped `group`.
- Scope types appear only as locals and parameters: refused as fields, elements, dict values, sum variants, results, `&` operands, and on the left of an assignment after the declaration.
- `wait(t)` gives T (`none` for `task`); `wait(g)` gives `[]T` in spawn order (`none` for `group`). Waiting twice gives the same result.
- Until step 4, spawn arguments must be plain (no slice, dict or pointer inside), so no program comes to rely on aliasing before the deep copy exists.
- A `group` declaration takes no initializer; it is a new empty group.

### IR

- **Entry functions.** Each spawn site gets `<f>$spawn<n>(*byte block)`, built in `ir/tasks.py`: it loads the arguments from the block, calls f and stores the result at the block's start. Block layout: result, then arguments, C-aligned; allocated with `hornet_alloc` (or `_atomic` when nothing in it holds a pointer).
- **The spawn.** Evaluate the arguments, store them into a new block, then `hornet_spawn(entry, block, group, where)`, which returns the task record. A new instruction, `IRFunctionAddress(dst, name)`, gives the entry's address (`leaq name(%rip)`, `adrp`/`add`).
- **Joins.** A spawn into a variable registers a deferred `hornet_join(t)` with the block's existing `deferred` list in `typed_builder.py`, so every way out of the block (end, `return`, `break`, `continue`) joins in reverse order, interleaved with the block's `defer`s. A `group` declaration registers `hornet_group_join(g)` the same way.
- **Waits.** `wait(t)` = `hornet_join(t)`, then a load from the block. `wait(g)` = `hornet_group_wait(g, size)`, which returns a new slice of the results copied in spawn order.
- **Escape analysis.** Arguments are copied into the block, so passing `&x` or a slice literal to a spawn needs no heap for x. Scope-type locals hold heap records and never escape, by the checks above.

### Backends

- `IRFunctionAddress` on both architectures.
- Stack probes for frames of 64 KB or more on Linux and macOS: x86-64 touches each 4 KB page below `%rsp` in a loop before moving it; AArch64 the same with `sub sp, sp, #4096` and `str xzr, [sp]`. Windows keeps `___chkstk_ms` from 4 KB.
- The runtime's C is built with `-Wframe-larger-than=32768 -Werror=frame-larger-than=`.

### Runtime

- **Task records** (`task.c`): heap objects that hold pointers. Fields: saved stack pointer, stack low and high, state (ready, running, parked, done), entry and block, waiters (a list of records), group, run-queue link, spawn site, and from later steps the cancelled flag and error texts.
- **The worker** (`hornet__worker()`): current task, FIFO run queue, table of live tasks. Task 0 is `main` on the thread's own stack. A spawn creates the record and stack and queues the task; the spawner runs on.
- **Stacks** (`switch.c`): POSIX `mmap(MAP_NORESERVE)` of size + 64 KB, the low 64 KB `mprotect`ed `PROT_NONE`; a free list of finished stacks, `MADV_DONTNEED` below the top 16 KB before reuse. Windows: fibers, `CreateFiberEx(64 KB commit, size reserve)`, main through `ConvertThreadToFiber`.
- **The switch:** `hornet__switch(&from_sp, to_sp)` per architecture pushes the callee-saved registers, swaps stack pointers and pops. x86-64: `rbx rbp r12-r15`; AArch64: `x19-x28 fp lr d8-d15`; Windows: `SwitchToFiber`. A new stack is built so its first switch returns into `hornet__task_start`, which calls the entry, marks the task done, readies its waiters and switches away.
- **Parking:** `hornet__park(reason)` and `hornet__ready(task)` are the only primitives; `join` and `group_wait` use them. With nothing ready, step 1 panics `all tasks are blocked`, listing each task's spawn site and what it waits for.
- **Collector roots:** the running task's stack from the current frame, as now; every other live task from its saved stack pointer to its high end; the worker's table and queue (C memory, scanned as a range). `__libc_stack_end` is used for task 0 only.
- **Stack overflow:** both handlers check the fault against the current task's guard, walk frames within its bounds, and add the spawn site: `panic: stack overflow in 'f' (in a task spawned at file:line:col)`. Any panic in a task gains the same suffix and ends the program.

### Tests

- Refusals: each form above that is an error, with its message.
- Results through `wait`; joins on every way out of a block, ordered with `defer`s (checked by printed order); groups in spawn order; tasks spawning tasks; 10,000 tasks.
- Overflow in a task names its function and spawn site; `HORNET_TASK_STACK=8M` lets a deeper recursion finish; a 100 KB local array overflows cleanly, not into a neighbour.
- `--gc-stress` with many parked tasks; every test on all three targets.

## Step 2: Channels and select

Tasks can talk: `chan[T]`, `send`, `recv`, `close`, `for v in c`, and `select`. Everything waits through step 1's `park`/`ready`; nothing new in the scheduler but the deadlock report's detail.

### Language and semantic checks

- Keywords `chan`, `select`, `closed`. `closed` is a payload-free built-in variant, like `none`.
- `chan[T]` is one word, a reference to a runtime record; copies share it. `chan[T](n)` makes one with room for n (0: unbuffered; negative: panic). `==` compares identity; a channel prints as `chan[T]`; it can't be a dict key.
- The zero value is a new unbuffered channel. Every place the IR builder zero-initializes storage (declarations, arrays, struct fields) calls `hornet_chan_new(0, size, holds_pointers, where)` for each channel the type holds; storage with no channel is unchanged.
- T can't be or hold a scope type or `closed`, and until step 4 must be plain.
- `send(c, v)` gives nothing; `recv(c)` gives `T | closed` (flattened when T is a sum); `close(c)` gives nothing. `for v in c:` receives until closed and drained.
- `select:` takes arms `recv(c) as v:`, `recv(c):`, `send(c, v):`, and at most one `else:`; at least one channel arm. In a `recv(c) as v` arm, v is `T | closed`.

### IR and calls

- `send(c, v)`: v is stored in a frame slot, then `hornet_send(c, &slot)`.
- `recv(c)`: `hornet_recv(c, &payload)` writes the value into the result's payload and returns 0 for a value, 1 for closed; the IR sets the tag.
- `close(c)`: `hornet_close(c, where)`.
- `select`: the IR fills an array of cases in the frame, each `{kind, chan, value address, closed}`, calls `hornet_select(cases, n, has_else)`, which returns the arm's index (-1 for `else`), and branches on it.

### Runtime (`chan.c`)

- **Record:** element size, whether elements hold pointers, capacity, a ring buffer (a heap object of that kind), count, head, closed, creation site, and FIFO queues of waiting senders and receivers.
- **A waiter** is a struct in the parked task's C frame: the task, the value's address (a sender's slot or a receiver's payload), and its select, if any. Parked frames stay put, so the addresses hold, and the collector finds them on the task's stack.
- **send:** a waiting receiver takes the value directly; else the buffer if it has room; else the sender parks until a receiver takes it. On a closed channel: `panic: send on a closed channel` (with the send's position).
- **recv:** from the buffer (then a parked sender's value refills it); else directly from a waiting sender; else closed and empty gives `closed`; else park.
- **close:** a second close panics. Every waiting receiver gets `closed`; every waiting sender panics as above.
- **select:** visit the cases in a random order (the worker's generator, seeded by `HORNET_SCHED_SEED` when set), take the first that can proceed; else `else` if present; else queue a waiter on every case's channel with a shared select record, park, and on waking remove the others.
- **Deadlock:** the report lists every blocked task: `sending on a channel made at file:line`, `receiving`, `in a select at file:line`, `waiting for a task spawned at file:line`.

### Tests

- Rendezvous on unbuffered channels; FIFO order; a full buffer blocks; drain after close; `for v in c`; `recv` giving `closed`.
- `select`: each arm kind, `else`, both of two ready arms chosen over 1,000 rounds, the binding's type.
- Panics: send on closed, double close, the deadlock report's text.
- Zero values: two declared channels are distinct; a struct copy shares its channel; a refused element type each.
- `--gc-stress` with values held only in buffers and in parked senders' slots; all three targets.

## Step 3: Cancellation and safepoints

Tasks can be cancelled and are preempted: a task observes cancellation after any call that can park, and safepoints are both preemption and cancellation points. Programs with no reachable `spawn` get no checks at all, so their code and cost are unchanged.

### What cancels

- `cancel(t)`, `cancel(g)` (every unfinished task of g; a later spawn into g starts cancelled).
- Leaving a block early (`return`, `break`, `continue`, or a cancelled task's own early return) cancels the block's unfinished tasks and groups, then joins them. Reaching the block's end only joins.
- So cancellation runs down the tree: a cancelled task's early return cancels its own children.
- A task returning an `Error` cancels nothing; `wait` on a cancelled task gives T's zero value (the block's result slot is zeroed at spawn).

### Compiler

- **Parking calls.** `ir/tasks.py` computes, over the whole program's call graph, which functions can park: those calling a parking runtime routine (`join`, `group_wait`, `send`, `recv`, `select`, the safepoint, and step 5's I/O and `blocking extern`s), or a function that can.
- **The check.** After each call to one: `cmpb $0, hornet_cancelled(%rip)` and `jne` to a cancellation exit (AArch64 as for safepoints). After a safepoint the check sits in its out-of-line block, so the fast path is unchanged.
- **The exit.** One out-of-line block per distinct set of open `defer`s at the check: `hornet__shield(+1)`, the open blocks' deferred calls innermost first (`leave(0)`, with cancel-joins for tasks), `hornet__shield(-1)`, then a return of the zero value (the zero-initialization routine for a composite result). The caller's own check then takes its exit.
- **Joins** registered in step 1 take a mode: plain on the block's end, cancel-then-join on every other way out.
- **Safepoints** lose `HORNET_SAFEPOINTS`: `optimize/safepoints.py` places them whenever the program has a reachable `spawn`.

### Runtime

- **The flag.** `_Atomic uint8_t hornet_cancelled` next to `hornet_preempt`, written only by the worker: on each switch it becomes the incoming task's `cancelled && shield == 0`; `cancel` of the running task and `hornet__shield` rewrite it. (Phase 2 needs it per worker.)
- **Parked when cancelled.** `cancel` readies a parked, unshielded task; its routine returns at once (a receive as `closed`, a join without waiting), and the compiled check takes the exit. Shielded parks are not interrupted; they are bounded by their own timeouts, and a cleanup that blocks forever shows in the deadlock report.
- **`hornet__safepoint`:** clears `hornet_preempt`; with others ready, puts the task at the back of the queue and switches. Step 5 adds a non-waiting poll first.
- **Timer thread** (`safepoint.c`), started at the first spawn: sleeps to 10 ms deadlines (`clock_nanosleep` absolute; Windows a high-resolution waitable timer, else `Sleep(10)`); sets `hornet_preempt` when the running task's slice, from the worker's atomic `running_since`, reaches 10 ms; waits on a condition variable while the worker is idle. It never touches the heap.
- **`posix_spawn`.** `hornet_process_run` moves from `fork` to `posix_spawn`, since a thread now exists: a child of `fork` can deadlock on a lock another thread held.

### `--sched-stress`

- `HORNET_SCHED_SEED=n`: ready tasks run in a seeded random order instead of FIFO; `hornet_preempt` stays set and each safepoint yields with probability ½ from the same generator; `select`'s order uses it too; no timer thread. One seed gives one interleaving, every run.
- `pytest --sched-stress` runs every program with a seed made from the test's id and `HORNET_SCHED_SEED_BASE` (default 0), so CI can sweep bases. Refused with `--quick`, as `--gc-stress` is; combinable with it.

### Tests

- Early return from a block whose task is blocked on a channel finishes at once; a task in a pure compute loop is cancelled at its next safepoint; cancellation reaches grandchildren.
- Defers run on cancellation, including ones that send on a buffered channel or wait for a child; nested shields.
- `cancel(g)` mid-flight; `wait` on a cancelled task gives zero; a spawn into a cancelled group.
- Preemption: a task looping on `select` with `else`, never parking, lets another task run.
- A program with no spawn compiles to exactly the same code as before (assembly compared).
- A new benchmark, `task_ping`: two tasks passing a counter over unbuffered channels a million times, to track switch cost.

## Step 4: The send rule

No two tasks share a mutable object: whatever crosses into a task (spawn arguments, a `send`ed value, a select send arm's value) is copied so the receiver owns it. Step 1's plain-only restriction on spawn arguments is lifted.

### Classification (semantic)

A new `sendable(type)` in `semantic/` puts each type in one of four kinds:

| Kind | Types | At the crossing |
| --- | --- | --- |
| plain | int, float, bool, byte, enums, `none`, `str` (immutable bytes, shared); structs, fixed arrays and sums whose parts are all plain | bit copy, as today |
| deep | slices, dicts, pointers to structs, and composites containing any of these | `hornet_deep_copy` |
| shared | `chan[T]` | the reference, as is |
| refused | `task`, `group`, their typed forms; `*byte`, `*int` and other pointers to scalars; function values closing over state (none exist yet); `Conn` before its rework below | error |

- Errors name the crossing and the part: `cannot send 'Job' to a task: field 'out' is a group, which never leaves its block` (at the argument's span).
- Pointer-receiver method spawns stay refused (step 1).

### Compiler

- At each crossing of a deep type: `hornet_deep_copy(dest, src, typedesc)` into the spawn block or the send slot. Plain types keep the existing copy; nothing is emitted for shared ones.
- Type descriptors gain what the walk needs: per field or element, offset and kind (plain run, pointer, slice, dict, str, chan, sum tag). They already exist for the collector's precise slot layout; extended rather than duplicated.

### Runtime: `deep_copy.c`

- `hornet_deep_copy(void *dest, const void *src, const hornet_typedesc *t)`: recursive over the descriptor, allocating each new object with the source's size class.
- A table of objects already copied (open-addressed, malloc'd, per call) maps each source to its copy: shared references stay shared within the copy, and cycles terminate.
- Slices copy only `[start, end)` of their backing array with capacity equal to length; dicts are rebuilt with the same iteration order.
- `str` bytes and channels are carried over as references.
- The copy runs on the sender, before the crossing, so the receiver never sees a half-made value; a collection during the copy finds the partial copy through the dest slot (rooted) and the table (scanned conservatively as a root while live).

### `Conn`

- `Conn` becomes its socket plus fields that are plain: the read buffer moves into the runtime, kept per socket (`hornet_tcp_read` fills a malloc'd buffer owned by the socket table; std:net copies out what a read returns).
- So `Conn` and `Request` (whose `_conn` is a `Conn`) are sendable, and a server can hand a request to a spawned handler.
- Closing a socket another task still reads is a use-after-close: the socket table generation-checks each id, so the read fails with `closed` rather than touching a reused descriptor.

### Tests

- Mutation after spawn or send isn't seen by the receiver, and the receiver's mutation isn't seen by the sender: nested slices of dicts of structs, sums holding slices, pointers to structs.
- Aliasing kept: a struct holding the same slice twice arrives holding one copy twice; a cyclic list arrives cyclic.
- A copy under `HORNET_GC_STRESS=1` (collection at every allocation inside the copy).
- Each refused kind gives its error text; `Request` handed to a task and answered there.
- Benchmark: `send_copy`, a 1,000-element slice of structs sent 10,000 times, to track copy cost.

## Step 5: I/O on Linux and macOS

A task waiting on the network, a timer or a slow system call parks instead of blocking the worker, so a server handles connections concurrently. Single-threaded programs see no change in behaviour.

### Poller (`poll_posix.c`)

- epoll on Linux, kqueue on macOS, created at the first spawn (before that, I/O keeps blocking as today, so programs without tasks need no poller).
- Sockets become non-blocking at creation. Each operation tries first; on `EAGAIN` it registers the descriptor one-shot for that direction with the task as the waiter, and parks.
- One waiter per descriptor and direction; a second is a panic (`two tasks reading the same connection`), since its order would be unspecified.
- `hornet__poll(timeout_ms)`: readies the waiters of descriptors that came ready. The worker calls it with 0 at each safepoint and when tasks remain ready, and with the next timer's deadline (or forever) when none are.
- An interrupted wait (`EINTR`) is retried; the I/O routines are audited for `EINTR` at the same time.

### Timers

- A binary heap of (deadline, task or channel) in the worker, on `hornet_monotonic_ms`.
- `std:time` gains `sleep(int ms)` (park until the deadline) and `after(int ms) -> chan[none]` (a channel of capacity 1 which the timer sends on, then closes; the heap holds it, so it lives until it fires).
- Socket deadlines move from `SO_RCVTIMEO`/`SO_SNDTIMEO` to the heap: a read with a timeout parks on the descriptor and the timer, and whichever comes first readies it (the other is removed). The error text stays `timed out`.
- A cancelled task's timer entries are removed with its waiters.

### Blocking pool (`pool.c`)

- Helper threads (up to 64, started on demand, idle ones exit after 10 s) for calls with no readiness model: `getaddrinfo`, regular-file reads and writes, `posix_spawn` and the wait for the child, terminal stdin, `fsync`.
- A job is a C function and a malloc'd argument block. The task parks; the helper runs the job and pushes the finished job to a lock-protected done list, then writes the worker's wakeup descriptor (an eventfd on Linux, a pipe on macOS) registered in the poller.
- **Helpers never touch the Hornet heap.** Inputs are copied into the block and results come back in malloc'd memory, copied into the heap by the worker. `hornet_read_line` and the file reads are reworked this way. Errors come back as text in the block.
- A cancelled task whose job is running parks shielded until the job finishes and then discards the result (a running system call isn't interrupted); jobs not yet started are dropped.
- stdout and stderr writes stay direct: they're short, usually to a terminal or pipe, and keeping them in order with `print` matters more.

### `blocking extern`

- `blocking extern int f(...)` marks a user extern as one that may block: calls go through the pool when tasks exist, directly otherwise.
- Its arguments must be plain values or pointers to scalars (`*byte` buffers); a pointer to the Hornet heap is refused, since the collector may run during the call (pinning comes later if needed).
- The standard library's own externs that block are marked, which is how the pool's job list above is chosen.

### Per-task state

- The error text for the net and system routines (`hornet_net_error` and friends), and the missing-key note, move from globals to the task record, so one task's failure can't overwrite another's between the call and the read.

### `std:http`

- `respond` becomes `respond(Request r, Response response) -> NoneResult`: the request carries its connection, so a handler needs no `Server`. `Server.respond` is removed.
- The idiom becomes:

```
Server s = listen("0.0.0.0", 8080)?
group handlers
while true:
    Request r = s.next()?
    spawn handle(r) in handlers
```

- `examples/serve.ht` moves to that idiom.

### Deadlock detection

- "All tasks are blocked" now means: none ready, no descriptor registered, no timer pending and no pool job running. A task waiting on `accept` forever is a server, not a deadlock.

### Tests

- 200 concurrent clients against a server whose handler sleeps 50 ms: total time well under serial time.
- Read deadline fires while another task keeps running; `after` in a `select` against a slow channel; `sleep` ordering.
- DNS and file reads through the pool while a task computes; a pool job outlived by a cancelled task.
- Two tasks reading one connection panic; an `EINTR` storm (a `SIGALRM` timer) changes nothing.
- Error text of one task survives another's failure.
- Existing HTTP server tests run with handlers spawned.

## Step 6: Windows I/O and stop signals

### Windows sockets through the pool

- Tasks run on fibers (step 1); there is no readiness poller yet, so each socket operation that would block is a pool job: `recv`, `send`, `accept`, `connect` run blocking on a helper thread with the deadline as `SO_RCVTIMEO`/`SO_SNDTIMEO` there.
- `pool.c` gains a Windows half: threads via `CreateThread`, the wakeup an auto-reset event the worker waits on with `WaitForSingleObject(event, next_timer)` in place of the poller's wait.
- The helper cap is raised to 256 on Windows, since each in-flight socket holds one; past it, jobs queue. Noted as the reason IOCP comes next.
- Cancellation of a task parked on a socket job: `CancelSynchronousIo` on the helper's thread, then the shielded wait for the job as on POSIX.
- Timers and `after` reuse step 5's heap unchanged.

### Stop signals as a channel

- `std:os` gains `stop_signals() -> chan[int]`: SIGINT and SIGTERM (Windows: Ctrl-C and Ctrl-Break, close, logoff, shutdown, given as 2 and 15) arrive as values on a channel of capacity 4.
- The first call installs the handling; until then the default behaviour stands. A signal arriving while the channel is full falls back to the default (so a stuck program can still be stopped).
- **POSIX.** `sigaction` without `SA_RESTART` writes the number to a self-pipe (async-signal-safe), registered in the poller; the worker sends it on the channel. On Linux the pipe could be a `signalfd`, but that needs the signal blocked in every thread, pool helpers included, so the pipe it is.
- **Windows.** `SetConsoleCtrlHandler`'s handler (on its own system thread) pushes the event to the done list and sets the wakeup event; for close, logoff and shutdown it then waits up to 4 s for the program to exit, as Windows allows.
- Without tasks (no worker loop) `stop_signals()` still works: the channel is received from on the main task, whose park drives the poller.
- `examples/serve.ht` stops on a signal: a `select` of `s.next()`-in-a-task against `recv(stop)`.

### Tests

- SIGINT and SIGTERM to a running server: handlers finish, defers run, exit 0 (native and qemu targets).
- A full channel falls back to the default (killed by the signal).
- Windows: Ctrl-C via `GenerateConsoleCtrlEvent` if Wine delivers it, skipped otherwise; concurrent clients against a Windows server.

## Cross-cutting

### Runtime entry points

Added to `tests/runtime/test_runtime_linking.py`'s list as each step lands:

| Step | Symbols |
| --- | --- |
| 1 | `hornet_spawn`, `hornet_join`, `hornet_group_join`, `hornet_group_wait`, `hornet__switch`, `hornet__task_start`, `hornet__park`, `hornet__ready`, `hornet__worker` |
| 2 | `hornet_chan_new`, `hornet_send`, `hornet_recv`, `hornet_close`, `hornet_select` |
| 3 | `hornet_cancel`, `hornet_group_cancel`, `hornet__shield`, `hornet_cancelled` |
| 4 | `hornet_deep_copy` |
| 5 | `hornet__poll`, `hornet_sleep`, `hornet_after`, `hornet__pool_run` |
| 6 | `hornet_stop_signals` |

### README

- A concurrency section: `spawn`, the scope types and that they never leave their block, channels and `select`, the five builtins, cancellation (what triggers it, that defers run, that **`wait` on a cancelled task gives T's zero value**), the send rule and what's refused, preemption.
- Settings: `HORNET_TASK_STACK`, `HORNET_SCHED_SEED`; the `--sched-stress` tier in the testing section.
- `std:time` `sleep`/`after`; `std:os` `stop_signals`; `std:http`'s `respond(r, response)`; `blocking extern`.
- Limits: one worker thread; about 32,000 live tasks on default Linux; Windows sockets cost a thread each while in flight.

### Risks

- **qemu-user and Wine.** Context switching, `mmap` guard pages, fibers and signal delivery under emulation are the likeliest places for target-only failures; step 1's tests are the canary.
- **The task cap.** `vm.max_map_count` (65,530) at two mappings per stack. Raising it, or one mapping per stack with the guard by `mprotect` (one VMA split, still two), are the options if it bites; checked at spawn with a clear panic.
- **`EINTR`.** The timer thread sends nothing, but stop signals arrive without `SA_RESTART`: every blocking call in the runtime needs a retry loop (audited in step 5, enforced by the storm test).
- **Pool and stdin.** A pool thread blocked reading the terminal can't be interrupted portably; a cancelled reader leaves one helper stuck until a line arrives.
- **Conservative scanning of parked stacks** (from the stack pointer saved at the switch to the top) retains more than precise scanning would; tolerable at expected task counts.

### Open items

- IOCP on Windows (phase 2), several workers (phase 2: per-worker flags, stealing, a thread-safe heap).
- Read-only sharing and move semantics in place of deep copy.
- Pinning for `blocking extern` heap pointers.

