// What tasks wait on besides each other and channels: deadlines (`sleep`, `after`, a socket's timeout), sockets
// (net.c, through the poller), and system calls on helper threads (pool.c). The worker looks for what has
// come ready each tick while tasks are ready (task.c's hornet_run_next), and waits for it when none is.
#include "internal.h"
#ifndef _WIN32
#include <time.h>
#endif

// The deadlines, earliest first: a binary heap (C memory).
static struct hornet_timer **hornet_timers;
static int64_t hornet_timer_count, hornet_timer_capacity;

static void hornet_timer_place(int64_t i, struct hornet_timer *timer) {
    hornet_timers[i] = timer;
    timer->index = i;
}

static void hornet_timer_up(int64_t i) {
    struct hornet_timer *timer = hornet_timers[i];
    while (i > 0 && hornet_timers[(i - 1) / 2]->deadline > timer->deadline) {
        hornet_timer_place(i, hornet_timers[(i - 1) / 2]);
        i = (i - 1) / 2;
    }
    hornet_timer_place(i, timer);
}

static void hornet_timer_down(int64_t i) {
    struct hornet_timer *timer = hornet_timers[i];
    for (;;) {
        int64_t child = 2 * i + 1;
        if (child >= hornet_timer_count) {
            break;
        }
        if (child + 1 < hornet_timer_count && hornet_timers[child + 1]->deadline < hornet_timers[child]->deadline) {
            child++;
        }
        if (hornet_timers[child]->deadline >= timer->deadline) {
            break;
        }
        hornet_timer_place(i, hornet_timers[child]);
        i = child;
    }
    hornet_timer_place(i, timer);
}

void hornet__timer_add(struct hornet_timer *timer) {
    if (hornet_timer_count == hornet_timer_capacity) {
        int64_t capacity = hornet_timer_capacity ? 2 * hornet_timer_capacity : 64;
        struct hornet_timer **grown = realloc(hornet_timers, (size_t)capacity * sizeof *grown);
        if (grown == NULL) {
            hornet__out_of_memory(capacity, (int64_t)sizeof *grown);
        }
        hornet_timers = grown;
        hornet_timer_capacity = capacity;
    }
    hornet_timers[hornet_timer_count] = timer;
    hornet_timer_up(hornet_timer_count++);
}

void hornet__timer_remove(struct hornet_timer *timer) {
    int64_t i = timer->index;
    if (i < 0 || i >= hornet_timer_count || hornet_timers[i] != timer) {
        return;
    }
    struct hornet_timer *last = hornet_timers[--hornet_timer_count];
    timer->index = -1;
    if (last != timer) {
        hornet_timer_place(i, last);
        hornet_timer_up(i);
        hornet_timer_down(last->index);
    }
}

// Each timer whose deadline has come, fired.
static void hornet_fire_timers(void) {
    int64_t now = hornet_monotonic_ms();
    while (hornet_timer_count > 0 && hornet_timers[0]->deadline <= now) {
        struct hornet_timer *due = hornet_timers[0];
        hornet__timer_remove(due);
        due->fire(due);
    }
}

void hornet__mark_timers(void (*mark)(uintptr_t low, uintptr_t high)) {
    for (int64_t i = 0; i < hornet_timer_count; i++) {
        mark((uintptr_t)&hornet_timers[i]->keep, (uintptr_t)(&hornet_timers[i]->keep + 1));
    }
}

void hornet__look_for_work(void) {
    hornet__poller_wait(0);
    hornet_fire_timers();
    hornet__pool_finished();
    hornet__deliver_signals();
}

int hornet__wait_for_work(void) {
    if (hornet_timer_count == 0 && hornet__net_waiting() == 0 && hornet__pool_busy() == 0 &&
        !hornet__stops_wanted()) {
        return 0;  // (once stop signals are wanted, one may yet come: a server waits for it)
    }
    int64_t timeout = -1;
    if (hornet_timer_count > 0) {
        timeout = hornet_timers[0]->deadline - hornet_monotonic_ms();
        timeout = timeout < 0 ? 0 : timeout;
    }
    hornet__poller_wait(timeout);
    hornet_fire_timers();
    hornet__pool_finished();
    hornet__deliver_signals();
    return 1;
}

// ---- std:time's sleep and after.

struct hornet_sleeper {
    struct hornet_timer timer;  // (first: the timer is the sleeper)
    struct hornet_task *task;
};

static void hornet_sleep_over(struct hornet_timer *timer) {
    hornet__ready(((struct hornet_sleeper *)timer)->task);
}

// `sleep(ms)`: the running task waits `ms` milliseconds (with no tasks, the thread does). 0 or less: it
// lets the others ready go first.
void hornet_sleep(int64_t ms) {
    if (!hornet__tasks_started()) {
        if (ms <= 0) {
            return;
        }
#ifdef _WIN32
        Sleep((DWORD)ms);
#else
        struct timespec left = {(time_t)(ms / 1000), (long)(ms % 1000) * 1000000L};
        while (nanosleep(&left, &left) != 0 && errno == EINTR) {
        }
#endif
        return;
    }
    if (HORNET_INTERRUPTED()) {
        return;
    }
    if (ms <= 0) {
        hornet__yield();
        return;
    }
    struct hornet_sleeper sleeper = {{hornet_monotonic_ms() + ms, -1, hornet_sleep_over, NULL},
                                     hornet__running_task()};
    hornet__timer_add(&sleeper.timer);
    hornet__park(HORNET_BLOCKED_SLEEPING, "", &sleeper.timer);
}

void hornet__chan_fire(void *chan);

static void hornet_after_over(struct hornet_timer *timer) {
    void *chan = timer->keep;
    free(timer);
    hornet__chan_fire(chan);
}

// `after(ms)`'s: in `ms` milliseconds, `chan` (made by std:time, with room for one) gets `none`, and is
// closed. Until then it is kept here.
void hornet_after(void *chan, int64_t ms) {
    struct hornet_timer *timer = malloc(sizeof *timer);
    if (timer == NULL) {
        hornet__out_of_memory(1, (int64_t)sizeof *timer);
    }
    *timer = (struct hornet_timer){hornet_monotonic_ms() + (ms > 0 ? ms : 0), -1, hornet_after_over, chan};
    hornet__timer_add(timer);
}
