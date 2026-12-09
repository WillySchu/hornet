// Helper threads, for system calls that may wait and that have no readiness to wait for (a file, a name
// lookup, a program run, standard input, a blocking extern; on Windows, a socket call): a task's call runs on
// one while the task waits, and the worker runs the others. Up to 64 helpers (256 on Windows, where each
// socket call waiting holds one), started as jobs come; one idle for 10 s ends. Past that, jobs queue.
//
// A job is in its task's frame, which stays where it is while the task waits, as do the arguments it
// points to (and the collector finds them on that task's stack). A helper never touches the Hornet heap
// but through those arguments' bytes; its error text is its own (hornet__error_buffer), and goes back in the
// job. A finished job goes on a list, and the worker is woken (hornet__poller_wake) to ready its task.
#include "internal.h"
#ifdef _WIN32
#include <windows.h>
#else
#include <pthread.h>
#include <signal.h>
#include <time.h>
#endif

enum { HORNET_JOB_QUEUED, HORNET_JOB_RUNNING, HORNET_JOB_DONE, HORNET_JOB_DROPPED };
#ifdef _WIN32
#define HORNET_HELPERS 256
#else
#define HORNET_HELPERS 64
#endif
#define HORNET_HELPER_IDLE_MS 10000

_Thread_local int hornet__on_helper;

#ifdef _WIN32
static SRWLOCK hornet_pool_lock = SRWLOCK_INIT;
static CONDITION_VARIABLE hornet_pool_work = CONDITION_VARIABLE_INIT;
#define HORNET_LOCK() AcquireSRWLockExclusive(&hornet_pool_lock)
#define HORNET_UNLOCK() ReleaseSRWLockExclusive(&hornet_pool_lock)
#define HORNET_SIGNAL() WakeConditionVariable(&hornet_pool_work)
#else
static pthread_mutex_t hornet_pool_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t hornet_pool_work = PTHREAD_COND_INITIALIZER;
#define HORNET_LOCK() pthread_mutex_lock(&hornet_pool_lock)
#define HORNET_UNLOCK() pthread_mutex_unlock(&hornet_pool_lock)
#define HORNET_SIGNAL() pthread_cond_signal(&hornet_pool_work)
#endif

// (Under the lock.)
static struct hornet_job *hornet_queued, *hornet_queued_last, *hornet_finished_jobs;
#ifdef _WIN32
// What each helper runs now, and its thread: a cancel stops the call it makes, if Windows can.
static _Thread_local HANDLE hornet_helper_thread;
#endif
static int64_t hornet_helpers, hornet_idle_helpers;
// (The worker's own.)
static int64_t hornet_jobs_busy;

// Wait for work (under the lock) at most the idle time: false if none came.
static int hornet_await_work(void) {
#ifdef _WIN32
    return SleepConditionVariableSRW(&hornet_pool_work, &hornet_pool_lock, HORNET_HELPER_IDLE_MS, 0) ||
           GetLastError() != ERROR_TIMEOUT;
#else
    struct timespec until;
    clock_gettime(CLOCK_REALTIME, &until);
    until.tv_sec += HORNET_HELPER_IDLE_MS / 1000;
    return pthread_cond_timedwait(&hornet_pool_work, &hornet_pool_lock, &until) == 0;
#endif
}

static void hornet_help(void) {
    hornet__on_helper = 1;
    HORNET_LOCK();
    for (;;) {
        while (hornet_queued == NULL) {
            hornet_idle_helpers++;
            int woken = hornet_await_work();
            hornet_idle_helpers--;
            if (!woken && hornet_queued == NULL) {
                hornet_helpers--;
                HORNET_UNLOCK();
                return;
            }
        }
        struct hornet_job *job = hornet_queued;
        hornet_queued = job->next;
        if (hornet_queued == NULL) {
            hornet_queued_last = NULL;
        }
        job->state = HORNET_JOB_RUNNING;
#ifdef _WIN32
        job->thread = hornet_helper_thread;
#endif
        HORNET_UNLOCK();
        char *error = hornet__error_buffer();
        error[0] = '\0';
        job->run(job);
        memcpy(job->error, error, HORNET_ERROR_SIZE);
        HORNET_LOCK();
        job->state = HORNET_JOB_DONE;
        job->next = hornet_finished_jobs;
        hornet_finished_jobs = job;
        hornet__poller_wake();
    }
}

#ifdef _WIN32
static DWORD WINAPI hornet_helper(LPVOID unused) {
    (void)unused;
    DuplicateHandle(GetCurrentProcess(), GetCurrentThread(), GetCurrentProcess(), &hornet_helper_thread, 0, FALSE,
                    DUPLICATE_SAME_ACCESS);
    hornet_help();
    CloseHandle(hornet_helper_thread);
    return 0;
}
#else
static void *hornet_helper(void *unused) {
    (void)unused;
    hornet_help();
    return NULL;
}
#endif

// A helper more (under the lock): false if none could be started.
static int hornet_start_helper(void) {
#ifdef _WIN32
    HANDLE thread = CreateThread(NULL, 256 * 1024, hornet_helper, NULL, STACK_SIZE_PARAM_IS_A_RESERVATION, NULL);
    if (thread == NULL) {
        return 0;
    }
    CloseHandle(thread);
#else
    pthread_attr_t attributes;
    pthread_t thread;
    if (pthread_attr_init(&attributes) != 0) {
        return 0;
    }
    pthread_attr_setdetachstate(&attributes, PTHREAD_CREATE_DETACHED);
    pthread_attr_setstacksize(&attributes, 256 * 1024);
    int failed = pthread_create(&thread, &attributes, hornet_helper, NULL);
    pthread_attr_destroy(&attributes);
    if (failed) {
        return 0;
    }
#endif
    hornet_helpers++;
    return 1;
}

int hornet__pool_run(struct hornet_job *job) {
    job->error[0] = '\0';
    if (!hornet__tasks_started()) {
        job->run(job);
        return 1;
    }
    if (HORNET_INTERRUPTED()) {
        return 0;
    }
    job->task = hornet__running_task();
    job->state = HORNET_JOB_QUEUED;
    job->next = NULL;
    HORNET_LOCK();
    if (hornet_queued_last != NULL) {
        hornet_queued_last->next = job;
    } else {
        hornet_queued = job;
    }
    hornet_queued_last = job;
    if (hornet_idle_helpers == 0 && hornet_helpers < HORNET_HELPERS && !hornet_start_helper() && hornet_helpers == 0) {
        HORNET_UNLOCK();
        fflush(stdout);
        fputs("panic: no thread could be started for a system call", stderr);
        hornet__panic_end();
    }
    HORNET_SIGNAL();
    HORNET_UNLOCK();
    hornet_jobs_busy++;
    hornet__park(HORNET_BLOCKED_CALLING, "", job);
    if (job->state == HORNET_JOB_DROPPED) {
        return 0;
    }
    if (job->error[0] != '\0') {
        memcpy(hornet__error_buffer(), job->error, HORNET_ERROR_SIZE);
    }
    return 1;
}

int64_t hornet__pool_busy(void) {
    return hornet_jobs_busy;
}

void hornet__pool_finished(void) {
    if (hornet_jobs_busy == 0) {
        return;
    }
    HORNET_LOCK();
    struct hornet_job *done = hornet_finished_jobs;
    hornet_finished_jobs = NULL;
    HORNET_UNLOCK();
    while (done != NULL) {
        struct hornet_job *next = done->next;  // (before the task can go on, and its frame with the job)
        hornet_jobs_busy--;
        hornet__ready(done->task);
        done = next;
    }
}

// A cancel of the task waiting for `job`: one not begun is dropped, and the task goes on at once; one
// running can't be stopped (but on Windows, where the call it makes is asked to: CancelSynchronousIo), and
// the task waits for it.
void hornet__pool_interrupt(void *waiting) {
    struct hornet_job *job = waiting;
    HORNET_LOCK();
#ifdef _WIN32
    if (job->state == HORNET_JOB_RUNNING && job->thread != NULL) {
        CancelSynchronousIo(job->thread);  // (under the lock: the helper is in this job's call, or just past it)
    }
#endif
    int dropped = job->state == HORNET_JOB_QUEUED;
    if (dropped) {
        struct hornet_job **link = &hornet_queued, *before = NULL;
        while (*link != job) {
            before = *link;
            link = &(*link)->next;
        }
        *link = job->next;
        if (hornet_queued_last == job) {
            hornet_queued_last = before;
        }
        job->state = HORNET_JOB_DROPPED;
    }
    HORNET_UNLOCK();
    if (dropped) {
        hornet_jobs_busy--;
        hornet__ready(job->task);
    }
}

// ---- Blocking externs: a call of one, by the compiled code, with up to six arguments.

struct hornet_blocking {
    int64_t (*function)(void);
    int64_t count;
    int64_t args[6];
};

static void hornet_call_blocking(struct hornet_job *job) {
    struct hornet_blocking *call = job->data;
    int64_t *a = call->args;
    typedef int64_t (*f0)(void);
    typedef int64_t (*f1)(int64_t);
    typedef int64_t (*f2)(int64_t, int64_t);
    typedef int64_t (*f3)(int64_t, int64_t, int64_t);
    typedef int64_t (*f4)(int64_t, int64_t, int64_t, int64_t);
    typedef int64_t (*f5)(int64_t, int64_t, int64_t, int64_t, int64_t);
    typedef int64_t (*f6)(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);
    void (*function)(void) = (void (*)(void))call->function;
    switch (call->count) {
        case 0: job->result = ((f0)function)(); break;
        case 1: job->result = ((f1)function)(a[0]); break;
        case 2: job->result = ((f2)function)(a[0], a[1]); break;
        case 3: job->result = ((f3)function)(a[0], a[1], a[2]); break;
        case 4: job->result = ((f4)function)(a[0], a[1], a[2], a[3]); break;
        case 5: job->result = ((f5)function)(a[0], a[1], a[2], a[3], a[4]); break;
        default: job->result = ((f6)function)(a[0], a[1], a[2], a[3], a[4], a[5]); break;
    }
}

// `function(args...)` (`count` of them), on a helper thread while the running task waits, if there are
// tasks; else at once. What it returns; anything, if the task was cancelled first.
int64_t hornet_blocking_call(int64_t (*function)(void), int64_t count, int64_t a0, int64_t a1, int64_t a2,
                             int64_t a3, int64_t a4, int64_t a5) {
    struct hornet_blocking call = {function, count, {a0, a1, a2, a3, a4, a5}};
    struct hornet_job job = {.run = hornet_call_blocking, .data = &call};
    return hornet__pool_run(&job) ? job.result : -1;
}
