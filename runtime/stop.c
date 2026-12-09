// Stop signals as a channel: `std:os`'s stop_signals(). Once it is called, SIGINT and SIGTERM (on Windows:
// Ctrl-C, as 2; Ctrl-Break, the console closing, logoff, and shutdown, as 15) arrive as values on a channel
// with room for 4, instead of ending the program. One that comes while the channel is full, or while 4 have
// come that the program hasn't yet taken in (one that never waits, say), ends it as it would have: so that a
// program stuck can still be stopped.
//
// A signal is only noted where it arrives: on POSIX, its number is written to a pipe (all a handler may
// safely do), which the poller watches; on Windows, the handler (on a thread of the system's) puts it on a
// list and wakes the worker. The worker passes each on (hornet__deliver_signals), when it looks for I/O.
#include "internal.h"
#ifdef _WIN32
#include <windows.h>
#else
#include <signal.h>
#endif

static void *hornet_stops;  // the channel (kept by the collector: hornet__mark_stops)
static _Atomic int hornet_unread;  // signals noted, not yet passed on to the channel

#ifdef _WIN32
static SRWLOCK hornet_stop_lock = SRWLOCK_INIT;
static int64_t hornet_pending[16];  // (under the lock)
static int hornet_pending_count;

static BOOL WINAPI hornet_console_event(DWORD event) {
    int64_t number = event == CTRL_C_EVENT ? 2 : 15;
    if (atomic_fetch_add(&hornet_unread, 1) >= 4) {
        return FALSE;  // (the next handler, the system's: the program ends)
    }
    AcquireSRWLockExclusive(&hornet_stop_lock);
    if (hornet_pending_count < 16) {
        hornet_pending[hornet_pending_count++] = number;
    }
    ReleaseSRWLockExclusive(&hornet_stop_lock);
    hornet__poller_wake();
    if (event == CTRL_CLOSE_EVENT || event == CTRL_LOGOFF_EVENT || event == CTRL_SHUTDOWN_EVENT) {
        Sleep(4000);  // (the time Windows allows: then it ends the program, whatever this returns)
    }
    return TRUE;
}
#else
static int hornet_stop_pipe[2] = {-1, -1};

static void hornet_note_signal(int number) {
    if (atomic_fetch_add(&hornet_unread, 1) >= 4) {
        signal(number, SIG_DFL);
        raise(number);
        return;
    }
    int saved = errno;
    unsigned char byte = (unsigned char)number;
    ssize_t written = write(hornet_stop_pipe[1], &byte, 1);
    (void)written;  // (a pipe that full has signals enough to deliver)
    errno = saved;
}

int hornet__signal_fd(void) {
    return hornet_stop_pipe[0];
}
#endif

// `stop_signals()`: the channel, made (and the handling started) at the first call.
void *hornet_stop_signals(void) {
    if (hornet_stops != NULL) {
        return hornet_stops;
    }
    hornet_stops = hornet_chan_new(4, 8, 0, NULL, "");
#ifdef _WIN32
    if (hornet__poller_on == 0) {
        hornet__poller_start();  // (the event the handler wakes the worker with)
    }
    SetConsoleCtrlHandler(hornet_console_event, TRUE);
#else
    if (pipe(hornet_stop_pipe) != 0) {
        perror("stop_signals");
        abort();
    }
    for (int i = 0; i < 2; i++) {
        fcntl(hornet_stop_pipe[i], F_SETFL, fcntl(hornet_stop_pipe[i], F_GETFL) | O_NONBLOCK);
        fcntl(hornet_stop_pipe[i], F_SETFD, FD_CLOEXEC);
    }
    hornet__poller_watch_signals();
    struct sigaction action;
    memset(&action, 0, sizeof action);
    action.sa_handler = hornet_note_signal;  // (no SA_RESTART: a call waiting is interrupted, and goes on)
    sigemptyset(&action.sa_mask);
    sigaction(SIGINT, &action, NULL);
    sigaction(SIGTERM, &action, NULL);
#endif
    return hornet_stops;
}

int hornet__stops_wanted(void) {
    return hornet_stops != NULL;
}

// The program ends as signal `number` would have ended it.
static void hornet_stop_now(int64_t number) {
    fflush(stdout);
#ifdef _WIN32
    (void)number;
    ExitProcess(0xC000013A);  // (STATUS_CONTROL_C_EXIT: what Ctrl-C ends a program with)
#else
    signal((int)number, SIG_DFL);
    raise((int)number);
    abort();
#endif
}

void hornet__deliver_signals(void) {
    if (hornet_stops == NULL) {
        return;
    }
    for (;;) {
        int64_t number;
#ifdef _WIN32
        AcquireSRWLockExclusive(&hornet_stop_lock);
        int any = hornet_pending_count > 0;
        if (any) {
            number = hornet_pending[0];
            memmove(hornet_pending, hornet_pending + 1, (size_t)--hornet_pending_count * sizeof *hornet_pending);
        }
        ReleaseSRWLockExclusive(&hornet_stop_lock);
        if (!any) {
            return;
        }
#else
        unsigned char byte;
        ssize_t got = read(hornet_stop_pipe[0], &byte, 1);
        if (got != 1) {
            if (got < 0 && errno == EINTR) {
                continue;
            }
            return;
        }
        number = byte;
#endif
        atomic_fetch_sub(&hornet_unread, 1);
        if (!hornet__chan_offer(hornet_stops, &number)) {
            hornet_stop_now(number);
        }
    }
}

void hornet__mark_stops(void (*mark)(uintptr_t low, uintptr_t high)) {
    mark((uintptr_t)&hornet_stops, (uintptr_t)(&hornet_stops + 1));
}
