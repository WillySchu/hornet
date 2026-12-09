// The poller, on POSIX systems: epoll on Linux, kqueue on macOS, made at the first spawn. A socket that
// can't be read or written yet is watched once (one-shot) for that, and what comes ready is handed to net.c.
// Helper threads wake the worker's wait through it too: an eventfd on Linux, a user event on macOS.
#include "internal.h"

#ifndef _WIN32
#ifdef __APPLE__
#include <sys/event.h>
#else
#include <sys/epoll.h>
#include <sys/eventfd.h>
#endif

int hornet__poller_on;
static int hornet_poller = -1;
#ifndef __APPLE__
static int hornet_wakeup = -1;
#endif
#define HORNET_WAKEUP_COOKIE (-1)
#define HORNET_SIGNALS_COOKIE (-2)

void hornet__poller_start(void) {
    if (hornet__poller_on) {
        return;
    }
#ifdef __APPLE__
    hornet_poller = kqueue();
    struct kevent wakeup;
    EV_SET(&wakeup, 1, EVFILT_USER, EV_ADD | EV_CLEAR, 0, 0, (void *)(intptr_t)HORNET_WAKEUP_COOKIE);
    if (hornet_poller < 0 || kevent(hornet_poller, &wakeup, 1, NULL, 0, NULL) < 0) {
        perror("kqueue");
        abort();
    }
#else
    hornet_poller = epoll_create1(EPOLL_CLOEXEC);
    hornet_wakeup = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    struct epoll_event wakeup = {.events = EPOLLIN, .data.u64 = (uint64_t)(int64_t)HORNET_WAKEUP_COOKIE};
    if (hornet_poller < 0 || hornet_wakeup < 0 || epoll_ctl(hornet_poller, EPOLL_CTL_ADD, hornet_wakeup, &wakeup) < 0) {
        perror("epoll");
        abort();
    }
#endif
    hornet__poller_on = 1;
    hornet__poller_watch_signals();
}

void hornet__poller_watch_signals(void) {
    int fd = hornet__signal_fd();
    if (!hornet__poller_on || fd < 0) {
        return;
    }
#ifdef __APPLE__
    struct kevent watch;
    EV_SET(&watch, fd, EVFILT_READ, EV_ADD, 0, 0, (void *)(intptr_t)HORNET_SIGNALS_COOKIE);
    kevent(hornet_poller, &watch, 1, NULL, 0, NULL);
#else
    struct epoll_event watch = {.events = EPOLLIN, .data.u64 = (uint64_t)(int64_t)HORNET_SIGNALS_COOKIE};
    epoll_ctl(hornet_poller, EPOLL_CTL_ADD, fd, &watch);
#endif
}

void hornet__poller_arm(int fd, int64_t cookie, int reading, int writing) {
#ifdef __APPLE__
    struct kevent changes[2];
    int n = 0;
    if (reading) {
        EV_SET(&changes[n++], fd, EVFILT_READ, EV_ADD | EV_ONESHOT, 0, 0, (void *)(intptr_t)cookie);
    }
    if (writing) {
        EV_SET(&changes[n++], fd, EVFILT_WRITE, EV_ADD | EV_ONESHOT, 0, 0, (void *)(intptr_t)cookie);
    }
    while (n > 0 && kevent(hornet_poller, changes, n, NULL, 0, NULL) < 0 && errno == EINTR) {
    }
#else
    if (!reading && !writing) {
        return;  // (a one-shot watch, fired, watches nothing more)
    }
    struct epoll_event event = {.events = (reading ? EPOLLIN : 0) | (writing ? EPOLLOUT : 0) | EPOLLONESHOT,
                                .data.u64 = (uint64_t)cookie};
    if (epoll_ctl(hornet_poller, EPOLL_CTL_MOD, fd, &event) < 0 && errno == ENOENT) {
        epoll_ctl(hornet_poller, EPOLL_CTL_ADD, fd, &event);
    }
#endif
}

void hornet__poller_wake(void) {
#ifdef __APPLE__
    struct kevent wakeup;
    EV_SET(&wakeup, 1, EVFILT_USER, 0, NOTE_TRIGGER, 0, (void *)(intptr_t)HORNET_WAKEUP_COOKIE);
    kevent(hornet_poller, &wakeup, 1, NULL, 0, NULL);
#else
    uint64_t one = 1;
    ssize_t written = write(hornet_wakeup, &one, sizeof one);
    (void)written;  // (one that can't be written has a count waiting already)
#endif
}

void hornet__poller_wait(int64_t timeout_ms) {
    if (!hornet__poller_on) {
        return;
    }
    enum { BATCH = 64 };
#ifdef __APPLE__
    struct kevent events[BATCH];
    struct timespec timeout = {(time_t)(timeout_ms / 1000), (long)(timeout_ms % 1000) * 1000000L};
    int n = kevent(hornet_poller, NULL, 0, events, BATCH, timeout_ms < 0 ? NULL : &timeout);
    for (int i = 0; i < n; i++) {
        int64_t cookie = (int64_t)(intptr_t)events[i].udata;
        if (cookie >= 0) {  // (a signal's pipe and the wakeup are for hornet__wait_for_work, after)
            int failed = (events[i].flags & (EV_EOF | EV_ERROR)) != 0;
            hornet__net_ready(cookie, events[i].filter == EVFILT_READ || failed,
                              events[i].filter == EVFILT_WRITE || failed);
        }
    }
#else
    struct epoll_event events[BATCH];
    int wait = timeout_ms < 0 ? -1 : timeout_ms > 1 << 30 ? 1 << 30 : (int)timeout_ms;
    int n = epoll_wait(hornet_poller, events, BATCH, wait);
    for (int i = 0; i < n; i++) {
        int64_t cookie = (int64_t)events[i].data.u64;
        if (cookie == HORNET_WAKEUP_COOKIE) {
            uint64_t count;
            ssize_t got = read(hornet_wakeup, &count, sizeof count);
            (void)got;
            continue;
        }
        if (cookie == HORNET_SIGNALS_COOKIE) {
            continue;  // (read by hornet__deliver_signals)
        }
        uint32_t what = events[i].events;
        int failed = (what & (EPOLLERR | EPOLLHUP)) != 0;
        hornet__net_ready(cookie, (what & EPOLLIN) != 0 || failed, (what & EPOLLOUT) != 0 || failed);
    }
#endif
    // (An interrupted wait, n < 0 with EINTR, returns: the caller looks again.)
}
#endif
