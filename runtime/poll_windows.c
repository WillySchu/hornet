// The poller, on Windows: until its sockets wait through helper threads too, they block as before, and
// there is only an event, which a helper sets when its job is done, for the worker to wait on.
#include "internal.h"

#ifdef _WIN32
#include <windows.h>

int hornet__poller_on;
static HANDLE hornet_wakeup;

void hornet__poller_start(void) {
    if (hornet_wakeup == NULL) {
        hornet_wakeup = CreateEventW(NULL, FALSE, FALSE, NULL);
    }
}

void hornet__poller_arm(int fd, int64_t cookie, int reading, int writing) {
    (void)fd, (void)cookie, (void)reading, (void)writing;
    abort();  // (no socket waits here: hornet__poller_on stays 0)
}

void hornet__poller_watch_signals(void) {
}

int hornet__signal_fd(void) {
    return -1;
}

void hornet__poller_wake(void) {
    SetEvent(hornet_wakeup);
}

void hornet__poller_wait(int64_t timeout_ms) {
    if (hornet_wakeup != NULL && timeout_ms != 0) {
        WaitForSingleObject(hornet_wakeup, timeout_ms < 0 ? INFINITE : (DWORD)timeout_ms);
    } else if (timeout_ms > 0) {
        Sleep((DWORD)timeout_ms);
    }
}
#endif
