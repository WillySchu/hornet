// What the system says: why a call failed, the environment, the process, and the time.
#include "internal.h"
#include <time.h>

// Why the running task's last system call failed, in memory of its own (the program's: the task's text
// goes when it does, and changes with its next failure).
const char *hornet_system_error(void) {
    const char *text = hornet__error_buffer();
    size_t n = strlen(text) + 1;
    return memcpy(hornet__alloc_items((int64_t)n, 1, 0), text, n);
}

// The C library's reason, errno's, for the call that just failed.
void hornet__errno_failed(void) {
    snprintf(hornet__error_buffer(), HORNET_ERROR_SIZE, "%s", strerror(errno));
}

#ifdef _WIN32
void hornet__system_failed_with(DWORD code) {
    char *text = hornet__error_buffer();
    DWORD n = FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, NULL, code, 0, text,
                             HORNET_ERROR_SIZE, NULL);
    while (n > 0 && (text[n - 1] == '\n' || text[n - 1] == '\r' || text[n - 1] == '.' || text[n - 1] == ' ')) {
        text[--n] = '\0';
    }
    if (n == 0) {
        snprintf(text, HORNET_ERROR_SIZE, "Windows error %lu", (unsigned long)code);
    }
}

void hornet__system_failed(void) {
    hornet__system_failed_with(GetLastError());
}
#else
void hornet__system_failed_with(int code) {
    snprintf(hornet__error_buffer(), HORNET_ERROR_SIZE, "%s", strerror(code));
}

void hornet__system_failed(void) {
    hornet__system_failed_with(errno);
}
#endif

// getenv: NULL when `name` isn't set.
const char *hornet_get_env(const char *name) {
    return getenv(name);
}

int64_t hornet_process_id(void) {
#ifdef _WIN32
    return (int64_t)GetCurrentProcessId();
#else
    return (int64_t)getpid();
#endif
}

// Milliseconds since 1970-01-01 00:00 UTC, by the system's clock.
int64_t hornet_time_ms(void) {
#ifdef _WIN32
    FILETIME now;  // 100 ns units since 1601
    GetSystemTimeAsFileTime(&now);
    int64_t ticks = (int64_t)(((uint64_t)now.dwHighDateTime << 32) | now.dwLowDateTime);
    return (ticks - 116444736000000000) / 10000;
#else
    struct timespec now;
    clock_gettime(CLOCK_REALTIME, &now);
    return (int64_t)now.tv_sec * 1000 + now.tv_nsec / 1000000;
#endif
}

// Milliseconds since some fixed time (the system's start, often), never going back.
int64_t hornet_monotonic_ms(void) {
#ifdef _WIN32
    return (int64_t)GetTickCount64();
#else
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (int64_t)now.tv_sec * 1000 + now.tv_nsec / 1000000;
#endif
}
