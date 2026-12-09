// TCP connections, for stdlib/net.ht.
//
// A socket is an int on POSIX and a SOCKET on Windows, where it isn't a file descriptor either:
// reading, writing, and closing one have calls of their own. Hornet sees an id instead: its place in a
// table of sockets here, and how many sockets that place had had (its generation), so that a use after a
// close fails, with "closed", rather than reaching whatever socket the system has given the number to
// since. (A Conn, which holds the id, can be in several tasks at once.)
//
// Once there are tasks, a socket doesn't block (POSIX): an operation that can't go ahead parks its task until
// the poller says it can, or its deadline (the connection's timeout) passes. On Windows, each call goes to a
// helper thread (pool.c) while its task waits, and its timeouts are the socket's own. A connection is read by
// one task at a time and written by one (a second panics: which would go first is anyone's guess); any
// number may wait to accept on a listener, in turn. A name is looked up on a helper thread.
//
// What a read gets is copied out of one buffer here into memory of its own: no buffer per socket.
#include "internal.h"
#ifndef _WIN32
#include <netinet/in.h>
#endif

#ifdef _WIN32
typedef SOCKET hornet_socket;
#define HORNET_NO_SOCKET INVALID_SOCKET
#define hornet_socket_close closesocket
#define HORNET_WOULD_WAIT() 0
#else
typedef int hornet_socket;
#define HORNET_NO_SOCKET (-1)
#define hornet_socket_close close
#define HORNET_WOULD_WAIT() (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINPROGRESS)
#endif

// Sending to a connection the other side has closed raises SIGPIPE, which would end the program
// without a word; an error from the call is wanted instead. Linux asks per send, macOS per socket
// (SO_NOSIGPIPE, below), and Windows has no such signal.
#ifdef MSG_NOSIGNAL
#define HORNET_SEND_FLAGS MSG_NOSIGNAL
#else
#define HORNET_SEND_FLAGS 0
#endif

// Why the running task's most recent hornet_tcp_* call failed (as hornet_system_error).
const char *hornet_net_error(void) {
    return hornet_system_error();
}

static void hornet_net_set_error(const char *text) {
    snprintf(hornet__error_buffer(), HORNET_ERROR_SIZE, "%s", text);
}

// Record the system's reason for the socket call that just failed.
static void hornet_net_failed(void) {
#ifdef _WIN32
    int code = WSAGetLastError();
    if (code == WSAETIMEDOUT) {
        hornet_net_set_error("timed out");
        return;
    }
    char text[128];
    DWORD n = FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, NULL, (DWORD)code, 0,
                             text, sizeof text, NULL);
    while (n > 0 && (text[n - 1] == '\n' || text[n - 1] == '\r' || text[n - 1] == '.' || text[n - 1] == ' ')) {
        text[--n] = '\0';
    }
    if (n == 0) {
        snprintf(text, sizeof text, "Winsock error %d", code);
    }
    hornet_net_set_error(text);
#else
    // A socket with a timeout reports one as "try again".
    hornet_net_set_error(errno == EAGAIN || errno == EWOULDBLOCK ? "timed out" : strerror(errno));
#endif
}

// ---- The table of sockets, and the tasks waiting on them.

// A task waiting until a socket can be read (or accepted on) or written, or its deadline.
struct hornet_io_wait {
    struct hornet_timer timer;  // (first: the timer is the wait)
    struct hornet_task *task;
    int64_t index;  // the socket's place
    int writing;
    int outcome;  // what ended the wait (HORNET_IO_...)
    struct hornet_io_wait *next;
};
enum { HORNET_IO_WAITING, HORNET_IO_READY, HORNET_IO_TIMED_OUT, HORNET_IO_CLOSED, HORNET_IO_CANCELLED };

struct hornet_socket_slot {
    hornet_socket s;
    uint32_t generation;  // (odd while in use)
    uint8_t listening;
    uint8_t waits;  // whether it doesn't block, but waits through the poller
    uint8_t reading, writing;  // (Windows) whether a helper reads or writes it now
    int64_t timeout_ms;  // bounds each read and write (0: no bound)
    struct hornet_io_wait *readers, *readers_last, *writer;
};

static struct hornet_socket_slot *hornet_sockets;  // C memory
static int64_t hornet_socket_count, hornet_socket_capacity;
static int64_t *hornet_free_slots;  // places closed sockets left, to be used again
static int64_t hornet_free_count;
static int64_t hornet_io_waiting;  // tasks in the slots' queues

#ifndef _WIN32
// Whether a socket made now doesn't block (and its waits park).
static int hornet_nonblocking(void) {
    return hornet__poller_on && hornet__tasks_started();
}
#endif

// `s`'s socket made not to block, if sockets don't now: 0, or -1 (the error set).
static int hornet_make_waiting(struct hornet_socket_slot *slot) {
#ifndef _WIN32
    if (!slot->waits && hornet_nonblocking()) {
        int flags = fcntl(slot->s, F_GETFL);
        if (flags < 0 || fcntl(slot->s, F_SETFL, flags | O_NONBLOCK) < 0) {
            hornet_net_failed();
            return -1;
        }
        slot->waits = 1;
    }
#else
    (void)slot;
#endif
    return 0;
}

// `s`'s id: a place in the table, and its generation.
static int64_t hornet_socket_id(hornet_socket s, int64_t timeout_ms, int listening) {
    int64_t index;
    if (hornet_free_count > 0) {
        index = hornet_free_slots[--hornet_free_count];
    } else {
        if (hornet_socket_count == hornet_socket_capacity) {
            int64_t capacity = hornet_socket_capacity ? 2 * hornet_socket_capacity : 64;
            struct hornet_socket_slot *grown = realloc(hornet_sockets, (size_t)capacity * sizeof *grown);
            int64_t *free_grown = realloc(hornet_free_slots, (size_t)capacity * sizeof *free_grown);
            if (grown == NULL || free_grown == NULL) {
                hornet__out_of_memory(capacity, (int64_t)sizeof *grown);
            }
            hornet_sockets = grown;
            hornet_free_slots = free_grown;
            hornet_socket_capacity = capacity;
        }
        index = hornet_socket_count++;
        hornet_sockets[index].generation = 0;
    }
    struct hornet_socket_slot *slot = &hornet_sockets[index];
    uint32_t generation = slot->generation + 1;
    *slot = (struct hornet_socket_slot){.s = s, .generation = generation, .listening = (uint8_t)listening,
                                        .timeout_ms = timeout_ms};
    return (int64_t)generation << 32 | index;
}

// The place of the socket `id` is, or -1 (and the error "closed") if it was closed.
static int64_t hornet_slot_of(int64_t id) {
    int64_t index = id & 0xffffffff;
    uint32_t generation = (uint32_t)((uint64_t)id >> 32);
    if (id <= 0 || index >= hornet_socket_count || hornet_sockets[index].generation != generation ||
        generation % 2 == 0) {
        hornet_net_set_error("closed");
        return -1;
    }
    return index;
}

// The poller watches the socket at `index` for what its waiting tasks wait for.
static void hornet_watch(int64_t index) {
    struct hornet_socket_slot *slot = &hornet_sockets[index];
    hornet__poller_arm((int)slot->s, index, slot->readers != NULL, slot->writer != NULL);
}

// `wait` out of its socket's queue, ended by `outcome`, and its task ready.
static void hornet_end_wait(struct hornet_io_wait *wait, int outcome) {
    struct hornet_socket_slot *slot = &hornet_sockets[wait->index];
    if (wait->writing) {
        slot->writer = NULL;
    } else {
        struct hornet_io_wait **link = &slot->readers, *before = NULL;
        while (*link != wait) {
            before = *link;
            link = &(*link)->next;
        }
        *link = wait->next;
        if (slot->readers_last == wait) {
            slot->readers_last = before;
        }
    }
    hornet_io_waiting--;
    hornet__timer_remove(&wait->timer);
    wait->outcome = outcome;
    hornet__ready(wait->task);
}

void hornet__net_ready(int64_t index, int readable, int writable) {
    if (index < 0 || index >= hornet_socket_count) {
        return;
    }
    struct hornet_socket_slot *slot = &hornet_sockets[index];
    if (readable && slot->readers != NULL) {
        hornet_end_wait(slot->readers, HORNET_IO_READY);  // (the first in line: an acceptor at a time)
    }
    if (writable && slot->writer != NULL) {
        hornet_end_wait(slot->writer, HORNET_IO_READY);
    }
    hornet_watch(index);  // (for what is still waited for)
}

#ifndef _WIN32
static void hornet_wait_timed_out(struct hornet_timer *timer) {
    struct hornet_io_wait *wait = (struct hornet_io_wait *)timer;
    int64_t index = wait->index;
    hornet_end_wait(wait, HORNET_IO_TIMED_OUT);
    hornet_watch(index);
}
#endif

void hornet__net_interrupt(void *waiter) {
    struct hornet_io_wait *wait = waiter;
    int64_t index = wait->index;
    hornet_end_wait(wait, HORNET_IO_CANCELLED);
    hornet_watch(index);
}

int64_t hornet__net_waiting(void) {
    return hornet_io_waiting;
}

#ifndef _WIN32
// The running task waits until the socket at `index` can be read (`writing`: written), or `deadline` (a
// hornet_monotonic_ms time; 0: none) passes. True when it can; else false, with the error set ("timed out",
// "closed") unless the task was cancelled.
static int hornet_wait_for(int64_t index, int writing, int64_t deadline, int doing) {
    if (HORNET_INTERRUPTED()) {
        return 0;
    }
    struct hornet_socket_slot *slot = &hornet_sockets[index];
    if (writing ? slot->writer != NULL : slot->readers != NULL && !slot->listening) {
        fflush(stdout);
        fprintf(stderr, "panic: two tasks %s the same connection", writing ? "writing to" : "reading");
        hornet__panic_end();
    }
    struct hornet_io_wait wait = {.timer = {deadline, -1, hornet_wait_timed_out, NULL},
                                  .task = hornet__running_task(), .index = index, .writing = writing};
    if (writing) {
        slot->writer = &wait;
    } else if (slot->readers_last != NULL) {
        slot->readers_last->next = &wait;
        slot->readers_last = &wait;
    } else {
        slot->readers = slot->readers_last = &wait;
    }
    hornet_io_waiting++;
    if (deadline > 0) {
        hornet__timer_add(&wait.timer);
    }
    hornet_watch(index);
    hornet__park(doing, "", &wait);
    if (wait.outcome == HORNET_IO_TIMED_OUT) {
        hornet_net_set_error("timed out");
    } else if (wait.outcome == HORNET_IO_CLOSED) {
        hornet_net_set_error("closed");
    }
    return wait.outcome == HORNET_IO_READY;
}
#endif

// A deadline `timeout_ms` from now (0: none).
static int64_t hornet_deadline(int64_t timeout_ms) {
    return timeout_ms > 0 ? hornet_monotonic_ms() + timeout_ms : 0;
}

// Close the socket `id` is: its place to be used again, and any task waiting on it told so. 0, or -1 if it
// was already.
static int64_t hornet_socket_close_id(int64_t id) {
    int64_t index = hornet_slot_of(id);
    if (index < 0) {
        return -1;
    }
    struct hornet_socket_slot *slot = &hornet_sockets[index];
    while (slot->readers != NULL) {
        hornet_end_wait(slot->readers, HORNET_IO_CLOSED);
    }
    if (slot->writer != NULL) {
        hornet_end_wait(slot->writer, HORNET_IO_CLOSED);
    }
    slot->generation++;
    hornet_free_slots[hornet_free_count++] = index;
    return hornet_socket_close(slot->s) == 0 ? 0 : -1;
}

#ifdef _WIN32
// A socket call on a helper thread (with tasks; else at once), its task waiting.
enum { HORNET_CALL_RECV, HORNET_CALL_SEND, HORNET_CALL_ACCEPT, HORNET_CALL_CONNECT };
struct hornet_socket_call {
    int what;
    SOCKET s;
    char *buffer;
    int length;
    const struct sockaddr *address;
    int address_length;
    int64_t result;
    SOCKET accepted;
    int error;
};

static void hornet_socket_job(struct hornet_job *job) {
    struct hornet_socket_call *call = job->data;
    switch (call->what) {
        case HORNET_CALL_RECV:
            call->result = recv(call->s, call->buffer, call->length, 0);
            break;
        case HORNET_CALL_SEND:
            call->result = send(call->s, call->buffer, call->length, 0);
            break;
        case HORNET_CALL_ACCEPT:
            call->accepted = accept(call->s, NULL, NULL);
            call->result = call->accepted == INVALID_SOCKET ? -1 : 0;
            break;
        default:
            call->result = connect(call->s, call->address, call->address_length);
            break;
    }
    call->error = WSAGetLastError();
}

// `call`'s result: -1 if it failed (WSAGetLastError says why), or its task was cancelled before it ran.
static int64_t hornet_socket_call(struct hornet_socket_call *call) {
    struct hornet_job job = {.run = hornet_socket_job, .data = call};
    if (!hornet__pool_run(&job)) {
        return -1;
    }
    WSASetLastError(call->error);
    return call->result;
}

// The socket `id` is, read (`writing`: written) by the running task alone: its place, or -1.
static int64_t hornet_claim(int64_t id, int writing) {
    int64_t index = hornet_slot_of(id);
    if (index >= 0 && (writing ? hornet_sockets[index].writing : hornet_sockets[index].reading)) {
        fflush(stdout);
        fprintf(stderr, "panic: two tasks %s the same connection", writing ? "writing to" : "reading");
        hornet__panic_end();
    }
    return index;
}

// After a call that a claim was for: its place again (moved, or closed meanwhile: -1, the error "closed").
static int64_t hornet_unclaim(int64_t id, int writing) {
    int64_t index = hornet_slot_of(id);
    if (index >= 0) {
        *(writing ? &hornet_sockets[index].writing : &hornet_sockets[index].reading) = 0;
    }
    return index;
}
#endif

// ---- Making connections.

// Winsock, started once before the first socket. 0 if it isn't available.
static int hornet_net_start(void) {
#ifdef _WIN32
    static int started = 0;
    WSADATA data;
    if (!started && WSAStartup(MAKEWORD(2, 2), &data) != 0) {
        hornet_net_set_error("Winsock is not available");
        return 0;
    }
    started = 1;
#endif
    return 1;
}

// The addresses of `host` (NULL: every one of this machine's, to listen on) and `port`; NULL if
// there are none. (On a helper thread, with tasks.)
static struct addrinfo *hornet_net_addresses(const char *host, int64_t port) {
    char service[16];
    snprintf(service, sizeof service, "%d", (int)port);
    struct addrinfo hints, *found = NULL;
    memset(&hints, 0, sizeof hints);
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = host == NULL ? AI_PASSIVE : 0;
    int rc = getaddrinfo(host, service, &hints, &found);
    if (rc != 0) {
#ifdef _WIN32
        WSASetLastError(rc);
        hornet_net_failed();
#else
        hornet_net_set_error(rc == EAI_SYSTEM ? strerror(errno) : gai_strerror(rc));
#endif
        return NULL;
    }
    return found;
}

struct hornet_lookup {
    const char *host;
    int64_t port;
    struct addrinfo *found;
};

static void hornet_look_up(struct hornet_job *job) {
    struct hornet_lookup *lookup = job->data;
    lookup->found = hornet_net_addresses(lookup->host, lookup->port);
}

// hornet_net_addresses, on a helper thread while the task waits (if there are tasks).
static struct addrinfo *hornet_net_look_up(const char *host, int64_t port) {
    struct hornet_lookup lookup = {host, port, NULL};
    struct hornet_job job = {.run = hornet_look_up, .data = &lookup};
    if (!hornet__pool_run(&job) && lookup.found != NULL) {  // (cancelled: it never ran)
        freeaddrinfo(lookup.found);
        lookup.found = NULL;
    }
    return lookup.found;
}

// A positive `timeout_ms` bounds each read and write on `s` (blocking, with no tasks yet; those that
// don't block keep the deadline themselves); and sending to a closed connection is an error, not SIGPIPE.
static void hornet_net_configure(hornet_socket s, int64_t timeout_ms) {
    if (timeout_ms > 0) {
#ifdef _WIN32
        DWORD timeout = (DWORD)timeout_ms;
#else
        struct timeval timeout = {(time_t)(timeout_ms / 1000), (suseconds_t)(timeout_ms % 1000 * 1000)};
#endif
        setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, (const char *)&timeout, sizeof timeout);
        setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, (const char *)&timeout, sizeof timeout);
    }
#ifdef SO_NOSIGPIPE
    int on = 1;
    setsockopt(s, SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof on);
#endif
}

// Connect the socket at `index` to `address`, waiting at most `timeout_ms` (once sockets don't block):
// whether it did.
static int hornet_connect_to(int64_t index, struct addrinfo *address, int64_t timeout_ms) {
    struct hornet_socket_slot *slot = &hornet_sockets[index];
    (void)timeout_ms;  // (Windows': its sockets block)
    if (hornet_make_waiting(slot) < 0) {
        return 0;
    }
#ifdef _WIN32
    struct hornet_socket_call call = {.what = HORNET_CALL_CONNECT, .s = slot->s, .address = address->ai_addr,
                                      .address_length = (int)address->ai_addrlen};
    if (hornet_socket_call(&call) == 0) {
        return 1;
    }
#else
    if (connect(slot->s, address->ai_addr, (socklen_t)address->ai_addrlen) == 0) {
        return 1;
    }
#endif
#ifndef _WIN32
    if (slot->waits && (errno == EINPROGRESS || errno == EINTR)) {
        int64_t id = (int64_t)slot->generation << 32 | index;
        if (!hornet_wait_for(index, 1, hornet_deadline(timeout_ms), HORNET_BLOCKED_CONNECTING)) {
            return 0;
        }
        index = hornet_slot_of(id);
        if (index < 0) {
            return 0;
        }
        int problem = 0;
        socklen_t size = sizeof problem;
        if (getsockopt(hornet_sockets[index].s, SOL_SOCKET, SO_ERROR, (char *)&problem, &size) == 0 && problem == 0) {
            return 1;
        }
        errno = problem;
    } else if (errno == EINPROGRESS) {  // what a connect that outlasts SO_SNDTIMEO reports
        errno = EAGAIN;
    }
#endif
    hornet_net_failed();
    return 0;
}

// Connect to `host` (a name or an address) on `port`, trying each address the name has. A positive
// `timeout_ms` bounds the connecting (on Linux, or once sockets don't block) and each later read and write.
// The socket's id, or -1.
int64_t hornet_tcp_connect(const char *host, int64_t port, int64_t timeout_ms) {
    if (!hornet_net_start()) {
        return -1;
    }
    struct addrinfo *found = hornet_net_look_up(host, port);
    if (found == NULL) {
        return -1;
    }
    int64_t id = -1;
    hornet_net_set_error("no address");
    for (struct addrinfo *a = found; a != NULL && id < 0 && !HORNET_INTERRUPTED(); a = a->ai_next) {
        hornet_socket s = socket(a->ai_family, a->ai_socktype, a->ai_protocol);
        if (s == HORNET_NO_SOCKET) {
            hornet_net_failed();
            continue;
        }
        hornet_net_configure(s, timeout_ms);
        id = hornet_socket_id(s, timeout_ms, 0);
        if (!hornet_connect_to(id & 0xffffffff, a, timeout_ms)) {
            char why[HORNET_ERROR_SIZE];
            memcpy(why, hornet__error_buffer(), HORNET_ERROR_SIZE);
            hornet_socket_close_id(id);
            memcpy(hornet__error_buffer(), why, HORNET_ERROR_SIZE);
            id = -1;
        }
    }
    freeaddrinfo(found);
    return id;
}

// ---- Reading and writing.

// What has arrived on a connection, up to 64 KB, in memory of its own (how much in *got); NULL with *got 0
// once the other side has closed, or -1 on an error.
char *hornet_tcp_read(int64_t id, int64_t *got) {
    static char arrived[65536];
    int64_t index = hornet_slot_of(id), deadline = 0;
    (void)deadline;
    *got = -1;
    if (index < 0 || hornet_make_waiting(&hornet_sockets[index]) < 0) {
        return NULL;
    }
#ifdef _WIN32
    (void)arrived;
    index = hornet_claim(id, 0);
    char *buffer = malloc(65536);  // (one for each, as reads go on at once)
    if (buffer == NULL) {
        hornet__out_of_memory(1, 65536);
    }
    hornet_sockets[index].reading = 1;
    struct hornet_socket_call call = {.what = HORNET_CALL_RECV, .s = hornet_sockets[index].s, .buffer = buffer,
                                      .length = 65536};
    int64_t n = hornet_socket_call(&call);
    if (hornet_unclaim(id, 0) < 0 || n < 0) {
        if (n < 0 && hornet_slot_of(id) >= 0) {
            hornet_net_failed();
        }
        free(buffer);
        return NULL;
    }
    *got = n;
    char *copy = n > 0 ? hornet_take(buffer, n) : NULL;
    if (n == 0) {
        free(buffer);
    }
    return copy;
#endif
    for (;;) {
        struct hornet_socket_slot *slot = &hornet_sockets[index];
        int64_t n = recv(slot->s, arrived, (int)sizeof arrived, 0);
        if (n > 0) {
            char *copy = hornet__alloc_items(n, 1, 0);
            memcpy(copy, arrived, (size_t)n);
            *got = n;
            return copy;
        }
        if (n == 0) {
            *got = 0;
            return NULL;
        }
#ifndef _WIN32
        if (errno == EINTR) {
            continue;
        }
        if (slot->waits && HORNET_WOULD_WAIT()) {
            deadline = deadline ? deadline : hornet_deadline(slot->timeout_ms);
            if (hornet_wait_for(index, 0, deadline, HORNET_BLOCKED_READING) && (index = hornet_slot_of(id)) >= 0) {
                continue;
            }
            return NULL;
        }
#endif
        hornet_net_failed();
        return NULL;
    }
}

// Send all `len` bytes to a connection; -1 on an error.
int64_t hornet_tcp_write(int64_t id, const char *ptr, int64_t len) {
    int64_t index = hornet_slot_of(id), deadline = 0, done = 0;
    (void)deadline;
    if (index < 0 || hornet_make_waiting(&hornet_sockets[index]) < 0) {
        return -1;
    }
#ifdef _WIN32
    index = hornet_claim(id, 1);
    hornet_sockets[index].writing = 1;
    while (done < len) {
        int64_t left = len - done;
        struct hornet_socket_call call = {.what = HORNET_CALL_SEND, .s = hornet_sockets[index].s,
                                          .buffer = (char *)ptr + done, .length = left > 1 << 30 ? 1 << 30 : (int)left};
        int64_t n = hornet_socket_call(&call);
        if (n < 0 || (index = hornet_slot_of(id)) < 0) {
            if (n < 0 && hornet_slot_of(id) >= 0) {
                hornet_net_failed();
            }
            hornet_unclaim(id, 1);
            return -1;
        }
        done += n;
    }
    hornet_unclaim(id, 1);
    return done;
#endif
    while (done < len) {
        struct hornet_socket_slot *slot = &hornet_sockets[index];
        int64_t left = len - done;
        int64_t n = send(slot->s, ptr + done, left > 1 << 30 ? 1 << 30 : (int)left, HORNET_SEND_FLAGS);
        if (n >= 0) {
            done += n;
            continue;
        }
#ifndef _WIN32
        if (errno == EINTR) {
            continue;
        }
        if (slot->waits && HORNET_WOULD_WAIT()) {
            deadline = deadline ? deadline : hornet_deadline(slot->timeout_ms);
            if (hornet_wait_for(index, 1, deadline, HORNET_BLOCKED_WRITING) && (index = hornet_slot_of(id)) >= 0) {
                continue;
            }
            return -1;
        }
#endif
        hornet_net_failed();
        return -1;
    }
    return done;
}

int64_t hornet_tcp_close(int64_t id) {
    return hornet_socket_close_id(id);
}

// ---- Listening.

// Listen on `port` of `host` (an address or a name; "" for all of this machine's), on the first of
// its addresses that can be had. Port 0 asks the system for a free one (hornet_tcp_local_port). The
// listening socket's id, or -1.
int64_t hornet_tcp_listen(const char *host, int64_t port) {
    if (!hornet_net_start()) {
        return -1;
    }
    struct addrinfo *found = hornet_net_look_up(host[0] == '\0' ? NULL : host, port);
    if (found == NULL) {
        return -1;
    }
    hornet_socket s = HORNET_NO_SOCKET;
    hornet_net_set_error("no address");
    for (struct addrinfo *a = found; a != NULL; a = a->ai_next) {
        s = socket(a->ai_family, a->ai_socktype, a->ai_protocol);
        if (s == HORNET_NO_SOCKET) {
            hornet_net_failed();
            continue;
        }
#ifndef _WIN32
        // A port a previous run's connections still linger on can be listened on at once. (Windows'
        // option of that name lets another program take a port in use, so it isn't asked for there.)
        int on = 1;
        setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &on, sizeof on);
#endif
        if (bind(s, a->ai_addr, (socklen_t)a->ai_addrlen) == 0 && listen(s, 128) == 0) {
            break;
        }
        hornet_net_failed();
        hornet_socket_close(s);
        s = HORNET_NO_SOCKET;
    }
    freeaddrinfo(found);
    return s == HORNET_NO_SOCKET ? -1 : hornet_socket_id(s, 0, 1);
}

// The next connection made to a listening socket, waiting for one (tasks waiting on one listener take
// connections in turn). A positive `timeout_ms` bounds each read and write on it. The connection's id,
// or -1.
int64_t hornet_tcp_accept(int64_t listener_id, int64_t timeout_ms) {
    int64_t index = hornet_slot_of(listener_id);
    if (index < 0 || hornet_make_waiting(&hornet_sockets[index]) < 0) {
        return -1;
    }
    for (;;) {
        struct hornet_socket_slot *slot = &hornet_sockets[index];
#ifdef _WIN32
        struct hornet_socket_call call = {.what = HORNET_CALL_ACCEPT, .s = slot->s};
        hornet_socket s = hornet_socket_call(&call) == 0 ? call.accepted : HORNET_NO_SOCKET;
        if (hornet_slot_of(listener_id) < 0) {  // (closed meanwhile)
            if (s != HORNET_NO_SOCKET) {
                closesocket(s);
            }
            return -1;
        }
#else
        hornet_socket s = accept(slot->s, NULL, NULL);
#endif
        if (s != HORNET_NO_SOCKET) {
            hornet_net_configure(s, timeout_ms);
            int64_t id = hornet_socket_id(s, timeout_ms, 0);
            if (hornet_make_waiting(&hornet_sockets[id & 0xffffffff]) < 0) {
                hornet_socket_close_id(id);
                return -1;
            }
            return id;
        }
#ifndef _WIN32
        if (errno == EINTR || errno == ECONNABORTED) {  // (one that closed before it was taken)
            continue;
        }
        if (slot->waits && HORNET_WOULD_WAIT()) {
            if (hornet_wait_for(index, 0, 0, HORNET_BLOCKED_ACCEPTING) && (index = hornet_slot_of(listener_id)) >= 0) {
                continue;
            }
            return -1;
        }
#endif
        hornet_net_failed();
        return -1;
    }
}

// The port a socket is on, or -1.
int64_t hornet_tcp_local_port(int64_t id) {
    struct sockaddr_storage address;
    socklen_t size = sizeof address;
    int64_t index = hornet_slot_of(id);
    if (index < 0) {
        return -1;
    }
    if (getsockname(hornet_sockets[index].s, (struct sockaddr *)&address, &size) != 0) {
        hornet_net_failed();
        return -1;
    }
    if (address.ss_family == AF_INET6) {
        return ntohs(((struct sockaddr_in6 *)&address)->sin6_port);
    }
    return ntohs(((struct sockaddr_in *)&address)->sin_port);
}

// Close a connection once what was written has gone: say nothing more will be, and read what the
// other side still sends (for up to a second, and a megabyte) until it closes too. Closing with
// what it sent unread would reset the connection, which can lose what was written before it arrives.
int64_t hornet_tcp_finish(int64_t id) {
    int64_t index = hornet_slot_of(id);
    if (index < 0 || hornet_make_waiting(&hornet_sockets[index]) < 0) {
        return -1;
    }
    hornet_socket s = hornet_sockets[index].s;
#ifdef _WIN32
    shutdown(s, SD_SEND);
    DWORD wait = 1000;
#else
    shutdown(s, SHUT_WR);
    struct timeval wait = {1, 0};
#endif
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, (const char *)&wait, sizeof wait);
    int64_t deadline = hornet_deadline(1000);
    (void)deadline;
    char unread[4096];
    for (int64_t drained = 0; drained < (1 << 20);) {
#ifdef _WIN32
        struct hornet_socket_call call = {.what = HORNET_CALL_RECV, .s = s, .buffer = unread, .length = sizeof unread};
        int n = (int)hornet_socket_call(&call);
        if (hornet_slot_of(id) < 0) {
            return -1;
        }
#else
        int n = (int)recv(s, unread, sizeof unread, 0);
#endif
        if (n > 0) {
            drained += n;
            continue;
        }
#ifndef _WIN32
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n < 0 && hornet_sockets[index].waits && HORNET_WOULD_WAIT() &&
            hornet_wait_for(index, 0, deadline, HORNET_BLOCKED_READING) && hornet_slot_of(id) >= 0) {
            continue;
        }
#endif
        break;
    }
    return hornet_socket_close_id(id);
}
