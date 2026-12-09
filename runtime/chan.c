// Channels: `chan[T](n)`, `send`, `recv`, `close`, and `select`. A channel's record is on the heap: its
// buffer (a ring of n values, on the heap too), and the tasks waiting to send on it and to receive from
// it, each queue in the order they came. One with no room (n is 0) passes each value from a sender
// straight to a receiver, each waiting for the other.
//
// A waiting task's waiter is in its own C frame (or, in a select, in the cases the compiled code made in
// its frame), and so is where the value comes from or goes: a parked task's frames stay where they are,
// and the collector finds what is there on its stack. A task that gives a waiter what it waits for takes
// it out of the queue (in a select, out of every queue it is in) and readies its task. So does a cancel,
// with nothing done: the routine returns at once, and the compiled code returns.
#include "internal.h"

struct hornet_waiter {
    struct hornet_task *task;
    void *value;  // what is sent, or where what is received goes
    struct hornet_waiter *next, *prev;
    struct hornet_chan *chan;  // whose queue it is in; NULL once out
    struct hornet_case *cases;  // a select's: its cases (each with a waiter), and how many; else NULL
    int64_t count;  // (else whether it sends)
    int64_t outcome;  // what it got: 1 taken; 2 its channel closed; 3 its task cancelled
};

// One of a select's arms, as the compiled code lays it out in its frame (ir/typed_builder.py's _CASE_*).
struct hornet_case {
    int64_t kind;  // 0 receive, 1 send
    struct hornet_chan *chan;
    void *value;
    int64_t closed;  // a receive's: whether it found the channel closed
    struct hornet_waiter waiter;
};
_Static_assert(sizeof(struct hornet_case) == 96, "ir/typed_builder.py's _CASE_SIZE");

struct hornet_queue {
    struct hornet_waiter *first, *last;
};

struct hornet_chan {
    int64_t size;  // of a value
    int64_t holds_pointers;
    int64_t capacity;
    char *buffer;  // capacity * size bytes, on the heap
    int64_t count, head;  // how many are in it, from the one at `head`
    int64_t closed;
    const char *made;  // where: `file:line:col`, or ''
    const unsigned char *deep;  // a value's type descriptor, if each passed on is copied deep (deep_copy.c)
    struct hornet_queue senders, receivers;
};

// A value passed on, from `from` to `to`: into the buffer, or to a receiver. What arrives is its own.
static inline __attribute__((always_inline)) void hornet_pass(struct hornet_chan *chan, void *to, const void *from) {
    memcpy(to, from, (size_t)chan->size);
    if (chan->deep != NULL) {
        hornet_deep_copy(to, chan->deep);
    }
}

static void hornet_enqueue(struct hornet_queue *queue, struct hornet_chan *chan, struct hornet_waiter *waiter) {
    waiter->chan = chan;
    waiter->next = NULL;
    waiter->prev = queue->last;
    if (queue->last != NULL) {
        queue->last->next = waiter;
    } else {
        queue->first = waiter;
    }
    queue->last = waiter;
}

static void hornet_unlink(struct hornet_waiter *waiter, int sending) {
    struct hornet_chan *chan = waiter->chan;
    if (chan == NULL) {
        return;
    }
    struct hornet_queue *queue = sending ? &chan->senders : &chan->receivers;
    if (waiter->prev != NULL) {
        waiter->prev->next = waiter->next;
    } else {
        queue->first = waiter->next;
    }
    if (waiter->next != NULL) {
        waiter->next->prev = waiter->prev;
    } else {
        queue->last = waiter->prev;
    }
    waiter->chan = NULL;
}

// `waiter` has what it waited for (`outcome`): out of every queue it, and its select's other cases,
// are in, and its task ready.
static void hornet_wake(struct hornet_waiter *waiter, int64_t outcome, int sending) {
    if (waiter->cases != NULL) {
        for (int64_t i = 0; i < waiter->count; i++) {
            hornet_unlink(&waiter->cases[i].waiter, (int)waiter->cases[i].kind);
        }
    } else {
        hornet_unlink(waiter, sending);
    }
    waiter->outcome = outcome;
    hornet__ready(waiter->task);
}

void hornet__chan_interrupt(struct hornet_waiter *waiter) {
    hornet_wake(waiter, 3, waiter->cases == NULL && waiter->count);
}

const char *hornet__waiter_made(const struct hornet_waiter *waiter) {
    return waiter != NULL && waiter->cases == NULL && waiter->chan != NULL ? waiter->chan->made : NULL;
}

// `chan[T](n)`: a new channel, with room for `capacity` values of `size` bytes each, each copied deep if
// `deep` (their type's descriptor) isn't NULL.
void *hornet_chan_new(int64_t capacity, int64_t size, int64_t holds_pointers, const unsigned char *deep,
                      const char *made) {
    if (capacity < 0) {
        char message[64];
        int length = snprintf(message, sizeof message, "negative channel capacity: %lld", (long long)capacity);
        hornet_panic_at(made, message, length);
    }
    struct hornet_chan *chan = hornet__heap_alloc((int64_t)sizeof *chan, 1, 1);
    chan->size = size;
    chan->holds_pointers = holds_pointers;
    chan->capacity = capacity;
    chan->made = made;
    chan->deep = deep;
    if (capacity > 0 && size > 0) {
        char *buffer = hornet__alloc_items(capacity, size, (int)holds_pointers);
        chan->buffer = buffer;  // (after: `chan` is on the stack while it is allocated)
    }
    return chan;
}

static void hornet_closed_panic(const char *at, const char *what) {
    hornet_panic_at(at, what, (int64_t)strlen(what));
}

// Whether a send can go ahead now, and if so, does it.
static int hornet_try_send(struct hornet_chan *chan, const void *value, const char *at) {
    if (chan->closed) {
        hornet_closed_panic(at, "send on a closed channel");
    }
    struct hornet_waiter *receiver = chan->receivers.first;
    if (receiver != NULL) {
        hornet_pass(chan, receiver->value, value);
        hornet_wake(receiver, 1, 0);
        return 1;
    }
    if (chan->count < chan->capacity) {
        int64_t tail = (chan->head + chan->count) % chan->capacity;
        chan->count++;  // (first: a collection while it is copied finds it)
        hornet_pass(chan, chan->buffer + tail * chan->size, value);
        return 1;
    }
    return 0;
}

// Whether a receive can go ahead now, and if so, does it: 1 for a value (at `value`), 2 for closed.
static int hornet_try_receive(struct hornet_chan *chan, void *value) {
    struct hornet_waiter *sender = chan->senders.first;
    if (chan->count > 0) {
        memcpy(value, chan->buffer + chan->head * chan->size, (size_t)chan->size);
        chan->head = (chan->head + 1) % chan->capacity;
        chan->count--;
        if (sender != NULL) {  // its value takes the room made
            int64_t tail = (chan->head + chan->count) % chan->capacity;
            chan->count++;
            hornet_pass(chan, chan->buffer + tail * chan->size, sender->value);
            hornet_wake(sender, 1, 1);
        }
        return 1;
    }
    if (sender != NULL) {
        hornet_pass(chan, value, sender->value);
        hornet_wake(sender, 1, 1);
        return 1;
    }
    return chan->closed ? 2 : 0;
}

// `send(c, v)`, `v` being at `value`: once a receiver takes it, or it is in the buffer.
void hornet_send(struct hornet_chan *chan, const void *value, const char *at) {
    if (hornet_try_send(chan, value, at) || HORNET_INTERRUPTED()) {  // (cancelled: no waiting)
        return;
    }
    struct hornet_waiter waiter = {.task = hornet__running_task(), .value = (void *)value, .count = 1};
    hornet_enqueue(&chan->senders, chan, &waiter);
    hornet__park(HORNET_BLOCKED_SENDING, at, &waiter);
    if (waiter.outcome == 2) {
        hornet_closed_panic(at, "send on a closed channel");
    }
}

// `recv(c)`: a value, put at `value` (0), or, the channel being closed and empty, nothing (1).
int64_t hornet_recv(struct hornet_chan *chan, void *value, const char *at) {
    int done = hornet_try_receive(chan, value);
    if (done || HORNET_INTERRUPTED()) {
        return done != 1;
    }
    struct hornet_waiter waiter = {.task = hornet__running_task(), .value = value};
    hornet_enqueue(&chan->receivers, chan, &waiter);
    hornet__park(HORNET_BLOCKED_RECEIVING, at, &waiter);
    return waiter.outcome != 1;
}

// `close(c)`: whoever waits to receive gets closed, and whoever waits to send panics.
void hornet_close(struct hornet_chan *chan, const char *at) {
    if (chan->closed) {
        hornet_closed_panic(at, "close of a closed channel");
    }
    chan->closed = 1;
    while (chan->receivers.first != NULL) {
        hornet_wake(chan->receivers.first, 2, 0);
    }
    while (chan->senders.first != NULL) {
        hornet_wake(chan->senders.first, 2, 1);
    }
}

// `select`: the first of its `count` cases (in an order chosen at random) that can go ahead, which it
// does; its index. If none can, -1 if it has an `else`; else it waits in every case's queue until one
// can, and is taken out of the others.
int64_t hornet_select(struct hornet_case *cases, int64_t count, int64_t has_else, const char *at) {
    int64_t order[64];
    int64_t *visit = count <= 64 ? order : hornet__alloc_items(count, (int64_t)sizeof *order, 0);
    for (int64_t i = 0; i < count; i++) {
        int64_t j = (int64_t)(hornet__random() % (uint64_t)(i + 1));  // (a shuffle, as it fills)
        visit[i] = visit[j];
        visit[j] = i;
    }
    for (int64_t k = 0; k < count; k++) {
        struct hornet_case *c = &cases[visit[k]];
        int done = c->kind ? hornet_try_send(c->chan, c->value, at) : hornet_try_receive(c->chan, c->value);
        if (done) {
            c->closed = done == 2 && !c->kind;
            return visit[k];
        }
    }
    if (has_else || HORNET_INTERRUPTED()) {
        return -1;
    }
    struct hornet_task *self = hornet__running_task();
    for (int64_t i = 0; i < count; i++) {
        struct hornet_waiter *waiter = &cases[i].waiter;
        *waiter = (struct hornet_waiter){.task = self, .value = cases[i].value, .cases = cases, .count = count};
        hornet_enqueue(cases[i].kind ? &cases[i].chan->senders : &cases[i].chan->receivers, cases[i].chan, waiter);
    }
    hornet__park(HORNET_BLOCKED_SELECTING, at, &cases[0].waiter);
    if (cases[0].waiter.outcome == 3) {
        return -1;
    }
    for (int64_t i = 0; i < count; i++) {
        if (cases[i].waiter.outcome != 0) {
            if (cases[i].kind && cases[i].waiter.outcome == 2) {
                hornet_closed_panic(at, "send on a closed channel");
            }
            cases[i].closed = cases[i].waiter.outcome == 2;
            return i;
        }
    }
    abort();  // (only a case's being taken readies it)
}

// An `after`'s channel, when its time comes (events.c): `none` sent if there is room (and it isn't closed),
// then it is closed.
void hornet__chan_fire(void *channel) {
    static const char nothing[16];
    struct hornet_chan *chan = channel;
    if (chan->closed) {
        return;
    }
    if (chan->size <= (int64_t)sizeof nothing && (chan->receivers.first != NULL || chan->count < chan->capacity)) {
        hornet_try_send(chan, nothing, "");
    }
    hornet_close(chan, "");
}

// A value sent on `channel` if it can go at once (to a receiver waiting, or into the buffer): whether it
// did. (A closed one takes nothing.)
int hornet__chan_offer(void *channel, const void *value) {
    struct hornet_chan *chan = channel;
    if (chan->closed || (chan->receivers.first == NULL && chan->count >= chan->capacity)) {
        return 0;
    }
    return hornet_try_send(chan, value, "");
}
