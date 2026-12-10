// Deep copies: what crosses into another task (a spawn's arguments, a sent value) is made its own. The
// value is first copied bit for bit (by the caller); then what it reaches through slices (only their windows:
// a copy's capacity is its length), dicts, and pointers is copied, and the copies put in its place, walking it
// by its type descriptor (ir/typedesc.py). A str's bytes and a channel are carried over as they are: the one
// never changes, and the other is meant to be shared.
//
// The copy has the shape of the original: two references to memory that overlaps (a pointer to a struct and
// one to its field, `&s[1]` beside `s`, `s` beside `s[1:]`) refer, in the copy, to memory that overlaps as
// theirs did. So it is made in three steps. A walk finds the memory reached (each pointer's target, each
// slice's window, a dict's header and buckets, as a span of bytes), each once, and each reference: where it
// is, in the value or in a span, and the span it refers to. Then the spans that overlap are joined, into one
// region each (they can only be parts of one object), and each region is copied. Last, each reference in the
// copies is pointed at the same place in its region's copy.
//
// The walk keeps a list of what is still to do rather than recursing, so that a long list doesn't run the
// stack out, and only reads. The regions' copies are held in an array the collector sees (on the stack, or on
// the heap) until the end, and nothing is allocated after them.
#include "internal.h"

// The table's keys, beside a place's address: a type descriptor's address (a place walked as that type), ~ a
// window's length, or a dict.
enum { HORNET_SEEN_DICT = 1 };

struct hornet_seen {
    uintptr_t at, key;  // (key 0: a free slot)
    int64_t span;  // the span it is in
};

struct hornet_to_do {
    void *at;
    const unsigned char *desc;
    int64_t span;  // the span `at` is in (-1: the value's own)
};

// Bytes reached through a reference, and whether they may hold pointers.
struct hornet_span {
    uintptr_t from, to;
    int64_t holds, index;  // (the order found in)
};

// Spans joined, and their copy.
struct hornet_region {
    uintptr_t from, to;
    void *copy;
    int64_t holds;
};

enum { HORNET_REFERENCE_POINTER, HORNET_REFERENCE_SLICE };

// A reference (a pointer, or a slice's ptr): where it is, and what it refers to.
struct hornet_reference {
    uintptr_t at, target;
    int64_t at_span, target_span, kind;  // (target_span -1: an empty slice's, which refers to nothing)
};

enum { HORNET_HERE = 16 };

struct hornet_copier {
    struct hornet_seen *table;  // open addressing, `capacity` (a power of two) entries
    int64_t count, capacity;
    struct hornet_to_do *work;
    int64_t pending, room;
    struct hornet_span *spans;
    int64_t span_count, span_room;
    struct hornet_reference *references;
    int64_t reference_count, reference_room;
    int64_t *region_of;  // each span's region, by the order found in
    struct hornet_region *regions;  // here, or on the heap
    struct hornet_seen table_here[2 * HORNET_HERE];  // (most values hold little: no malloc for them)
    struct hornet_to_do work_here[2 * HORNET_HERE];
    struct hornet_span spans_here[HORNET_HERE];
    struct hornet_reference references_here[HORNET_HERE];
    int64_t region_of_here[HORNET_HERE];
    struct hornet_region regions_here[HORNET_HERE];
};

// The list at `*list`, with room for `*room` items of `size`, given room for twice as many (out of `here`, its
// first room, into malloc's).
static void hornet_grow(void *list, int64_t *room, size_t size, const void *here) {
    void *old;
    memcpy(&old, list, sizeof old);
    void *grown = old != here ? realloc(old, (size_t)(2 * *room) * size) : malloc((size_t)(2 * *room) * size);
    if (grown == NULL) {
        hornet__out_of_memory(2 * *room, (int64_t)size);
    }
    if (old == here) {
        memcpy(grown, old, (size_t)*room * size);
    }
    memcpy(list, &grown, sizeof grown);
    *room *= 2;
}

static uint64_t hornet_seen_hash(uintptr_t at, uintptr_t key) {
    return ((uint64_t)at ^ (uint64_t)key * 0x9e3779b97f4a7c15u) * 0xff51afd7ed558ccdu;
}

static struct hornet_seen *hornet_seen_slot(struct hornet_copier *c, uintptr_t at, uintptr_t key) {
    uint64_t mask = (uint64_t)c->capacity - 1;
    for (uint64_t i = hornet_seen_hash(at, key) >> 7 & mask;; i = (i + 1) & mask) {
        struct hornet_seen *slot = &c->table[i];
        if (slot->key == 0 || (slot->at == at && slot->key == key)) {
            return slot;
        }
    }
}

// The entry for `at` as `key`, made if there is none (*made says whether it was). It moves when the table grows.
static struct hornet_seen *hornet_note(struct hornet_copier *c, const void *at, uintptr_t key, int *made) {
    struct hornet_seen *slot = hornet_seen_slot(c, (uintptr_t)at, key);
    *made = slot->key == 0;
    if (!*made) {
        return slot;
    }
    if (2 * (c->count + 1) > c->capacity) {
        struct hornet_seen *old = c->table;
        int64_t old_capacity = c->capacity;
        c->capacity *= 2;
        c->table = malloc((size_t)c->capacity * sizeof *c->table);
        if (c->table == NULL) {
            hornet__out_of_memory(c->capacity, (int64_t)sizeof *c->table);
        }
        memset(c->table, 0, (size_t)c->capacity * sizeof *c->table);
        for (int64_t i = 0; i < old_capacity; i++) {
            if (old[i].key != 0) {
                *hornet_seen_slot(c, old[i].at, old[i].key) = old[i];
            }
        }
        if (old != c->table_here) {
            free(old);
        }
        slot = hornet_seen_slot(c, (uintptr_t)at, key);
    }
    *slot = (struct hornet_seen){(uintptr_t)at, key, -1};
    c->count++;
    return slot;
}

static void hornet_to_do(struct hornet_copier *c, void *at, const unsigned char *desc, int64_t span) {
    if (!(read_desc_word(desc, 0) & HORNET_TYPEDESC_DEEP)) {
        return;  // (nothing in it to follow)
    }
    if (c->pending == c->room) {
        hornet_grow(&c->work, &c->room, sizeof *c->work, c->work_here);
    }
    c->work[c->pending++] = (struct hornet_to_do){at, desc, span};
}

// A span found; its index.
static int64_t hornet_add_span(struct hornet_copier *c, const void *from, int64_t size, int holds) {
    if (c->span_count == c->span_room) {
        hornet_grow(&c->spans, &c->span_room, sizeof *c->spans, c->spans_here);
    }
    c->spans[c->span_count] = (struct hornet_span){(uintptr_t)from, (uintptr_t)from + (uintptr_t)size, holds,
                                                   c->span_count};
    return c->span_count++;
}

static void hornet_add_reference(struct hornet_copier *c, const void *at, int64_t at_span, const void *target,
                                 int64_t target_span, int64_t kind) {
    if (c->reference_count == c->reference_room) {
        hornet_grow(&c->references, &c->reference_room, sizeof *c->references, c->references_here);
    }
    c->references[c->reference_count++] =
        (struct hornet_reference){(uintptr_t)at, (uintptr_t)target, at_span, target_span, kind};
}

static int hornet_holds(const unsigned char *desc) {
    return (read_desc_word(desc, 0) & HORNET_TYPEDESC_HOLDS) != 0;
}

static int hornet_deep(const unsigned char *desc) {
    return (read_desc_word(desc, 0) & HORNET_TYPEDESC_DEEP) != 0;
}

// The span a pointer's target, `size` bytes of `desc`, is in: a new one the first time it is reached as that
// type (unless it was as an element of a window), its parts then to walk.
static int64_t hornet_reached(struct hornet_copier *c, void *target, const unsigned char *desc, int64_t size) {
    int made;
    struct hornet_seen *seen = hornet_note(c, target, (uintptr_t)desc, &made);
    if (made) {
        seen->span = hornet_add_span(c, target, size, hornet_holds(desc));
        hornet_to_do(c, target, desc, seen->span);
    }
    return seen->span;
}

// The span a window of `len` elements at `ptr` is in: a new one the first time it is reached, its elements
// then each to walk, once, as a pointer's target is.
static int64_t hornet_window(struct hornet_copier *c, char *ptr, int64_t len, const unsigned char *element,
                             int64_t width) {
    int made;
    struct hornet_seen *seen = hornet_note(c, ptr, ~(uintptr_t)len, &made);
    if (!made) {
        return seen->span;
    }
    int64_t window = seen->span = hornet_add_span(c, ptr, len * width, hornet_holds(element));
    for (int64_t i = 0; hornet_deep(element) && i < len; i++) {
        struct hornet_seen *item = hornet_note(c, ptr + i * width, (uintptr_t)element, &made);
        if (made) {
            item->span = window;
            hornet_to_do(c, ptr + i * width, element, window);
        }
    }
    return window;
}

// A dict's span (its header's), the first time it is reached with its buckets' and a reference to them, and
// their values to walk.
static int64_t hornet_dict(struct hornet_copier *c, struct hornet_dict *dict, const unsigned char *desc) {
    int made;
    struct hornet_seen *seen = hornet_note(c, dict, HORNET_SEEN_DICT, &made);
    if (!made) {
        return seen->span;
    }
    int64_t header = seen->span = hornet_add_span(c, dict, (int64_t)sizeof *dict, 1);
    if (dict->buckets != NULL) {
        int64_t buckets = hornet_add_span(c, dict->buckets, dict->capacity * dict->stride, (int)dict->holds_pointers);
        hornet_add_reference(c, &dict->buckets, header, dict->buckets, buckets, HORNET_REFERENCE_POINTER);
        const unsigned char *value = (const unsigned char *)read_desc_word(desc, 4);
        for (int64_t i = 0; i < dict->capacity; i++) {
            char *bucket = (char *)dict->buckets + i * dict->stride;
            if (bucket[0] == HORNET_DICT_BUCKET_OCCUPIED) {
                hornet_to_do(c, bucket + dict->value_offset, value, buckets);
            }
        }
    }
    return header;
}

// A part of the original (or of the bit copy, which refers to what the original does), in span `span`.
static void hornet_find(struct hornet_copier *c, void *at, const unsigned char *desc, int64_t span) {
    switch ((int)(read_desc_word(desc, 0) & HORNET_TYPEDESC_MASK)) {
        case HORNET_TYPEDESC_ARRAY: {  // [tag, name, element, count, element width]
            const unsigned char *element = (const unsigned char *)read_desc_word(desc, 2);
            int64_t count = (int64_t)read_desc_word(desc, 3), width = (int64_t)read_desc_word(desc, 4);
            for (int64_t i = 0; i < count; i++) {
                hornet_to_do(c, (char *)at + i * width, element, span);
            }
            break;
        }
        case HORNET_TYPEDESC_STRUCT: {  // [tag, name, field count, (name, descriptor, offset) per field]
            int64_t fields = (int64_t)read_desc_word(desc, 2);
            for (int64_t i = 0; i < fields; i++) {
                const unsigned char *field = (const unsigned char *)read_desc_word(desc, 3 + 3 * i + 1);
                hornet_to_do(c, (char *)at + read_desc_word(desc, 3 + 3 * i + 2), field, span);
            }
            break;
        }
        case HORNET_TYPEDESC_SUM: {  // [tag, variant count, variant descriptors...]: the tag, then the payload
            int32_t variant;
            memcpy(&variant, at, sizeof variant);
            hornet_to_do(c, (char *)at + 8, (const unsigned char *)read_desc_word(desc, 2 + variant), span);
            break;
        }
        case HORNET_TYPEDESC_SLICE: {  // [tag, name, element, element width]
            const struct hornet_slice *slice = at;
            int64_t width = (int64_t)read_desc_word(desc, 3), window = -1;
            if (slice->len > 0 && width > 0) {
                const unsigned char *element = (const unsigned char *)read_desc_word(desc, 2);
                window = hornet_window(c, slice->ptr, slice->len, element, width);
            }
            hornet_add_reference(c, at, span, slice->ptr, window, HORNET_REFERENCE_SLICE);
            break;
        }
        case HORNET_TYPEDESC_POINTER: {  // [tag, target, target width]
            void *target = read_ptr(at);
            int64_t width = (int64_t)read_desc_word(desc, 2);
            if (target != NULL && width > 0) {
                int64_t reached = hornet_reached(c, target, (const unsigned char *)read_desc_word(desc, 1), width);
                hornet_add_reference(c, at, span, target, reached, HORNET_REFERENCE_POINTER);
            }
            break;
        }
        case HORNET_TYPEDESC_DICT: {  // [tag, name, key, key width, value, value width]
            struct hornet_dict *dict = read_ptr(at);
            if (dict != NULL) {
                hornet_add_reference(c, at, span, dict, hornet_dict(c, dict, desc), HORNET_REFERENCE_POINTER);
            }
            break;
        }
        default:
            break;  // (a str's bytes, a channel: carried over)
    }
}

static int hornet_span_order(const void *a, const void *b) {
    uintptr_t x = ((const struct hornet_span *)a)->from, y = ((const struct hornet_span *)b)->from;
    return (x > y) - (x < y);
}

// The spans joined into regions, and each region copied.
static void hornet_copy_regions(struct hornet_copier *c) {
    int64_t n = c->span_count, count = 0;
    for (int64_t i = 1; i < n; i++) {
        if (c->spans[i].from < c->spans[i - 1].from) {  // (else in order already, as often)
            qsort(c->spans, (size_t)n, sizeof *c->spans, hornet_span_order);
            break;
        }
    }
    if (n > HORNET_HERE) {
        c->region_of = malloc((size_t)n * sizeof *c->region_of);
        if (c->region_of == NULL) {
            hornet__out_of_memory(n, (int64_t)sizeof *c->region_of);
        }
    }
    for (int64_t i = 0; i < n; i++) {
        struct hornet_span span = c->spans[i];  // (the regions' spans are written over these, as they are read)
        if (count > 0 && span.from < c->spans[count - 1].to) {  // (overlapping: one object's)
            struct hornet_span *joined = &c->spans[count - 1];
            joined->to = span.to > joined->to ? span.to : joined->to;
            joined->holds |= span.holds;
        } else {
            c->spans[count++] = span;
        }
        c->region_of[span.index] = count - 1;
    }
    if (count > HORNET_HERE) {
        c->regions = hornet__alloc_items(count, (int64_t)sizeof *c->regions, 1);
    }
    for (int64_t i = 0; i < count; i++) {
        c->regions[i] = (struct hornet_region){c->spans[i].from, c->spans[i].to, NULL, c->spans[i].holds};
    }
    for (int64_t i = 0; i < count; i++) {
        struct hornet_region *region = &c->regions[i];
        int64_t size = (int64_t)(region->to - region->from);
        void *copy = hornet__alloc_items(1, size, (int)region->holds);
        memcpy(copy, (const void *)region->from, (size_t)size);
        region->copy = copy;
    }
}

// Where `original`, in span `span` (-1: in the value, which stays where it is), is in its region's copy.
static char *hornet_moved(const struct hornet_copier *c, int64_t span, uintptr_t original) {
    if (span < 0) {
        return (char *)original;
    }
    const struct hornet_region *region = &c->regions[c->region_of[span]];
    return (char *)region->copy + (original - region->from);
}

// The value at `value` (a bit copy of one of type `desc`) made its own: see the top of the file.
void hornet_deep_copy(void *value, const unsigned char *desc) {
    struct hornet_copier c = {.capacity = 2 * HORNET_HERE, .room = 2 * HORNET_HERE, .span_room = HORNET_HERE,
                              .reference_room = HORNET_HERE};
    c.table = c.table_here;
    c.work = c.work_here;
    c.spans = c.spans_here;
    c.references = c.references_here;
    c.region_of = c.region_of_here;
    c.regions = c.regions_here;
    hornet_to_do(&c, value, desc, -1);
    while (c.pending > 0) {
        struct hornet_to_do next = c.work[--c.pending];
        hornet_find(&c, next.at, next.desc, next.span);
    }
    hornet_copy_regions(&c);
    for (int64_t i = 0; i < c.reference_count; i++) {
        const struct hornet_reference *r = &c.references[i];
        char *at = hornet_moved(&c, r->at_span, r->at);
        if (r->kind == HORNET_REFERENCE_SLICE) {
            struct hornet_slice *slice = (struct hornet_slice *)at;
            slice->cap = slice->len;
            if (r->target_span >= 0) {
                slice->ptr = hornet_moved(&c, r->target_span, r->target);
            }
        } else {
            char *moved = hornet_moved(&c, r->target_span, r->target);
            memcpy(at, &moved, sizeof moved);
        }
    }
    if (c.table != c.table_here) {
        free(c.table);
    }
    if (c.work != c.work_here) {
        free(c.work);
    }
    if (c.spans != c.spans_here) {
        free(c.spans);
    }
    if (c.references != c.references_here) {
        free(c.references);
    }
    if (c.region_of != c.region_of_here) {
        free(c.region_of);
    }
}
