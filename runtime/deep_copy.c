// Deep copies: what crosses into another task (a spawn's arguments, a sent value) is made its own. The
// value is first copied bit for bit (by the caller); then each slice (only its window: the copy's
// capacity is its length), dict, and pointer's target in it is copied, and the copy put in its place,
// walking the value by its type descriptor (ir/typedesc.py). Each is copied once per crossing: a table
// maps what was copied to its copy, so what is shared within the value stays shared, and a cycle stays a
// cycle. A str's bytes and a channel are carried over as they are: the one never changes, and the other is
// meant to be shared.
//
// The walk keeps a list of what is still to do rather than recursing, so that a long list doesn't run
// the stack out. Each copy is put in place before anything else is allocated, so a collection meanwhile
// finds every copy from the value, and every original still to be copied from the copy that holds it.
#include "internal.h"

enum { HORNET_COPIED_POINTER = -1, HORNET_COPIED_DICT = -2 };

// What was copied (where it was; a slice's length, or what kind of thing it was) and its copy.
struct hornet_copied {
    uintptr_t from;
    int64_t extent;
    void *copy;
};

struct hornet_to_do {
    void *at;  // a part of a copy, still holding what it was copied from
    const unsigned char *desc;
};

struct hornet_copier {
    struct hornet_copied *table;  // open addressing, `capacity` (a power of two) entries
    int64_t count, capacity;
    struct hornet_to_do *work;
    int64_t pending, room;
    struct hornet_copied table_here[16];  // (most values hold little: no malloc for them)
    struct hornet_to_do work_here[32];
};

static uint64_t hornet_copied_hash(uintptr_t from, int64_t extent) {
    return ((uint64_t)from ^ (uint64_t)extent * 0x9e3779b97f4a7c15u) * 0xff51afd7ed558ccdu;
}

static struct hornet_copied *hornet_copied_slot(struct hornet_copier *c, uintptr_t from, int64_t extent) {
    uint64_t mask = (uint64_t)c->capacity - 1;
    for (uint64_t i = hornet_copied_hash(from, extent) >> 7 & mask;; i = (i + 1) & mask) {
        struct hornet_copied *slot = &c->table[i];
        if (slot->copy == NULL || (slot->from == from && slot->extent == extent)) {
            return slot;
        }
    }
}

static void *hornet_grown(void *old, int64_t count, size_t size, int on_heap) {
    void *grown = on_heap ? realloc(old, (size_t)count * size) : malloc((size_t)count * size);
    if (grown == NULL) {
        hornet__out_of_memory(count, (int64_t)size);
    }
    return grown;
}

static void hornet_note_copy(struct hornet_copier *c, uintptr_t from, int64_t extent, void *copy) {
    if (2 * (c->count + 1) > c->capacity) {
        struct hornet_copied *old = c->table;
        int64_t old_capacity = c->capacity;
        c->capacity *= 2;
        c->table = hornet_grown(NULL, c->capacity, sizeof *c->table, 0);
        memset(c->table, 0, (size_t)c->capacity * sizeof *c->table);
        for (int64_t i = 0; i < old_capacity; i++) {
            if (old[i].copy != NULL) {
                *hornet_copied_slot(c, old[i].from, old[i].extent) = old[i];
            }
        }
        if (old != c->table_here) {
            free(old);
        }
    }
    *hornet_copied_slot(c, from, extent) = (struct hornet_copied){from, extent, copy};
    c->count++;
}

static void hornet_to_do(struct hornet_copier *c, void *at, const unsigned char *desc) {
    if (!(read_desc_word(desc, 0) & HORNET_TYPEDESC_DEEP)) {
        return;  // (nothing in it to follow)
    }
    if (c->pending == c->room) {
        int moved = c->work != c->work_here;
        struct hornet_to_do *grown = hornet_grown(moved ? c->work : NULL, 2 * c->room, sizeof *c->work, moved);
        if (!moved) {
            memcpy(grown, c->work, (size_t)c->pending * sizeof *c->work);
        }
        c->work = grown;
        c->room *= 2;
    }
    c->work[c->pending++] = (struct hornet_to_do){at, desc};
}

static int hornet_holds(const unsigned char *desc) {
    return (read_desc_word(desc, 0) & HORNET_TYPEDESC_HOLDS) != 0;
}

// The copy of what `from` is (`extent`: see hornet_copied), made by `make` with `size` bytes if there is
// none yet; *made says whether it was.
static void *hornet_copy_of(struct hornet_copier *c, const void *from, int64_t extent, int64_t count, int64_t size,
                            int holds, int *made) {
    struct hornet_copied *found = hornet_copied_slot(c, (uintptr_t)from, extent);
    *made = found->copy == NULL;
    if (!*made) {
        return found->copy;
    }
    void *copy = hornet__alloc_items(count, size > 0 ? size : 1, holds);
    memcpy(copy, from, (size_t)(count * size));
    hornet_note_copy(c, (uintptr_t)from, extent, copy);
    return copy;
}

// One part of a copy, which still holds what it was copied from.
static void hornet_follow(struct hornet_copier *c, void *at, const unsigned char *desc) {
    int made;
    switch ((int)(read_desc_word(desc, 0) & HORNET_TYPEDESC_MASK)) {
        case HORNET_TYPEDESC_ARRAY: {  // [tag, name, element, count, element width]
            const unsigned char *element = (const unsigned char *)read_desc_word(desc, 2);
            int64_t count = (int64_t)read_desc_word(desc, 3), width = (int64_t)read_desc_word(desc, 4);
            for (int64_t i = 0; i < count; i++) {
                hornet_to_do(c, (char *)at + i * width, element);
            }
            break;
        }
        case HORNET_TYPEDESC_STRUCT: {  // [tag, name, field count, (name, descriptor, offset) per field]
            int64_t fields = (int64_t)read_desc_word(desc, 2);
            for (int64_t i = 0; i < fields; i++) {
                const unsigned char *field = (const unsigned char *)read_desc_word(desc, 3 + 3 * i + 1);
                hornet_to_do(c, (char *)at + read_desc_word(desc, 3 + 3 * i + 2), field);
            }
            break;
        }
        case HORNET_TYPEDESC_SUM: {  // [tag, variant count, variant descriptors...]: the tag, then the payload
            int32_t variant;
            memcpy(&variant, at, sizeof variant);
            hornet_to_do(c, (char *)at + 8, (const unsigned char *)read_desc_word(desc, 2 + variant));
            break;
        }
        case HORNET_TYPEDESC_SLICE: {  // [tag, name, element, element width]
            struct hornet_slice *slice = at;
            const unsigned char *element = (const unsigned char *)read_desc_word(desc, 2);
            int64_t width = (int64_t)read_desc_word(desc, 3);
            slice->cap = slice->len;
            if (slice->len == 0 || width == 0) {
                break;  // (nothing in it to share)
            }
            char *copy = hornet_copy_of(c, slice->ptr, slice->len, slice->len, width, hornet_holds(element), &made);
            slice->ptr = copy;
            for (int64_t i = 0; made && i < slice->len; i++) {
                hornet_to_do(c, copy + i * width, element);
            }
            break;
        }
        case HORNET_TYPEDESC_POINTER: {  // [tag, target, target width]
            void *target = read_ptr(at);
            const unsigned char *target_desc = (const unsigned char *)read_desc_word(desc, 1);
            if (target != NULL) {
                int64_t width = (int64_t)read_desc_word(desc, 2);
                void *copy = hornet_copy_of(c, target, HORNET_COPIED_POINTER, 1, width, hornet_holds(target_desc),
                                            &made);
                memcpy(at, &copy, sizeof copy);
                if (made) {
                    hornet_to_do(c, copy, target_desc);
                }
            }
            break;
        }
        case HORNET_TYPEDESC_DICT: {  // [tag, name, key, key width, value, value width]: its header, then buckets
            struct hornet_dict *dict = read_ptr(at);
            if (dict == NULL) {
                break;
            }
            struct hornet_dict *copy = hornet_copy_of(c, dict, HORNET_COPIED_DICT, 1, (int64_t)sizeof *dict, 1,
                                                      &made);
            memcpy(at, &copy, sizeof copy);
            if (!made || copy->buckets == NULL) {
                break;
            }
            char *buckets = hornet__alloc_items(copy->capacity, copy->stride, (int)copy->holds_pointers);
            memcpy(buckets, copy->buckets, (size_t)(copy->capacity * copy->stride));  // (the keys, all plain)
            copy->buckets = buckets;
            const unsigned char *value = (const unsigned char *)read_desc_word(desc, 4);
            for (int64_t i = 0; i < copy->capacity; i++) {
                char *bucket = buckets + i * copy->stride;
                if (bucket[0] == HORNET_DICT_BUCKET_OCCUPIED) {
                    hornet_to_do(c, bucket + copy->value_offset, value);
                }
            }
            break;
        }
        default:
            break;  // (a str's bytes, a channel: carried over)
    }
}

// The value at `value` (a bit copy of one of type `desc`) made its own: see the top of the file.
void hornet_deep_copy(void *value, const unsigned char *desc) {
    struct hornet_copier c = {.capacity = 16, .room = 32};
    c.table = c.table_here;
    c.work = c.work_here;
    hornet_to_do(&c, value, desc);
    while (c.pending > 0) {
        struct hornet_to_do next = c.work[--c.pending];
        hornet_follow(&c, next.at, next.desc);
    }
    if (c.table != c.table_here) {
        free(c.table);
    }
    if (c.work != c.work_here) {
        free(c.work);
    }
}
