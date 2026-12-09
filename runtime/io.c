// Files and standard streams, for stdlib/os.ht. What may wait on a file (all but hornet_is_terminal,
// hornet_take, and hornet_write_stream) runs on a helper thread when there are tasks (a blocking extern):
// none touches the heap, and each failure notes why (hornet__errno_failed) for its task.
#include "internal.h"

// Write all `len` bytes to `fd`, retrying partial writes; -1 on error.
int64_t hornet_write_fd(int64_t fd, const char *ptr, int64_t len) {
    int64_t done = 0;
    while (done < len) {
        ssize_t n = write((int)fd, ptr + done, (size_t)(len - done));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            hornet__errno_failed();
            return -1;
        }
        done += n;
    }
    return done;
}

// hornet_write_fd, for standard output and error: at once, on the thread, in order with print.
int64_t hornet_write_stream(int64_t fd, const char *ptr, int64_t len) {
    return hornet_write_fd(fd, ptr, len);
}

// open(2) for writing, creating or truncating (open is variadic, so it's called from C).
int64_t hornet_open_write(const char *path) {
    int fd;
    while ((fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | HORNET_O_BINARY, 0644)) < 0 && errno == EINTR) {
    }
    if (fd < 0) {
        hornet__errno_failed();
    }
    return fd;
}

// open(2) for reading.
int64_t hornet_open_read(const char *path) {
    int fd;
    while ((fd = open(path, O_RDONLY | HORNET_O_BINARY)) < 0 && errno == EINTR) {
    }
    if (fd < 0) {
        hornet__errno_failed();
    }
    return fd;
}

// read(2): up to `len` bytes; 0 at the end, -1 on error. (C's own returns an int on Windows.)
// Standard input goes through stdio, so that this and hornet_read_line share what is buffered.
int64_t hornet_read_fd(int64_t fd, char *ptr, int64_t len) {
    for (;;) {
        if (fd == 0) {
            size_t n = fread(ptr, 1, (size_t)len, stdin);
            if (n == 0 && ferror(stdin)) {
                if (errno == EINTR) {
                    clearerr(stdin);
                    continue;
                }
                hornet__errno_failed();
                return -1;
            }
            return (int64_t)n;
        }
        int64_t n = read((int)fd, ptr, (unsigned int)len);
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n < 0) {
            hornet__errno_failed();
        }
        return n;
    }
}

// The next line of standard input, without its "\n" or "\r\n", in C memory (malloc's), which
// hornet_take makes the caller's; its length goes to *len. NULL at the end of the input (*len 0), or on an
// error (*len -1).
char *hornet_read_line(int64_t *len) {
    size_t cap = 0, n = 0;
    char *line = NULL;
    int c;
    for (;;) {
        c = getc(stdin);
        if (c == EOF && ferror(stdin) && errno == EINTR) {
            clearerr(stdin);
            continue;
        }
        if (c == EOF || c == '\n') {
            break;
        }
        if (n == cap) {
            cap = cap == 0 ? 128 : cap * 2;
            char *grown = realloc(line, cap);
            if (grown == NULL) {
                hornet__out_of_memory((int64_t)cap, 1);
            }
            line = grown;
        }
        line[n++] = (char)c;
    }
    if (c == EOF && n == 0) {
        *len = ferror(stdin) ? -1 : 0;
        if (*len < 0) {
            hornet__errno_failed();
        }
        free(line);
        return NULL;
    }
    if (n > 0 && line[n - 1] == '\r') {
        n--;
    }
    *len = (int64_t)n;
    return line != NULL ? line : malloc(1);  // (an empty line is still somewhere)
}

// `len` bytes of C memory (malloc's) made the program's: copied to the heap, and freed.
char *hornet_take(char *from, int64_t len) {
    char *taken = hornet__alloc_items(len > 0 ? len : 1, 1, 0);
    memcpy(taken, from, (size_t)len);
    free(from);
    return taken;
}

// Whether `fd` is a terminal (so a person, not a file or a pipe, is at the other end).
int64_t hornet_is_terminal(int64_t fd) {
    return isatty((int)fd) != 0;
}

int64_t hornet_close_fd(int64_t fd) {
    int64_t closed = close((int)fd);
    if (closed < 0) {
        hornet__errno_failed();
    }
    return closed;
}

// Why the running task's last file call failed (as hornet_system_error).
const char *hornet_error_message(void) {
    return hornet_system_error();
}
