// Running another program, on POSIX systems (see process_windows.c). By posix_spawn, not fork: once the
// timer's thread is running (safepoint.c), a child of fork could wait for ever on a lock it held.
#include "internal.h"

#ifndef _WIN32
#include <spawn.h>

extern char **environ;

// Where the program `name` is, in `path` (`size` bytes), as execvp would find it: 0, or why not. (Found
// here, not by posix_spawnp: under an emulator, one that isn't there can seem to start and exit 127.)
static int hornet_find_program(const char *name, char *path, size_t size) {
    if (strchr(name, '/') != NULL) {
        snprintf(path, size, "%s", name);
        return access(path, X_OK) == 0 ? 0 : errno;
    }
    const char *dirs = getenv("PATH");
    int why = ENOENT;
    for (const char *dir = dirs != NULL ? dirs : "/bin:/usr/bin"; *name != '\0';) {
        const char *end = strchr(dir, ':');
        size_t length = end != NULL ? (size_t)(end - dir) : strlen(dir);
        snprintf(path, size, "%.*s%s%s", (int)length, dir, length > 0 ? "/" : "", name);
        if (access(path, X_OK) == 0) {
            return 0;
        }
        why = errno == EACCES ? EACCES : why;
        if (end == NULL) {
            break;
        }
        dir = end + 1;
    }
    return why;
}

// A new file in $TMPDIR (or /tmp), already unlinked: it goes when its descriptors do. -1 on failure.
static int hornet_temporary_file(void) {
    const char *dir = getenv("TMPDIR");
    char path[4096];
    snprintf(path, sizeof path, "%s/hornet-XXXXXX", dir != NULL && *dir != '\0' ? dir : "/tmp");
    int fd = mkstemp(path);
    if (fd >= 0) {
        unlink(path);
        fcntl(fd, F_SETFD, FD_CLOEXEC);
    }
    return fd;
}

// Run the program `args` names (found on PATH unless it has a directory), with `count` arguments
// one after another in `args`, each ending in a zero byte (the first is the program); wait for it.
// Its input is empty, and what it writes to its standard output and error goes to files, read from
// the start through *out_fd and *err_fd: the caller reads and closes them. The exit code, with
// *signal 0, or the signal that ended it (POSIX) in *signal; -1 if it couldn't be started.
int64_t hornet_process_run(const char *args, int64_t count, int64_t *out_fd, int64_t *err_fd, int64_t *signal) {
    *signal = 0;
    *out_fd = *err_fd = -1;
    char **argv = hornet__scratch_alloc((count + 1) * (int64_t)sizeof(char *));
    const char *arg = args;
    for (int64_t i = 0; i < count; i++) {
        argv[i] = (char *)arg;
        arg += strlen(arg) + 1;
    }
    argv[count] = NULL;
    int out = hornet_temporary_file(), err = hornet_temporary_file(), in = open("/dev/null", O_RDONLY | O_CLOEXEC);
    if (out < 0 || err < 0 || in < 0) {
        hornet__system_failed();
        goto failed;
    }
    char path[4096];
    posix_spawn_file_actions_t actions;
    int why = count > 0 ? hornet_find_program(argv[0], path, sizeof path) : ENOENT;
    if (why == 0) {
        why = posix_spawn_file_actions_init(&actions);
    }
    if (why == 0) {
        posix_spawn_file_actions_adddup2(&actions, in, 0);
        posix_spawn_file_actions_adddup2(&actions, out, 1);
        posix_spawn_file_actions_adddup2(&actions, err, 2);
        pid_t pid;
        why = posix_spawn(&pid, path, &actions, NULL, argv, environ);
        posix_spawn_file_actions_destroy(&actions);
        int status = 0;
        while (why == 0 && waitpid(pid, &status, 0) < 0 && errno == EINTR) {
        }
        if (why == 0) {
            close(in);
            lseek(out, 0, SEEK_SET);
            lseek(err, 0, SEEK_SET);
            *out_fd = out;
            *err_fd = err;
            hornet__scratch_free(argv);
            if (WIFSIGNALED(status)) {
                *signal = WTERMSIG(status);
                return 0;
            }
            return WEXITSTATUS(status);
        }
    }
    hornet__system_failed_with(why);
failed:
    hornet__scratch_free(argv);
    if (out >= 0) close(out);
    if (err >= 0) close(err);
    if (in >= 0) close(in);
    return -1;
}
#endif
