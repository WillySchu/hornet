// The file system: directories, and moving and removing files, for stdlib/os.ht. Each may wait on the
// disk, and so runs on a helper thread when there are tasks (a blocking extern): none touches the heap.
#include "internal.h"

// A new directory in the temporary directory: its path written to `path` (`size` bytes), and its length;
// -1 on failure.
int64_t hornet_make_temp_dir(char *path, int64_t size) {
#ifdef _WIN32
    char dir[MAX_PATH + 1];
    if (GetTempPathA(sizeof dir, dir) == 0) {
        hornet__system_failed();
        return -1;
    }
    for (unsigned attempt = 0; attempt < 1000; attempt++) {
        snprintf(path, (size_t)size, "%shornet-%lu-%lu-%u", dir, (unsigned long)GetCurrentProcessId(),
                 (unsigned long)GetTickCount(), attempt);
        if (CreateDirectoryA(path, NULL)) {
            return (int64_t)strlen(path);
        }
        if (GetLastError() != ERROR_ALREADY_EXISTS) {
            break;
        }
    }
    hornet__system_failed();
    return -1;
#else
    const char *dir = getenv("TMPDIR");
    snprintf(path, (size_t)size, "%s/hornet-XXXXXX", dir != NULL && *dir != '\0' ? dir : "/tmp");
    if (mkdtemp(path) == NULL) {
        hornet__system_failed();
        return -1;
    }
    return (int64_t)strlen(path);
#endif
}

static int hornet_is_directory(const char *path) {
#ifdef _WIN32
    DWORD attributes = GetFileAttributesA(path);
    return attributes != INVALID_FILE_ATTRIBUTES && (attributes & FILE_ATTRIBUTE_DIRECTORY) != 0;
#else
    struct stat info;
    return stat(path, &info) == 0 && S_ISDIR(info.st_mode);
#endif
}

// Make the directory `path`, and those it is in, as needed: 0, or -1 (with what is made kept).
int64_t hornet_make_dirs(const char *path) {
    size_t n = strlen(path);
    char *partial = hornet__scratch_alloc((int64_t)n + 1);
    memcpy(partial, path, n + 1);
    for (size_t i = 1; i <= n; i++) {
        if (i < n && partial[i] != '/' && partial[i] != '\\') {
            continue;
        }
        char kept = partial[i];
        partial[i] = '\0';
        int made;
#ifdef _WIN32
        made = (i == 2 && partial[1] == ':') || CreateDirectoryA(partial, NULL)  // (`C:` is no directory to make)
               || GetLastError() == ERROR_ALREADY_EXISTS;
#else
        made = mkdir(partial, 0777) == 0 || errno == EEXIST;
#endif
        if (!made || !hornet_is_directory(partial)) {
            if (made) {  // (it exists, but is something else)
#ifdef _WIN32
                hornet__system_failed_with(ERROR_DIRECTORY);
#else
                hornet__system_failed_with(ENOTDIR);
#endif
            } else {
                hornet__system_failed();
            }
            hornet__scratch_free(partial);
            return -1;
        }
        partial[i] = kept;
    }
    hornet__scratch_free(partial);
    return 0;
}

int64_t hornet_path_exists(const char *path) {
#ifdef _WIN32
    return GetFileAttributesA(path) != INVALID_FILE_ATTRIBUTES;
#else
    struct stat info;
    return stat(path, &info) == 0;
#endif
}

// Rename `from` to `to`, replacing what `to` was: 0, or -1.
int64_t hornet_rename(const char *from, const char *to) {
#ifdef _WIN32
    if (!MoveFileExA(from, to, MOVEFILE_REPLACE_EXISTING | MOVEFILE_COPY_ALLOWED)) {
#else
    if (rename(from, to) != 0) {
#endif
        hornet__system_failed();
        return -1;
    }
    return 0;
}

// Remove the file, or the empty directory, `path`: 0, or -1.
int64_t hornet_remove(const char *path) {
#ifdef _WIN32
    if (!(hornet_is_directory(path) ? RemoveDirectoryA(path) : DeleteFileA(path))) {
#else
    if (remove(path) != 0) {
#endif
        hornet__system_failed();
        return -1;
    }
    return 0;
}
