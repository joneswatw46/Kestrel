#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

static int env_count(const char* name) {
    const char* value = getenv(name);
    if (!value || !*value) return 0;
    return atoi(value);
}

static int is_kestrel(void) {
    char path[512];
    const ssize_t n = readlink("/proc/self/exe", path, sizeof(path) - 1);
    if (n <= 0) return 0;
    path[n] = '\0';
    return strstr(path, "kestrel") != NULL;
}

ssize_t read(int fd, void* buf, size_t count) {
    static ssize_t (*real_read)(int, void*, size_t);
    static int remaining = -1;
    if (!real_read) real_read = dlsym(RTLD_NEXT, "read");
    if (remaining < 0) remaining = env_count("KESTREL_TEST_EINTR_READ");
    if (remaining > 0 && is_kestrel()) {
        struct stat st;
        if (fstat(fd, &st) == 0 && S_ISFIFO(st.st_mode)) {
            remaining--;
            errno = EINTR;
            return -1;
        }
    }
    return real_read(fd, buf, count);
}

pid_t waitpid(pid_t pid, int* status, int options) {
    static pid_t (*real_waitpid)(pid_t, int*, int);
    static int remaining = -1;
    if (!real_waitpid) real_waitpid = dlsym(RTLD_NEXT, "waitpid");
    if (remaining < 0) remaining = env_count("KESTREL_TEST_EINTR_WAITPID");
    if (remaining > 0 && is_kestrel()) {
        remaining--;
        errno = EINTR;
        return -1;
    }
    return real_waitpid(pid, status, options);
}
