/* toolbox: run one tool of a jailed job with only the files it needs (toolbox.py says why).
 *
 *   toolbox --exec PROGRAM [--read PATH]... [--write PATH]... -- ARGV0 ARGS...
 *
 * Landlocks this process so it can read and execute only beneath each --read path, read and write
 * only beneath each --write path, and read and execute the PROGRAM file itself and each library
 * LD_PRELOAD names, then execs PROGRAM with ARGV0 ARGS. Every process the tool starts inherits the
 * same limits. Where the kernel has them, TCP and signals and abstract sockets outside the tool's own
 * processes are refused too. A call that changes who may reach a file (a mode, an owner, an ACL, the umask),
 * which Landlock does not govern, does nothing (quiet_access_changes), and the tool runs with umask 077, so
 * what it makes gives other users nothing, unless the directory carries a default ACL, which the operator
 * sets and which decides for the serve's own files there too. A path that does not exist grants nothing.
 * Any failure exits 126 before the tool runs, so a tool never runs without its limits. */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/audit.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <sched.h>
#include <signal.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

#ifndef __NR_landlock_create_ruleset
#define __NR_landlock_create_ruleset 444
#define __NR_landlock_add_rule 445
#define __NR_landlock_restrict_self 446
#endif

/* the system calls Linux added after the oldest headers this builds with, numbered alike on every arch */
#ifndef __NR_io_uring_setup
#define __NR_io_uring_setup 425
#endif
#ifndef __NR_fchmodat2
#define __NR_fchmodat2 452
#endif
#ifndef __NR_setxattrat
#define __NR_setxattrat 463
#endif
#ifndef __NR_removexattrat
#define __NR_removexattrat 466
#endif

#if defined(__x86_64__)
#define NATIVE_ARCH AUDIT_ARCH_X86_64
#elif defined(__aarch64__)
#define NATIVE_ARCH AUDIT_ARCH_AARCH64
#else
#error "toolbox: no system call filter for this architecture"
#endif

struct ruleset_attr { uint64_t fs, net, scoped; };
struct path_beneath { uint64_t allowed; int32_t parent_fd; } __attribute__((packed));

#define FS_EXECUTE (1ULL << 0)
#define FS_WRITE_FILE (1ULL << 1)
#define FS_READ_FILE (1ULL << 2)
#define FS_READ_DIR (1ULL << 3)
#define FS_TRUNCATE (1ULL << 14)
#define FS_IOCTL_DEV (1ULL << 15)
/* the rights a rule on a file (not a directory) may carry; the kernel refuses any other */
#define FILE_RIGHTS (FS_EXECUTE | FS_WRITE_FILE | FS_READ_FILE | FS_TRUNCATE | FS_IOCTL_DEV)
#define READ_RIGHTS (FS_EXECUTE | FS_READ_FILE | FS_READ_DIR)

static int fail(const char *what, const char *arg) {
    fprintf(stderr, "toolbox: %s%s%s\n", what, arg ? ": " : "", arg ? arg : "");
    return 126;
}

/* Every filesystem right this kernel's Landlock knows, so each is refused unless a rule grants it:
 * ABI 1 has 13, ABI 2 adds REFER, ABI 3 TRUNCATE and ABI 5 IOCTL_DEV. */
static uint64_t fs_rights(long abi) {
    uint64_t r = (1ULL << 13) - 1;
    if (abi >= 2) r |= 1ULL << 13;
    if (abi >= 3) r |= FS_TRUNCATE;
    if (abi >= 5) r |= FS_IOCTL_DEV;
    return r;
}

/* Add a path-beneath rule granting (want & handled). A missing path grants nothing. ``reg_only`` (the
 * program and each LD_PRELOAD entry) requires a regular file, so a directory there cannot grant read
 * and execute on a whole subtree. */
static int add_rule(int ruleset, const char *path, uint64_t want, uint64_t handled, int reg_only) {
    int fd = open(path, O_PATH | O_CLOEXEC);
    if (fd < 0) return 0;
    struct stat st;
    if (fstat(fd, &st)) { close(fd); return -1; }
    if (reg_only && !S_ISREG(st.st_mode)) { close(fd); return 0; }
    uint64_t allowed = want & handled;
    if (!S_ISDIR(st.st_mode)) allowed &= FILE_RIGHTS;
    struct path_beneath rule = { allowed, fd };
    long rc = syscall(__NR_landlock_add_rule, ruleset, 1 /* LANDLOCK_RULE_PATH_BENEATH */, &rule, 0);
    close(fd);
    return rc ? -1 : 0;
}

/* The calls that change who may reach a file: its mode, its owner, an ACL (an xattr), or the umask that a new
 * file's mode is cut by. Landlock does not govern them, so without this a tool could open a directory the serve
 * relies on, or a file it makes, to other users, or lock the serve out of a directory. */
static const long access_calls[] = {
    __NR_umask,
#ifdef __NR_chmod
    __NR_chmod,
#endif
#ifdef __NR_chown
    __NR_chown,
#endif
#ifdef __NR_lchown
    __NR_lchown,
#endif
    __NR_fchmod, __NR_fchmodat, __NR_fchmodat2, __NR_fchown, __NR_fchownat,
    __NR_setxattr, __NR_lsetxattr, __NR_fsetxattr, __NR_removexattr, __NR_lremovexattr, __NR_fremovexattr,
    __NR_setxattrat, __NR_removexattrat,
};
#define N_ACCESS_CALLS (sizeof access_calls / sizeof access_calls[0])

#ifndef MSG_FASTOPEN
#define MSG_FASTOPEN 0x20000000
#endif

/* A seccomp filter under which each of access_calls returns 0 and changes nothing, so a tool that sets a
 * mode as it goes (cp -p, a linker's chmod of its output) runs on, as it does where the mode is already
 * what it asks for. io_uring, which can set an xattr without a system call the filter sees, and every call
 * of another ABI (i386 or x32 from an x86-64 process, numbered differently) are refused with EPERM. So is
 * a send with MSG_FASTOPEN, which connects by itself, should a tool ever be handed a socket.
 * No socket() succeeds at all: no tool needs one, and Landlock governs only a TCP socket's bind and connect,
 * so a UNIX path socket (the user's session bus), UDP, raw IP, SCTP, SMC, MPTCP, vsock, netlink and a
 * listen() on an unbound TCP socket were each a way for a compiler to send what it read to someone else.
 * A UNIX stream or seqpacket socketpair stays, since its ends are connected to each other for good, but a
 * datagram (or raw, which the UNIX domain makes a datagram) pair is refused, because a sendto() or
 * connect() can aim its unbound sockets at any datagram path socket, and so is a pair of any other
 * domain. */
static int quiet_access_changes(void) {
    struct sock_filter f[48 + 2 * N_ACCESS_CALLS];
    unsigned k = 0;
    f[k++] = (struct sock_filter)BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, arch));
    f[k++] = (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, NATIVE_ARCH, 1, 0);
    f[k++] = (struct sock_filter)BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | EPERM);
    f[k++] = (struct sock_filter)BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, nr));
#ifdef __x86_64__
    f[k++] = (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JGE | BPF_K, 0x40000000 /* __X32_SYSCALL_BIT */, 0, 1);
    f[k++] = (struct sock_filter)BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | EPERM);
#endif
    for (unsigned j = 0; j < N_ACCESS_CALLS; j++) {
        f[k++] = (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, (uint32_t)access_calls[j], 0, 1);
        f[k++] = (struct sock_filter)BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | 0);
    }
    f[k++] = (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, __NR_io_uring_setup, 0, 1);
    f[k++] = (struct sock_filter)BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | EPERM);
    /* socket(): none at all. No compiler, disassembler or profiler import needs one, and Landlock governs
     * only a TCP socket's bind and connect: a UDP, raw, SCTP, SMC, vsock or netlink socket is outside it,
     * and so is listen() on an unbound TCP socket, which binds a port that anyone the firewall lets in
     * can connect to and read from. */
    f[k++] = (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, __NR_socket, 0, 1);
    f[k++] = (struct sock_filter)BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | EPERM);
    /* socketpair(): the UNIX domain only (args[0]; TIPC has pairs too, and asking for one loads its
     * module), and no type (args[1]) with bit 0x2, SOCK_DGRAM or SOCK_RAW */
    f[k++] = (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, __NR_socketpair, 0, 6);
    f[k++] = (struct sock_filter)BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, args[0]));
    f[k++] = (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, AF_UNIX, 0, 2);
    f[k++] = (struct sock_filter)BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, args[1]));
    f[k++] = (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JSET | BPF_K, 0x2, 0, 1);
    f[k++] = (struct sock_filter)BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | EPERM);
    f[k++] = (struct sock_filter)BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW);
    /* sendto() and sendmmsg() carry their flags in args[3], sendmsg() in args[2] */
    f[k++] = (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, __NR_sendto, 1, 0);
    f[k++] = (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, __NR_sendmmsg, 0, 4);
    f[k++] = (struct sock_filter)BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, args[3]));
    f[k++] = (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JSET | BPF_K, MSG_FASTOPEN, 0, 1);
    f[k++] = (struct sock_filter)BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | EPERM);
    f[k++] = (struct sock_filter)BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW);
    f[k++] = (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, __NR_sendmsg, 0, 4);
    f[k++] = (struct sock_filter)BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, args[2]));
    f[k++] = (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JSET | BPF_K, MSG_FASTOPEN, 0, 1);
    f[k++] = (struct sock_filter)BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | EPERM);
    f[k++] = (struct sock_filter)BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW);
    f[k++] = (struct sock_filter)BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW);
    struct sock_fprog prog = { (unsigned short)k, f };
    return prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &prog, 0, 0);
}

static volatile sig_atomic_t guard_stop = 0;
static volatile sig_atomic_t guard_group = 0;  /* the compiler's group once it exists */
static pid_t guard_self = 0;                   /* the guard's pid, which the anchor and the compiler check */
static pid_t guard_owner = 0;                  /* the process that started the guard (its argv[2]) */

/* The stop kills the group from the handler too: a stop arriving after the wait loop looked at guard_stop and before
 * waitpid blocks would otherwise wait out the whole compile, because nothing else wakes the loop. */
static void stop_guard(int sig) {
    int saved = errno;
    guard_stop = sig;
    if (guard_group > 0) kill(-guard_group, SIGKILL);
    errno = saved;
}

/* The guard's parent-death signal. Linux sends it when the THREAD that started the guard ends, and then makes another
 * thread of the same process the guard's parent, so a long-lived child that a short-lived thread started (a guest
 * worker's warm engine, started on a thread of its own) would end with that thread. So the guard stops only once its
 * parent is no longer the owner process, which is when the owner's last thread has ended. */
static void owner_gone(int sig) {
    (void)sig;
    if (getppid() != guard_owner) stop_guard(SIGTERM);
}

/* The anchor's end of the group when the guard dies first: a guard killed by SIGKILL (a caller's kill of a compile's
 * process group, which holds the guard alone, or a kill of the guard itself) cannot stop the compile, and no process
 * in the group can leave it (keep_group), so this one kill, the anchor's own included, ends them all. */
static void end_group(int sig) {
    (void)sig;
    kill(0, SIGKILL);
}

static int anchor(void *argument) {
    int ready = *(int *)argument;
    if (setpgid(0, 0)) _exit(126);
    signal(SIGHUP, end_group);
    if (prctl(PR_SET_PDEATHSIG, SIGHUP, 0, 0, 0) || getppid() != guard_self) kill(0, SIGKILL);
    if (write(ready, "R", 1) != 1) _exit(126);
    close(ready);
    close(0);
    close(1);
    close(2);
    signal(SIGTERM, SIG_DFL);
    for (;;) pause();
}

/* A Landlock layer that scopes signals and abstract unix sockets (ABI 6), so that no process of the group, whatever
 * program it runs, our own unwrapped ones too, can signal the guard or the anchor, or anything else outside the
 * group's own domain. It governs no file right but REFER, which every layer refuses unless a rule grants it, and grants
 * that beneath the root, so it changes nothing the file layers decide. A kernel without the scopes adds nothing here:
 * a personal install, whose guest serve is where a stranger's build runs, refuses such a kernel. */
static int scope_group(void) {
    long abi = syscall(__NR_landlock_create_ruleset, NULL, 0, 1 /* LANDLOCK_CREATE_RULESET_VERSION */);
    if (abi < 6) return 0;
    const uint64_t refer = 1ULL << 13;
    struct ruleset_attr attr = { refer, 0, 3 /* LANDLOCK_SCOPE_ABSTRACT_UNIX_SOCKET | LANDLOCK_SCOPE_SIGNAL */ };
    int ruleset = (int)syscall(__NR_landlock_create_ruleset, &attr, sizeof attr, 0);
    if (ruleset < 0) return -1;
    int failed = add_rule(ruleset, "/", refer, refer, 0) || syscall(__NR_landlock_restrict_self, ruleset, 0);
    close(ruleset);
    return failed ? -1 : 0;
}

/* The compiler's own confinement before its exec: no process of the group can leave it (setsid, setpgid, setns,
 * unshare, a clone with CLONE_PARENT or a new namespace), nor signal outside it (scope_group). */
static int keep_group(void) {
    struct sock_filter f[64];
    unsigned k = 0;
    f[k++] = (struct sock_filter)BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, arch));
    f[k++] = (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, NATIVE_ARCH, 1, 0);
    f[k++] = (struct sock_filter)BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | EPERM);
    f[k++] = (struct sock_filter)BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, nr));
#ifdef __x86_64__
    f[k++] = (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JGE | BPF_K, 0x40000000, 0, 1);
    f[k++] = (struct sock_filter)BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | EPERM);
#endif
    const int denied[] = { __NR_setsid, __NR_setpgid, __NR_setns, __NR_unshare };
    for (unsigned j = 0; j < sizeof(denied) / sizeof(denied[0]); j++) {
        f[k++] = (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, denied[j], 0, 1);
        f[k++] = (struct sock_filter)BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | EPERM);
    }
    /* clone3's pointed-to flags cannot be checked by seccomp. libc falls back to clone. */
    f[k++] = (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, __NR_clone3, 0, 1);
    f[k++] = (struct sock_filter)BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | ENOSYS);
    f[k++] = (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, __NR_clone, 0, 8);
    f[k++] = (struct sock_filter)BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, args[0]));
    f[k++] = (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JSET | BPF_K,
        CLONE_PARENT | CLONE_NEWPID | CLONE_NEWUSER | CLONE_NEWNS |
        CLONE_NEWCGROUP | CLONE_NEWIPC | CLONE_NEWNET | CLONE_NEWUTS, 0, 1);
    f[k++] = (struct sock_filter)BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | EPERM);
    f[k++] = (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JSET | BPF_K, CLONE_THREAD, 3, 0);
    f[k++] = (struct sock_filter)BPF_STMT(BPF_ALU | BPF_AND | BPF_K, CSIGNAL);
    f[k++] = (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SIGCHLD, 1, 0);
    f[k++] = (struct sock_filter)BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | EPERM);
    f[k++] = (struct sock_filter)BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW);
    f[k++] = (struct sock_filter)BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW);
    struct sock_fprog program = { (unsigned short)k, f };
    return prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) || scope_group() ||
           prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &program, 0, 0);
}

static int compiler_guard(int argc, char **argv) {
    if (argc < 6 || strcmp(argv[4], "--")) return fail("bad compiler guard arguments", NULL);
    guard_owner = (pid_t)strtol(argv[2], NULL, 10);
    struct sigaction action = { .sa_handler = stop_guard };
    struct sigaction parent = { .sa_handler = owner_gone };
    struct sigaction reap = { .sa_handler = SIG_DFL };
    sigemptyset(&action.sa_mask);
    sigemptyset(&parent.sa_mask);
    sigemptyset(&reap.sa_mask);
    sigset_t wake;
    sigemptyset(&wake);
    sigaddset(&wake, SIGTERM);
    sigaddset(&wake, SIGINT);
    sigaddset(&wake, SIGHUP);
    sigaddset(&wake, SIGUSR1);
    sigaddset(&wake, SIGCHLD);
    if (sigaction(SIGTERM, &action, NULL) || sigaction(SIGINT, &action, NULL) ||
        sigaction(SIGHUP, &action, NULL) || sigaction(SIGUSR1, &parent, NULL) || sigaction(SIGCHLD, &reap, NULL) ||
        sigprocmask(SIG_UNBLOCK, &wake, NULL) || prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) ||
        prctl(PR_SET_PDEATHSIG, SIGUSR1, 0, 0, 0)) return fail("compiler guard setup failed", NULL);
    if (guard_owner != getppid()) return 126;
    guard_self = getpid();
    int ready[2];
    if (pipe2(ready, O_CLOEXEC)) return fail("compiler group pipe failed", NULL);
    const size_t stack_size = 64 * 1024;
    char *stack = malloc(stack_size);
    if (!stack) return fail("compiler group stack failed", NULL);
    /* A non-SIGCHLD anchor is reaped separately after every compiler descendant.
     * Its unreaped PID prevents the owned process group from ever naming a reuse. */
    pid_t group = clone(anchor, stack + stack_size, 0, &ready[1]);
    free(stack);
    close(ready[1]);
    char marker;
    if (group < 0) return 126;
    /* The parent-death signal can interrupt this wait: the thread that started the guard ends while it waits, as a
     * guest worker's engine thread does, and owner_gone stops nothing while the owner lives. So only a stop ends the
     * wait, or else a loaded box lost such an engine at its start. */
    ssize_t got;
    do got = read(ready[0], &marker, 1); while (got < 0 && errno == EINTR && !guard_stop);
    /* A stop that came before the tool exists, the owner's death or a cancel, starts no tool: one recorded while the
     * guard was not in the read above (after its parent check, say) let the read finish and the tool start until the
     * wait loop's first pass. One after this reaches the group from the handler or that
     * pass. A stopped guard exits as at its end. */
    if (got != 1 || marker != 'R' || guard_stop) {
        kill(group, SIGKILL);
        while (waitpid(group, NULL, __WCLONE) < 0 && errno == EINTR) {}
        return guard_stop ? 128 + guard_stop : 126;
    }
    close(ready[0]);
    guard_group = group;
    pid_t child = fork();
    if (child == 0) {
        signal(SIGTERM, SIG_DFL);
        signal(SIGINT, SIG_DFL);
        signal(SIGHUP, SIG_DFL);
        signal(SIGUSR1, SIG_DFL);
        /* a compile whose guard died before it joined the group, which the anchor then ended, ends too */
        if (prctl(PR_SET_PDEATHSIG, SIGKILL, 0, 0, 0) || getppid() != guard_self) _exit(126);
        if (setpgid(0, group)) _exit(126);
        char *fds = strdup(argv[3]), *save = NULL;
        if (!fds) _exit(126);
        for (char *p = strtok_r(fds, ",", &save); p; p = strtok_r(NULL, ",", &save)) {
            if (strcmp(p, "-")) close((int)strtol(p, NULL, 10));
        }
        free(fds);
        if (keep_group()) _exit(126);
        execvp(argv[5], argv + 5);
        _exit(127);
    }
    /* The child joins the group itself too, before its exec. Whichever runs first, the group's kill below reaches
     * it, where a stop that beat the child's setpgid killed only the anchor and left the compile running. */
    if (child > 0) setpgid(child, group);
    int result = 126, killed = 0, status, stop_owned = child < 0;
    for (;;) {
        if ((guard_stop || stop_owned) && !killed) { kill(-group, SIGKILL); killed = 1; }
        pid_t ended = waitpid(-1, &status, 0);  /* SIGCHLD descendants, never the anchor. */
        if (ended < 0 && errno == EINTR) continue;
        if (ended < 0 && errno == ECHILD) break;
        if (ended < 0) { stop_owned = 1; continue; }
        if (ended == child) {
            result = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
            /* A compiler that returned with a live descendant has not completed its
             * operation. Stop those owned readers and report failure after reaping. */
            pid_t left;
            do { left = waitpid(-1, &status, WNOHANG); } while (left > 0);
            if (left == 0) { result = 125; stop_owned = 1; }
        }
    }
    kill(group, SIGKILL);
    while (waitpid(group, &status, __WCLONE) < 0 && errno == EINTR) {}
    /* Internal cleanup is not a cancellation. A received signal keeps its reason
     * even when the compiler is reaped before its killed descendants. */
    return guard_stop ? 128 + guard_stop : result;
}

int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "--guard")) return compiler_guard(argc, argv);
    long abi = syscall(__NR_landlock_create_ruleset, NULL, 0, 1 /* LANDLOCK_CREATE_RULESET_VERSION */);
    if (abi < 1) return fail("this kernel has no Landlock", NULL);
    uint64_t handled = fs_rights(abi);
    /* no rule ever grants TCP, so handling it refuses every bind and connect; scoping (ABI 6) keeps
     * signals and abstract unix sockets inside the tool's own processes */
    struct ruleset_attr attr = { handled, abi >= 4 ? 3 : 0, abi >= 6 ? 3 : 0 };
    size_t size = abi >= 6 ? 24 : (abi >= 4 ? 16 : 8);
    int ruleset = (int)syscall(__NR_landlock_create_ruleset, &attr, size, 0);
    if (ruleset < 0) return fail("landlock_create_ruleset failed", NULL);
    const char *program = NULL;
    int i = 1;
    for (; i < argc; i++) {
        if (!strcmp(argv[i], "--")) { i++; break; }
        if (i + 1 >= argc) return fail("missing a value after", argv[i]);
        const char *opt = argv[i], *val = argv[++i];
        if (!strcmp(opt, "--exec")) { program = val; continue; }
        /* a write root grants everything the kernel handles EXCEPT execute, so a compiler can create,
         * read, write, truncate and remove its intermediates there but cannot run a file it wrote */
        uint64_t want = !strcmp(opt, "--read") ? READ_RIGHTS
                      : !strcmp(opt, "--write") ? (handled & ~(uint64_t)FS_EXECUTE) : 0;
        if (!want) return fail("unknown option", opt);
        if (add_rule(ruleset, val, want, handled, 0)) return fail("cannot add a rule for", val);
    }
    if (!program || i >= argc) return fail("usage: toolbox --exec PROGRAM [--read P] [--write P] -- ARGV...", NULL);
    /* the program and its preloads by their own paths, so a tool kept outside the read roots runs
     * without its directory becoming readable; a regular file only, so a directory cannot grant a subtree */
    if (strchr(program, '/') && add_rule(ruleset, program, FS_EXECUTE | FS_READ_FILE, handled, 1))
        return fail("cannot add a rule for", program);
    const char *preload = getenv("LD_PRELOAD");
    if (preload) {
        char *list = strdup(preload), *save = NULL;
        if (!list) return fail("out of memory", NULL);
        for (char *p = strtok_r(list, ": ", &save); p; p = strtok_r(NULL, ": ", &save))
            if (add_rule(ruleset, p, FS_EXECUTE | FS_READ_FILE, handled, 1))
                return fail("cannot add a rule for", p);
        free(list);
    }
    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)) return fail("PR_SET_NO_NEW_PRIVS failed", NULL);
    if (syscall(__NR_landlock_restrict_self, ruleset, 0)) return fail("landlock_restrict_self failed", NULL);
    close(ruleset);
    umask(077);
    if (quiet_access_changes()) return fail("the seccomp filter did not install", NULL);
    execvp(program, argv + i);
    perror(program);
    return 127;
}
