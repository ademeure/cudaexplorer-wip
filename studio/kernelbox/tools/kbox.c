// kbox — KernelBox CLI dispatcher.

#include <libgen.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define VERSION "0.2.0"

static char g_exec_dir[4096];
static char g_python_cmd[4096] = "python3";

static int join2(char *out, size_t out_sz, const char *a, const char *b) {
    size_t a_len = strlen(a);
    size_t b_len = strlen(b);

    if (a_len + b_len + 1 > out_sz)
        return -1;

    memcpy(out, a, a_len);
    memcpy(out + a_len, b, b_len + 1);
    return 0;
}

static int join3(char *out, size_t out_sz,
                 const char *a, const char *b, const char *c) {
    size_t a_len = strlen(a);
    size_t b_len = strlen(b);
    size_t c_len = strlen(c);

    if (a_len + b_len + c_len + 1 > out_sz)
        return -1;

    memcpy(out, a, a_len);
    memcpy(out + a_len, b, b_len);
    memcpy(out + a_len + b_len, c, c_len + 1);
    return 0;
}

static void resolve_exec_dir(const char *argv0) {
    char buf[4096];
    char tmp[4096];
    const char *dir;

    ssize_t len = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (len > 0) {
        buf[len] = '\0';
        dir = dirname(buf);
    } else if (argv0 && strchr(argv0, '/')) {
        snprintf(tmp, sizeof(tmp), "%s", argv0);
        dir = dirname(tmp);
    } else {
        dir = ".";
    }

    snprintf(g_exec_dir, sizeof(g_exec_dir), "%s", dir);
}

static void set_python_cmd(const char *value) {
    size_t len;

    if (!value || !*value)
        return;
    len = strlen(value);
    if (len >= sizeof(g_python_cmd))
        len = sizeof(g_python_cmd) - 1;
    memcpy(g_python_cmd, value, len);
    g_python_cmd[len] = '\0';
}

static void prepend_path_dir(const char *dir) {
    const char *old_path = getenv("PATH");
    size_t old_len = (old_path && *old_path) ? strlen(old_path) : 0;
    size_t new_len = strlen(dir) + (old_len ? old_len + 1 : 0) + 1;
    char *new_path = malloc(new_len);

    if (!new_path)
        return;

    if (old_len)
        snprintf(new_path, new_len, "%s:%s", dir, old_path);
    else
        snprintf(new_path, new_len, "%s", dir);

    setenv("PATH", new_path, 1);
    free(new_path);
}

static void setup_python_cmd_without_path(void) {
    const char *path = getenv("PATH");
    const char *candidates[] = {
        "/usr/local/bin/python3",
        "/opt/homebrew/bin/python3",
        "/usr/bin/python3",
        "/bin/python3",
        "/usr/local/bin/python",
        "/usr/bin/python",
    };

    if (path && *path)
        return;

    for (size_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); i++) {
        if (access(candidates[i], X_OK) == 0) {
            set_python_cmd(candidates[i]);
            return;
        }
    }
}

static void setup_python_cmd(void) {
    char dir[4096];
    const char *override = getenv("KBOX_PYTHON");

    if (override && *override) {
        set_python_cmd(override);
        return;
    }

    snprintf(dir, sizeof(dir), "%s", g_exec_dir);
    for (int depth = 0; depth < 4; depth++) {
        const char *python_names[] = {"python3", "python"};
        for (size_t i = 0; i < sizeof(python_names) / sizeof(python_names[0]); i++) {
            char probe[4096];
            char venv_bin[4096];
            if (join3(probe, sizeof(probe), dir, "/.venv/bin/", python_names[i]) != 0)
                continue;
            if (access(probe, X_OK) == 0) {
                if (join2(venv_bin, sizeof(venv_bin), dir, "/.venv/bin") != 0)
                    continue;
                set_python_cmd(probe);
                prepend_path_dir(venv_bin);
                return;
            }
        }
        char *slash = strrchr(dir, '/');
        if (!slash || slash == dir) break;
        *slash = '\0';
    }

    setup_python_cmd_without_path();
}

static void print_main_help(void) {
    fprintf(stderr,
        "KernelBox %s\n\n"
        "For a personal deployment, run these from the checkout root.\n"
        "  uv run cx.py --help             Choose an MCP server or installation file\n"
        "  uv run cx.py --kbox tools       List KernelBox tools on Everything\n"
        "  uv run cx.py --kernelbox-only tools    List tools on KernelBox MCP only\n"
        "See docs/clients.md for GPU requests and batches.\n\n"
        "The native launcher uses Python with KernelBox and its dependencies installed.\n"
        "  kbox COMMAND --help\n"
        "  kbox <test_file.py> [options]   The same as kbox iterate <test_file.py>\n"
        "  kbox version\n\n"
        "Commands:\n"
        "  iterate    Rerun a test file's run() on every save and check it (local GPU)\n"
        "  batch      Run every test file in a directory, or a reference-kernel registry\n"
        "  run        Run one cubin on a GPU across the KernelBox MCP boundary\n"
        "  profile    Profile one cubin with Nsight Compute across the boundary\n"
        "  sass       Edit SASS in cubins and A/B two cubins\n"
        "  mcp        Run the MCP server on stdio (--selftest probes the boundary)\n"
        "  compileiq  Tune ptxas heuristics with GPU feedback\n"
        "  doctor     Check the environment and print the exports that fix it\n"
        "  quickrun   Run the six-argument QuickRun kernel convention\n"
        "  climb      Score candidate kernels against a task's measured speed of light\n"
        "  stress     Check a candidate bit for bit against a reference under load\n\n"
        "Examples, from studio/kernelbox:\n"
        "  kbox iterate examples/dev/test_tutorial_01_basics.py\n"
        "  kbox iterate examples/dev/test_scale.py --once --bench\n"
        "  kbox batch examples/dev/\n"
        "  kbox batch -r kernelbox.ref_kernels.registry --seeds 10\n",
        VERSION);
}

/* Put the checkout directory `rel` (relative to the launcher's directory) in
 * front of PYTHONPATH when it holds the package whose __init__.py is `init`. */
static void prepend_local_package(const char *rel, const char *init) {
    char pkg[4096], local[4096];
    if (join2(pkg, sizeof(pkg), g_exec_dir, rel) != 0
            || join2(local, sizeof(local), pkg, init) != 0
            || access(local, R_OK) != 0)
        return;
    char *resolved = realpath(pkg, NULL);
    const char *dir = resolved ? resolved : pkg;
    const char *old = getenv("PYTHONPATH");
    size_t need = strlen(dir) + (old && *old ? strlen(old) + 1 : 0) + 1;
    char *val = malloc(need);
    if (!val) {
        free(resolved);
        return;
    }
    if (old && *old)
        snprintf(val, need, "%s:%s", dir, old);
    else
        snprintf(val, need, "%s", dir);
    setenv("PYTHONPATH", val, 1);
    free(val);
    free(resolved);
}

/* Run `python -m <module> ARGS...` with the source tree's python/ first on
 * PYTHONPATH when kbox runs from a checkout (prefer-local): a venv whose editable install
 * points at another checkout must not serve this one's code. The kerneltools
 * library beside KernelBox (studio/kerneltools/python) comes right after it,
 * for the same reason, so it is prepended first. */
static int exec_module(const char *module, int argc, char **argv, int offset) {
    prepend_local_package("/../../../../core", "/rsi_core/__init__.py");
    prepend_local_package("/../../../kerneltools/python", "/kerneltools/__init__.py");
    prepend_local_package("/../../python", "/kernelbox/__init__.py");

    int forwarded = argc - offset;
    char **cmd = calloc((size_t)forwarded + 4, sizeof(char *));
    if (!cmd) {
        perror("calloc");
        return 1;
    }
    cmd[0] = g_python_cmd;
    cmd[1] = "-m";
    cmd[2] = (char *)module;
    for (int i = 0; i < forwarded; i++)
        cmd[i + 3] = argv[i + offset];
    cmd[forwarded + 3] = NULL;

    if (strchr(g_python_cmd, '/'))
        execv(g_python_cmd, cmd);
    else
        execvp(g_python_cmd, cmd);
    perror("exec");
    free(cmd);
    return 1;
}

int main(int argc, char **argv) {
    resolve_exec_dir(argv[0]);
    setup_python_cmd();

    if (argc < 2) {             /* no command is a usage error */
        print_main_help();
        return 2;
    }
    if (strcmp(argv[1], "--help") == 0 || strcmp(argv[1], "-h") == 0) {
        print_main_help();
        return 0;
    }

    if (strcmp(argv[1], "version") == 0) {
        printf("kbox %s\n", VERSION);
        return 0;
    }

    static const struct {
        const char *cmd;
        const char *module;
    } commands[] = {
        {"iterate",   "kernelbox.iterate_cli"},
        {"batch",     "kernelbox.batch_cli"},
        {"run",       "kernelbox.remote_run"},
        {"profile",   "kernelbox.profile_cli"},
        {"sass",      "kernelbox.sassedit"},
        {"mcp",       "kernelbox.mcp"},
        {"compileiq", "kernelbox.compileiq_cli"},
        {"doctor",    "kernelbox.doctor"},
        {"quickrun",  "kernelbox.quickrun_compat"},
        {"climb",     "kernelbox.climb"},
        {"stress",    "kernelbox.stress"},
    };
    for (size_t i = 0; i < sizeof(commands) / sizeof(commands[0]); i++) {
        if (strcmp(argv[1], commands[i].cmd) == 0)
            return exec_module(commands[i].module, argc, argv, 2);
    }
    size_t len = strlen(argv[1]);       /* kbox test.py is kbox iterate test.py */
    if (len > 3 && strcmp(argv[1] + len - 3, ".py") == 0)
        return exec_module("kernelbox.iterate_cli", argc, argv, 1);
    fprintf(stderr, "Unsupported command. Run uv run cx.py --help from the checkout root.\n\n");
    print_main_help();
    return 1;
}
