#ifndef KERNELBOX_CONFINE_H
#define KERNELBOX_CONFINE_H

/* The exit status of a worker, or of the exec wrapper of a worker under a tool, that does not start
 * because KBOX_WORKER_CONFINE=required and the kernel could not apply its rule set and system call filter.
 * kernelbox/_worker_ipc.py CONFINE_REFUSED_EXIT is the same number, and the spawner turns it into a start
 * error that offers no retry. */
#define KBOX_EXIT_CONFINE_REFUSED 77

/* Confine this process with the worker's Landlock rule set and system call filter, as KBOX_WORKER_CONFINE
 * says (confine.c). Returns 0 when the worker goes on, confined or not, and -1 when it must not start (the
 * word was "required" and the rule set or the filter could not be applied to every thread), after one
 * stderr line that says why. */
int kbox_confine_worker(void);

/* The exec wrapper of a worker under NCU or compute-sanitizer, the worker binary's second mode:
 * `kbox_worker_daemon --confine-exec RUN_DIR [--exec-dir DIR]... [--write-dir DIR]... [--lock-dir DIR]
 * [--env NAME=VALUE]... -- COMMAND...` (confine.c). It applies the outer layer of the rule set as
 * KBOX_WORKER_CONFINE says, then execs COMMAND (the tool, which starts the worker) in its place: where the
 * layer holds, with its OOM score raised to 500, each --env setting and the private folder RUN_DIR as its
 * TMPDIR, HOME and working folder, and otherwise as it would start without the wrapper. --lock-dir names
 * ncu's private lock folder inside RUN_DIR. Both layers open it without following a link. The wrapper returns
 * only when it does not exec, after one stderr line that says why. It returns KBOX_EXIT_CONFINE_REFUSED
 * where the word is "required" and the rule set could not be applied, 2 for a malformed command line,
 * 1 or 127 where the run folder or COMMAND could not be used. */
int kbox_confine_exec(int argc, char **argv);

#endif /* KERNELBOX_CONFINE_H */
