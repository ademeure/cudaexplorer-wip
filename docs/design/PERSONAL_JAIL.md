# What a person's jail refuses, call by call

Every person's serve on a personal-retention box runs as one Unix user, the same user as the front and
its warm parent. The kernel lets a process act on any object its own user owns unless something refuses.
So the jail must refuse each such call itself, and a call nobody thought of is open by default.

On 2026-11-11 four holes of this one kind were found, each alone: the count of descriptors in flight
, `prlimit64` on another process, and then, by the probe behind this page, the calls that
change another process's priority, CPU set and scheduling, and the System V objects that are one
namespace for the user. This page is the whole table, so that the next one is found by reading a list
and not by accident. `studio/kernelscope/tests/test_personal_jail_table.py` runs every row from inside a
real person's jail, against a process and files that are not that person's.

Two layers refuse. **Landlock** (`serve/personal_backend.py`: `confine_reads`, `confine_reach`, and
`toolbox.confine_workspace`) governs files that are opened or listed, TCP ports, signals, abstract
sockets, and ptrace-class access to a process outside the domain. The **filter**
(`personal_backend.syscall_filter`, a seccomp denylist) refuses calls Landlock does not govern.

## Refused

| What a person might do to a process that is not theirs | Refused by |
|---|---|
| Signal it: `kill`, `tkill`, `tgkill`, `rt_sigqueueinfo`, `pidfd_send_signal` | Landlock's signal scope |
| Read or set its resource limits: `prlimit64` | the filter: only the caller, as pid 0 |
| Change its priority, CPU set, scheduling class or I/O priority: `setpriority`, `sched_setaffinity`, `sched_setscheduler`, `sched_setparam`, `sched_setattr`, `ioprio_set` | the filter: only the caller, as 0 |
| Trace it or read its memory: `ptrace`, `process_vm_readv` and `writev`, `kcmp`, `process_madvise`, `process_mrelease`, `perf_event_open`, `setns` | the filter |
| Take a descriptor out of it: `pidfd_getfd` | Landlock's ptrace rule, alone. The filter allows the call on any target, because a person's own processes hand descriptors to each other with it (`rsi_core.fdpull`), and each process that hands one over tells yama that any process may take from it. From inside a jail, a take from such a process outside it was still refused. One hand-over costs 73 µs at the median and 0.6 ms at the 99th percentile (2,000 of them on one host, 2026-11-11), and an action makes about ten, so under 1 ms per action; a compile's time did not move (1.76 s and 1.81 s against 1.76 s and 1.79 s on the same main, 18 compiles each, twice) |
| Read its memory or state through `/proc`: `mem`, `environ`, `cmdline`, `status`, a descriptor's target | Landlock's file rules: under `/proc` the read layer grants only the caller's own entry, so this holds for a person's own children too |
| Leave it a child to reap: `clone` with `CLONE_PARENT`, whose child belongs to the shared warm parent | the filter |
| Read its robust list or move its pages: `get_robust_list`, `move_pages`, `migrate_pages` | Landlock's ptrace rule |

| What a person might do to an object of the shared user | Refused by |
|---|---|
| Open, list, truncate, create, remove or rename a file outside their own directories | Landlock's file rules |
| Set or remove an extended attribute on any file they could name | the filter: every form of `setxattr` and `removexattr`, the two `at` forms included |
| Get a file handle by name: `name_to_handle_at`, `open_by_handle_at` | the filter |
| Use System V shared memory, semaphores or message queues, or POSIX message queues | the filter: all of `shm*`, `sem*`, `msg*`, `mq_*` |
| Open or create a file in `/dev/shm` that is not theirs | Landlock's file rules |
| Hold an nvdisasm slot of the box or of another person: a slot is an exclusive lock, which needs only a read descriptor | Landlock's file rules: each person's serve has slot files of its own in its work root (`toolbox.confine_workspace`), and the box's do not open |
| Open any socket but a TCP socket of the two internet families (so no UDP, UNIX, netlink, packet, raw, SCTP, MPTCP or ICMP "ping" socket), or a socket pair that is not a UNIX stream or seqpacket pair. A name lookup goes to the resolver over TCP instead (`RES_OPTIONS=use-vc`, which the warm parent's environment sets) | the filter |
| Bind a TCP port, an ephemeral one included, which would hold one of the box's local ports: the serve answers on the listener its front bound and handed it, and an outgoing connect takes its port without a bind | Landlock's net rules, which grant no bind |
| Call `listen()`, which on a socket no `bind()` gave a port binds one the kernel picks, on every address, and which Landlock does not see | the system call filter, for any socket: the listener the serve answers on was set listening by its front |
| Take a lease or a delegation on a file (`fcntl` with `F_SETLEASE` or `F_SETDELEG`), which needs only ownership and a read descriptor and holds up every conflicting open for 45 s | the filter |
| Set a file's flags by path (`file_setattr`), which needs only ownership | the filter |
| Make a native AIO context (`io_setup`), which comes out of one count for the whole box | the filter |
| Watch a directory with inotify or fanotify, which need only ownership and are counted per user | the filter; `rsi_core.fswatch` falls back to stats |
| Reach the kernel keyring, BPF, `io_uring`, the kernel log, a new namespace | the filter, or the kernel's own rule |

## Open, and why

The bar the owner set: strong enough, not insanely good. A row that lets one person stop, slow,
starve or kill another person's processes or the box's own must be closed. A row that only lets a person
learn a small fact is listed with its reason and left.

**Rows that let one person stop others. These are owed.**

| Open today | What a person can do with it | Why it is open | What closes it |
|---|---|---|---|
| `chmod`, `utime` and `chown`, by path or on a descriptor (`fchmodat2`, `lchown`, `fchownat`, `utimes`, `futimesat` and `fchmod`, `fchown`, `futimens` too), on another person's files and directories and on the release's own files, **on a box that cannot make the namespace view** (the next section) | make another person's kernels, or the release's code, unreadable for everyone; change file times that caches trust | they need ownership of the file, not a write open of it, so Landlock has no say, and the filter cannot read a path | the namespace view, which closes it wherever the box's AppArmor lets the serve's program make a user namespace; the front says "namespace view: off" at its start and in its status where it cannot |
| Local ports held by outgoing TCP connections, to a KernelBox port or, where a KernelBox host is a name, the resolver's port 53, on any host | hold the local ports toward one destination, such as the people's KernelBox, so that other serves' new connections to it fail. Not measured: the only test would use up the shared box's range | a connect takes a local port without a bind, and Landlock names a port, not a host. A bind, a `listen()` and every UDP socket are refused (the table above) | a network view per person, or a broker for KernelBox calls |
| epoll watches (`fs.epoll.max_user_watches`, one count per user) | make every other serve's and the front's new watches fail, which stops their event loops taking new connections | the limit is about 4 % of memory's worth of watches, and one person's memory cap is larger than that. By arithmetic, not measured | raise the limit past what one person's cap can hold (a root setting), since the serve's own event loop needs epoll |
| Pipe pages past the user's soft limit (`fs.pipe-user-pages-soft`, 64 MiB) | make every new pipe of every serve one page long instead of sixteen, which slows them and stops nothing | counted per user | set the soft limit to none (a root setting) |

**Rows that only show a small fact. Left open.**

| Open today | What a person can learn | Why it is left |
|---|---|---|
| `stat`, `access`, `statfs`, `listxattr`, `getxattr`, `chdir`, and an open with `O_PATH`, on a file that is not opened | that a file exists, and its size, times, mode and attributes | Landlock does not govern metadata; the names under another person's directory cannot be listed |
| `/proc/<pid>`: its listing, its thread ids, its descriptors' numbers | which processes exist, and how many descriptors and threads each has | Landlock does not govern a listing or a stat; the contents are refused |
| Reads of another process's scheduling state: `getpriority`, `sched_getaffinity`, `sched_getscheduler`, `sched_getattr`, `ioprio_get`, `getpgid`, `getsid` | its priority and CPU set | the filter can only compare the target with 0, and shells and thread libraries read these for their own children and threads by number |
| `pidfd_open` on any process | nothing alone: what a pidfd can do is refused above | the serve tracks its own workers with it |
| Putting a descriptor in flight on a UNIX socket (`sendmsg`, `sendmmsg`), which the kernel counts for the whole user and holds against every sender's soft limit | nothing, and it stops nobody: no process of a person's serve needs to pass a descriptor that way any more (they hand them over with `pidfd_getfd`, `rsi_core.fdpull`), and every sender outside a person's serve (the front's fork exchange, the box's own serve, KernelBox's workers) raises its limit to its hard one for the send (`fdpull.room_to_pass`), which no person's process can reach | the calls cannot be refused: Python's asyncio finishes a partial write with `sendmsg`, which is every large KernelBox request, and `sendmmsg` can do nothing `sendmsg` cannot. A refusal of both was tried on 2026-11-11 and dropped, measured under it |
| Pending signals and timers, counted per user | nothing of another person; past the count, other processes' queued real-time signals and new timers fail, which nothing the serve or the front uses | the serve's own threads and tools signal themselves |
| A file's flags through a descriptor (the attribute `ioctl`s) | nothing | they need the file opened, which Landlock governs, and the flags an owner may set on a file it can only read neither stop nor slow its readers |

One thing the refusals cost: any call that names its own process or thread by number and not as 0 gets EPERM, because the filter can tell the caller only by a target of 0. That is a library that pins or schedules its threads by thread id (`pthread_setaffinity_np`, `pthread_setschedparam`, an OpenMP runtime told to bind) and a tool that names its own pid (`renice -p $$`). Nothing the serve runs does this by default: `nvcc`, a split compile with threads and an NVRTC compile were traced and made no refused call, and a real build and edit load ran clean under the filter.

## The namespace view

A person's serve makes itself a view of the filesystem at its start, before its Landlock layers and its
filter (`serve/person_view.py`): a user namespace and a mount namespace in which every mount is read-only
but `/proc` and the person's own home, and the people's directory holds that home alone. It then gives up
every capability it holds there. So the calls of the first owed row fail as a class: on the release's
files and the toolkit's with "read-only file system", and on another person's files with "no such file",
because those files are not in the view at all. What the serve held before it entered the view would still lead to the box's writable mounts, so it lets go of it: it opens its cgroup counters again inside the view, and a test from outside checks that every file a serve and its processes hold is on a mount of the serve's own namespace. Two things are left. One is the person's own lifetime lock, whose mode the front puts back before each use.

The other is a forked process's own program. Every serve is a fork of the front's warm parent and keeps a reference to the file that parent was started from, on the box's own mount, and the kernel will not let a process re-name its program while it maps it. Through that reference a person can change that file's mode, in a loop if they like, though never its content. So that file is one nothing else depends on: the front starts each warm parent from a fresh copy of the interpreter (`kscope-warm-python.<pid>.<n>` beside its own), removes the copy's name as soon as the parent has made its first ctypes callback (at most 10 s after it starts, `zygote.py` `PRIMED_WAIT_S`), and the parent names the release's ordinary interpreter as the program it and every serve start their own programs from. The callback comes first because the interpreter links libffi in, and libffi maps its callbacks' trampolines from the file that holds its own code, which it opens by the name /proc/self/maps gives it: with that name gone it writes them to an unlinked file in `$TMPDIR` (else /tmp) that it keeps open read-write, which the private-fork guard refuses (seen on a workstation, 2026-11-29). So every serve holds that copy read-only too, which gives it nothing its own program's reference does not. The ordinary interpreter is then in no person's reach, the supervisor, the front, the viewer and KernelBox go on starting from it, and a person looping on the mode of the last copy changes a file with no name that is never started again: 40 starts of 40 from fresh copies ran against such a loop.

| Measured on a B200 host, 2026-11-12 | |
|---|---|
| Entering the view, once at a serve's start | 2.7 ms |
| `nvcc` of a small kernel inside the view | the same as outside (0.26 s) |
| The front, outside, opening a waiting child's descriptor through `/proc` | works |
| Landlock, the filter and `rsi_core.fdpull`'s take, inside the view | work |

The AppArmor profile names only those copies, by their name pattern. What it does not widen, each a row of the test, run from inside a person's jail:

| A person's process tries to | With the view | Without it |
|---|---|---|
| make a further user namespace (`unshare` or `clone` with `CLONE_NEWUSER`), or a mount namespace | EPERM, from the filter | EPERM, from the filter |
| start the interpreter again and make a user namespace from it | EPERM: the new process inherits the filter, and the ordinary interpreter has no profile | EPERM |
| create a file under the profile's name pattern, or link or rename one there | EROFS: the directory is read-only in the view | EACCES, from Landlock: it is outside the person's home |
| `chmod` the interpreter the serve starts its programs from, by path or from a program it started | EROFS | allowed (the first owed row) |
| `chmod` or `utime` a release file | EROFS | allowed |
| `chmod`, `utime` or `stat` another person's file | ENOENT | allowed |

A front whose copy cannot build a view says why: the probe at its start runs a fresh copy as a separate process and builds a whole view with it. A later copy that cannot be made or started is said in the log, and only the warm parent it was for starts without one, so only the serves forked from that parent get no view. A front that requires person isolation refuses those serves, and replaces that parent at most once every 10 minutes (`people.WARM_RETRY_S`) so that the next one tries a copy again. A front that does not require it still says "on" in its status meanwhile, because the next parent may have its copy.

A box may refuse it. Ubuntu's AppArmor gives a user namespace no capability unless the program that makes
it has a profile that allows one (`kernel.apparmor_restrict_unprivileged_userns`). The front finds out
once at its start (`person_view.probe`, which runs a fresh interpreter copy as a separate process that builds a whole view): where the answer is no, it prints one WARNING line,
its status says `namespace_view: {"on": false, "why": ...}`, and people's serves start as they did before
the view existed, unless the front requires person isolation (`KSCOPE_REQUIRE_PERSON_ISOLATION=1`, which a
fresh self-host install with a workspace per person sets through install.json). There a missing profile
refuses every person's serve, and the guest serve, with `personal_isolation_unavailable`, until the owner
installs the profile or turns the requirement off (`CUDA Explorer people --isolation off`). On any front the
guest serve starts only inside its view. 

**Why by the table, and not a user per person.** Every row here comes from one fact, that all people's
serves share a Unix user, and a user or a namespace per person would close most of them at once. It would
also need a privileged step at every serve's start and a change of ownership for every person's files.
Closing the rows one by one needs neither: each closing is small, is tested by the row's own line in the
test, and can land alone. The cost is that the table must be complete, which is why it is a test and why
a new kernel call of this kind belongs in it before anything else. The one place where a namespace may
still be the cheapest closing is the first owed row above.

**The route to take if the owed list grows again: a user id per person.** The box's user already has a range of subordinate ids, and with the `uidmap` helper installed each person's serve could run in a user namespace mapped to an id of its own. That would give each person their own kernel counts (descriptors in flight, epoll watches, pipe pages, pending signals) and make `chmod` on anyone else's files fail on ownership, which closes the per-user rows as a class. Its cost is not the helper: every person's files change owner, on a live box with hundreds of people's data to migrate, and every path of the front that touches a person's files (erase, forget, snapshots, rollback, release checks) would have to go through a mapped helper. It was weighed on 2026-11-11 and not taken.

## The guest serve

A self-host install started with `--preview-builds on` lets a visitor who has no account compile one file in its
preview, which only compiles. The people front runs those builds in one serve of its own,
the guest serve (`serve/guests.py`), which it forks from the same warm parent as a person's serve. Its builds run in
two warm workers, one on each guest lane (`@guest0`, `@guest1`), each forked ahead of the build it serves and serving
visitors' builds one at a time for at most an hour (`serve/guest_build.py`). The builds on one worker share its
scratch root and the caches it keeps in RAM, while the two workers stay apart, each in a layer of its own. A visitor
is more of a stranger than an invited person, so the guest serve has every layer of a person's serve, as in the
table above, and these besides:

| What a guest build might do | Refused by |
|---|---|
| Open any new socket, TCP and UDP included, or an `epoll` instance | the guest filter (`guests.syscall_filter`, `SERVE_REFUSED`), stacked on the person's filter. The serve's listener, its control pipe and its NVRTC channel were open before it, and the guest serve has no KernelBox to reach |
| Change a file's mode, by path (`chmod`, `fchmodat`, `fchmodat2`) anywhere in the guest serve's tree, or through a descriptor (`fchmod`) in a guest worker: `chmod 0` on a worker's scratch root would stop every later build there | the guest filter, which refuses the calls by path, since the serve's own atomic writes set a mode through a descriptor; and in a guest worker a filter of its own under which all four do nothing and answer 0 (`BUILD_QUIET`), as the tool sandbox makes a compiler's mode change do nothing, so that a copy that keeps modes (the inline-SASS patch chain's copies of a dump, `shutil.copytree`) still works there |
| Make a directory its owner cannot list, enter or empty (`mkdir`, `mkdirat` with a mode short of `0700`, or a `umask` that takes those bits away), so that no removal reaches what it holds, which would stay in the guests' memory | the guest worker's filter (`BUILD_MODES`, and `BUILD_REFUSED`, which refuses `umask` once the worker has set 077). The umask is 077 for the worker and its tools, and any later mode change does nothing there, so a directory keeps the mode it was made with |
| Leave a process running past its build (`setsid`, a fork in the background, a daemon), which would read and change the later builds on its worker and outlive the worker | the compiler guard (`toolbox --guard`), under which every child of a guest worker runs, our own programs too (`toolbox._guarded`): its filter refuses `setsid`, `setpgid`, `unshare`, `setns` and `CLONE_PARENT`, so nothing leaves the child's process group, a Landlock layer of its own scopes signals and abstract sockets, so nothing in the group can kill the guard and its anchor and stay, and the guard ends that group when the child ends, when the worker process ends (not the thread that started the child), or its anchor does once anything kills the guard. A child still running when its build ends is stopped then, with its group, and the reply retires the worker (`toolbox.stop_guarded`). The exceptions are by design, all of them our own programs under the guard, for the worker's life: the `sass serve` engines and the nvdisasm pipe daemons of inline SASS, which serve every later build on that worker (`guest_build._kept_children`). A child the worker makes by `os.fork` runs under no guard, so each such child makes itself unable to start a process (`rsi_core.speculate.forbid_new_processes`): the quick split's libclang parse (`speculate.json_in_child`), and each compile of the guest serve's NVRTC server, whose children no build could stop |
| Read a guest worker's memory, though in the guest serve it stays dumpable, so that the serve's NVRTC server can take each build's channel from it (`rsi_core.fdpull`, which also sets `PR_SET_PTRACER_ANY`) | Landlock's ptrace scoping: a process may trace, read or take descriptors from only a process in its own domain or one nested in it, so a person's serve and the other worker, whose domains are siblings, are refused. The person filter refuses `ptrace` and `process_vm_readv` too, but not `pidfd_getfd`, which the NVRTC server needs. An unconfined process of the same user, such as the front, could read the worker |
| Leave files in its scratch root for a later build, such as a chain of directories deeper than the open-file limit | each build ends by removing everything in the worker's scratch root, all a build's tools may write (`toolbox.remove_tree`, which holds three descriptors whatever the depth). Should anything stay, the reply asks the serve to retire the worker, and its replacement starts with a fresh root; the serve removes the old one, and a root that still cannot go stays until the serve ends. Inline SASS's dump bundles, which serve later builds, are in no file: the worker keeps each in its RAM as a tar (`patch._GUEST_BUNDLES`), so a build's tools cannot change them |
| Read, list or change the other worker's builds, or the guest serve's own data, or signal the other worker, the NVRTC server or the guest serve | the worker's own Landlock layer (`guests.confine_build`), installed at its start before any thread: reads of the public roots (the scheduler bundle among them), the NVRTC channel's directory, `/proc/self` and its own scratch root, writes of that root alone, and signals and abstract sockets only within the worker's own processes |
| Read the row text that other processes read, which the row reader keeps in the scheduler bundle's `_fastload` (`rowrw-*.jsonl`), or write a scheduler cache another process then reads | where the release baked the guests' scheduler folder (`serve/guest_sched.py`), the guest serve's read roots leave the bundle's `_fastload` out and grant that folder in its place (`guests.GuestServe.read_roots`), read-only both in Landlock and on disk (files 0444, the folder 0555); every fast-load lookup of the guest serve and its workers goes to the folder (`SASS_SCHED_FASTLOAD_DIR`), whose entries all derive from the release's bundle, schemas and code. The guest serve also drops the row readers it inherited from the warm template, whose answers came from that `_fastload` (`resident.forget_row_readers`); the memory they held is freed, not overwritten. A guest's source may include only toolkit headers and its compilers run in the tool sandbox, so no guest-controlled path reached those files before; this is defence in depth |
| Make the guest serve run code by what a build's worker sends it | nothing it sends is unpickled: a guest lane's worker answers in JSON (`guests.WorkerEnd`), read as data (`guests.ServeEnd`, `zygote.wire_recv`), as the front reads a person's serve |
| Leave `SCHED_IDLE`, or lower its nice value of 19, it or anything it starts | `RLIMIT_NICE` (0, 0), set before the serve forks anything (`guests.lower_priority`), and again at every guest worker's start, on every serve (`guest_build.start_worker`) |
| Use more than two CPUs, 2.5 GiB of memory and 256 tasks (2,048 MiB and 64 tasks more for each arch lane, `KSCOPE_GUEST_EXTRA_ARCHES`, two unset), or take CPU time people want | the `guests/` cgroup beside `people/` (`person_cgroups.guest_limits`): `cpu.weight` 1, `cpu.max` two CPUs, and memory taken out of the people's shared cap, which keeps only the arch lanes it can spare (`guest_arches_fitting`), with `memory.oom.group` 0 so a kill takes one process. Without the cpu controller, or with a people's cap under 5 GiB, which could not give up 2.5 GiB and keep as much, there is no `guests/` and no build (`person_cgroups.guests_refusal`); the cap is never raised to make room |
| Read a secret of the front | nothing to read: the warm parent never held one, and the guest serve's start config carries no KernelBox |
| Act as a person, or reach a path other than the build and its two SASS columns | the front: the door signs a visitor in a header of its own (`principal.visitor_of`), which `resolve_actor` never reads, and the front relays only `POST /api/guest_build`, `/api/sass_pane` and `/api/sass_pipes`, to the guest serve alone, which answers no other path but the front's own `POST /api/guest_status` (which arches its builds load, `guests.GuestServe.loading`) |

The owed rows above that a guest build could still use, as any process of the shared Unix user can, are two: the
release manifest's exclusive lock, which a build's worker can take because its layer reads the release tree, and
so delay new people's installs (a turn the front grants would close it, as for people), and pipe pages, which slow
other serves' new pipes and stop nothing. The guest filter closes the other two for guests, local ports (no new
socket) and epoll watches (no epoll instance), and the mode changes of the first row. A stranger reaches these only
through a compiler or a parser that their source has taken over.

Its home is a fresh directory under `/dev/shm`, removed when the serve stops, and a front that stopped uncleanly
leaves one that the next front's start removes (`guests.sweep_homes`). Inside it, each build stops every process it
started and removes everything in its worker's scratch root before it answers, and a worker's root goes once the
serve has retired it (`guest_build.remove_scratch`), so what a build starts or writes lasts no longer than its own
build, or, where something defeats that removal, than its worker; the engines, pipe daemons and dump bundles above
last as long as their worker.
The guest serve refuses to start, with one sentence a visitor reads ("Builds are off in this preview.") and the
reason in the front's log, on a box that cannot give it its namespace view or its own cgroup (`GuestServe.why_off`).
`studio/kernelscope/tests/test_guest_jail_table.py` runs the table above from inside a guest worker, with the rows
of its own, checks that nvcc still compiles there, that nothing such a worker leaves in its root stays, and that a
tool it starts leaves no process behind; `test_native_compiler_guard.py` that nothing under the guard can kill it and
stay, and that a child outlives the thread that started it but not its process; `test_guest_serve.py` scans the guest
serve's memory for every secret of the front.

Two closings are filed and not built. A subordinate user id for the guest serve, where the installer can add one,
would give guests kernel counts of their own. And the NVRTC server takes a client's descriptors by the pid
the client writes, which every build's worker could write as another's, so it should learn the pid from the kernel
with `SCM_CREDENTIALS`.

## KernelBox's GPU workers

A person's kernel runs in a KernelBox worker (`kbox_worker_daemon`), which runs as the same Unix user as every
person's serve and outside any person's jail. Once the worker is ready to serve, it holds a Landlock rule set of
its own (`studio/kernelbox/src/confine.c`). It may open the NVIDIA device nodes, `/dev/null` and `/dev/urandom`,
read beneath `/usr`, `/lib`, `/lib64`, `/etc`, `/proc`, `/sys`, the CUDA toolkit and the folders of the libraries
it has loaded (the release's `bin` and `cuda/lib64`), use its own empty MPS folder, and write into the folder of
a requested coredump or a profile's private NCU lock folder. It opens nothing in any person's workspace, the
front's files or the store, and nothing else in the home folder or `/tmp`. It binds and connects no TCP port,
signals no process outside itself and reaches no abstract socket outside itself. A system call filter lets none of
its threads make a socket or a socket pair, connect, bind, listen or use io_uring, so it reaches no UNIX socket by
its path and sends no UDP packet either; it still accepts its parent's connection and sends and receives on the
sockets it holds. cuda-gdb, which decodes a run's coredump, runs under the same filter, and where that filter does
not install, a storeless KernelBox under `required` starts no cuda-gdb, as it starts no such worker. A storeless
KernelBox under `required`, as a personal-retention box runs, starts no worker without the rule set on every
thread and the filter, which need Landlock version 8 (Linux 7.0 has it), above the version 6 the personal install
itself needs. No setting lowers that: the supervisor gives `KBOX_WORKER_CONFINE=on` or `off`, and the deploy-wide
compute-sanitizer settings (`KBOX_WORKER_SANITIZER` and its two companions, which put every worker but an NCU
profile's or a coredump run's under compute-sanitizer), only to the
KernelBox of an install for its owner alone, and on an install whose people run kernels it leaves them out with a
warning, which `CUDA Explorer status` repeats.

The rule set governs what the worker's code opens and calls, but a kernel on a GPU whose driver has HMM on reads and
writes the worker's host memory directly, rule set or not. So the worker turns HMM off for its own process: it adds
the driver's per-process flag to libcuda's `UVM_INITIALIZE` call (`studio/kernelbox/src/worker/worker_uvm.c`), and
after every context it makes it asks the driver about every `/dev/nvidia-uvm` file it holds, and runs no kernel
unless each initialised one says that a kernel reaches device memory alone. So the driver's HMM on refuses nothing
by itself, and where the flag holds, plain, NCU and compute-sanitizer runs go on. The flag fails with an
`nvidia_uvm` version it knows no flag for or cannot read, on a machine that is not x86-64 (such as a Grace system),
with a driver that refuses the flag, and with a binary that does not export the worker's `ioctl()`. There a worker
refuses a GPU with HMM on with the code `pageable_host_memory` and words that say why, until the host loads
`nvidia_uvm` with `uvm_disable_hmm=1` (a Grace system's ATS has no such setting) or the operator sets
`KBOX_WORKER_PAGEABLE_ACCESS=allow`, except that under a required rule set on a kernel without Landlock version 8 a
run with an NCU profile or a compute-sanitizer is refused with `confinement_unavailable` first. Where the flag
holds, every run on such a kernel gets `confinement_unavailable`. A GPU whose driver does not answer is refused
with `pageable_access_unknown`. KernelBox's server (`mcp/sched.py`) also refuses a person's kernel on a GPU with
HMM on before any worker starts, unless the machine is x86-64 (elsewhere the worker sets no flag), the worker binary
carries the flag's mark, the server has started no worker from a binary without it since it started, and the
operator has not set `KBOX_WORKER_PAGEABLE_ACCESS=allow`. SECURITY.md has the bits by driver version.

A run that asks for an NCU profile or a compute-sanitizer of its own starts the tool through the worker binary's
exec wrapper (`kbox_worker_daemon --confine-exec`), which applies an outer layer of the rule set before the tool
starts, so the tool and the worker it starts hold it from their first instruction. The outer layer grants what
the worker's rule set grants, and also execute beneath the system folders, the CUDA toolkit and the tool's install
folder, the listing of every folder beneath `/dev`, file writes in the run's report or log folder, and a private
run folder, mode 0700, that is the tool's `TMPDIR`, `HOME` and working folder and holds the worker's socket.
For NCU the spawner makes `nvidia/nsight_compute` there for this profile alone. NCU opens that folder's own mode to
everyone, so the run folder's mode is what keeps other Unix users out. Another person's worker runs as the same Unix
user, and its own rule set keeps it from opening, listing or writing anything there. Landlock does not govern
`chmod`, so that worker could still change the run folder's mode and make the profile fail. The wrapper passes
its path to the worker in `KBOX_WORKER_LOCK_DIR`. Both layers check that it lies inside the run folder and open
it without following links. Under `required` either layer refuses the profile if the folder is missing, lies
outside the run folder, requires following a link or cannot be opened with `openat2`.
From version 2026.4 on, NCU's library in the worker opens every folder on the way to its lock, from `/` down. No rule
grants a folder above the run folder. Where one is refused, the worker opens a bare handle to it instead (`O_PATH`,
`studio/kernelbox/src/worker/worker_lockwalk.c`), which Landlock does not govern and which can neither read nor list it.
A server whose `TMPDIR` or `HOME` lies beneath `/dev` gets no outer layer,
so a storeless KernelBox under `required` refuses its profiled and sanitized runs and names the cause.
Where the word is `on`, as on an install for its owner alone, a run without the outer layer goes
on as it would without the wrapper, but with no-new-privileges wherever the kernel refused the layer's last step, for
any reason (past its 16 layers, say), after one line, and the profile reads ncu's own logs in the server's temp
folder (its `TMPDIR` when absolute and present) and in `/tmp` beside the copies of its confined launches.
The outer layer has no system call filter, because each tool's front end and the library it injects into the
worker reach each other over a socket as they start. Whether this is the UNIX socket in the run folder still
needs a check on a real GPU. Once the worker is ready it applies its
own rule set and filter inside the outer layer. It may still make, write and remove files in the private lock
folder. It cannot write the report, rewrite the tool's other files or reach its front end by a new socket.
Landlock does not govern `chmod`, so it can still change the modes of the run folder's entries. Where
the word is `required`, as on a storeless KernelBox, an NCU profile run as root through sudo (`KBOX_NCU_SUDO`) is
refused: its worker binds its socket in `/tmp` and chowns it by path, and it would keep root's powers under any rule
set. Such a host lets the driver allow profiling without root (`NVreg_RestrictProfilingToAdminUsers=0`) instead.
Under `on` or `off`, on an install for its owner alone, a root profile runs without the rule set, as before.

Four things stay open on a storeless KernelBox. Reads beneath the system folders stay allowed. A profiled or
sanitized run's tool may still execute programs beneath the system folders, and holds no system call filter, so it
can make a UDP socket and reach any UNIX socket by its path, the user's session bus among them; a person's host
code in the worker cannot, but it can send the tool anything over their connection. A
host that names its own MPS folder is not proved under the filter, because the driver reaches an MPS server
through a UNIX socket, and a context it makes after the start (a context reset) may need a new one. Until a check
on a real GPU driver, neither is the worker's own empty MPS folder at a context reset after a fault or at a helper
GPU's context. And the server trusts a worker and its exec wrapper to apply the rule set they were told to; it
does not check. Outside a storeless KernelBox, where the word is `on`, a kernel below Landlock version 8 confines
only the worker's own thread and the threads it starts, not those the CUDA driver started before the rule set,
and a root NCU profile runs without the rule set.

## Keeping it whole

A new row belongs in the test first. If the kernel gains a call that takes another process or a
same-user object as its target, add it to the probe: if it is allowed, it goes to the filter or to the
open table with its reason, and the test holds whichever it is. The filter's program is pinned by
`test_personal_isolation_reach.py`, so a change to it is always a deliberate one with a review.
