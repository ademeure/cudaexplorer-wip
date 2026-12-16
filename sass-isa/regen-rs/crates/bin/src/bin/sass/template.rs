//! `sass template`: one warmed engine per schema that forks a confined child for each engine a
//! person needs. A child answers the `sass serve` protocol and shares the template's tables
//! without copying them. The contract with the front, which starts templates and hands children
//! to people's serves, is `sass-isa/docs/ENGINE_TEMPLATE.md`. Read that page first: every number
//! and every order of steps here is a promise made there.
//!
//! Isolation rests on this file, so it stays small and does three things. The template loads a
//! schema from a descriptor, checks its sha256 and confines itself. On `fork` it makes a child
//! whose only descriptors are its two pipes. On its first byte the child confines itself to an
//! allowlist that has no call to open, connect, signal, fork or exec, and only then reads a
//! request.

use super::*;

#[derive(clap::Args, Debug)]
pub(super) struct TemplateArgs {
    /// The descriptor (3 or higher) the schema is read from. The front opened it.
    #[arg(long)]
    schema_fd: i32,
    /// A sha256 the schema's bytes may have, in hex. Repeat it for each accepted schema.
    #[arg(long = "sha256", required = true)]
    sha256: Vec<String>,
    /// Bytes of one request line of a child, before its newline.
    #[arg(long, default_value_t = 1 << 20, value_parser = clap::value_parser!(u64).range(1..=1 << 30))]
    line_cap: u64,
    /// Milliseconds of CPU time a child may spend on one request.
    #[arg(long, default_value_t = 10_000, value_parser = clap::value_parser!(u64).range(1..=3_600_000))]
    deadline_ms: u64,
    /// Milliseconds of CPU time past the deadline at which a request still running ends its
    /// child. A fifth of the deadline when not given.
    #[arg(long, value_parser = clap::value_parser!(u64).range(1..=3_600_000))]
    grace_ms: Option<u64>,
    /// MiB a child may allocate over what it inherits.
    #[arg(long, default_value_t = 256, value_parser = clap::value_parser!(u64).range(1..=1 << 20))]
    growth_mib: u64,
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
pub(super) fn run_template(_: TemplateArgs) -> Result<()> {
    anyhow::bail!("sass template runs on Linux x86-64 only")
}

/// Arm the alarm that bounds one request by CPU time, or disarm it with `None`. After the first
/// duration of this process's CPU time the alarm's handler marks the assembler's budget spent,
/// and the second duration later it ends the process. CPU time and not the clock, so a busy box
/// kills no honest request. Only a template's child calls it: the template installed the handler.
pub(super) fn set_cpu_alarm(deadline_and_grace: Option<(std::time::Duration, std::time::Duration)>) {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        let timeval = |d: std::time::Duration| libc::timeval {
            tv_sec: d.as_secs() as _,
            tv_usec: d.subsec_micros() as _,
        };
        let (after, again) = deadline_and_grace.unwrap_or_default();
        let timer = libc::itimerval {
            it_interval: timeval(again),
            it_value: timeval(after),
        };
        // SAFETY: `timer` outlives the call, and a null old value is allowed.
        unsafe { libc::syscall(libc::SYS_setitimer, libc::ITIMER_PROF as usize, &timer, 0usize) };
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    let _ = deadline_and_grace;
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(super) use linux::run_template;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(super) mod linux {
    use super::*;
    use libc::{c_long, sock_filter};
    use regen_sass::assembler::budget;
    use sha2::{Digest, Sha256};
    use std::fs::File;
    use std::io::Read;
    use std::mem::ManuallyDrop;
    use std::os::fd::FromRawFd;
    use std::time::Duration;

    /// Exit status of a child that could not confine itself. It answers nothing.
    const UNCONFINED_EXIT: i32 = 70;
    /// Exit status of a child whose engine panicked, which is Rust's own status for a panic.
    const PANIC_EXIT: i32 = 101;
    /// Exit status of a child that read a request line over the cap.
    const LONG_LINE_EXIT: i32 = 78;
    /// Exit status of a child whose request was still running a fifth past its CPU deadline.
    const DEADLINE_EXIT: i32 = 79;

    /// The CPU alarm's handler. The first alarm of a request marks the budget spent, which an
    /// assemble answers with an error. A request still running at the next alarm ends the child.
    extern "C" fn on_cpu_alarm(_: libc::c_int) {
        if budget::mark_spent(true) {
            // SAFETY: `_exit` is safe in a signal handler.
            unsafe { libc::_exit(DEADLINE_EXIT) }
        }
    }

    // ---- the seccomp allowlists ----

    /// What one allowed call's arguments must be. Anything else kills the process.
    #[derive(Clone, Copy)]
    pub(crate) enum Args {
        Any,
        /// Argument `.0` is one of `.1`.
        OneOf(u32, &'static [u32]),
        /// For each `(argument, mask, want)`: `argument & mask == want`.
        Masked(&'static [(u32, u32, u32)]),
    }
    pub(crate) type Rule = (c_long, Args);

    /// Private anonymous memory that is not executable: `prot` has no PROT_EXEC, and `flags` is
    /// exactly MAP_PRIVATE and MAP_ANONYMOUS, with or without MAP_NORESERVE and the two
    /// fixed-address flags (mimalloc reserves without commit, and gives memory back by mapping
    /// over its own). So no mapping that grows down like a stack and none of huge-page files:
    /// only memory the data limit counts. A fixed address reaches only the child's own memory.
    const PRIVATE_ANON: Args = Args::Masked(&[
        (2, libc::PROT_EXEC as u32, 0),
        (
            3,
            !((libc::MAP_NORESERVE | libc::MAP_FIXED | libc::MAP_FIXED_NOREPLACE) as u32),
            (libc::MAP_PRIVATE | libc::MAP_ANONYMOUS) as u32,
        ),
    ]);
    /// `prctl`'s option that names a memory mapping. mimalloc calls it after a mapping when its
    /// build's headers have it, so it is allowed for the day a toolchain turns it on.
    const PR_SET_VMA: u32 = 0x5356_4d41;
    /// glibc's allocator moves a large block with `mremap`. The shipped build (static musl with
    /// mimalloc) never calls it, so there a child has no call that can enlarge a mapping the
    /// data limit does not count.
    #[cfg(target_env = "musl")]
    pub(crate) const REMAP: &[Rule] = &[];
    #[cfg(not(target_env = "musl"))]
    pub(crate) const REMAP: &[Rule] = &[(libc::SYS_mremap, Args::OneOf(3, &[0, libc::MREMAP_MAYMOVE as u32]))];

    /// Memory may become readable and writable, never executable.
    const READ_WRITE: Args = Args::Masked(&[(2, !((libc::PROT_READ | libc::PROT_WRITE) as u32), 0)]);
    /// The advice the allocators give: pages to drop, to free lazily, and to back with huge
    /// pages or not. Never the advice that offers pages to the kernel's page merging.
    const ADVICE: Args = Args::OneOf(
        2,
        &[
            libc::MADV_DONTNEED as u32,
            libc::MADV_FREE as u32,
            libc::MADV_HUGEPAGE as u32,
            libc::MADV_NOHUGEPAGE as u32,
        ],
    );
    const CPU_ALARM: Args = Args::OneOf(0, &[libc::ITIMER_PROF as u32]);

    /// A child after its byte: its two pipes, memory, the request alarm and exit. `REMAP` is
    /// installed with it (`child_rules`).
    pub(crate) const CHILD_RULES: &[Rule] = &[
        (libc::SYS_read, Args::OneOf(0, &[0])),
        (libc::SYS_write, Args::OneOf(0, &[1, 2])),
        (libc::SYS_brk, Args::Any),
        (libc::SYS_mmap, PRIVATE_ANON),
        (libc::SYS_munmap, Args::Any),
        (libc::SYS_prctl, Args::OneOf(0, &[PR_SET_VMA])),
        (libc::SYS_mprotect, READ_WRITE),
        (libc::SYS_madvise, ADVICE),
        (libc::SYS_futex, Args::Any),
        (libc::SYS_getrandom, Args::Any),
        (libc::SYS_clock_gettime, Args::Any),
        (libc::SYS_setitimer, CPU_ALARM),
        (libc::SYS_rt_sigprocmask, Args::Any),
        (libc::SYS_sigaltstack, Args::Any),
        (libc::SYS_rt_sigreturn, Args::Any),
        (libc::SYS_exit, Args::Any),
        (libc::SYS_exit_group, Args::Any),
    ];

    /// What the template may do beyond a child, or more widely than one: make, prepare and reap
    /// a child. Its filter is these rules and then the child's, and the first rule for a call
    /// decides, so the template's list holds the child's by construction. A child runs under it
    /// until its own filter. No call here takes a path, a socket or a signal.
    pub(crate) const TEMPLATE_EXTRA: &[Rule] = &[
        (libc::SYS_read, Args::Any),
        (libc::SYS_write, Args::Any),
        // Making a child: its pipes and the fork (musl forks with `fork`, glibc with `clone` and
        // exactly these flags, which share nothing with the parent).
        (libc::SYS_pipe2, Args::Any),
        (libc::SYS_fork, Args::Any),
        (
            libc::SYS_clone,
            Args::OneOf(
                0,
                &[(libc::CLONE_CHILD_SETTID | libc::CLONE_CHILD_CLEARTID | libc::SIGCHLD) as u32],
            ),
        ),
        // What libc does in a fresh child: musl sets its thread id address (and newer ones ask
        // for the thread id), glibc sets its robust list.
        (libc::SYS_set_tid_address, Args::Any),
        (libc::SYS_gettid, Args::Any),
        (libc::SYS_set_robust_list, Args::Any),
        // The child's setup before its own filter, and the template's reaping.
        (libc::SYS_dup2, Args::Any),
        (libc::SYS_close, Args::Any),
        (libc::SYS_close_range, Args::Any),
        (
            libc::SYS_prctl,
            // Only the option is checked. The huge-page option's value is not: it acts on the
            // caller's own memory alone, so the worst a template can do with it is slow its forks.
            Args::OneOf(
                0,
                &[
                    libc::PR_SET_DUMPABLE as u32,
                    libc::PR_SET_NO_NEW_PRIVS as u32,
                    libc::PR_SET_THP_DISABLE as u32,
                    PR_SET_VMA,
                ],
            ),
        ),
        // Its own data limit, and no other limit of any process.
        (
            libc::SYS_prlimit64,
            Args::Masked(&[(0, !0, 0), (1, !0, libc::RLIMIT_DATA as u32)]),
        ),
        // Installing a filter, with no flags, and no other seccomp operation.
        (
            libc::SYS_seccomp,
            Args::Masked(&[(0, !0, libc::SECCOMP_SET_MODE_FILTER as u32), (1, !0, 0)]),
        ),
        (libc::SYS_wait4, Args::Any),
    ];

    pub(crate) fn child_rules() -> Vec<Rule> {
        [CHILD_RULES, REMAP].concat()
    }
    pub(crate) fn template_rules() -> Vec<Rule> {
        [TEMPLATE_EXTRA, CHILD_RULES, REMAP].concat()
    }

    const fn stmt(code: u32, k: u32) -> sock_filter {
        sock_filter { code: code as u16, jt: 0, jf: 0, k }
    }
    fn jump(code: u32, k: u32, jt: usize, jf: usize) -> sock_filter {
        let offset = |n: usize| u8::try_from(n).expect("a seccomp rule too long for one jump");
        sock_filter { code: code as u16, jt: offset(jt), jf: offset(jf), k }
    }
    const LOAD: u32 = libc::BPF_LD | libc::BPF_W | libc::BPF_ABS;
    const JEQ: u32 = libc::BPF_JMP | libc::BPF_JEQ | libc::BPF_K;
    const JGE: u32 = libc::BPF_JMP | libc::BPF_JGE | libc::BPF_K;
    const AND: u32 = libc::BPF_ALU | libc::BPF_AND | libc::BPF_K;
    const RET: u32 = libc::BPF_RET | libc::BPF_K;
    const KILL: sock_filter = stmt(RET, libc::SECCOMP_RET_KILL_PROCESS);
    const ALLOW: sock_filter = stmt(RET, libc::SECCOMP_RET_ALLOW);
    /// Offsets in `seccomp_data`: the call number, the architecture, then six 64-bit arguments
    /// (the low half first on x86-64).
    const NR: u32 = 0;
    const ARCH: u32 = 4;
    const fn arg_lo(i: u32) -> u32 {
        16 + 8 * i
    }
    const AUDIT_ARCH_X86_64: u32 = 0xC000_003E;
    /// Call numbers from here up are the x32 ABI's, which this filter does not describe.
    const X32_SYSCALL_BIT: u32 = 0x4000_0000;

    /// The filter program for an allowlist. A call it does not allow, a call of another
    /// architecture or ABI, and an allowed call with other arguments each kill the process.
    /// Each rule is one block that returns for its own call and falls through, with the call
    /// number still loaded, for any other.
    pub(crate) fn filter(rules: &[Rule]) -> Vec<sock_filter> {
        let mut p = vec![
            stmt(LOAD, ARCH),
            jump(JEQ, AUDIT_ARCH_X86_64, 1, 0),
            KILL,
            stmt(LOAD, NR),
            jump(JGE, X32_SYSCALL_BIT, 0, 1),
            KILL,
        ];
        for (nr, args) in rules {
            let nr = *nr as u32;
            match args {
                Args::Any => p.extend([jump(JEQ, nr, 0, 1), ALLOW]),
                Args::OneOf(arg, values) => {
                    let n = values.len();
                    // The argument's high half must be 0, then its low half one of the values.
                    p.push(jump(JEQ, nr, 0, n + 5));
                    p.push(stmt(LOAD, arg_lo(*arg) + 4));
                    p.push(jump(JEQ, 0, 0, n + 1));
                    p.push(stmt(LOAD, arg_lo(*arg)));
                    for (i, v) in values.iter().enumerate() {
                        p.push(jump(JEQ, *v, n - i, 0));
                    }
                    p.extend([KILL, ALLOW]);
                }
                Args::Masked(conds) => {
                    let k = conds.len();
                    p.push(jump(JEQ, nr, 0, 3 * k + 2));
                    for (j, (arg, mask, want)) in conds.iter().enumerate() {
                        p.push(stmt(LOAD, arg_lo(*arg)));
                        p.push(stmt(AND, *mask));
                        p.push(jump(JEQ, *want, 0, 3 * (k - j) - 2));
                    }
                    p.extend([ALLOW, KILL]);
                }
            }
        }
        p.push(KILL);
        p
    }

    /// Raw system calls, so that what runs between a fork and a filter is exactly what is
    /// written here and not what a libc wraps around it. Each returns -1 on failure. The three
    /// unused arguments are passed as 0, because `prctl` refuses an option whose spare
    /// arguments are not.
    unsafe fn sys3(nr: c_long, a: usize, b: usize, c: usize) -> c_long {
        libc::syscall(nr, a, b, c, 0usize, 0usize, 0usize)
    }

    /// Confine this process, for good, to a filter program. A filter stacks on any earlier
    /// one, so a child's can only narrow the template's. It allocates nothing.
    pub(crate) fn install_program(program: &[sock_filter]) -> std::io::Result<()> {
        let prog = libc::sock_fprog {
            len: program.len() as u16,
            filter: program.as_ptr() as *mut sock_filter,
        };
        // SAFETY: `prog` points at `program`, which outlives both calls.
        unsafe {
            if sys3(libc::SYS_prctl, libc::PR_SET_NO_NEW_PRIVS as usize, 1, 0) != 0
                || sys3(
                    libc::SYS_seccomp,
                    libc::SECCOMP_SET_MODE_FILTER as usize,
                    0,
                    &prog as *const _ as usize,
                ) != 0
            {
                return Err(std::io::Error::last_os_error());
            }
        }
        Ok(())
    }

    // ---- the template ----

    /// A descriptor this process was started with, as a file that is never closed by a drop.
    fn borrowed(fd: i32) -> ManuallyDrop<File> {
        // SAFETY: descriptors 0, 1 and 2 stay open for the life of the process.
        ManuallyDrop::new(unsafe { File::from_raw_fd(fd) })
    }

    pub(crate) fn run_template(a: TemplateArgs) -> Result<()> {
        // Not dumpable, before anything else: no other process of this user can open the command
        // pipe through /proc, during the load or after, and a killed template writes no core.
        // SAFETY: a plain prctl on this process.
        anyhow::ensure!(
            unsafe { sys3(libc::SYS_prctl, libc::PR_SET_DUMPABLE as usize, 0, 0) } == 0,
            "template: could not mark itself not dumpable"
        );
        // The front starts a template with nothing in its environment, so the engine's four
        // settings read from it stay at their defaults for every child.
        if let Some((name, _)) = std::env::vars_os().next() {
            anyhow::bail!("template: the environment must be empty (found {:?})", name);
        }
        anyhow::ensure!(a.schema_fd >= 3, "template: --schema-fd must be 3 or higher");
        for fd in 0..3 {
            // SAFETY: F_GETFD only reads the descriptor's flags.
            anyhow::ensure!(
                unsafe { libc::fcntl(fd, libc::F_GETFD) } != -1,
                "template: descriptor {fd} must be open"
            );
        }
        let mut bytes = Vec::new();
        // SAFETY: the front opened this descriptor for the template, which owns it from here
        // and closes it when the read ends.
        unsafe { File::from_raw_fd(a.schema_fd) }
            .read_to_end(&mut bytes)
            .context("template: read the schema descriptor")?;
        let sha: String = Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect();
        anyhow::ensure!(
            a.sha256.iter().any(|h| h.eq_ignore_ascii_case(&sha)),
            "template: the schema's sha256 {sha} is not on the list, refusing to serve"
        );
        let schema: Value = serde_json::from_slice(&bytes).context("template: parse the schema")?;
        regen_bin::targets::check_schema(&schema)?;
        drop(bytes);
        let variants = schema
            .get("variants")
            .and_then(|x| x.as_object())
            .context("schema has no variants")?;
        let engine = std::fs::read("/proc/self/exe").context("template: read the engine binary")?;
        let engine_sha: String = Sha256::digest(&engine).iter().map(|b| format!("{b:02x}")).collect();
        drop(engine);
        let growth = (a.growth_mib as usize) << 20;
        let mut child = Child {
            asm: Assembler::new(&schema),
            resolver: Resolver::build(&schema),
            variants,
            order: schema.get("_modifier_order"),
            limits: Limits {
                line_cap: a.line_cap as usize,
                cpu_deadline: Some((
                    Duration::from_millis(a.deadline_ms),
                    Duration::from_millis(a.grace_ms.unwrap_or((a.deadline_ms / 5).max(1))),
                )),
                identity: Some((sha.clone(), engine_sha)),
            },
            growth,
            data_limit: 0,
            filter: filter(&child_rules()),
        };

        // A fork copies one thread, and the filter below refuses a new one.
        let threads = std::fs::read_dir("/proc/self/task").map(|d| d.count()).unwrap_or(0);
        anyhow::ensure!(threads == 1, "template: {threads} threads, a fork needs exactly one");
        // The kernel's own bound on a child's memory: the template's data size and the growth.
        let status = std::fs::read_to_string("/proc/self/status").context("template: read its status")?;
        let data_kb: u64 = status
            .lines()
            .find_map(|l| l.strip_prefix("VmData:"))
            .and_then(|v| v.split_whitespace().next()?.parse().ok())
            .context("template: no VmData in its status")?;
        child.data_limit = data_kb * 1024 + growth as u64;
        // SAFETY: plain signal and descriptor calls on this process, with valid arguments.
        unsafe {
            // Whatever the front's own signal settings were: a child that ends stays a zombie
            // until it is reaped by name, and the CPU alarm reaches its handler.
            libc::signal(libc::SIGCHLD, libc::SIG_DFL);
            libc::signal(libc::SIGPROF, on_cpu_alarm as extern "C" fn(libc::c_int) as libc::sighandler_t);
            let mut alarm: libc::sigset_t = std::mem::zeroed();
            libc::sigemptyset(&mut alarm);
            libc::sigaddset(&mut alarm, libc::SIGPROF);
            libc::sigprocmask(libc::SIG_UNBLOCK, &alarm, std::ptr::null_mut());
            // A stack of at most 8 MiB, for the template and every child. A child has no call
            // that raises it, so its stack is not a way round its data limit.
            let stack = libc::rlimit { rlim_cur: 8 << 20, rlim_max: 8 << 20 };
            anyhow::ensure!(
                libc::setrlimit(libc::RLIMIT_STACK, &stack) == 0,
                "template: could not limit its stack"
            );
            // A child sets its data limit itself, which the kernel refuses above the hard limit
            // this process was started with. Refuse now, not once per child.
            let mut data: libc::rlimit = std::mem::zeroed();
            anyhow::ensure!(
                libc::getrlimit(libc::RLIMIT_DATA, &mut data) == 0 && data.rlim_max >= child.data_limit,
                "template: its hard data limit is under the {} bytes a child needs",
                child.data_limit
            );
            // glibc makes its random-number state on the first call, with a mapping the filter
            // refuses. Make that call now.
            let mut warm = 0u8;
            libc::getrandom(&mut warm as *mut u8 as *mut _, 1, 0);
            // Nothing but the two pipes and the log from here on, so a child's pipes get the
            // numbers `fork_child` expects.
            anyhow::ensure!(
                sys3(libc::SYS_close_range, 3, u32::MAX as usize, 0) == 0,
                "template: close_range failed"
            );
        }
        install_program(&filter(&template_rules())).context("template: install the seccomp filter")?;

        let (commands, replies) = (borrowed(0), borrowed(1));
        let (mut commands, mut replies) = (std::io::BufReader::new(&*commands), &*replies);
        writeln!(replies, "ready {sha}")?;
        let mut line = String::new();
        loop {
            line.clear();
            if commands.read_line(&mut line)? == 0 {
                return Ok(());
            }
            let mut words = line.split_ascii_whitespace();
            let reply = match (words.next(), words.next(), words.next()) {
                (Some("fork"), None, _) => match fork_child(&child) {
                    Ok(pid) => format!("pid {pid}"),
                    Err(why) => format!("error {why}"),
                },
                // Only a positive pid: 0 and negative values would wait for any child.
                (Some("reap"), Some(pid), None) if pid.parse::<i32>().is_ok_and(|pid| pid > 0) => {
                    reap(pid.parse().expect("checked above"))
                }
                // The front writes two commands only, so anything else is not the front.
                _ => anyhow::bail!("template: a line that is neither `fork` nor `reap <pid>`, exiting"),
            };
            writeln!(replies, "{reply}")?;
        }
    }

    /// The reply to `reap <pid>`. It never blocks, and it frees a pid only when the front names it.
    fn reap(pid: i32) -> String {
        let mut status = 0;
        // SAFETY: `status` outlives the call.
        match unsafe { libc::waitpid(pid, &mut status, libc::WNOHANG) } {
            0 => format!("alive {pid}"),
            got if got == pid && libc::WIFSIGNALED(status) => {
                format!("reaped {pid} signal {}", libc::WTERMSIG(status))
            }
            got if got == pid => format!("reaped {pid} exit {}", libc::WEXITSTATUS(status)),
            _ => format!("nochild {pid}"),
        }
    }

    /// What a child serves with. It is all built before the first fork and never written after.
    struct Child<'a> {
        asm: Assembler<'a>,
        resolver: Resolver<'a>,
        variants: &'a serde_json::Map<String, Value>,
        order: Option<&'a Value>,
        limits: Limits,
        /// Bytes a child may allocate over what it inherits, counted by the allocator.
        growth: usize,
        /// `RLIMIT_DATA` for a child: the kernel's bound, which a child has no call to raise.
        data_limit: u64,
        /// The child's filter program, built once so that a child allocates nothing to install it.
        filter: Vec<sock_filter>,
    }

    fn pipe() -> Result<[i32; 2], String> {
        let mut ends = [-1; 2];
        // SAFETY: `ends` has room for the two descriptors.
        match unsafe { libc::pipe2(ends.as_mut_ptr(), libc::O_CLOEXEC) } {
            0 => Ok(ends),
            _ => Err(format!("pipe: {}", std::io::Error::last_os_error())),
        }
    }

    /// Fork one child and return its pid once it holds its pipes on 0, 1, 3 and 4 and waits for
    /// its byte. The template keeps no copy of any end.
    fn fork_child(child: &Child) -> Result<i32, String> {
        // The template holds 0, 1 and 2 only, so the pipes are 3 to 8. The child's moves below
        // rely on these numbers.
        let made = pipe().and_then(|a| pipe().and_then(|b| pipe().map(|c| (a, b, c))));
        let close_pipes = || unsafe {
            // SAFETY: the template holds nothing from 3 up but these pipes.
            sys3(libc::SYS_close_range, 3, u32::MAX as usize, 0);
        };
        let (requests, answers, ready) = match made {
            Ok(pipes) if pipes == ([3, 4], [5, 6], [7, 8]) => pipes,
            Ok(pipes) => {
                close_pipes();
                return Err(format!("the pipes are {pipes:?}, not 3 to 8"));
            }
            Err(why) => {
                close_pipes();
                return Err(why);
            }
        };
        // SAFETY: the template has one thread, so the child may run any code.
        let pid = unsafe { libc::fork() };
        if pid == 0 {
            run_child(child, requests, answers, ready);
        }
        let fork_error = std::io::Error::last_os_error();
        // SAFETY: plain descriptor calls on the template's own pipe ends.
        unsafe {
            for fd in [requests[0], requests[1], answers[0], answers[1], ready[1]] {
                libc::close(fd);
            }
            if pid < 0 {
                libc::close(ready[0]);
                return Err(format!("fork: {fork_error}"));
            }
            // One byte when the child's descriptors are in place, then the end of the pipe when
            // the child has closed this pipe too and holds its four descriptors only. The end
            // with no byte before it means the child died.
            let mut byte = 0u8;
            let mut was_ready = false;
            loop {
                match libc::read(ready[0], &mut byte as *mut u8 as *mut _, 1) {
                    1 => was_ready = true,
                    -1 if std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted => {}
                    _ => break,
                }
            }
            libc::close(ready[0]);
            if !was_ready {
                // The front never learned this pid, so nobody else will reap it.
                libc::waitpid(pid, std::ptr::null_mut(), 0);
                return Err("the child ended before it was ready".to_string());
            }
        }
        Ok(pid)
    }

    /// The child's whole life. Before its byte it only arranges descriptors and waits. After
    /// it, it is confined before it reads a request.
    fn run_child(child: &Child, requests: [i32; 2], answers: [i32; 2], ready: [i32; 2]) -> ! {
        // SAFETY: raw calls on this process's own descriptors, each checked.
        unsafe {
            let fail = || -> ! { libc::_exit(UNCONFINED_EXIT) };
            // 0 and 1 were the template's command and reply pipes: the moves close the child's
            // copies of them. 3 and 4 are the ends the opener reaches through /proc.
            for (from, to) in [(requests[0], 0), (answers[1], 1), (requests[1], 3), (answers[0], 4)] {
                if sys3(libc::SYS_dup2, from as usize, to as usize, 0) != to as c_long {
                    fail();
                }
            }
            // No huge pages for this child's own new memory. The template keeps its huge pages,
            // which is what makes the fork fast. Without this the child's first new memory
            // arrives as 2 MiB pages, where the box grants them. A kernel that refuses only costs that memory, so the result is unused.
            sys3(libc::SYS_prctl, libc::PR_SET_THP_DISABLE as usize, 1, 0);
            // Close the log (2) and everything from 5 up but the ready pipe. Become dumpable,
            // which the opener's /proc route needs until the byte. Say ready, and close that pipe.
            if sys3(libc::SYS_close, 2, 0, 0) != 0
                || sys3(libc::SYS_close_range, 5, ready[1] as usize - 1, 0) != 0
                || sys3(libc::SYS_close_range, ready[1] as usize + 1, u32::MAX as usize, 0) != 0
                || sys3(libc::SYS_prctl, libc::PR_SET_DUMPABLE as usize, 1, 0) != 0
                || sys3(libc::SYS_write, ready[1] as usize, b"k".as_ptr() as usize, 1) != 1
                || sys3(libc::SYS_close, ready[1] as usize, 0, 0) != 0
            {
                fail();
            }
            // The byte. The front has joined this process to its person's cgroup by now. The
            // child holds this pipe's other end itself, so the read never sees the pipe's end:
            // a child nobody sends a byte waits until the front kills it.
            let mut byte = 0u8;
            loop {
                match sys3(libc::SYS_read, 0, &mut byte as *mut u8 as usize, 1) {
                    1 => break,
                    -1 if std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted => {}
                    _ => libc::_exit(0),
                }
            }
            // Confinement, complete before the first request is read: only the two pipes, no
            // /proc route to them, the data limit, no new privileges, and the allowlist.
            let data = libc::rlimit64 { rlim_cur: child.data_limit, rlim_max: child.data_limit };
            if sys3(libc::SYS_close_range, 2, u32::MAX as usize, 0) != 0
                || sys3(libc::SYS_prctl, libc::PR_SET_DUMPABLE as usize, 0, 0) != 0
                || libc::syscall(libc::SYS_prlimit64, 0usize, libc::RLIMIT_DATA as usize, &data, 0usize, 0usize, 0usize) != 0
                || install_program(&child.filter).is_err()
            {
                fail();
            }
        }
        alloc_cap::cap_growth(child.growth);
        let mut order = child.order.cloned();
        let (requests, answers) = (borrowed(0), borrowed(1));
        // A panic must not leave this frame: unwinding further would drop the template's tables,
        // and every free would copy a shared page into this child.
        let served = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            serve_loop(
                &mut std::io::BufReader::new(&*requests),
                &mut &*answers,
                &child.asm,
                &child.resolver,
                child.variants,
                &mut order,
                Some(&child.limits),
            )
        }));
        let status = match served {
            Ok(Ok(Ended::Input)) => 0,
            Ok(Ok(Ended::LongLine)) => LONG_LINE_EXIT,
            Ok(Err(_)) => 1,
            Err(_) => PANIC_EXIT,
        };
        // SAFETY: ends this process without running the template's exit handlers.
        unsafe { libc::_exit(status) }
    }
}

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
mod tests {
    use super::linux::*;
    use libc::c_long;

    /// How a forked copy of this process ends after it installs each of `filters` in turn and
    /// then makes one raw call: `Ok(0)` when the call was allowed, `Err(signal)` when it died.
    /// The copy makes raw calls only, so the test harness's other threads do not matter.
    fn ends(filters: &[Vec<Rule>], nr: c_long, args: [usize; 6]) -> Result<i32, i32> {
        let programs: Vec<_> = filters.iter().map(|rules| filter(rules)).collect();
        let mut status = 0;
        // SAFETY: the child runs no code but raw system calls on values built before the fork.
        unsafe {
            let pid = libc::fork();
            assert!(pid >= 0);
            if pid == 0 {
                // Not dumpable, as a real child is: a kill then writes no core.
                libc::syscall(libc::SYS_prctl, libc::PR_SET_DUMPABLE as usize, 0usize, 0usize, 0usize, 0usize);
                for program in &programs {
                    if install_program(program).is_err() {
                        libc::syscall(libc::SYS_exit_group, 99);
                    }
                }
                libc::syscall(nr, args[0], args[1], args[2], args[3], args[4], args[5]);
                libc::syscall(libc::SYS_exit_group, 0);
            }
            assert_eq!(libc::waitpid(pid, &mut status, 0), pid);
        }
        if libc::WIFSIGNALED(status) {
            Err(libc::WTERMSIG(status))
        } else {
            Ok(libc::WEXITSTATUS(status))
        }
    }

    const RW: usize = (libc::PROT_READ | libc::PROT_WRITE) as usize;
    const ANON: usize = (libc::MAP_PRIVATE | libc::MAP_ANONYMOUS) as usize;
    const NO_FD: usize = usize::MAX;
    static SLASH_BYTES: [u8; 2] = *b"/\0";

    /// Calls no engine process may make, the template included: anything that takes a path, a
    /// socket or a signal, starts a program or a thread, or makes memory executable or shared.
    fn never() -> Vec<(&'static str, c_long, [usize; 6])> {
        #[allow(non_snake_case)]
        let SLASH = SLASH_BYTES.as_ptr() as usize;
        let thread = (libc::CLONE_VM | libc::CLONE_THREAD | libc::CLONE_SIGHAND) as usize;
        vec![
            ("open", libc::SYS_open, [SLASH, 0, 0, 0, 0, 0]),
            ("openat", libc::SYS_openat, [libc::AT_FDCWD as usize, SLASH, 0, 0, 0, 0]),
            ("openat2", libc::SYS_openat2, [libc::AT_FDCWD as usize, SLASH, 0, 0, 0, 0]),
            ("creat", libc::SYS_creat, [SLASH, 0, 0, 0, 0, 0]),
            ("unlink", libc::SYS_unlink, [SLASH, 0, 0, 0, 0, 0]),
            ("chdir", libc::SYS_chdir, [SLASH, 0, 0, 0, 0, 0]),
            ("stat", libc::SYS_stat, [SLASH, 0, 0, 0, 0, 0]),
            ("socket", libc::SYS_socket, [libc::AF_UNIX as usize, libc::SOCK_STREAM as usize, 0, 0, 0, 0]),
            ("connect", libc::SYS_connect, [0, 0, 0, 0, 0, 0]),
            ("bind", libc::SYS_bind, [0, 0, 0, 0, 0, 0]),
            ("sendmsg", libc::SYS_sendmsg, [1, 0, 0, 0, 0, 0]),
            ("recvmsg", libc::SYS_recvmsg, [0, 0, 0, 0, 0, 0]),
            ("execve", libc::SYS_execve, [SLASH, 0, 0, 0, 0, 0]),
            ("execveat", libc::SYS_execveat, [0, SLASH, 0, 0, 0, 0]),
            ("kill", libc::SYS_kill, [0, 0, 0, 0, 0, 0]),
            ("tkill", libc::SYS_tkill, [0, 0, 0, 0, 0, 0]),
            ("tgkill", libc::SYS_tgkill, [0, 0, 0, 0, 0, 0]),
            ("rt_sigqueueinfo", libc::SYS_rt_sigqueueinfo, [0, 0, 0, 0, 0, 0]),
            ("pidfd_open", libc::SYS_pidfd_open, [1, 0, 0, 0, 0, 0]),
            ("ptrace", libc::SYS_ptrace, [0, 0, 0, 0, 0, 0]),
            ("process_vm_readv", libc::SYS_process_vm_readv, [1, 0, 0, 0, 0, 0]),
            ("a thread", libc::SYS_clone, [thread, 0, 0, 0, 0, 0]),
            ("clone3", libc::SYS_clone3, [0, 0, 0, 0, 0, 0]),
            ("vfork", libc::SYS_vfork, [0; 6]),
            ("prctl of another option", libc::SYS_prctl, [libc::PR_SET_NAME as usize, SLASH, 0, 0, 0, 0]),
            ("prlimit64 of another process", libc::SYS_prlimit64, [1, libc::RLIMIT_DATA as usize, 0, 0, 0, 0]),
            ("prlimit64 of another limit", libc::SYS_prlimit64, [0, libc::RLIMIT_NOFILE as usize, 0, 0, 0, 0]),
            ("mprotect to executable", libc::SYS_mprotect, [0, 4096, 7, 0, 0, 0]),
            ("madvise for page merging", libc::SYS_madvise, [0, 4096, libc::MADV_MERGEABLE as usize, 0, 0, 0]),
            ("mmap executable", libc::SYS_mmap, [0, 4096, RW | libc::PROT_EXEC as usize, ANON, NO_FD, 0]),
            ("mmap shared", libc::SYS_mmap, [0, 4096, RW, (libc::MAP_SHARED | libc::MAP_ANONYMOUS) as usize, NO_FD, 0]),
            ("mmap of a file", libc::SYS_mmap, [0, 4096, RW, libc::MAP_PRIVATE as usize, 0, 0]),
            ("mmap that grows down", libc::SYS_mmap, [0, 4096, RW, ANON | libc::MAP_GROWSDOWN as usize, NO_FD, 0]),
            ("seccomp of another operation", libc::SYS_seccomp, [libc::SECCOMP_SET_MODE_STRICT as usize, 0, 0, 0, 0, 0]),
            ("seccomp with a flag", libc::SYS_seccomp, [libc::SECCOMP_SET_MODE_FILTER as usize, 1, 0, 0, 0, 0]),
            ("getpid", libc::SYS_getpid, [0; 6]),
            ("mmap of huge pages", libc::SYS_mmap, [0, 4096, RW, ANON | libc::MAP_HUGETLB as usize, NO_FD, 0]),
            ("mremap to a fixed address", libc::SYS_mremap, [0, 4096, 4096, (libc::MREMAP_MAYMOVE | libc::MREMAP_FIXED) as usize, 0, 0]),
            ("memfd_create", libc::SYS_memfd_create, [SLASH, 0, 0, 0, 0, 0]),
            ("io_uring_setup", libc::SYS_io_uring_setup, [1, 0, 0, 0, 0, 0]),
            ("bpf", libc::SYS_bpf, [0, 0, 0, 0, 0, 0]),
            ("setitimer of another clock", libc::SYS_setitimer, [libc::ITIMER_REAL as usize, 0, 0, 0, 0, 0]),
            ("the x32 write", libc::SYS_write + 0x4000_0000, [1, SLASH, 0, 0, 0, 0]),
        ]
    }

    /// Point d: a child that attempts any call outside its allowlist is killed. The child's
    /// filter is installed over the template's, as in a real child.
    #[test]
    fn a_call_outside_the_childs_allowlist_kills_it() {
        let child = &[template_rules(), child_rules()];
        #[allow(non_snake_case)]
        let SLASH = SLASH_BYTES.as_ptr() as usize;
        let mut refused = never();
        // What the template may do and a child, after its byte, may not.
        refused.extend([
            ("fork", libc::SYS_fork, [0; 6]),
            ("clone as fork", libc::SYS_clone, [0x0120_0011, 0, 0, 0, 0, 0]),
            ("pipe2", libc::SYS_pipe2, [0, 0, 0, 0, 0, 0]),
            ("dup2", libc::SYS_dup2, [0, 5, 0, 0, 0, 0]),
            ("close", libc::SYS_close, [0, 0, 0, 0, 0, 0]),
            ("close_range", libc::SYS_close_range, [3, 9, 0, 0, 0, 0]),
            ("wait4", libc::SYS_wait4, [NO_FD, 0, 0, 0, 0, 0]),
            ("prctl dumpable", libc::SYS_prctl, [libc::PR_SET_DUMPABLE as usize, 1, 0, 0, 0, 0]),
            ("prctl huge pages on again", libc::SYS_prctl, [libc::PR_SET_THP_DISABLE as usize, 0, 0, 0, 0, 0]),
            ("seccomp", libc::SYS_seccomp, [0, 0, 0, 0, 0, 0]),
            ("prlimit64 of its data limit", libc::SYS_prlimit64, [0, libc::RLIMIT_DATA as usize, 0, 0, 0, 0]),
            ("read of another descriptor", libc::SYS_read, [3, 0, 0, 0, 0, 0]),
            ("read of its answers", libc::SYS_read, [1, 0, 0, 0, 0, 0]),
            ("read of 0 with high bits", libc::SYS_read, [1 << 32, 0, 0, 0, 0, 0]),
            ("write to its requests", libc::SYS_write, [0, SLASH, 0, 0, 0, 0]),
            ("write to another descriptor", libc::SYS_write, [3, SLASH, 0, 0, 0, 0]),
        ]);
        for (name, nr, args) in refused {
            assert_eq!(ends(child, nr, args), Err(libc::SIGSYS), "{name} did not kill the child");
        }
        // The controls: the calls a child serves with are answered, so the kills above are the
        // filter's verdict on those calls and not on something every probe does.
        let zero = [0u8; 64];
        let buf = zero.as_ptr() as usize;
        for (name, nr, args) in [
            ("read", libc::SYS_read, [0, buf, 0, 0, 0, 0]),
            ("write", libc::SYS_write, [1, buf, 0, 0, 0, 0]),
            ("write to 2", libc::SYS_write, [2, buf, 0, 0, 0, 0]),
            ("brk", libc::SYS_brk, [0; 6]),
            ("mmap", libc::SYS_mmap, [0, 4096, RW, ANON, NO_FD, 0]),
            ("mmap with no reserve", libc::SYS_mmap, [0, 4096, RW, ANON | libc::MAP_NORESERVE as usize, NO_FD, 0]),
            ("mmap at a fixed address", libc::SYS_mmap, [0, 4096, 0, ANON | libc::MAP_FIXED_NOREPLACE as usize, NO_FD, 0]),
            ("prctl naming a mapping", libc::SYS_prctl, [0x5356_4d41, 0, 0, 0, 0, 0]),
            ("munmap", libc::SYS_munmap, [4096, 4096, 0, 0, 0, 0]),
            ("madvise", libc::SYS_madvise, [0, 0, libc::MADV_DONTNEED as usize, 0, 0, 0]),
            ("mprotect", libc::SYS_mprotect, [0, 0, RW, 0, 0, 0]),
            ("getrandom", libc::SYS_getrandom, [buf, 0, 0, 0, 0, 0]),
            ("clock_gettime", libc::SYS_clock_gettime, [0, buf, 0, 0, 0, 0]),
            ("setitimer", libc::SYS_setitimer, [libc::ITIMER_PROF as usize, buf, 0, 0, 0, 0]),
            ("rt_sigprocmask", libc::SYS_rt_sigprocmask, [0, 0, 0, 8, 0, 0]),
            ("sigaltstack", libc::SYS_sigaltstack, [0, 0, 0, 0, 0, 0]),
        ] {
            assert_eq!(ends(child, nr, args), Ok(0), "{name} is on the child's allowlist");
        }
    }

    /// Point a, for the template itself: after its load it cannot open, connect, exec or signal.
    #[test]
    fn a_call_outside_the_templates_allowlist_kills_it() {
        let template = &[template_rules()];
        for (name, nr, args) in never() {
            assert_eq!(ends(template, nr, args), Err(libc::SIGSYS), "{name} did not kill the template");
        }
        let fds = [0i32; 2];
        for (name, nr, args) in [
            ("pipe2", libc::SYS_pipe2, [fds.as_ptr() as usize, libc::O_CLOEXEC as usize, 0, 0, 0, 0]),
            ("fork", libc::SYS_fork, [0; 6]),
            ("wait4", libc::SYS_wait4, [NO_FD, 0, libc::WNOHANG as usize, 0, 0, 0]),
            ("close", libc::SYS_close, [999, 0, 0, 0, 0, 0]),
            ("prctl dumpable", libc::SYS_prctl, [libc::PR_SET_DUMPABLE as usize, 0, 0, 0, 0, 0]),
            ("prctl huge pages off", libc::SYS_prctl, [libc::PR_SET_THP_DISABLE as usize, 1, 0, 0, 0, 0]),
            ("prlimit64 of its data limit", libc::SYS_prlimit64, [0, libc::RLIMIT_DATA as usize, 0, 0, 0, 0]),
        ] {
            assert_eq!(ends(template, nr, args), Ok(0), "{name} is on the template's allowlist");
        }
    }
}
