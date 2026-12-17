"use strict";
// window.KPlanHelp: short help for every key of a launch plan (TOML or Python), shown on hover and
// in completion by planhelp_editor.js and next to the Perf & power controls.
//
// One entry per key, keyed by its dotted path. A path segment the user names (a parameter, a shape,
// a pack group) is `*`, so `args.*.seed` is the seed of any argument's fill. Two families sit beside
// the paths: `fill=<kind>` is one fill (`fill=randn`), with `fill=<kind>.<key>` where a key means
// something particular for that fill, and `tmap.<key>` is a key of a tensor-map binding. Each entry
// has `what` (one or two plain sentences), `values` (with units), `default` and `example` (one
// line of TOML). The table is data with no DOM, and it loads in node
// (tests/test_planhelp_coverage.py holds it to the keys the plan check accepts).
(function () {
  const ENTRIES = {};
  // The sections of the reference page (planref.html), in the order it shows them. Each entry
  // belongs to the section named by the last S() above it; a fill's entries are all in "fills".
  const SECTIONS = [
    { id: "launch", title: "The launch", blurb: "How many blocks and threads, and on which GPU." },
    { id: "args", title: "Arguments and buffers", blurb: "What each kernel parameter is bound to." },
    { id: "defines", title: "Defines", blurb: "Preprocessor defines the plan gives the compile." },
    { id: "binding", title: "An argument's binding", blurb: "The keys of one argument's table, such as x = { fill = \"randn\", n = 4096 }." },
    { id: "fills", title: "Fills", blurb: "The values fill can take, and the keys particular to each." },
    { id: "tmap", title: "Tensor maps", blurb: "The keys of a CUtensorMap parameter's binding." },
    { id: "check", title: "Checking results", blurb: "Reference values or a reference build for the outputs, and how close they must be. Every way to check a kernel is under Checking outputs in help {topic: \"loop\"}." },
    { id: "returns", title: "What a run returns", blurb: "How much of each buffer comes back, what is saved, and what a value trace or a ktime run records." },
    { id: "bench", title: "Timing", blurb: "How a timed run measures the kernel." },
    { id: "shapes", title: "Shapes", blurb: "Named problem sizes." },
    { id: "sweep", title: "Sweeps", blurb: "The points a sweep runs." },
    { id: "task", title: "Tasks", blurb: "A kernel to beat, with its reference check and timing rules." },
    { id: "replay", title: "Replaying a captured launch", blurb: "Running a launch's own parameter bytes again." },
    { id: "program", title: "Program plans", blurb: "A sequence of launches across a project's targets, on shared buffers." },
    { id: "other", title: "Other keys", blurb: "Notes kept with the plan, and keys from KernelBox plans that are ignored or refused." },
  ];
  let SECTION = null;
  const S = (id) => { SECTION = id; };
  // more: { keys: [...] } on a fill, { complete: false } for a key completion should not offer
  // (an alias, a legacy spelling, a key that is accepted and ignored), { section } for an entry
  // kept apart from its section's others.
  function E(id, what, values, dflt, example, more) {
    ENTRIES[id] = Object.assign({ id, what, values, default: dflt, example,
      section: id.startsWith("fill=") ? "fills" : SECTION }, more || {});
  }
  const QUIET = { complete: false };

  // ---- top level: the launch
  S("launch");
  E("grid", "The number of blocks in the launch, per dimension.",
    "an integer, a list of 1 to 3 integers, or a string of 1 to 3 comma-separated dims expressions such as \"n / 256, 1\"; list elements are plain integers, except that dimension x may be \"num_sms\" or \"N*num_sms\"",
    "required", "grid = [16, 1, 1]");
  E("block", "The number of threads per block, per dimension.",
    "an integer, a list of 1 to 3 integers, or a string of 1 to 3 comma-separated dims expressions such as \"tpb\"; list elements are plain integers; at most 1024 threads in all",
    "required", "block = [256, 1, 1]");
  E("smem", "Dynamic shared memory per block, in bytes.",
    "0 to 233472 bytes (the worker's opt-in ceiling, which no GPU reaches), or a dims expression; each GPU's own per-block maximum is lower", "0", "smem = 49152");
  E("shmem", "Another name for smem: dynamic shared memory per block, in bytes.",
    "0 to 233472 bytes (the worker's opt-in ceiling, which no GPU reaches), or a dims expression; each GPU's own per-block maximum is lower", "0", "shmem = 49152", QUIET);
  E("cooperative", "Launches the grid as a cooperative launch, which grid.sync() needs. The whole grid must fit on the GPU at once. A persistent cluster kernel, whose clusters wait on each other, should set it too: a grid with more clusters than the GPU holds at once is then refused by name (cluster_coresidency, naming the most it holds) instead of hanging.",
    "true or false", "false", "cooperative = true");
  E("cluster", "The thread block cluster shape the launch uses.",
    "[x, y, z], integers ≥ 1, at most 16 blocks per cluster", "no cluster", "cluster = [2, 1, 1]");
  E("preferred_cluster", "A larger cluster the GPU tries first and falls back from to the regular cluster when it runs short of room (CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION, sm_100 and newer). run, ktime and the traces carry it; profile refuses a plan with it.",
    "[x, y, z]: x and y multiples of the cluster's, z the cluster's own, dividing the grid, at most 16 blocks", "none", "preferred_cluster = [4, 1, 1]");
  E("cluster_policy", "How the GPU spreads a cluster's blocks over its SMs (CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE). It acts on a launch with a cluster only.",
    "\"default\", \"spread\" or \"load_balancing\"; \"rubin_dsmem_locality\" is refused (Rubin only)", "the driver's default", "cluster_policy = \"spread\"");
  E("portable_cluster_size", "Whether the launch may use a cluster larger than the portable 8 blocks (CU_LAUNCH_ATTRIBUTE_PORTABLE_CLUSTER_SIZE_MODE). It acts on a launch with a cluster only. A cluster above 8 blocks gets the non-portable size anyway, so profile takes \"allow_non_portable\" and refuses \"require_portable\".",
    "\"default\", \"require_portable\" or \"allow_non_portable\"", "the function's own setting", "portable_cluster_size = \"allow_non_portable\"");
  E("l2_window", "An L2 access policy window over one buffer parameter, which every launch of a run carries (CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW). A persisting window keeps lines in the L2 set-aside of l2_persist_bytes. run, ktime and the traces carry it; profile refuses a plan with it.",
    "a table { param, offset?, bytes?, hit_ratio?, hit_prop?, miss_prop? }", "none", "l2_window = { param = \"w\", hit_ratio = 1.0 }");
  E("l2_window.param", "The buffer parameter the window covers.", "a buffer parameter's name", "required", "param = \"w\"");
  E("l2_window.offset", "Where the window starts in the buffer, in bytes.", "0 or more bytes", "0", "offset = 0");
  E("l2_window.bytes", "How many bytes the window covers.", "1 or more bytes, within the buffer and the GPU's maximum window",
    "the rest of the buffer, capped at the GPU's maximum window", "bytes = 33554432");
  E("l2_window.hit_ratio", "The share of the window's lines that get hit_prop; the rest get miss_prop.", "a number from 0 to 1", "1.0", "hit_ratio = 0.6");
  E("l2_window.hit_prop", "The L2 policy of the window's hit lines.", "\"persisting\", \"normal\" or \"streaming\"", "\"persisting\"", "hit_prop = \"persisting\"");
  E("l2_window.miss_prop", "The L2 policy of the window's other lines.", "\"streaming\" or \"normal\" (CUDA takes no persisting misses)", "\"streaming\"", "miss_prop = \"streaming\"");
  E("l2_persist_bytes", "The L2 set-aside for persisting lines during a run (cuCtxSetLimit CU_LIMIT_PERSISTING_L2_CACHE_SIZE). The worker sets it for the run and resets the persisting lines and the limit afterwards. MIG disables the set-aside, and the run then refuses by name.",
    "1 or more bytes, capped at the GPU's maximum set-aside", "none", "l2_persist_bytes = 33554432");
  E("smem_carveout", "How much of the combined L1 and shared-memory pool to prefer as shared memory, on every launch of a run (CU_LAUNCH_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT). smem sizes each block's dynamic shared memory; this sets the split. It is a preference the driver may override, so read the split a launch got with profile (NCU's launch__shared_mem_config_size). run, ktime, the traces and profile carry it.",
    "-1 to 100: a percentage of the GPU's maximum shared memory, rounded up to a size the GPU supports; 0 or \"max_l1\" is the most L1, 100 or \"max_shared\" the most shared memory, and -1 or \"default\" lets the driver choose", "-1 (the driver chooses)", "smem_carveout = 100");
  E("gpu", "Another name for gpu_type: the GPU the plan runs on.", "a GPU catalog label",
    "the serve's default GPU", "gpu = \"B200\"", QUIET);
  E("gpu_type", "The GPU the plan runs on.", "a GPU catalog label such as \"H100\", \"B200\" or \"RTX-PRO-6000\"",
    "the serve's default GPU", "gpu_type = \"B200\"");
  E("allowed_arches", "Restricts the plan to GPUs whose SM architecture is in this list; runs on any other GPU or server refuse immediately without dispatching or offering a rebuild.",
    "a non-empty list of SM architecture names such as [\"sm_100a\", \"sm_103a\"]",
    "not set (any matching GPU)", "allowed_arches = [\"sm_100a\", \"sm_103a\"]");
  E("gpu_count", "How many GPUs the launch uses.", "an integer 1 to 8, or \"auto\"",
    "1 (\"auto\" when multi_gpu = true)", "gpu_count = 2");
  E("multi_gpu", "Allows the launch to use more than one GPU.", "true or false", "not set (one GPU)",
    "multi_gpu = true");
  E("h5_every_gpu", "Saves every input and output buffer as each GPU held it in the run's .h5, as <buffer>_0 to <buffer>_<N-1>, beside GPU 0's datasets (the Plan tab's \"Save every GPU's inputs and outputs in the .h5\"). Inputs are read before the launch and outputs after it; only GPU 0 is still checked and timed.",
    "true or false; needs a fixed gpu_count of 2 to 8", "false (GPU 0 only)", "h5_every_gpu = true");
  E("exec", "Runs the launch on one locality domain's SMs: one die of a B200 or B300, through a green context. The run refuses a result that does not say it ran there. It cannot go with gpu_count or multi_gpu, a cluster runs only where it fits the domain's SMs (exec_side_cluster), and a grid of num_sms needs the GPU's measured per-domain SM count (70 on a B200) or sm_count.",
    "a table with side and, optionally, supplemental, sm_count and coschedule", "not set (the whole GPU)", "exec = { side = 0 }");
  E("exec.side", "The locality domain whose SMs run the launch, or \"any\" for every domain's guaranteed SMs at once (140 on a B200, 70 per die; driver API 13050). A grid of num_sms blocks then fits those SMs, and %smid stays physical.",
    "0, 1 or \"any\"", "required in [exec]", "side = 1");
  E("exec.sm_count", "Runs on only this many of the side's SMs, for a per-side scaling curve. The driver grants it exactly or the run refuses (exec_sm_count_over above the domain's count), and a grid of num_sms sizes to it.",
    "an even count of at least 2", "not set (every SM of the side)", "sm_count = 32");
  E("exec.coschedule", "How many SMs the driver's split keeps together for clusters (its coscheduledSmCount). sm_count must be a multiple of it. Without sm_count the split derives a count that can be smaller than the domain's (64 of 70 for 16), so a grid of num_sms then needs sm_count.",
    "an even count from 2 to 32", "not set (the driver's default, 8 on sm_90 and later)", "coschedule = 8");
  E("exec.supplemental", "Adds the domain's supplemental SMs (76 and 72 on a B200 instead of 70). It needs driver API 13050, and since the count differs per domain and chip, the grid must be written as numbers.",
    "true or false", "false", "supplemental = true");
  E("timeout", "How long one run may take before it is stopped, in seconds.", "a number of seconds",
    "the serve's run timeout", "timeout = 60");
  E("dims", "Named sizes that counts, fills, grid and block can use in expressions.",
    "a table of name = integer or expression, at most 256 names", "none", "dims = { n = 4096 }");
  E("dims.*", "One named size. Expressions elsewhere in the plan can use its name.",
    "an integer, or an expression over other dims", "required", "n = 4096");

  // ---- top level: defines (docs/PLAN_DEFINES.md)
  S("defines");
  E("defines", "C++ preprocessor defines. Each reaches NVCC as one -D, with one value for the whole file, so every plan of the file's kernels must agree on it. A request's own defines, and the ones the page set, go on top name by name.",
    "a table of NAME = an integer, a float, true, false or one identifier; at most 64 names, none starting with __, _ and a capital, CUDA or NV", "none", "defines = { VEC = 4 }");
  E("defines.*", "One C++ define, as NVCC gets it: VEC = 4 is -DVEC=4.",
    "an integer, a float, true, false, or one identifier such as a type name", "required", "VEC = 4");
  E("sass_defines", "Defines that only inline SASS reads, written #NAME in a __sass__ row, where an immediate goes. NVCC never sees them, so each kernel's plan gives its own value with no second compile. A name C++ also reads belongs in defines.",
    "a table of NAME = a number C++ and the assembler read alike (4, -4, 0x10 or 1.5; no leading zero, suffix or + sign); the names follow the rules of defines, and no name is in both tables", "none", "sass_defines = { STRIDE = 2 }");
  E("sass_defines.*", "One SASS define: IADD3 $j, $i, #STRIDE, RZ reads it as the immediate 2.",
    "a number C++ and the assembler read alike, such as 4, -4, 0x10 or 1.5", "required", "STRIDE = 2");

  // ---- top level: arguments and buffers
  S("args");
  E("args", "The kernel's arguments, by parameter name: a fill table, a spec string, an h5 binding or a list for a pointer, and a number for a scalar.",
    "a table keyed by parameter name", "every scalar must be given", "args = { n = 4096 }");
  E("args.*", "The binding of one kernel parameter: its contents if it is a pointer, its value if it is a scalar.",
    "a fill table, \"float32;n=4096\", { h5, dataset }, a list of numbers, a number, or a tensor-map binding",
    "a pointer gets a derived default; a scalar is required", "x = { fill = \"randn\", n = 4096 }");
  E("buffers", "Buffers that no pointer parameter reaches, read only through a tensor map.",
    "a table of name = binding with a dtype", "none", "buffers = { b = { dtype = \"uint8\", fill = \"zero\", n = 4096 } }");
  E("buffers.*", "One buffer that only a tensor map reads. It takes a dtype and a fill, an h5 binding or n.",
    "a spec string such as \"uint8;n=4096\", or a table with dtype", "required",
    "b = { dtype = \"uint8\", fill = \"ue8m0\", n = 4096 }");
  E("outputs", "Names the buffers that are outputs. Every other buffer becomes an input.",
    "a list of buffer names", "outputs follow the signature (a const pointer is an input)", "outputs = [\"out\"]");
  E("inputs", "Binds the input buffers by position, as KernelBox plans do. Prefer args, which binds by name.",
    "a list of bindings in signature order", "none", "inputs = [\"float32;n=4096\"]");
  E("params", "Binds every parameter by position, as KernelBox plans do. Prefer args, which binds by name.",
    "a list with one entry per parameter", "none", "params = [\"in\", \"out\", { scalar = \"i32\", value = 4096 }]");
  E("extra_params", "Binds the unbound scalars by position, as KernelBox plans do. Prefer args.",
    "a list of numbers", "none", "extra_params = [1.0, 4096]");
  E("n", "Binds the scalar parameter named n, as KernelBox plans do.", "an integer or a dims expression",
    "none", "n = 4096");
  E("packs", "Pack groups: several pointers share one u8 buffer at byte offsets the plan states.",
    "a table of group name = { bytes = N }", "none", "packs = { qk = { bytes = 4096 } }");
  E("packs.*", "One pack group, shipped as a single u8 buffer.", "a table with bytes", "required",
    "qk = { bytes = 4096 }");
  E("packs.*.bytes", "The pack group's total size in bytes.", "an integer > 0 bytes or a dims expression",
    "required", "qk = { bytes = 4096 }");
  E("places", "Pins buffers to one memory side of a two-sided GPU (B200, B300).",
    "a table of buffer name = \"side0\", \"side1\", \"any\" or \"stripe\"", "none", "places = { w = \"side0\" }");
  E("places.*", "The memory side this buffer is placed on.",
    "\"side0\", \"side1\", \"any\" (the GPU balances) or \"stripe\" (spread over both)", "none", "w = \"side0\"");
  E("probes", "Output buffers whose values change every launch, such as a timestamp log or a ticket. The timing check skips them and nothing verifies them. A buffer only the first launch writes (weights or a cache the kernel generates once) is a probe too, because the timing check would read it as skipped work and withhold the time. A pointer to const the kernel writes (a counter) can be one, and is then an output.",
    "a list of output buffer names", "none", "probes = [\"stamps\"]");
  E("allow_slow", "Turns the plan check's refusal of fills it finds slow by construction into a warning: a buffer that a CPU takes 2 s or more to draw in its form, at the higher of the rate a job measured and the rate the docs gave, when another form is at least twice as fast (a quantized fill drawn in full or as its tile, or randn, rand or randbytes drawn in full; help {topic: \"speed\"} lists the sizes it refuses from). Without it such a plan is refused with code slow_plan, and with it the same sentences come back as notes and the plan's other checks still run. A program takes it too, and each step's plan carries it. A [task] plan is never refused for this, only warned.",
    "true or false", "false (a slow plan is refused)", "allow_slow = true");

  // ---- top level: checking results
  S("check");
  E("expected", "Reference values for outputs, by output name. Every run compares the whole buffer within atol and rtol.",
    "a table of output name = { h5, dataset } or a list of numbers", "none (the run only says it ran)",
    "expected = { out = { h5 = \"ref.h5\", dataset = \"out\" } }");
  E("expected.*", "The reference for one output buffer.", "{ h5 = \"file\", dataset = \"name\" } or a list of numbers",
    "none", "out = { h5 = \"ref.h5\", dataset = \"out\" }");
  E("expected.*.h5", "The HDF5 file that holds the reference. A bare file name resolves next to the plan.",
    "a path string; {<dim>} and {shape} name the point", "required", "out = { h5 = \"ref.h5\", dataset = \"out\" }");
  E("expected.*.dataset", "The dataset inside the h5 file that holds the reference.",
    "a dataset name; {<dim>} and {shape} name the point", "required", "out = { h5 = \"ref.h5\", dataset = \"out\" }");
  E("expected.*.set_row", "Judge the output as rows of this many elements, each row against the reference's as an " +
    "unordered multiset (a top-k's indices or values; duplicates count): exact, +0 equal to -0, NaN equal to NaN, " +
    "ties as the reference broke them. Judged on the serve over the whole buffer.",
    "an int or a dims expression that divides the buffer's count", "none (element by element within atol and rtol)",
    "idx = { h5 = \"ref.h5\", dataset = \"idx\", set_row = \"k\" }");
  E("atol", "The absolute tolerance an output may differ from its reference by.", "a number ≥ 0", "1e-5",
    "atol = 1e-3");
  E("rtol", "The relative tolerance, a fraction of the reference value.", "a number ≥ 0", "1e-5", "rtol = 1e-3");
  E("tol", "Tolerances per output buffer. A field left out takes the plan's atol or rtol.",
    "a table of output name = { atol, rtol }", "the plan's atol and rtol", "tol = { out = { atol = 1e-2, rtol = 1e-2 } }");
  E("tol.*", "The tolerances of one output buffer.", "{ atol = a, rtol = r }", "the plan's atol and rtol",
    "out = { atol = 1e-2, rtol = 1e-2 }");
  E("tol.*.atol", "This output's absolute tolerance.", "a number ≥ 0", "the plan's atol", "out = { atol = 1e-2 }");
  E("tol.*.rtol", "This output's relative tolerance.", "a number ≥ 0", "the plan's rtol", "out = { rtol = 1e-2 }");
  E("ref", "A saved build, such as an fp64 version or another kernel's, that run with compare: true checks this kernel's outputs against when the run names no ref of its own and runs no SASS patch (patch_id 0 and an inline SASS build count as no patch). A run's own ref wins.",
    "a version id, \"v_\" and 24 hex", "none", "ref = \"v_0123456789abcdef01234567\"");
  E("ref_launch", "The ref's own launch, when it needs another grid, block or shared memory than this plan's. A key left out is this plan's.",
    "{ grid, block, shmem }, each as the top-level key takes it, without num_sms", "this plan's launch",
    "ref_launch = { grid = [64, 1, 1] }");

  // ---- top level: what a run returns
  S("returns");
  E("readback", "How many elements of each buffer the run returns.",
    "an integer for every buffer, or a table of buffer name = integer; 0 returns nothing; dims expressions allowed",
    "the whole buffer, within the run's byte budget", "readback = { out = 1024 }");
  E("readback.*", "How many elements of this buffer the run returns.",
    "an integer ≥ 0 or a dims expression; 0 returns nothing", "the whole buffer", "out = 1024");
  E("saved", "How many leading values of each output the run's .h5 keeps, when this plan needs more than the Saved outputs setting (a lesson that reads whole buffers or diffs two runs). The plan's count may save more than Saved outputs allows, even past the most this server saves, but never more values than the run reads back. It never changes what the run returns or how it is judged.",
    "an integer for every output, or a table of output name = integer; dims expressions allowed",
    "the Saved outputs setting (the first 256 values of each output)", "saved = { y = \"n\" }");
  E("saved.*", "How many leading values of this output the run's .h5 keeps, when that is more than the Saved outputs setting, but never more values than the run reads back.",
    "an integer ≥ 0 or a dims expression", "the Saved outputs setting", "y = 4096");
  E("capture", "Whether the run fetches input buffers too, or outputs only.",
    "\"both\" or \"outputs\" (inputs keep a 16-element glimpse)", "\"both\"", "capture = \"outputs\"");
  E("save_h5", "Saves the run's buffers to an .h5 file.", "true or false", "true", "save_h5 = false");
  E("trace", "Settings for the CUDA value trace.", "a table with warp or warps", "warp 0", "trace = { warp = 0 }");
  E("trace.warp", "The warp the value trace records.", "a warp index ≥ 0, or -1 (or \"all\") for every warp", "0",
    "trace = { warp = -1 }");
  E("trace.warps", "A set of warps the value trace records, in place of warp: some blocks, or the blocks on some SMs, crossed with some warps of each.",
    "text such as \"blocks=0,17,40 in_block=0,3\" or \"smids=0,1 in_block=0 one_block_per_sm=true\", or the same as a table", "none: warp decides",
    "trace = { warps = \"blocks=0,17,40 in_block=0,3\" }");
  E("ktime_compare", "For ktime only: compare just these elements of a buffer against the base run.",
    "a table of buffer name = list of element indices", "every returned element is compared",
    "ktime_compare = { stamps = [4] }");
  E("ktime_compare.*", "The element indices of this buffer that ktime compares.",
    "a non-empty list of distinct indices inside the buffer", "every returned element", "stamps = [4, 5]");

  // ---- top level: timing
  S("bench");
  E("bench", "Times the kernel: true uses the defaults, a table sets each timing option.",
    "true, false, or a table of timing options", "false", "bench = { benchtime = 0.25, warmup = 10 }");
  E("bench.timed", "Whether a plain run is timed. false keeps the table for Perf, Power and other timed runs, and a plain run stays untimed.",
    "true or false", "true, so a table times plain runs", "bench = { timed = false, benchtime = 0.5 }");
  E("benchmark", "Another name for bench.", "true, false, or a table of timing options", "false",
    "benchmark = true", QUIET);
  E("bench.benchtime", "The perf target time: how long the timed launches of one measurement run in total.",
    "more than 0 and at most 1 s (1000 ms)", "0.25 s", "bench = { benchtime = 0.5 }");
  E("bench.warmup", "Untimed launches run before the timed ones.", "0 to 200 launches", "10",
    "bench = { warmup = 20 }");
  E("bench.launches", "Launches chained between one pair of timing events. Every reported time is still per launch.",
    "1 to 1024, or \"auto\" (fits a sample to launch_window_us)", "1", "bench = { launches = \"auto\" }");
  E("bench.launch_window_us", "The time one timed sample should span when launches is \"auto\".",
    "10 to 100000 µs", "200 µs", "bench = { launches = \"auto\", launch_window_us = 500 }");
  E("bench.l2_start", "The L2 cache state each timed launch starts from. Preparing it happens outside the timing.",
    "\"full-clean\", \"full-dirty\", \"warm\" (the kernel ran just before) or \"none\"", "\"full-clean\"",
    "bench = { l2_start = \"warm\" }");
  E("bench.l2_mode", "The older way to choose the L2 preparation. It cannot go with l2_start.",
    "\"memset_read\", \"read\", \"memset\" or \"none\"", "\"memset_read\"", "bench = { l2_mode = \"none\" }");
  E("bench.l2_flush", "Legacy L2 switch: false skips the L2 preparation. Use l2_start instead.", "true or false",
    "true", "bench = { l2_flush = false }", QUIET);
  E("bench.l2_dirty", "Legacy L2 switch: true leaves dirty lines in L2. Use l2_start = \"full-dirty\" instead.",
    "true or false", "false", "bench = { l2_dirty = true }", QUIET);
  E("bench.l2_read_only", "Legacy L2 switch: true prepares L2 with reads only. Use l2_mode = \"read\" instead.",
    "true or false", "false", "bench = { l2_read_only = true }", QUIET);
  E("bench.wall_time", "Adds wall-clock statistics beside the GPU-event times.", "true or false", "false",
    "bench = { wall_time = true }");
  E("bench.power", "Samples board power during the timed launches; \"raw\" also returns every reading.",
    "true, false or \"raw\"", "true (\"raw\" with phased)", "bench = { power = \"raw\" }");
  E("bench.launch_times", "Records the time of every timed launch, for a graph and a CSV download after the run. It costs nothing when off.",
    "true or false", "false", "bench = { launch_times = true }");
  E("bench.verify_last_launch", "Also checks the outputs the last timed launch left, before the check launch, against the first launch's (probes skipped); a difference withholds the time. The check launch alone starts from the start state, while before every timed sample KernelBox puts back the seed of each seeded buffer the first launch wrote and, because a CUDA Explorer run never clears its outputs, leaves zero-filled ones as the launch before left them, so a kernel whose state spans launches is timed on another state. A phased run (Power) reads no launch, so it leaves this out.",
    "true or false", "false", "bench = { verify_last_launch = true }");
  E("bench.readback_last_launch", "Saves the outputs of the last timed launch to the .h5 (and judges them) instead of the first launch's, which a freshly loaded module ran (cold code and TLB). It cannot go with compare (which judges each side's first launch on the GPU) or h5_every_gpu, and a phased run (Power) reads no launch, so it leaves this out.",
    "true or false", "false", "bench = { readback_last_launch = true }");
  E("bench.span", "Times the kernel by its own stamps: from the earliest CTA's entry to the last CTA's exit, read from the %globaltimer stamps each CTA writes into the buffer parameter named here, so the launch's own overhead (1.3 to 2.3 us on a B200) and the event tick are not in it. Each CTA writes one record of four 64-bit words at index 4 * (its linear block index): %globaltimer at entry, %globaltimer at exit (after its last __syncthreads), %smid, and an unused word. The run zeroes the records before every timed sample and reads them after it, outside the timing, and reports bench.span (median_us, cv, the CTAs' entry spread and each CTA's SM in the last sample) beside the event times; bench_pair then also calls the pair on spans (timing.span). The buffer becomes a probe. It needs one launch per sample (launches \"auto\" picks 1), and a phased run (Power) leaves it out.",
    "the name of an unsigned long long* parameter holding 4 words per CTA", "off",
    "bench = { span = \"stamps\" }");
  E("bench.pre", "A pre-phase: another function of the same build, launched before every timed launch (and the check launch) after the L2 preparation and any warm launch, outside the timing, so the kernel is timed from the state it leaves: a warm entry, a prefetch hook, or a component that runs before it in a persistent megakernel. Its parameters must be the kernel's first ones, by name and kind, and it runs on the kernel's arguments, by default on the kernel's grid, block and shared memory (the same CTAs on the same SMs only as far as the hardware schedules them alike). It sets the state the kernel starts from, never its results: the first launch runs without it, and nothing puts back what it writes. It needs one launch per sample (launches \"auto\" picks 1) and a KernelBox server with benchmark.pre_steps, and a phased run (Power) leaves it out.",
    "a function name, or a table { function, grid?, block?, smem? }", "off",
    "bench = { pre = \"warm_entry\" }");
  E("bench.phased", "Phased timing: a settle phase, an idle warm-up, a measured phase cut into intervals, then a cool-down. true uses the server's defaults.",
    "true, or a table of pre_ms, idle_ms, measure_ms, interval_ms and post_ms", "off",
    "bench = { phased = { measure_ms = 2000 } }");
  E("bench.phased.pre_ms", "How long the GPU settles before the idle warm-up, in milliseconds.",
    "whole milliseconds, within the server's range", "the server's default", "bench = { phased = { pre_ms = 1000 } }");
  E("bench.phased.idle_ms", "How long the idle warm-up runs before measuring, in milliseconds. 0 skips it.",
    "whole milliseconds, within the server's range", "the server's default", "bench = { phased = { idle_ms = 1 } }");
  E("bench.phased.measure_ms", "How long the measured phase runs, in milliseconds.",
    "whole milliseconds, within the server's range", "the server's default", "bench = { phased = { measure_ms = 2000 } }");
  E("bench.phased.interval_ms", "The length of each interval the measured phase is cut into, in milliseconds. 0 makes the phase one interval.",
    "whole milliseconds, at most measure_ms, within the server's range", "the server's default",
    "bench = { phased = { interval_ms = 50 } }");
  E("bench.phased.post_ms", "How long the cool-down after the measured phase runs, in milliseconds.",
    "whole milliseconds, within the server's range", "the server's default", "bench = { phased = { post_ms = 200 } }");

  // ---- top level: replaying a captured launch
  S("replay");
  E("param_bytes", "Replays a captured launch's whole parameter buffer, with its addresses pointed at the plan's buffers. A plan has args or param_bytes, never both.",
    "a table with launch, patches and not_pointer_tables", "none", "param_bytes = { launch = \"ab4df300fabb\", patches = [] }");
  E("param_bytes.launch", "The stored launch whose parameter buffer is replayed.",
    "a launch id of this kernel, captured on its current build", "required", "param_bytes = { launch = \"ab4df300fabb\" }");
  E("param_bytes.patches", "The address fields to point at the plan's buffers.",
    "a list of { at, buffer, offset }", "required (may be empty)", "patches = [{ at = 64, buffer = \"a\" }]");
  E("param_bytes.patches.at", "The byte position of the address field in the parameter buffer.",
    "an integer ≥ 0 bytes", "required", "patches = [{ at = 64, buffer = \"a\" }]");
  E("param_bytes.patches.buffer", "The buffer whose address is written at this field.", "a buffer name",
    "required", "patches = [{ at = 64, buffer = \"a\" }]");
  E("param_bytes.patches.offset", "Bytes added to the buffer's address before it is written.",
    "an integer ≥ 0 bytes", "the offset the capture recorded", "patches = [{ at = 64, buffer = \"a\", offset = 256 }]");
  E("param_bytes.not_pointer_tables", "Buffers whose apparent pointer tables you have checked and know are not pointers.",
    "a list of buffer names", "none", "param_bytes = { not_pointer_tables = [\"b\"] }");

  // ---- top level: shapes, sweeps and tasks
  S("shapes");
  E("shapes", "Named problem sizes. Each one overlays dims and may change the launch.",
    "a table of shape name = table of dims and launch keys", "none", "shapes = { small = { n = 1024 } }");
  E("shapes.*", "One named problem size: its dims, and optionally its own grid, block, smem or args.",
    "a table of dim = value plus the shape keys", "none", "small = { n = 1024, target = true }");
  E("shapes.*.*", "A dim's value at this shape.", "an integer or a dims expression", "the value in [dims]",
    "small = { n = 1024 }");
  E("shapes.*.target", "Marks a size that must get faster in a climb or bench task.", "true or false",
    "false (with none marked, every shape counts)", "big = { n = 1048576, target = true }");
  E("shapes.*.check", "Which inputs this shape is checked with: every hidden variant, or the args as written only.",
    "\"all\" or \"args\"", "\"all\"", "huge = { n = 268435456, check = \"args\" }");
  E("shapes.*.note", "A short note about this shape.", "a string", "none", "small = { n = 1024, note = \"decode\" }");
  E("shapes.*.grid", "This shape's grid, in place of the plan's.", "as grid", "the plan's grid",
    "big = { n = 1048576, grid = [4096, 1, 1] }");
  E("shapes.*.block", "This shape's block, in place of the plan's.", "as block", "the plan's block",
    "big = { n = 1048576, block = [512, 1, 1] }");
  E("shapes.*.smem", "This shape's dynamic shared memory, in bytes.", "as smem", "the plan's smem",
    "big = { n = 1048576, smem = 98304 }");
  E("shapes.*.shmem", "Another name for this shape's smem, in bytes.", "as smem", "the plan's smem",
    "big = { shmem = 98304 }", QUIET);
  E("shapes.*.cooperative", "Whether this shape launches cooperatively.", "true or false", "the plan's cooperative",
    "big = { cooperative = true }");
  E("shapes.*.args", "Argument bindings that replace the plan's at this shape, by name.", "a table like args",
    "the plan's args", "big = { args = { x = { fill = \"randn\", n = \"n\" } } }");
  E("shapes.*.expected", "References that replace the plan's at this shape, by output name.", "a table like expected",
    "the plan's expected", "big = { expected = { out = { h5 = \"ref_big.h5\", dataset = \"out\" } } }");
  E("default_shape", "The shape a single run uses.", "a shape name", "the first shape", "default_shape = \"small\"");
  S("sweep");
  E("sweep", "The points the sweep op runs: named shapes, generated products and seeded draws.",
    "a table with points, product, draw and max_points", "every shape", "sweep = { points = [\"small\", \"big\"] }");
  E("sweep.points", "The named shapes the sweep runs, in order. Each entry names a table under [shapes]. The points product and draw generate (such as B2-S264) join after them on their own, so points never names one, and naming one is refused as a point named twice. An entry is never a table of dims, so declare that size as a shape (a [shapes.small] table holding n = 1024) and name it here. The sweep op's own points list picks a subset of every point, generated ones included.", "a list of shape names",
    "every declared shape, then the generated ones", "sweep = { points = [\"small\", \"big\"] }");
  E("sweep.product", "Generates one shape for every combination of the listed dim values.",
    "a table of dim = list of values", "none", "sweep = { product = { B = [1, 2, 8], S = [17, 264] } }");
  E("sweep.product.*", "The values this dim takes in the product.", "a list of integers, 0 or more", "required",
    "product = { B = [1, 2, 8] }");
  E("sweep.draw", "Generates shapes from sizes drawn with a seed written in the plan.",
    "a table with seed, count and dim = { range, count, odd, prime }; each point draws one size for every dim", "none",
    "sweep = { draw = { S = { range = [17, 8191], count = 4 } } }");
  E("sweep.draw.seed", "The seed the sizes are drawn with. The same seed draws the same sizes every time.",
    "an integer or a string", "\"eval\"", "draw = { seed = 7, S = { range = [17, 8191] } }");
  E("sweep.draw.count", "How many points the draw makes. Each point draws one size for every drawn dim.", "an integer 1 to 256",
    "required, unless every drawn dim gives the same count", "draw = { count = 4, S = { range = [17, 8191] } }");
  E("sweep.draw.*", "How one dim's sizes are drawn.", "a table with range, count, odd and prime", "none",
    "S = { range = [17, 8191], count = 4 }");
  E("sweep.draw.*.range", "The smallest and largest size to draw, both included.", "[lo, hi], integers with 1 ≤ lo ≤ hi",
    "required", "S = { range = [17, 8191] }");
  E("sweep.draw.*.count", "The draw's point count, given on a dim instead of on draw. The draw has one count for all its dims, so every dim must end up with the same one, and a dim that leaves it out takes draw.count.",
    "an integer 1 to 256", "draw.count", "S = { range = [17, 8191], count = 4 }");
  E("sweep.draw.*.odd", "Makes every drawn size odd, a size a power-of-two kernel does not special-case.",
    "true or false", "true, or false when prime = true", "S = { range = [17, 8191], odd = false }");
  E("sweep.draw.*.prime", "Makes every drawn size a prime.", "true or false", "false",
    "S = { range = [17, 8191], prime = true }");
  E("sweep.max_points", "The most points the sweep may run. A larger sweep is refused before anything runs.",
    "an integer 1 to 256 points", "64", "sweep = { max_points = 128 }");

  S("task");
  E("task", "Makes the plan a kbox climb and bench task: the kernel to beat, its reference check and its timing rules. A serve runs only its launch.",
    "a table", "none", "task = { name = \"rmsnorm\", arch = \"sm_100a\", entry = \"rmsnorm\" }");
  E("task.name", "The task's name.", "a non-empty string", "required", "task = { name = \"rmsnorm\" }");
  E("task.summary", "One line saying what the task is.", "a string", "\"\"", "task = { summary = \"RMSNorm over rows\" }");
  E("task.arch", "The GPU architecture the task is built for.", "an arch such as \"sm_100a\"", "required",
    "task = { arch = \"sm_100a\" }");
  E("task.entry", "The kernel function the task launches.", "a function name", "required",
    "task = { entry = \"rmsnorm\" }");
  E("task.baseline", "The source file of the kernel to beat, next to the plan.", "a relative file path",
    "\"baseline.cu\"", "task = { baseline = \"baseline.cu\" }");
  E("task.holdout", "Keeps the task out of guides and suite tables.", "true or false", "false",
    "task = { holdout = true }");
  E("task.check", "How a candidate's outputs are checked against the reference.", "a table", "required",
    "check = { reference = \"ref.py:rmsnorm\" }");
  E("task.check.reference", "The Python function that computes the reference outputs.",
    "\"<file>.py:<function>\", a file next to the plan", "required", "reference = \"ref.py:rmsnorm\"");
  E("task.check.inout", "Outputs whose starting bytes the kernel reads, or does not overwrite in full. They are not poisoned.",
    "a list of output names", "[]", "inout = [\"acc\"]");
  E("task.check.fixed", "Inputs every hidden input variant keeps as written.", "a list of input names", "[]",
    "fixed = [\"bias\"]");
  E("task.check.scratch", "Buffers the kernel writes that are never checked.", "a list of buffer names", "[]",
    "scratch = [\"workspace\"]");
  E("task.check.max_bad_frac", "The fraction of an output's elements that may miss the tolerance.",
    "a number from 0 up to 1 (not included), or a table of output name = fraction", "0", "max_bad_frac = 0.001");
  E("task.check.input_variants", "The hidden input distributions a candidate is also checked with.",
    "a list of variant strings such as \"randn*8\", or tables", "[]", "input_variants = [\"randn*8\", \"randn+3\"]");
  E("task.check.input_variants.name", "The variant's name.", "a string other than \"args\"", "its variant string",
    "input_variants = [{ name = \"short\", args = { len = { fill = \"randint\", n = 8, lo = 1, hi = 4 } } }]");
  E("task.check.input_variants.variant", "The variant in climb's grammar, BASE*SCALE+OFFSET, applied to float inputs.",
    "a string such as \"randn*8\"", "none", "input_variants = [{ variant = \"randn*8\", inputs = [\"q\"] }]");
  E("task.check.input_variants.inputs", "The inputs the variant applies to.", "a list of input names",
    "every float input not in fixed", "input_variants = [{ variant = \"randn*8\", inputs = [\"q\", \"k\"] }]");
  E("task.check.input_variants.args", "Inputs rebound with fill tables for this variant.", "a table like args",
    "none", "input_variants = [{ name = \"short\", args = { len = { fill = \"randint\", n = 8, lo = 1, hi = 4 } } }]");
  E("task.check.input_variants.build", "A function in the reference's file that builds this variant's inputs.",
    "a function name", "none", "input_variants = [{ name = \"clustered\", build = \"clustered\" }]");
  E("task.check.variant_tol", "Tolerances for particular input variants.",
    "a table of variant name = { atol, rtol }", "the plan's tolerances", "variant_tol = { \"randn*1000\" = { atol = 2e-3 } }");
  E("task.check.variant_tol.*", "The tolerances of one input variant, named as in input_variants. A field left out keeps the plan's tolerance.",
    "{ atol = a, rtol = r }, each a number or a table of output name = number", "the plan's atol and rtol",
    "variant_tol = { \"randn*8\" = { atol = 0.1 } }");
  E("task.check.variant_tol.*.atol", "This variant's absolute tolerance, for every output or per output name.",
    "a number ≥ 0, or a table of output name = number", "the plan's atol",
    "variant_tol = { \"randn*8\" = { atol = 0.1 } }");
  E("task.check.variant_tol.*.rtol", "This variant's relative tolerance, for every output or per output name.",
    "a number ≥ 0, or a table of output name = number", "the plan's rtol",
    "variant_tol = { \"randn*8\" = { rtol = 0.01 } }");
  E("task.check.variant_tol.*.atol.*", "This variant's absolute tolerance for one output.", "a number ≥ 0",
    "the variant's atol for every output", "variant_tol = { \"randn*8\" = { atol = { out = 0.1 } } }");
  E("task.check.variant_tol.*.rtol.*", "This variant's relative tolerance for one output.", "a number ≥ 0",
    "the variant's rtol for every output", "variant_tol = { \"randn*8\" = { rtol = { out = 0.01 } } }");
  E("task.check.deterministic", "Requires the same output bytes on every launch. false lets float outputs vary, as an atomic reduction does.",
    "true or false", "true", "deterministic = false");
  E("task.check.suspicious_speedup", "The speedup over the baseline that makes the check run again before it is believed.",
    "a number", "5.0", "suspicious_speedup = 10.0");
  E("task.check.allow_device_globals", "Lets the kernels keep writable __device__ state.", "true or false", "false",
    "allow_device_globals = true");
  E("task.check.compare", "How each output is compared with the reference, by output name.",
    /* not a wait: a code example or abbreviated explanation. */ "a table of output name = { kind, ... }", "allclose for every output", "compare = { out = { kind = \"cosine\", min = 0.98 } }");
  E("task.check.compare.*", "How this output is compared.", "a table with kind and that kind's keys",
    "{ kind = \"allclose\" }", "out = { kind = \"cosine\", min = 0.98 }");
  E("task.check.compare.*.kind", "The comparison for this output.", "\"allclose\", \"topk_gather\" or \"cosine\"",
    "\"allclose\"", "out = { kind = \"cosine\", min = 0.98 }");
  E("task.check.compare.*.range", "Compares only the elements at flat offsets from lo up to hi.",
    "[lo, hi], integers or dims expressions", "the whole buffer", "out = { kind = \"allclose\", range = [0, \"n\"] }");
  E("task.check.compare.*.values", "For topk_gather: the output that holds the values the indices pick.",
    "another output's name", "required for topk_gather", "idx = { kind = \"topk_gather\", values = \"vals\", input = \"x\", k = 8 }");
  E("task.check.compare.*.input", "For topk_gather: the input the indices point into.", "an input buffer's name",
    "required for topk_gather", "idx = { kind = \"topk_gather\", values = \"vals\", input = \"x\", k = 8 }");
  E("task.check.compare.*.k", "For topk_gather: the number of indices per row.", "an integer ≥ 1 or a dims expression",
    "required for topk_gather", "idx = { kind = \"topk_gather\", values = \"vals\", input = \"x\", k = \"K\" }");
  E("task.check.compare.*.min", "For cosine: the smallest cosine similarity with the reference that passes.",
    "a number above 0 and at most 1", "required for cosine", "out = { kind = \"cosine\", min = 0.98 }");
  E("task.check.compare.*.norm", "For cosine: bounds the output's size relative to the reference's, which the cosine alone does not see.",
    "[lo, hi], 0 ≤ lo ≤ hi, hi > 0", "no bound", "out = { kind = \"cosine\", min = 0.98, norm = [0.99, 1.01] }");
  E("task.sol", "The work one launch does, for the speed-of-light figures.", "a table", "none",
    "sol = { bytes = \"8 * n\", peak_bw = 8000 }");
  E("task.sol.bytes", "The bytes one launch moves.", "an integer or a dims expression, in bytes", "none",
    "bytes = \"2 * 4 * n\"");
  E("task.sol.flops", "The floating-point operations one launch does.", "an integer or a dims expression", "none",
    "flops = \"2 * M * N * K\"");
  E("task.sol.streamed", "The part of bytes read once from DRAM.", "an integer or a dims expression, in bytes",
    "none", "streamed = \"4 * n\"");
  E("task.sol.resident", "The part of bytes that stays in L2 across launches.", "an integer or a dims expression, in bytes",
    "none", "resident = \"4 * n\"");
  E("task.sol.written", "The part of bytes written.", "an integer or a dims expression, in bytes", "none",
    "written = \"4 * n\"");
  E("task.sol.peak_bw", "The memory bandwidth peak the bytes are measured against.", "a peak name, or a number in GB/s",
    "none", "peak_bw = 8000");
  E("task.sol.peak_flops", "The compute peak the flops are measured against.", "a peak name, or a number in TFLOP/s",
    "none", "peak_flops = 2250");
  E("task.sol.resident_args", "The buffers that stay resident in L2.", "a list of buffer names", "[]",
    "resident_args = [\"w\"]");
  E("task.timing", "How a climb or bench times the candidate against the incumbent.", "a table", "the climb defaults",
    "timing = { rounds = 4, min_gain = 0.01 }");
  E("task.timing.rounds", "How many timed A/B rounds compare two kernels.", "an integer", "4", "rounds = 8");
  E("task.timing.benchtime", "The timed time of each round, in seconds.", "a number of seconds", "0.1 s",
    "benchtime = 0.2");
  E("task.timing.warmup", "Untimed launches before each timed round.", "an integer", "the climb default",
    "warmup = 10");
  E("task.timing.l2_mode", "The L2 preparation before each timed launch. Use one of l2_mode and l2_start.",
    "\"memset_read\", \"read\", \"memset\" or \"none\"", "\"memset_read\"", "l2_mode = \"none\"");
  E("task.timing.l2_start", "The L2 state each timed launch starts from. Use one of l2_start and l2_mode.",
    "\"full-clean\", \"full-dirty\", \"warm\" or \"none\"", "\"full-clean\"", "l2_start = \"warm\"");
  E("task.timing.accept", "Which target shapes must get faster for a candidate to win.",
    "\"all\" or \"any\"", "\"all\"", "accept = \"any\"");
  E("task.timing.eval_timeout_s", "How long one evaluation may run, in seconds.", "a number of seconds",
    "the climb default", "eval_timeout_s = 120");
  E("task.timing.baseline_arm", "Times the baseline in every round beside the incumbent.", "true or false", "true",
    "baseline_arm = false");
  E("task.timing.min_gain", "The smallest speedup that counts as faster, as a fraction.", "a number, 0.01 is 1 %",
    "0.01", "min_gain = 0.02");
  E("task.timing.confirm", "Runs fresh confirm rounds before a faster candidate is kept.", "true or false", "true",
    "confirm = false");
  E("task.timing.dither", "Varies the launch phase between rounds. false times one launch per event pair.",
    "true or false", "true", "dither = false");
  E("task.build", "How the task's kernels are compiled.", "a table with nvcc_flags", "the climb defaults",
    "build = { nvcc_flags = [\"-O3\", \"-lineinfo\"] }");
  E("task.build.nvcc_flags", "Extra flags for NVCC when building the baseline and every candidate.",
    "a list of strings", "[\"-O3\", \"-lineinfo\"]", "nvcc_flags = [\"-O3\", \"-lineinfo\"]");
  E("task.provenance", "Where a ported task came from, and its licence.", "a table of strings", "none",
    "provenance = { repo = \"https://example.org/bench\", license = \"MIT\" }");
  E("task.provenance.repo", "The repository the task came from.", "a string", "none", "repo = \"https://example.org/bench\"");
  E("task.provenance.commit", "The commit the task was taken at.", "a string", "none", "commit = \"4f2a9c1\"");
  E("task.provenance.path", "The path of the original inside its repository.", "a string", "none",
    "path = \"kernels/rmsnorm.cu\"");
  E("task.provenance.license", "The original's licence.", "a string", "none", "license = \"MIT\"");
  E("task.provenance.copyright", "The original's copyright line.", "a string", "none",
    "copyright = \"2025 The Authors\"");

  // ---- top level: keys that are accepted and not used
  S("other");
  const ignored = (k) => E(k, "Accepted from KernelBox plans and ignored: CUDA Explorer runs the kernel it built.",
    "any", "none", k + " = \"\"", QUIET);
  ["kernel", "kernel_source", "triton_kernel"].forEach(ignored);
  const refusedSuite = (k) => E(k, "Not supported in a CUDA Explorer plan, which describes one kernel and one launch; a plan that sets it is refused.",
    "not supported", "none", "# " + k + " is refused", QUIET);
  ["h5_suite", "suite", "kernel_mode", "scratch_ptr"].forEach(refusedSuite);
  E("name", "A name for the plan. CUDA Explorer does not read it.", "a string", "none", "name = \"saxpy\"", QUIET);
  E("description", "A description of the plan, kept with it.", "a string", "none", "description = \"saxpy on 4096 floats\"");
  E("notes", "Notes kept with the plan.", "a string or a list of strings", "none", "notes = \"timed on B200\"");
  E("seed", "Accepted from KernelBox plans and not read. Give each fill its own seed.", "an integer", "none",
    "seed = 1", QUIET);
  E("iters", "Accepted from KernelBox plans and not read. bench sets how timing repeats.", "an integer", "none",
    "iters = 100", QUIET);
  E("warmup", "Accepted from KernelBox plans and not read. Use bench.warmup.", "an integer", "none", "warmup = 10", QUIET);
  E("reference", "Ignored by plans (accepted from KernelBox files and not read). Use expected for output arrays or ref = \"v_…\" for a saved build.",
    "any", "none", "reference = \"ref.h5\"", QUIET);
  E("check", "Ignored by plans (accepted from KernelBox files and not read). Use expected, atol, and rtol.", "any", "none",
    "check = true", QUIET);
  E("compare", "Ignored by plans (accepted from KernelBox files and not read). Pass compare: true on run or use ref_compare.",
    "any", "none", "compare = true", QUIET);

  // ---- program plans (a launch sequence across a project's targets)
  S("program");
  E("steps", "A program plan's launches, in order. Each step runs one target's kernel on the shared buffers.",
    "a list of step tables ([[steps]])", "required in a program plan", "steps = [{ kernel = \"blur::blur3x3\", grid = [256, 256], block = [16, 16], args = { in = { buf = \"img\" } } }]");
  E("steps.kernel", "The kernel this step launches.", "\"<target>::<function>\"", "required",
    "kernel = \"blur::blur3x3\"");
  E("steps.grid", "This step's grid.", "an integer or a list of 1 to 3 integers", "required", "grid = [256, 256]");
  E("steps.block", "This step's block.", "an integer or a list of 1 to 3 integers", "required", "block = [16, 16]");
  E("steps.smem", "This step's dynamic shared memory, in bytes.", "an integer ≥ 0 bytes", "0", "smem = 0");
  E("steps.args", "This step's arguments by parameter name: { buf = \"<buffer>\" } for a pointer, a number for a scalar.",
    "a table keyed by parameter name", "required", "args = { in = { buf = \"img\" }, n = 4096 }");
  E("steps.args.*.buf", "The program buffer this pointer parameter uses.", "a name from [buffers]", "required",
    "args = { in = { buf = \"img\" } }");
  E("versions", "For a program compare: the version each target is compared against.",
    "a table of target name = version id", "each target's pinned reference", "versions = { histo = \"v_0123abcd\" }");
  E("versions.*", "The version this target is compared against.", /* not a wait: a code example or abbreviated explanation. */ "a version id \"v_...\"", "the pinned reference",
    "histo = \"v_0123abcd\"");

  // ---- the keys of an argument's binding (args.<param>, buffers.<name>)
  S("binding");
  E("args.*.fill", "How the buffer's contents are made: the name of a fill.",
    "a fill name such as randn, zero, seq, constant, randint, perm or a quantized fill",
    "required for a pointer in [args]; a [buffers] table with only n is zeroed", "x = { fill = \"randn\", n = 4096 }");
  E("args.*.n", "The buffer's length in elements.", "an integer ≥ 1 or a dims expression such as \"2*n\"",
    "required unless shape gives it", "x = { fill = \"randn\", n = 4096 }");
  E("args.*.count", "Another name for n: the buffer's length in elements.", "an integer ≥ 1 or a dims expression",
    "required unless shape gives it", "x = { fill = \"zero\", count = 4096 }");
  E("args.*.shape", "The buffer's dimensions, outermost first. The length is their product, and the reference sees an array of that shape.",
    "a list of integers or dims expressions", "one dimension of n elements", "w = { fill = \"randn\", shape = [64, 64] }");
  E("args.*.seed", "The seed of a random fill. With seed 0 or 1 the stream is also salted by the argument's position, so two arguments get different bytes. Any other seed salts with 0, so the same seed, fill, keys, type and size give the same bytes wherever the argument sits. An explicit salt replaces the position.",
    "an integer", "1", "x = { fill = \"randn\", n = 4096, seed = 7 }");
  E("args.*.salt", "Sets the number that salts the random stream, in place of the default one.",
    "an integer 0 to 2147483647", "the argument's position for seed 0 or 1, else 0",
    "x = { fill = \"randn\", n = 4096, seed = 7, salt = 3 }");
  E("args.*.value", "The value of a constant fill, or the 32-bit word a bits fill repeats.",
    "a number; an integer for bits", "0", "x = { fill = \"constant\", n = 4096, value = 1.5 }");
  E("args.*.digest", "The recorded digest of the fill's bytes. The run checks the regenerated bytes against it.",
    "\"<algorithm>:<hex>\"", "none (a conversion writes it)", /* not a wait: a code example or abbreviated explanation. */ "x = { fill = \"randn\", n = 4096, digest = \"blake3:<64 hex digits>\" }");
  E("args.*.sha256", "The older spelling of digest: the sha256 of the fill's bytes.", "64 hex characters",
    "none", /* not a wait: a code example or abbreviated explanation. */ "x = { fill = \"randn\", n = 4096, sha256 = \"<64 hex digits>\" }", QUIET);
  E("args.*.fast", "How a random fill is drawn: the fast mix fill, the full draw, or a repeated tile. \"mix\" works on randn, rand and randbytes only. A tile works on randn, randbytes and the quantized fills, never on rand. The AWQ triple takes no fast.",
    "\"mix\", false (the full draw), true (a 64 KiB tile) or a tile size of at least 4096 bytes; on randn, rand and randbytes, true means \"mix\" outside a [task] plan",
    "the mix fill on randn, rand and randbytes (the full draw in a [task] plan); the full draw on a quantized fill",
    "x = { fill = \"randn\", n = 4096, fast = false }");
  E("args.*.wrap", "Makes seq or linspace repeat every N elements.", "an integer ≥ 1 or a dims expression",
    "no repeat", "idx = { fill = \"seq\", n = 4096, wrap = 128 }");
  E("args.*.std", "The standard deviation of the normal draws.", "a finite number > 0",
    "1 for randn; set per format for the quantized fills", "w = { fill = \"randn\", n = 4096, std = 0.02 }");
  E("args.*.mean", "The mean added to randn's draws.", "a finite number", "0",
    "g = { fill = \"randn\", n = 4096, std = 0.1, mean = -0.05 }");
  E("args.*.lo", "The low end of a range: randint's smallest integer, or a quantized fill's lowest scale exponent.",
    "an integer or a dims expression", "required for randint; set per format otherwise",
    "len = { fill = \"randint\", n = 8, lo = 1, hi = 64 }");
  E("args.*.hi", "The high end of a range: randint's largest integer, or a quantized fill's highest scale exponent.",
    "an integer or a dims expression", "required for randint; set per format otherwise",
    "len = { fill = \"randint\", n = 8, lo = 1, hi = 64 }");
  E("args.*.cols", "The row length of a quantized weight, in elements.", "an integer ≥ 1 or a dims expression",
    "required for the *_randn pairs and the AWQ triple", "w = { fill = \"e4m3_randn\", n = 16777216, cols = 4096 }");
  E("args.*.block", "The tile size of a block-scaled e4m3 weight: one scale per block × block tile.",
    "an integer ≥ 1 or a dims expression", "128", "w = { fill = \"e4m3_randn\", n = 16777216, cols = 4096, block = 128 }");
  E("args.*.group", "The number of codes that share one scale along a row of a quantized weight.",
    "an integer ≥ 1 or a dims expression", "per format: 32 for e2m1, 16 for q2 and nvfp4, 128 for e4m3_f32 and AWQ",
    "w = { fill = \"e2m1_randn\", n = 8388608, cols = 4096, group = 32 }");
  E("args.*.pair", "Ties a codes buffer to its scales buffer: two buffers with the same pair, seed and keys describe one weight.",
    "an integer or a dims expression", "the salt: the argument's position for seed 0 or 1, else 0",
    "s = { fill = \"e4m3_randn_scales\", n = 1024, cols = 4096, pair = 1 }");
  E("args.*.signed", "Gives e5m2 bytes a random sign.", "true or false", "false",
    "s = { fill = \"e5m2\", n = 4096, signed = true }");
  E("args.*.frac", "Gives u4_awq_zeros fractional zero points instead of whole numbers. Set it on all three AWQ buffers.",
    "true or false", "false", "z = { fill = \"u4_awq_zeros\", shape = [\"K // 128\", \"N\"], cols = \"N\", frac = true }");
  E("args.*.pool", "perm draws distinct integers from 0 up to pool − 1.", "an integer ≥ 1 or a dims expression",
    "required for perm", "ids = { fill = \"perm\", n = 64, pool = 1024 }");
  E("args.*.total", "The item count offsets splits into n − 1 balanced parts. The last offset equals it.",
    "an integer or a dims expression", "required for offsets", "off = { fill = \"offsets\", n = \"E + 1\", total = \"T * top_k\" }");
  E("args.*.h5", "The HDF5 file the buffer's data comes from. A bare file name resolves next to the plan.",
    "a path string; {<dim>} and {shape} name the point", "none", "x = { h5 = \"data.h5\", dataset = \"x\" }");
  E("args.*.dataset", "The dataset inside the h5 file.", "a dataset name; {<dim>} and {shape} name the point",
    "required with h5", "x = { h5 = \"data.h5\", dataset = \"x\" }");
  E("args.*.pack", "Places this buffer inside a pack group, which ships as one u8 buffer.",
    "a group name declared under [packs]", "none", "q = { pack = \"qk\", offset = 0, fill = \"randn\", n = 512 }");
  E("args.*.offset", "The byte offset of this buffer inside its pack group.", "an integer ≥ 0 bytes",
    "required with pack", "k = { pack = \"qk\", offset = 2048, fill = \"zero\", n = 512 }");
  E("args.*.dtype", "Retypes the buffer: its element type, whatever the pointer's type says.",
    "float32, float16, bfloat16, float64, int32, uint32, int64, uint64, int16, uint16, int8, uint8 or bool",
    "the pointer's type (required in [buffers])", "x = { fill = \"randn\", n = 4096, dtype = \"float16\" }");
  E("args.*.buffer", "The buffer a page_side table describes.", "the name of another buffer parameter",
    "required for page_side", "t = { fill = \"page_side\", buffer = \"w\" }");
  E("args.*.gpu_id", "Binds a 32-bit or 64-bit integer scalar to the ordinal of the GPU that runs this copy of the launch, 0 on the first. Without gpu_count it makes the launch use every available GPU, up to 8.",
    "true, as the binding's only key", "none (a scalar takes a number)", "gpu = { gpu_id = true }");
  E("args.*.num_gpu", "Binds a 32-bit or 64-bit integer scalar to the number of GPUs the launch runs on. Without gpu_count it makes the launch use every available GPU, up to 8.",
    "true, as the binding's only key", "none (a scalar takes a number)", "total = { num_gpu = true }");
  E("steps.args.*", "The binding of one parameter in this step.", "{ buf = \"<buffer>\" } or a number", "required",
    "in = { buf = \"img\" }", { section: "program" });

  // per-fill meanings that differ from the shared key above
  E("fill=randint.lo", "randint's smallest integer, included.", "an integer or a dims expression", "required",
    "len = { fill = \"randint\", n = 8, lo = 1, hi = 64 }");
  E("fill=randint.hi", "randint's largest integer, included.", "an integer or a dims expression", "required",
    "len = { fill = \"randint\", n = 8, lo = 1, hi = 64 }");
  E("fill=perm.group", "How many distinct integers each draw holds; n must be a multiple of it.",
    "an integer from 1 to pool, or a dims expression", "pool", "ids = { fill = \"perm\", n = 64, pool = 1024, group = 8 }");
  E("fill=randn.std", "The standard deviation of randn's normal draws. Float buffers only.", "a finite number > 0",
    "1", "w = { fill = \"randn\", n = 4096, std = 0.02 }");

  // ---- the keys of a tensor-map binding (a CUtensorMap parameter)
  S("tmap");
  E("tmap.tensor_map", "Makes this parameter a tensor map over the named buffer. The GPU worker encodes the descriptor at launch.",
    "a [buffers] name or a pointer parameter's name", "required", "b_tmap = { tensor_map = \"b\", dtype = \"uint8\", global_dim = [128, 7168], box_dim = [128, 128] }");
  E("tmap.dtype", "The element type the map reads.", "\"uint8\", \"float16\", \"bfloat16\", \"float32\" or \"float64\"",
    "required", "b_tmap = { tensor_map = \"b\", dtype = \"bfloat16\" }");
  E("tmap.global_dim", "The tensor's size per dimension, in elements, innermost first.",
    "a list of 1 to 5 integers or dims expressions", "required", "b_tmap = { tensor_map = \"b\", global_dim = [128, 7168, 64] }");
  E("tmap.global_strides", "The bytes between consecutive indices of each dimension after the first, innermost first.",
    "a list of rank − 1 integers, each a multiple of 16 bytes", "packed", "b_tmap = { tensor_map = \"b\", global_strides = [8192, 128] }");
  E("tmap.box_dim", "The tile one TMA copy moves, per dimension, innermost first.", "a list of integers 1 to 256",
    "required", "b_tmap = { tensor_map = \"b\", box_dim = [128, 128, 1] }");
  E("tmap.element_strides", "The step between elements a copy takes, per dimension.", "a list of integers 1 to 8",
    "all 1", "b_tmap = { tensor_map = \"b\", element_strides = [1, 1, 1] }");
  E("tmap.interleave", "The map's interleave layout.", "\"none\" only", "\"none\"",
    "b_tmap = { tensor_map = \"b\", interleave = \"none\" }");
  E("tmap.swizzle", "The shared memory swizzle pattern of each copy.", "\"none\", \"32b\", \"64b\" or \"128b\"",
    "\"none\"", "b_tmap = { tensor_map = \"b\", swizzle = \"128b\" }");
  E("tmap.l2_promotion", "How far L2 promotes each access.", "\"none\", \"64b\", \"128b\" or \"256b\"", "\"none\"",
    "b_tmap = { tensor_map = \"b\", l2_promotion = \"128b\" }");
  E("tmap.oob_fill", "What a copy reads outside the tensor's bounds.", "\"none\" (zeros) or \"nan_request_zero_fma\" (float types only)",
    "\"none\"", "b_tmap = { tensor_map = \"b\", oob_fill = \"nan_request_zero_fma\" }");
  E("tmap.offset", "The bytes from the buffer's start to the tensor's first element.", "an integer ≥ 0, a multiple of 16 bytes",
    "0", "b_tmap = { tensor_map = \"b\", offset = 4096 }");

  // ---- the fills (the value of `fill`)
  S("fills");
  const SEEDED = ["seed", "salt"];
  // The keys each quantized format's generator reads (kerneltools seed_patterns.quant_params refuses
  // the others by name); tests/test_planhelp_coverage.py probes the generator to hold these lists.
  const QKEYS = {
    e4m3: ["std", "lo", "hi", "cols", "block", "pair"],
    e2m1: ["std", "lo", "hi", "cols", "group", "pair"],
    rowgroup: ["std", "cols", "group", "pair"],
    awq: ["std", "cols", "group", "pair", "frac"],
    uniform: [], ue8m0: ["lo", "hi"], e5m2: ["lo", "hi", "signed"],
  };
  const F = (kind, what, values, example, keys) =>
    E("fill=" + kind, what, values, "none", example, { keys });
  F("zero", "Zeros. The worker makes them, so nothing is uploaded.", "any element type",
    "out = { fill = \"zero\", n = 4096 }", []);
  F("zeros", "Zeros, the same as zero.", "any element type", "out = { fill = \"zeros\", n = 4096 }", []);
  F("ones", "Ones, built on the serve and shipped as data.", "any element type", "x = { fill = \"ones\", n = 4096 }", []);
  F("const", "Every element is value.", "any element type", "x = { fill = \"const\", n = 4096, value = 2 }", ["value"]);
  F("constant", "Every element is value, the same as const.", "any element type",
    "x = { fill = \"constant\", n = 4096, value = 2 }", ["value"]);
  F("bits", "The 32-bit word value repeated over the buffer's bytes, little-endian.", "any element type",
    "x = { fill = \"bits\", n = 4096, value = 1065353216 }", ["value"]);
  F("seq", "The element's index: 0, 1, 2 and on.", "any element type", "idx = { fill = \"seq\", n = 4096 }", ["wrap"]);
  F("linspace", "Evenly spaced floats from 0 to 1 (an integer buffer gets the index).", "any element type",
    "x = { fill = \"linspace\", n = 4096 }", ["wrap"]);
  F("lis", "A short repeating pattern: floats from 0.5 to 6.5 in steps of 0.5, integers the index plus salt.",
    "any element type", "x = { fill = \"lis\", n = 4096 }", ["salt"]);
  F("rand", "Uniform random floats from 0 up to 1, built on the serve.", "float buffers only",
    "x = { fill = \"rand\", n = 4096, seed = 3 }", SEEDED.concat(["fast"]));
  E("fill=rand.fast", "How rand is drawn: the mix fill or the full draw. rand never takes a tile.",
    "\"mix\" or false (the full draw); true means \"mix\" outside a [task] plan and is refused in one",
    "the mix fill (the full draw in a [task] plan)", "x = { fill = \"rand\", n = 4096, fast = \"mix\" }");
  F("randn", "Normal random floats, std × z + mean. The worker regenerates them, so nothing is uploaded.",
    "float buffers (an integer buffer truncates)", "x = { fill = \"randn\", n = 4096, seed = 1 }",
    SEEDED.concat(["std", "mean", "fast"]));
  F("randbytes", "Full-range random bytes.", "u8 buffers only", "b = { fill = \"randbytes\", n = 4096 }",
    SEEDED.concat(["fast"]));
  F("randint", "Uniform random integers from lo to hi, both included.",
    "integer buffers, or a float buffer that holds every integer in the range exactly",
    "len = { fill = \"randint\", n = 8, lo = 1, hi = 64 }", SEEDED.concat(["lo", "hi"]));
  F("perm", "Distinct random integers from 0 up to pool − 1, group of them per draw.", "integer buffers only",
    "ids = { fill = \"perm\", n = 64, pool = 1024 }", SEEDED.concat(["pool", "group"]));
  F("offsets", "Balanced segment offsets: n − 1 parts of total, and the last offset is total. No randomness.",
    "integer buffers only", "off = { fill = \"offsets\", n = 9, total = 4096 }", ["total"]);
  const Q = (kind, fmt, what, values, example) => {
    const awq = fmt === "awq";
    F(kind, what, values, example, SEEDED.concat(QKEYS[fmt], awq ? [] : ["fast"]));
    if (!awq) E("fill=" + kind + ".fast", "How this quantized fill is drawn: the full draw, or one tile repeated over the buffer. \"mix\" is refused here.",
      "false (the full draw), true (a 64 KiB tile) or a tile size of at least 4096 bytes", "the full draw",
      example.replace(/ \}$/, ", fast = 65536 }"));
  };
  Q("e4m3_randn", "e4m3", "Random fp8 e4m3 weight codes from a normal sample, scaled per block × block tile. Pair it with e4m3_randn_scales.",
    "u8 buffers; needs cols", "w = { fill = \"e4m3_randn\", n = 16777216, cols = 4096, pair = 1 }");
  Q("e4m3_randn_scales", "e4m3", "The ue8m0 scale of each tile of an e4m3_randn weight. Give it the same keys as the codes.",
    "u8 buffers; needs cols", "s = { fill = \"e4m3_randn_scales\", n = 1024, cols = 4096, pair = 1 }");
  Q("e4m3_uniform", "uniform", "Random fp8 e4m3 codes, uniform over the 254 finite codes.", "u8 buffers",
    "w = { fill = \"e4m3_uniform\", n = 4096 }");
  Q("e2m1_randn", "e2m1", "Random fp4 e2m1 weight codes, two per byte with the low nibble first, scaled per group of a row.",
    "u8 buffers; needs cols", "w = { fill = \"e2m1_randn\", n = 8388608, cols = 4096, pair = 1 }");
  Q("e2m1_randn_scales", "e2m1", "One ue8m0 scale per group of an e2m1_randn row. Give it the same keys as the codes.",
    "u8 buffers; needs cols", "s = { fill = \"e2m1_randn_scales\", n = 524288, cols = 4096, pair = 1 }");
  Q("e2m1_uniform", "uniform", "Random bytes, each a valid pair of e2m1 codes.", "u8 buffers",
    "w = { fill = \"e2m1_uniform\", n = 4096 }");
  Q("q2_randn", "rowgroup", "Random 2-bit Q2 weight codes, four per byte, from a normal sample per group.",
    "u8 buffers; needs cols", "w = { fill = \"q2_randn\", n = 4194304, cols = 4096, pair = 1 }");
  Q("q2_randn_scales", "rowgroup", "The two e5m2 scale bytes of each Q2 group. Give it the same keys as the codes.",
    "u8 buffers; needs cols", "s = { fill = \"q2_randn_scales\", n = 2097152, cols = 4096, pair = 1 }");
  Q("q2_uniform", "uniform", "Random bytes, each four valid Q2 codes.", "u8 buffers", "w = { fill = \"q2_uniform\", n = 4096 }");
  Q("ue8m0", "ue8m0", "Random ue8m0 scale exponents, uniform from lo to hi.", "u8 buffers; lo and hi from 1 to 254",
    "s = { fill = \"ue8m0\", n = 4096, lo = 120, hi = 127 }");
  Q("e5m2", "e5m2", "Random finite fp8 e5m2 bytes with exponents from lo to hi and a random mantissa.",
    "u8 buffers; lo and hi from 0 to 30", "s = { fill = \"e5m2\", n = 4096, lo = 10, hi = 20 }");
  Q("nvfp4_randn", "rowgroup", "NVFP4 weight codes: e2m1 nibbles, low nibble first, with one scale per 16 codes of a row.",
    "u8 buffers; needs cols", "w = { fill = \"nvfp4_randn\", n = 8388608, cols = 4096, pair = 1 }");
  Q("nvfp4_randn_scales", "rowgroup", "The e4m3 scale byte of each 16-code group of an nvfp4_randn weight. Give it the same keys as the codes.",
    "u8 buffers; needs cols", "s = { fill = \"nvfp4_randn_scales\", n = 1048576, cols = 4096, pair = 1 }");
  Q("e4m3_f32_randn", "rowgroup", "fp8 e4m3 weight codes with one f32 scale per group of a row.", "u8 buffers; needs cols",
    "w = { fill = \"e4m3_f32_randn\", n = 16777216, cols = 4096, pair = 1 }");
  Q("e4m3_f32_randn_scales", "rowgroup", "The f32 scale of each group of an e4m3_f32_randn weight. Give it the same keys as the codes.",
    "f32 buffers; needs cols", "s = { fill = \"e4m3_f32_randn_scales\", n = 131072, cols = 4096, pair = 1 }");
  Q("u4_awq", "awq", "AWQ int4 weight codes of W[K, N], two per byte along K. It is one of a triple with u4_awq_scales and u4_awq_zeros.",
    "u8 buffers; needs cols (= N)", "w_q = { fill = \"u4_awq\", shape = [\"K // 2\", \"N\"], cols = \"N\", group = 128, pair = 1 }");
  Q("u4_awq_scales", "awq", "The bf16 scale of each group of K rows and each column of an AWQ weight.",
    "bf16 buffers; needs cols (= N)", "scales = { fill = \"u4_awq_scales\", shape = [\"K // 128\", \"N\"], cols = \"N\", group = 128, pair = 1 }");
  Q("u4_awq_zeros", "awq", "The bf16 zero point of each group of K rows and each column of an AWQ weight. With frac = true it is fractional.",
    "bf16 buffers; needs cols (= N)", "zeros = { fill = \"u4_awq_zeros\", shape = [\"K // 128\", \"N\"], cols = \"N\", group = 128, pair = 1 }");
  F("sm_side", "The map from SM to memory side, measured on the GPU that runs the kernel: one byte per SM, side in the top bit and rank below.",
    "u8 buffers, always 256 bytes", "sm_side = { fill = \"sm_side\" }", []);
  F("page_side", "The memory side of each 2 MiB page of another buffer, measured at launch. Use it with side_hash to find any address's side.",
    "u8 buffers; the length comes from buffer", "t = { fill = \"page_side\", buffer = \"w\" }", ["buffer"]);
  F("side_hash", "The address mask that, with page_side, gives the side of any address: one u32.",
    "u32 buffers, one element", "h = { fill = \"side_hash\" }", []);

  // ---- fixed choices: the values completion offers for a key, each with one line. A key whose values
  // are "true or false" gets both. tests/test_planhelp_coverage.py holds each list to what the check takes.
  const C = (ids, choices) => [].concat(ids).forEach((id) => { ENTRIES[id].choices = choices; });
  const q = (v) => "\"" + v + "\"";
  C("args.*.dtype", [
    [q("float32"), "32-bit float"], [q("float16"), "16-bit float (half)"],
    [q("bfloat16"), "bfloat16: 16 bits with float32's range"], [q("float64"), "64-bit float"],
    [q("int32"), "32-bit signed integer"], [q("uint32"), "32-bit unsigned integer"],
    [q("int64"), "64-bit signed integer"], [q("uint64"), "64-bit unsigned integer"],
    [q("int16"), "16-bit signed integer"], [q("uint16"), "16-bit unsigned integer"],
    [q("int8"), "8-bit signed integer"], [q("uint8"), "8-bit unsigned integer, one byte"],
    [q("bool"), "one byte per element, 0 or 1"]]);
  C("tmap.dtype", [
    [q("uint8"), "8-bit unsigned integer, one byte"], [q("float16"), "16-bit float (half)"],
    [q("bfloat16"), "bfloat16: 16 bits with float32's range"], [q("float32"), "32-bit float"],
    [q("float64"), "64-bit float"]]);
  C("tmap.swizzle", [[q("none"), "no swizzle"], [q("32b"), "32-byte swizzle"], [q("64b"), "64-byte swizzle"],
    [q("128b"), "128-byte swizzle"]]);
  C("tmap.l2_promotion", [[q("none"), "no promotion"], [q("64b"), "64 bytes"], [q("128b"), "128 bytes"],
    [q("256b"), "256 bytes"]]);
  C("tmap.oob_fill", [[q("none"), "zeros outside the tensor"],
    [q("nan_request_zero_fma"), "NaN outside the tensor, float types only"]]);
  C("tmap.interleave", [[q("none"), "no interleave, the only layout taken"]]);
  C(["bench.l2_start", "task.timing.l2_start"], [
    [q("full-clean"), "the L2 fully cleaned before each launch"],
    [q("full-dirty"), "the L2 filled with dirty scratch lines before each launch"],
    [q("warm"), "the same launch ran untimed right before"], [q("none"), "no preparation: whatever ran before"]]);
  C(["bench.l2_mode", "task.timing.l2_mode"], [
    [q("memset_read"), "clean lines: write the scratch, then read a buffer no kernel gets"],
    [q("read"), "clean lines: read a buffer no kernel gets"],
    [q("memset"), "dirty lines: read a buffer no kernel gets, then write the scratch"],
    [q("none"), "no preparation: whatever ran before"]]);
  C("bench.power", [["true", "sample board power"], ["false", "no power samples"],
    [q("raw"), "sample power and return every reading"]]);
  C("bench.timed", [["true", "plain runs are timed with the table"],
    ["false", "plain runs stay untimed; timed runs keep the table"]]);
  C("cluster_policy", [[q("default"), "the driver's default"], [q("spread"), "spread a cluster's blocks over the SMs"],
    [q("load_balancing"), "let the hardware balance the blocks"]]);
  C("portable_cluster_size", [[q("default"), "the function's own setting"],
    [q("require_portable"), "at most the portable 8 blocks"], [q("allow_non_portable"), "up to 16 blocks"]]);
  C("l2_window.hit_prop", [[q("persisting"), "kept in the persisting set-aside"],
    [q("normal"), "the ordinary policy"], [q("streaming"), "evicted first"]]);
  C("l2_window.miss_prop", [[q("streaming"), "evicted first"], [q("normal"), "the ordinary policy"]]);
  C("capture", [[q("both"), "inputs and outputs"], [q("outputs"), "outputs, with a glimpse of each input"]]);
  C("places.*", [[q("side0"), "memory side 0"], [q("side1"), "memory side 1"], [q("any"), "the GPU balances"],
    [q("stripe"), "spread over both sides"]]);
  C("shapes.*.check", [[q("all"), "every hidden variant of the inputs"], [q("args"), "the args as written only"]]);
  C("task.check.compare.*.kind", [[q("allclose"), "element by element, within atol and rtol"],
    [q("topk_gather"), "the top k values, gathered"], [q("cosine"), "the cosine similarity, at least min"]]);
  for (const e of Object.values(ENTRIES))
    if (e.values === "true or false" && !e.choices) e.choices = [["true", "on"], ["false", "off"]];

  // ------------------------------------------------------------------ lookup
  const isFamily = (id) => id.startsWith("fill=") || id.startsWith("tmap.");
  const BY_LEN = {};
  for (const id of Object.keys(ENTRIES)) {
    if (isFamily(id)) continue;
    const segs = id.split(".");
    (BY_LEN[segs.length] = BY_LEN[segs.length] || []).push(segs);
  }
  function entry(id) { return Object.prototype.hasOwnProperty.call(ENTRIES, id) ? ENTRIES[id] : null; }
  // The entry whose path matches `segs`, `*` matching any one segment; the fewest `*` wins.
  function matchPath(segs) {
    let best = null, bestWild = Infinity;
    for (const pat of BY_LEN[segs.length] || []) {
      let wild = 0, ok = true;
      for (let i = 0; i < pat.length && ok; i++) {
        if (pat[i] === "*") wild++;
        else if (pat[i] !== segs[i]) ok = false;
      }
      if (ok && wild < bestWild) { best = pat; bestWild = wild; }
    }
    return best ? ENTRIES[best.join(".")] : null;
  }
  // A path that names an argument binding somewhere other than [args] reads as args.<name>.<key>.
  function canonical(segs) {
    const s = segs.slice();
    if (s[0] === "buffers" && s.length >= 3) return ["args"].concat(s.slice(1));
    if (s[0] === "shapes" && s[2] === "args" && s.length >= 5) return ["args"].concat(s.slice(3));
    if (s[0] === "shapes" && s[2] === "expected" && s.length >= 4) return ["expected"].concat(s.slice(3));
    const iv = s.indexOf("input_variants");
    if (s[0] === "task" && iv === 2 && s[3] === "args" && s.length >= 6) return ["args"].concat(s.slice(4));
    return s;
  }
  const isBinding = (s) => s[0] === "args" && s.length === 3;
  // `segs`: the table path and the key; `siblings`: the other keys of the same table, as
  // {key: value text}, which says whether it is a tensor map and which fill it is.
  function resolve(segs, siblings) {
    if (!segs || !segs.length) return null;
    const sib = siblings || {};
    const s = canonical(segs.map(String));
    const key = s[s.length - 1];
    if (isBinding(s)) {
      if ("tensor_map" in sib || key === "tensor_map") return entry("tmap." + key);
      const kind = typeof sib.fill === "string" ? sib.fill : null;
      if (kind && entry("fill=" + kind + "." + key)) return entry("fill=" + kind + "." + key);
    }
    return matchPath(s) || (s[0] === "expected" && s.length === 3 ? matchPath(["args", "*", key]) : null);
  }
  // The entries for the keys a table at `path` takes, for completion.
  function children(path, siblings) {
    const sib = siblings || {};
    const s = canonical((path || []).map(String).concat(["\u0000"])).slice(0, -1);
    if (s[0] === "args" && s.length === 2) {
      if ("tensor_map" in sib)
        return Object.keys(ENTRIES).filter((id) => id.startsWith("tmap."))
          .map((id) => Object.assign({}, ENTRIES[id], { key: id.slice(5) }));
      const kind = typeof sib.fill === "string" && entry("fill=" + sib.fill) ? sib.fill : null;
      const mine = kind ? new Set(["fill", "n", "count", "shape"].concat(entry("fill=" + kind).keys)) : null;
      const out = [];
      for (const segs of BY_LEN[3] || []) {
        if (segs[0] !== "args" || segs[1] !== "*") continue;
        if (mine && !mine.has(segs[2])) continue;
        const e = resolve(["args", "x", segs[2]], sib);
        if (e) out.push(Object.assign({}, e, { key: segs[2] }));
      }
      if (!kind) out.push(Object.assign({}, ENTRIES["tmap.tensor_map"], { key: "tensor_map" }));
      return out;
    }
    const out = [], seen = new Set();
    for (const segs of BY_LEN[s.length + 1] || []) {
      const key = segs[segs.length - 1];
      if (key === "*" || seen.has(key)) continue;
      let ok = true;
      for (let i = 0; i < s.length && ok; i++) ok = segs[i] === "*" || segs[i] === s[i];
      if (!ok) continue;
      const e = matchPath(s.concat([key]));
      if (e && e.id === segs.join(".")) { seen.add(key); out.push(Object.assign({}, e, { key })); }
    }
    return out;
  }
  function fillKinds() {
    return Object.keys(ENTRIES).filter((id) => /^fill=[^.]+$/.test(id))
      .map((id) => Object.assign({}, ENTRIES[id], { key: id.slice(5) }));
  }
  // What a reader sees as the entry's name: the user's own path when there is one.
  function title(e, segs) {
    if (!e) return "";
    if (e.id.startsWith("fill=")) return "fill = \"" + e.id.slice(5).split(".")[0] + "\"" +
      (e.id.includes(".") ? " · " + e.id.split(".").pop() : "");
    return segs && segs.length ? segs.join(".") : e.id.replace(/\*/g, "<name>");
  }

  const API = { ENTRIES, SECTIONS, entry, resolve, children, fillKinds, title,
    ids: () => Object.keys(ENTRIES) };
  if (typeof window !== "undefined") window.KPlanHelp = API;
  if (typeof module === "object" && module.exports) module.exports = API;
})();
