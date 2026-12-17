# Welcome
id: source-1
title: Welcome to CUDA Explorer
notice: This is a self-hosted workspace.
update: quiet
---
:::register
Use **Register** to start your own workspace.
:::

[Read the GPU microarchitecture wiki](https://github.com/ademeure/cudaexplorer-wip/tree/main/uarch-wiki) for instruction timing, memory behavior and practical tuning notes.

Press **Build** and select a line of CUDA. The SASS pane highlights the instructions it produced. You can do this without a GPU.

In **demo_saxpy_fma**, pin the current build with **ref**. Replace the multiply and add with the commented **FFMA**, build again and open **diff**. Which instruction disappeared? On Turing, start with **demo_plans_timing** and compare its two CUDA implementations.

:::preview
You can explore this example without an account. Log in to edit and save kernels.
:::

:::compile-only
Paste a single CUDA file and press **Build**. The preview does not save your source.{share: To keep a kernel for 7
days or show it to someone, press **Share**. It makes a public link, and anyone who has the link can see, edit and
compile a copy of your code for those 7 days.}

Log in to run a kernel or edit a project with multiple files.
:::

With a GPU, choose a reference beside **Run** to compare outputs. **Perf** measures the kernel. Open **Warp timeline** to see where a warp waited. {gpu:The configured GPU is {gpu}.}

Modal charges the owner for CPU and GPU work. Vera Rubin supports CUDA compilation and disassembly only.

[Guide](guide.html) · [Inline SASS](sassref.html) · [Launch plans](planref.html) · [Pair with an agent](pair.html) · [ISA viewer](viewer:)

:::theme
Choose a theme.
:::

# About
title: About CUDA Explorer
---
CUDA Explorer maps CUDA source to the instructions the compiler generated. Inspect builds side by side, then use a GPU to check results and measure changes.

# Login page
title: CUDA Explorer
---
If this workspace requires an invite, ask its owner for a link.

# Sign in to do this
title: Log in to do this
refused: Log in or register to continue.
refused-invite: Log in to continue.
stopped: Log in or register to continue.
stopped-invite: Log in to continue.
---
:::preview
You can explore this example without an account. Log in to build, run, profile, edit or save your work.
:::

:::compile-only
You can compile a single CUDA file in the preview. Log in to run, profile or save it.
:::
