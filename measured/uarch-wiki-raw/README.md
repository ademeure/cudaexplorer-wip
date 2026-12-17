# Raw experiments behind the uarch wiki

These are two of the experiment folders behind the wiki, trimmed, to show what kind of work
the agents did. They measure the fifth-generation tensor core instructions on Blackwell.

You probably don't need to read them, whether you're a human or an agent, because everything
that matters is described more concisely in the [uarch wiki](../../uarch-wiki/README.md).
They're far from perfect, but they may be useful as inspiration for how to microbenchmark
and analyse future hardware.

- [E0590](E0590-tcgen05-inline-sass-microbench/README.md) measures the instructions' encodings,
  latency and throughput with inline SASS.
- [E0591](E0591-tcgen05-gap-closure/README.md) fills the gaps E0590 left and corrects it.
