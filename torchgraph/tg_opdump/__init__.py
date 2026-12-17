"""tg_opdump: read torchgraph op dumps (torchgraph-opdump@1 and @2).

numpy and h5py only; ``import tg_opdump`` never imports torch (only
``to_torch``/``Dump.tensor`` do, when called). See tg_opdump/format.py for the supported encodings.

    import tg_opdump
    with tg_opdump.open("model_ops.h5") as d:
        for g in d.groups("forward", "line"):
            print(g.name, [op.call for op in g.ops])
        values, dtype = tg_opdump.decode(d.stored(key), d.info(key).attrs)
"""
from tg_opdump.format import (FORMAT, FORMAT_V1, UnknownEncoding, decode,
                              encoding, true_dtype)
from tg_opdump.read import (Dump, Group, Op, TensorInfo, UnknownFormat,
                            open, to_torch)
from tg_opdump.v1 import V1Unsupported

__all__ = ["FORMAT", "FORMAT_V1", "Dump", "Group", "Op", "TensorInfo",
           "UnknownEncoding", "UnknownFormat", "V1Unsupported", "decode",
           "encoding", "open", "to_torch", "true_dtype"]
