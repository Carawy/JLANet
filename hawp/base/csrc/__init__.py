import os
import os.path as osp

__this__ = osp.dirname(__file__)
# Ninja/MSVC can fail to resolve source files when the repository path contains
# non-ASCII characters on Windows.  The Windows runner may provide an ASCII
# mirror of these three source files; other platforms keep using this folder.
__source_dir__ = os.environ.get("HAWP_CUDA_SOURCE_DIR", __this__)

# The CUDA encoder is required by training target generation, but not by
# inference.  Import-time JIT compilation can terminate the Python process on
# Windows before an exception can be caught.  Keep evaluation imports safe and
# make training compilation an explicit action.
_C = None
if os.environ.get("HAWP_BUILD_CUDA_EXT", "0") == "1":
    from torch.utils.cpp_extension import load

    _C = load(
        name="_C",
        sources=[
            osp.join(__source_dir__, "binding.cpp"),
            osp.join(__source_dir__, "linesegment.cu"),
        ],
    )

__all__ = ["_C"]

#_C = load(name='base._C', sources=['lltm_cuda.cpp', 'lltm_cuda_kernel.cu'])
