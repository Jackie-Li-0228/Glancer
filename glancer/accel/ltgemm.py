"""Matrix multiply through cuBLASLt with an explicitly chosen algorithm.

PyTorch's F.linear lets the GPU library pick the kernel (tile size, pipeline stages, split-K) by an internal rule. For
some sequence lengths that pick is clearly slower than another kernel the library also offers. This module calls the
library directly (ctypes), so that the algorithm can be listed, timed and fixed per shape. The arithmetic is the same
product; only the order of the additions inside it can differ between kernels.

F.linear(x, w): x is (rows, k) and w is (n, k), both row-major BF16; the result is (rows, n). In the library's
column-major terms that is  C[n x rows] = A^T[n x k] * B[k x rows]  with A = w's memory as (k x n) and B = x's as (k x rows).
"""
import ctypes
from pathlib import Path

CUDA_R_32F, CUDA_R_16BF = 0, 14
COMPUTE_32F = 68
OP_N, OP_T = 0, 1
DESC_TRANSA, DESC_TRANSB = 3, 4
PREF_MAX_WORKSPACE = 1
CONFIG = dict(id=0, tile=1, splitk=2, reduction=3, swizzle=4, custom=5, stages=6)
CAP_SPLITK, CAP_REDUCTION_MASK, CAP_SWIZZLE, CAP_TILES, CAP_CUSTOM_MAX, CAP_STAGES = 0, 1, 2, 6, 7, 13
P = ctypes.c_void_p


class Algo(ctypes.Structure):
    _fields_ = [('data', ctypes.c_uint64 * 8)]


class Heuristic(ctypes.Structure):
    _fields_ = [('algo', Algo), ('workspace', ctypes.c_size_t), ('state', ctypes.c_int), ('waves', ctypes.c_float),
                ('reserved', ctypes.c_int * 4)]


assert ctypes.sizeof(Algo) == 64 and ctypes.sizeof(Heuristic) == 96


class Problem:
    def __init__(self, desc, a, b, c, shape):
        self.desc, self.a, self.b, self.c, self.shape = desc, a, b, c, shape


class Lt:
    def __init__(self, torch):
        self.torch = torch
        torch.zeros(1, device='cuda')                                  # make sure the CUDA context exists
        path = next(Path(torch.__file__).resolve().parent.parent.glob('nvidia/cu1*/lib/libcublasLt.so.*'))
        lib = self.lib = ctypes.CDLL(str(path))
        lib.cublasLtCreate.argtypes = [ctypes.POINTER(P)]
        lib.cublasLtMatmulDescCreate.argtypes = [ctypes.POINTER(P), ctypes.c_int, ctypes.c_int]
        lib.cublasLtMatmulDescSetAttribute.argtypes = [P, ctypes.c_int, P, ctypes.c_size_t]
        lib.cublasLtMatmulDescDestroy.argtypes = [P]
        lib.cublasLtMatrixLayoutCreate.argtypes = [ctypes.POINTER(P), ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int64]
        lib.cublasLtMatrixLayoutDestroy.argtypes = [P]
        lib.cublasLtMatmulPreferenceCreate.argtypes = [ctypes.POINTER(P)]
        lib.cublasLtMatmulPreferenceSetAttribute.argtypes = [P, ctypes.c_int, P, ctypes.c_size_t]
        lib.cublasLtMatmulAlgoGetHeuristic.argtypes = [P, P, P, P, P, P, P, ctypes.c_int, ctypes.POINTER(Heuristic), ctypes.POINTER(ctypes.c_int)]
        lib.cublasLtMatmul.argtypes = [P, P, P, P, P, P, P, P, P, P, P, P, ctypes.POINTER(Algo), P, ctypes.c_size_t, P]
        lib.cublasLtMatmulAlgoConfigGetAttribute.argtypes = [ctypes.POINTER(Algo), ctypes.c_int, P, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
        lib.cublasLtMatmulAlgoConfigSetAttribute.argtypes = [ctypes.POINTER(Algo), ctypes.c_int, P, ctypes.c_size_t]
        lib.cublasLtMatmulAlgoCapGetAttribute.argtypes = [ctypes.POINTER(Algo), ctypes.c_int, P, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
        lib.cublasLtMatmulAlgoGetIds.argtypes = [P, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                                 ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
        lib.cublasLtMatmulAlgoInit.argtypes = [P, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                               ctypes.c_int, ctypes.POINTER(Algo)]
        lib.cublasLtMatmulAlgoCheck.argtypes = [P, P, P, P, P, P, ctypes.POINTER(Algo), ctypes.POINTER(Heuristic)]
        self.handle = P()
        self.check(lib.cublasLtCreate(ctypes.byref(self.handle)), 'create')
        self.alpha = ctypes.c_float(1.0); self.beta = ctypes.c_float(0.0)
        self.pref = P(); self.check(lib.cublasLtMatmulPreferenceCreate(ctypes.byref(self.pref)), 'preference')
        self.max_workspace = 64 << 20
        limit = ctypes.c_uint64(self.max_workspace)
        self.check(lib.cublasLtMatmulPreferenceSetAttribute(self.pref, PREF_MAX_WORKSPACE, ctypes.byref(limit), 8), 'workspace limit')
        self.workspace = torch.empty(self.max_workspace, dtype=torch.uint8, device='cuda')

    @staticmethod
    def check(status, what):
        if status != 0:
            raise RuntimeError(f'cuBLASLt {what} failed with status {status}')

    def problem(self, n, k, rows):
        lib = self.lib
        desc = P(); self.check(lib.cublasLtMatmulDescCreate(ctypes.byref(desc), COMPUTE_32F, CUDA_R_32F), 'descriptor')
        for attribute, value in ((DESC_TRANSA, OP_T), (DESC_TRANSB, OP_N)):
            op = ctypes.c_int32(value)
            self.check(lib.cublasLtMatmulDescSetAttribute(desc, attribute, ctypes.byref(op), 4), 'transpose flag')
        layouts = []
        for r, c in ((k, n), (k, rows), (n, rows)):
            layout = P(); self.check(lib.cublasLtMatrixLayoutCreate(ctypes.byref(layout), CUDA_R_16BF, r, c, r), 'layout')
            layouts.append(layout)
        return Problem(desc, *layouts, shape=(n, k, rows))

    def release(self, problem):
        self.lib.cublasLtMatmulDescDestroy(problem.desc)
        for layout in (problem.a, problem.b, problem.c):
            self.lib.cublasLtMatrixLayoutDestroy(layout)

    def heuristics(self, problem, count=64):
        """The library's own candidates for this problem, its first choice first: [(Algo, workspace bytes)]."""
        results = (Heuristic * count)(); found = ctypes.c_int(0)
        self.check(self.lib.cublasLtMatmulAlgoGetHeuristic(self.handle, problem.desc, problem.a, problem.b, problem.c, problem.c, self.pref,
                                                          count, results, ctypes.byref(found)), 'heuristic')
        out = []
        for i in range(found.value):
            if results[i].state == 0 and results[i].workspace <= self.max_workspace:
                algo = Algo(); ctypes.memmove(ctypes.byref(algo), ctypes.byref(results[i].algo), 64)
                out.append((algo, int(results[i].workspace)))
        return out

    def describe(self, algo):
        out = {}
        for name, attribute in CONFIG.items():
            value = ctypes.c_int32(0); written = ctypes.c_size_t(0)
            if self.lib.cublasLtMatmulAlgoConfigGetAttribute(ctypes.byref(algo), attribute, ctypes.byref(value), 4, ctypes.byref(written)) == 0:
                out[name] = value.value
        return out

    def key(self, algo):
        d = self.describe(algo)
        return tuple(d.get(name) for name in ('id', 'tile', 'stages', 'splitk', 'reduction', 'swizzle', 'custom'))

    def _cap_list(self, algo, attribute):
        buffer = (ctypes.c_uint32 * 256)(); written = ctypes.c_size_t(0)
        if self.lib.cublasLtMatmulAlgoCapGetAttribute(ctypes.byref(algo), attribute, buffer, ctypes.sizeof(buffer), ctypes.byref(written)) != 0:
            return [0]
        return list(buffer[:written.value // 4]) or [0]

    def _cap_int(self, algo, attribute):
        value = ctypes.c_int32(0); written = ctypes.c_size_t(0)
        if self.lib.cublasLtMatmulAlgoCapGetAttribute(ctypes.byref(algo), attribute, ctypes.byref(value), 4, ctypes.byref(written)) != 0:
            return 0
        return value.value

    def enumerate(self, problem, splitk=(0,), custom_limit=8):
        """Every algorithm / tile / stages / swizzle / custom-option combination the library accepts for this problem."""
        lib = self.lib
        ids = (ctypes.c_int * 256)(); found = ctypes.c_int(0)
        types = (COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF)
        self.check(lib.cublasLtMatmulAlgoGetIds(self.handle, *types, 256, ids, ctypes.byref(found)), 'algorithm ids')
        out = []; seen = set()
        for algo_id in ids[:found.value]:
            base = Algo()
            if lib.cublasLtMatmulAlgoInit(self.handle, *types, algo_id, ctypes.byref(base)) != 0:
                continue
            tiles = self._cap_list(base, CAP_TILES); stages = self._cap_list(base, CAP_STAGES)
            swizzles = (0, 1) if self._cap_int(base, CAP_SWIZZLE) else (0,)
            customs = range(min(self._cap_int(base, CAP_CUSTOM_MAX), custom_limit) + 1)
            splits = splitk if self._cap_int(base, CAP_SPLITK) else (0,)
            reduction_mask = self._cap_int(base, CAP_REDUCTION_MASK)
            for tile in tiles:
                for stage in stages:
                    for swizzle in swizzles:
                        for custom in customs:
                            for split in splits:
                                algo = Algo(); ctypes.memmove(ctypes.byref(algo), ctypes.byref(base), 64)
                                settings = [('tile', tile), ('stages', stage), ('swizzle', swizzle), ('custom', custom)]
                                if split:
                                    reduction = 2 if reduction_mask & 2 else (4 if reduction_mask & 4 else 1)   # reduce in compute type if offered
                                    settings += [('splitk', split), ('reduction', reduction)]
                                ok = True
                                for name, value in settings:
                                    v = ctypes.c_int32(value)
                                    ok = ok and lib.cublasLtMatmulAlgoConfigSetAttribute(ctypes.byref(algo), CONFIG[name], ctypes.byref(v), 4) == 0
                                if not ok:
                                    continue
                                result = Heuristic()
                                if lib.cublasLtMatmulAlgoCheck(self.handle, problem.desc, problem.a, problem.b, problem.c, problem.c,
                                                               ctypes.byref(algo), ctypes.byref(result)) != 0 or result.state != 0:
                                    continue
                                if result.workspace > self.max_workspace:
                                    continue
                                checked = Algo(); ctypes.memmove(ctypes.byref(checked), ctypes.byref(result.algo), 64)
                                k = self.key(checked)
                                if k not in seen:
                                    seen.add(k); out.append((checked, int(result.workspace)))
        return out

    def configure(self, problem, config):
        """Rebuild an algorithm from its saved settings (id, tile, stages, splitk, reduction, swizzle, custom) and let the
        library check it for this problem. config None = the library's own first choice. Returns (Algo, workspace bytes)."""
        if config is None:
            return self.heuristics(problem, 1)[0]
        types = (COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF)
        algo = Algo()
        self.check(self.lib.cublasLtMatmulAlgoInit(self.handle, *types, config[0], ctypes.byref(algo)), 'algorithm init')
        for name, value in zip(('tile', 'stages', 'splitk', 'reduction', 'swizzle', 'custom'), config[1:]):
            v = ctypes.c_int32(value)
            self.check(self.lib.cublasLtMatmulAlgoConfigSetAttribute(ctypes.byref(algo), CONFIG[name], ctypes.byref(v), 4), 'algorithm setting ' + name)
        result = Heuristic()
        self.check(self.lib.cublasLtMatmulAlgoCheck(self.handle, problem.desc, problem.a, problem.b, problem.c, problem.c,
                                                    ctypes.byref(algo), ctypes.byref(result)), 'algorithm check')
        assert result.state == 0 and result.workspace <= self.max_workspace, (config, result.state, result.workspace)
        checked = Algo(); ctypes.memmove(ctypes.byref(checked), ctypes.byref(result.algo), 64)
        assert self.key(checked) == tuple(config), (self.key(checked), config)
        return checked, int(result.workspace)

    def matmul(self, problem, w, x, out, algo, workspace_bytes, workspace=None):
        """out[rows, n] = x[rows, k] @ w[n, k]^T on the current stream (so it is recorded when a CUDA graph is being captured)."""
        workspace = self.workspace if workspace is None else workspace
        stream = self.torch.cuda.current_stream().cuda_stream
        status = self.lib.cublasLtMatmul(self.handle, problem.desc, ctypes.byref(self.alpha), w.data_ptr(), problem.a, x.data_ptr(), problem.b,
                                        ctypes.byref(self.beta), out.data_ptr(), problem.c, out.data_ptr(), problem.c, ctypes.byref(algo),
                                        workspace.data_ptr() if workspace_bytes else None, workspace_bytes, stream)
        self.check(status, 'matmul')
        return out
