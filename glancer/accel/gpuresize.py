"""Exact image resize on the GPU.

The library resizes 8-bit frames on the CPU with torchvision (bicubic, antialias), which runs PyTorch's integer
resampling: per output pixel a short window of input pixels times 16-bit integer weights, summed in 32 bits, rounded
and clipped back to 8 bits -- first along the width for every input row, then along the height. This module does the
same integer arithmetic with the same weights on the GPU, so the resized pixels are bit-identical, and it reads a PIL image's own pixel memory without converting it first.
"""
import ctypes
import math

import numpy as np

BLOCK = 1024


def _cubic(x):
    """Keys cubic filter, a = -0.5; same expressions and order as PyTorch's antialias bicubic filter."""
    a = -0.5
    x = abs(x)
    if x < 1.0:
        return ((a + 2) * x - (a + 3)) * x * x + 1
    if x < 2.0:
        return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a
    return 0.0


def axis_table(input_size, output_size):
    """Window start, integer weights, weight precision (bits) and window length for one axis.
    Follows PyTorch's _compute_index_ranges_int16_weights for antialias=True, align_corners=False, size given."""
    scale = input_size / output_size
    support = (4 * 0.5) * scale if scale >= 1.0 else 4 * 0.5
    ksize = int(math.ceil(support)) * 2 + 1
    invscale = 1.0 / scale if scale >= 1.0 else 1.0
    starts = np.zeros(output_size, dtype=np.int32)
    weights = np.zeros((output_size, ksize), dtype=np.float64)
    wt_max = 0.0
    for i in range(output_size):
        center = scale * (i + 0.5)
        xmin = max(int(center - support + 0.5), 0)
        xsize = min(int(center + support + 0.5), input_size) - xmin
        xsize = min(max(xsize, 0), ksize)
        total = 0.0
        row = [0.0] * xsize
        for j in range(xsize):
            w = _cubic((j + xmin - center + 0.5) * invscale)
            row[j] = w
            total += w
        if total != 0.0:
            for j in range(xsize):
                row[j] /= total
                wt_max = max(wt_max, row[j])
        weights[i, :xsize] = row
        starts[i] = xmin
    precision = 0
    while precision < 22:
        if int(0.5 + wt_max * (1 << (precision + 1))) >= (1 << 15):
            break
        precision += 1
    scaled = weights * float(1 << precision)
    integers = np.where(scaled < 0, np.trunc(-0.5 + scaled), np.trunc(0.5 + scaled)).astype(np.int32)
    return starts, integers, precision, ksize


# ---------------------------------------------------------------------------------- a PIL image's own pixel memory
class _ArrowArray(ctypes.Structure):
    pass


_ArrowArray._fields_ = [('length', ctypes.c_int64), ('null_count', ctypes.c_int64), ('offset', ctypes.c_int64),
                        ('n_buffers', ctypes.c_int64), ('n_children', ctypes.c_int64), ('buffers', ctypes.POINTER(ctypes.c_void_p)),
                        ('children', ctypes.POINTER(ctypes.POINTER(_ArrowArray))), ('dictionary', ctypes.c_void_p),
                        ('release', ctypes.c_void_p), ('private_data', ctypes.c_void_p)]
_get_pointer = ctypes.pythonapi.PyCapsule_GetPointer
_get_pointer.restype = ctypes.c_void_p
_get_pointer.argtypes = [ctypes.py_object, ctypes.c_char_p]


def frame_view(frame):
    """(view, keepalive): an (H, W, C) 8-bit view of a frame's own memory, without converting it; None if the frame
    cannot be read that way.
    PIL RGB images are stored as 4 bytes per pixel (R, G, B, unused). Pillow exports that memory through the Arrow
    interface when the image sits in one memory block, which holds for frames up to 16 MB (about 4 megapixels).
    numpy arrays (H, W, 3 or 4) are used as they are."""
    if isinstance(frame, np.ndarray):
        assert frame.dtype == np.uint8 and frame.ndim == 3 and frame.shape[2] in (3, 4), (frame.dtype, frame.shape)
        return np.ascontiguousarray(frame), frame
    assert frame.mode == 'RGB', frame.mode
    width, height = frame.size
    try:
        capsules = frame.__arrow_c_array__()
    except (ValueError, AttributeError):          # several memory blocks, or a Pillow without the Arrow export
        return None
    top = _ArrowArray.from_address(_get_pointer(capsules[1], b'arrow_array'))
    assert top.n_children == 1 and top.length == width * height, (top.n_children, top.length)
    child = top.children[0].contents
    assert child.length >= (top.offset + top.length) * 4 and child.n_buffers == 2
    address = child.buffers[1] + (top.offset * 4 + child.offset)
    view = np.ctypeslib.as_array((ctypes.c_uint8 * (height * width * 4)).from_address(address)).reshape(height, width, 4)
    return view, capsules


def frame_parts(frame, megabytes=12):
    """For a PIL frame too large to read directly: horizontal strips, each small enough to be read directly.
    Cropping copies the pixels once (about 2 ms for 20 MB) and uses only Pillow's public interface."""
    width, height = frame.size
    rows = max(1, int(megabytes * 1e6) // (width * 4))
    parts = []
    for top in range(0, height, rows):
        strip = frame.crop((0, top, width, min(top + rows, height)))
        view = frame_view(strip)
        if view is None:                          # last resort: convert the strip
            array = np.asarray(strip)
            view = (array, array)
        parts.append(view)
    return parts


# ---------------------------------------------------------------------------------- the GPU kernel
def install(torch, block_h=256, warps_h=8, block_v=1024, warps_v=4):
    """Returns resize(x, height, width): x is an 8-bit (N, H, W, C) contiguous CUDA tensor with C = 3 or 4 (a 4th
    channel is ignored); the result is (N, height, width, 3)."""
    import triton
    import triton.language as tl

    @triton.jit
    def horizontal_kernel(src, dst, start, weight, width_in, width_out, precision, C: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0)                                    # one input row of one image
        xs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)       # output positions in that row
        mask = xs < width_out
        first = tl.load(start + xs, mask=mask, other=0)
        source = src + row * width_in * C
        half = 1 << (precision - 1)
        red = tl.zeros([BLOCK], dtype=tl.int32) + half
        green = tl.zeros([BLOCK], dtype=tl.int32) + half
        blue = tl.zeros([BLOCK], dtype=tl.int32) + half
        for k in tl.static_range(K):
            w = tl.load(weight + xs * K + k, mask=mask, other=0)
            pixel = source + tl.minimum(first + k, width_in - 1) * C     # padded taps have weight 0; keep their address valid
            red += tl.load(pixel, mask=mask, other=0).to(tl.int32) * w
            green += tl.load(pixel + 1, mask=mask, other=0).to(tl.int32) * w
            blue += tl.load(pixel + 2, mask=mask, other=0).to(tl.int32) * w
        target = dst + (row * width_out + xs) * 3
        tl.store(target, tl.minimum(tl.maximum(red >> precision, 0), 255).to(tl.uint8), mask=mask)
        tl.store(target + 1, tl.minimum(tl.maximum(green >> precision, 0), 255).to(tl.uint8), mask=mask)
        tl.store(target + 2, tl.minimum(tl.maximum(blue >> precision, 0), 255).to(tl.uint8), mask=mask)

    @triton.jit
    def vertical_kernel(src, dst, start, weight, height_in, height_out, inner, precision, K: tl.constexpr, BLOCK: tl.constexpr):
        line = tl.program_id(0)                                   # (image, output row)
        y = line % height_out
        image = line // height_out
        columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)  # values along the row (width x 3)
        mask = columns < inner
        first = tl.load(start + y)
        total = tl.zeros([BLOCK], dtype=tl.int32) + (1 << (precision - 1))
        for k in tl.static_range(K):
            w = tl.load(weight + y * K + k)
            index = tl.minimum(first + k, height_in - 1)
            total += tl.load(src + (image * height_in + index) * inner + columns, mask=mask, other=0).to(tl.int32) * w
        total = tl.minimum(tl.maximum(total >> precision, 0), 255)
        tl.store(dst + (image * height_out + y) * inner + columns, total.to(tl.uint8), mask=mask)

    tables = {}

    def table(input_size, output_size):
        key = (input_size, output_size)
        hit = tables.get(key)
        if hit is None:
            starts, weights, precision, ksize = axis_table(input_size, output_size)
            hit = tables[key] = (torch.from_numpy(starts).cuda(), torch.from_numpy(np.ascontiguousarray(weights)).cuda(), precision, ksize)
        return hit

    def resize(x, height, width):
        n, h, w, c = x.shape
        assert c in (3, 4) and x.dtype == torch.uint8 and x.is_contiguous() and x.numel() < 2 ** 31, (x.shape, x.dtype)
        if w != width:                                            # width first, on every input row, as the library does
            starts, weights, precision, ksize = table(w, width)
            out = torch.empty((n, h, width, 3), dtype=torch.uint8, device=x.device)
            horizontal_kernel[(n * h, triton.cdiv(width, block_h))](x, out, starts, weights, w, width, precision, C=c, K=ksize,
                                                                  BLOCK=block_h, num_warps=warps_h)
            x = out
        elif c == 4:
            x = x[..., :3].contiguous()
        if h != height:
            starts, weights, precision, ksize = table(h, height)
            out = torch.empty((n, height, width, 3), dtype=torch.uint8, device=x.device)
            vertical_kernel[(n * height, triton.cdiv(width * 3, block_v))](x, out, starts, weights, h, height, width * 3, precision,
                                                                           K=ksize, BLOCK=block_v, num_warps=warps_v)
            x = out
        return x

    return resize
