"""Lean forward pass built directly from Qwen3.5's layers with CUDA-graph replay.

What changes compared with calling the model normally (no weights or formulas change):
  * index tensors that depend only on the image layout (vision position embedding, rotary tables, segment
    lengths) are computed once per layout and reused;
  * the language model's 3-D position ids are computed on the CPU with numpy instead of ~100 tiny GPU operations;
  * after the last layer's token mixer only the final token is processed (the rest cannot reach the answer);
  * only the 16 answer-option rows of the output head are evaluated;
  * optionally, the norm / MLP / residual part of every language layer and the vision blocks are compiled so that
    chains of element-wise operations become single GPU kernels.
"""
import collections
import contextlib
import os

import numpy as np

_no_region = contextlib.nullcontext()


def region(name):
    """Marks a part of the forward pass (no-op by default; can be patched for profiling)."""
    return _no_region


def rope_positions(types, grids, merge):
    """numpy version of Qwen3_5Model.get_rope_index for one un-padded sequence with images only."""
    length = len(types); out = np.zeros((3, length), dtype=np.int64)
    change = np.flatnonzero(np.diff(types)) + 1
    starts = np.concatenate(([0], change)); ends = np.concatenate((change, [length]))
    position = 0; grid = iter(grids)
    for s, e in zip(starts.tolist(), ends.tolist()):
        if types[s] == 0:
            out[:, s:e] = np.arange(e - s) + position; position += e - s
        else:
            t, h, w = next(grid); lh, lw = h // merge, w // merge
            assert t == 1 and e - s == lh * lw, (t, h, w, s, e)
            out[0, s:e] = position
            out[1, s:e] = np.repeat(np.arange(lh), lw) + position
            out[2, s:e] = np.tile(np.arange(lw), lh) + position
            position += max(h, w) // merge
    return out


def install_preprocess_direct(pipe):
    """Exact preprocessing v4. Same pixels and token ids as the library (check_exact.py), with less bookkeeping:
      * resize on CPU threads, one upload of the stacked 8-bit images, then the library's own rescale/normalise and
        patchify functions called directly on the GPU (falls back to the library path when image sizes differ);
      * the prompt is tokenised with one placeholder per image and the placeholders are repeated with numpy, instead
        of tokenising a string with ~1,000 repeated placeholders."""
    from concurrent.futures import ThreadPoolExecutor
    from transformers.image_utils import SizeDict
    torch = pipe.torch; ip = pipe.processor.image_processor; tok = pipe.processor.tokenizer
    image_token = pipe.processor.image_token; merge = ip.merge_size ** 2
    image_token_id = pipe.model.config.image_token_id; spatial_merge = ip.merge_size
    pool = ThreadPoolExecutor(16)
    kw = dict(do_resize=False, size=None, resample=None, do_rescale=ip.do_rescale, rescale_factor=ip.rescale_factor,
              do_normalize=ip.do_normalize, image_mean=ip.image_mean, image_std=ip.image_std, patch_size=ip.patch_size,
              temporal_patch_size=ip.temporal_patch_size, merge_size=ip.merge_size, disable_grouping=None, return_tensors='pt')

    def one(args):
        image, pixels = args
        tensor = torch.from_numpy(np.array(image)).permute(2, 0, 1)[None]
        return ip.resize(images=tensor, size=SizeDict(shortest_edge=65536, longest_edge=pixels), resample=ip.resample,
                         factor=ip.patch_size * ip.merge_size)[0]

    def preprocess(images, prompt, pixels):
        resized = list(pool.map(one, [(image, pixels) for image in images]))
        if len({tuple(r.shape) for r in resized}) == 1:
            batch = torch.stack(resized).to('cuda')
            batch = ip.rescale_and_normalize(batch, ip.do_rescale, ip.rescale_factor, ip.do_normalize, ip.image_mean, ip.image_std)
            patches, grid_h, grid_w = ip.patchify(batch, patch_size=ip.patch_size, merge_size=ip.merge_size,
                                                  temporal_patch_size=ip.temporal_patch_size)
            pixel_values = patches.reshape(-1, patches.shape[-1])
            grids = [[1, grid_h, grid_w]] * len(images)
            grid = torch.tensor(grids, dtype=torch.long)
        else:
            feats = ip._preprocess(images=[r.to('cuda') for r in resized], **kw)
            pixel_values = feats['pixel_values']; grid = feats['image_grid_thw']; grids = grid.tolist()
        short = tok([prompt], return_tensors='np')['input_ids'][0]
        repeats = np.ones(len(short), dtype=np.int64)
        where = np.flatnonzero(short == image_token_id); assert len(where) == len(images)
        repeats[where] = [g[0] * g[1] * g[2] // merge for g in grids]
        ids = np.repeat(short, repeats)
        types = (ids == image_token_id).astype(np.int64)
        positions = torch.from_numpy(rope_positions(types, grids, spatial_merge))[:, None, :]
        ids = torch.from_numpy(ids)[None]
        return dict(input_ids=ids, attention_mask=torch.ones_like(ids), mm_token_type_ids=torch.from_numpy(types)[None],
                    pixel_values=pixel_values, image_grid_thw=grid, position_ids=positions, _layout=tuple(map(tuple, grids)))

    def to_device(inputs):
        return {k: (v.to('cuda') if torch.is_tensor(v) else v) for k, v in inputs.items()}

    pipe.preprocess = preprocess; pipe.to_device = to_device


def install_preprocess_frames(pipe, gpu_megabytes=24):
    """Exact preprocessing v5. Same pixels and token ids as the library (check_exact.py). Compared with v4:
      * frames are read from their own memory instead of being converted to arrays first (the conversion was
        9-12 ms of v4's 14 ms for a 16-image request);
      * requests with little pixel data (up to `gpu_megabytes`) are copied to page-locked memory on threads, uploaded
        once and resized on the GPU with the library's integer arithmetic (gpuresize.py); requests with more pixel
        data are resized on CPU threads with PyTorch's own resize, because moving that much data to the GPU costs more
        than resizing it where it is. Both give bit-identical pixels;
      * the prompt is tokenised while the threads work.
    Frames may be PIL RGB images or numpy arrays (H, W, 3)."""
    import warnings
    from concurrent.futures import ThreadPoolExecutor
    from transformers.image_utils import PILImageResampling
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
    from . import gpuresize
    warnings.filterwarnings('ignore', message='The given NumPy array is not writable')
    torch = pipe.torch; F = torch.nn.functional; ip = pipe.processor.image_processor; tok = pipe.processor.tokenizer
    merge = ip.merge_size ** 2; image_token_id = pipe.model.config.image_token_id; spatial_merge = ip.merge_size
    factor = ip.patch_size * ip.merge_size
    assert ip.resample == PILImageResampling.BICUBIC and ip.do_resize, (ip.resample, ip.do_resize)
    pool = ThreadPoolExecutor(16)
    resize_gpu = gpuresize.install(torch)
    kw = dict(do_resize=False, size=None, resample=None, do_rescale=ip.do_rescale, rescale_factor=ip.rescale_factor,
              do_normalize=ip.do_normalize, image_mean=ip.image_mean, image_std=ip.image_std, patch_size=ip.patch_size,
              temporal_patch_size=ip.temporal_patch_size, merge_size=ip.merge_size, disable_grouping=None, return_tensors='pt')
    limit = gpu_megabytes * 1e6
    pinned = collections.OrderedDict()
    stats = dict(gpu_resize_requests=0, cpu_resize_requests=0, frames_read_in_parts=0, mixed_size_requests=0)

    def interpolate(view, size):                 # PyTorch's CPU resize of an 8-bit (H, W, C) view; what torchvision calls
        tensor = torch.from_numpy(view).permute(2, 0, 1)[None]
        return F.interpolate(tensor, size=size, mode='bicubic', align_corners=False, antialias=True)

    def cpu_frame(frame, view, height, width):
        if view is not None:
            return interpolate(view[0], (height, width))[:, :3]
        # a frame in several memory blocks: width pass strip by strip, join, then the height pass -- the library also
        # finishes the width pass on every row before the height pass, so the result is the same
        parts = gpuresize.frame_parts(frame)
        wide = torch.cat([interpolate(v, (v.shape[0], width))[:, :3] for v, _ in parts], dim=2)
        return F.interpolate(wide, size=(height, width), mode='bicubic', align_corners=False, antialias=True)

    def buffer(shape):
        hit = pinned.get(shape)
        if hit is None:
            tensor = torch.empty(shape, dtype=torch.uint8).pin_memory()
            hit = pinned[shape] = (tensor, tensor.numpy())
            while len(pinned) > 1 and sum(t.numel() for t, _ in pinned.values()) > 512e6:
                pinned.popitem(last=False)
        else:
            pinned.move_to_end(shape)
        return hit

    def copy_frame(target, index, view):
        target[index] = view

    def text_side(prompt, grids):
        """Token ids, text/image kinds and position ids of a prompt whose images have the patch grids `grids`."""
        short = tok([prompt], return_tensors='np')['input_ids'][0]
        repeats = np.ones(len(short), dtype=np.int64)
        where = np.flatnonzero(short == image_token_id); assert len(where) == len(grids)
        repeats[where] = [g[0] * g[1] * g[2] // merge for g in grids]
        ids = np.repeat(short, repeats)
        types = (ids == image_token_id).astype(np.int64)
        positions = torch.from_numpy(rope_positions(types, grids, spatial_merge))[:, None, :]
        ids = torch.from_numpy(ids)[None]
        return dict(input_ids=ids, attention_mask=torch.ones_like(ids), mm_token_type_ids=torch.from_numpy(types)[None], position_ids=positions)

    def preprocess(images, prompt, pixels, text=None):
        """text: optional replacement for `text_side` (overlap.py hands in one that keeps the result of an unchanged text)."""
        views = [gpuresize.frame_view(frame) for frame in images]
        shapes = [tuple(v[0].shape) if v is not None else (frame.size[1], frame.size[0], 4) for frame, v in zip(images, views)]
        targets = [smart_resize(s[0], s[1], factor=factor, min_pixels=65536, max_pixels=pixels) for s in shapes]
        on_gpu = all(v is not None for v in views) and sum(s[0] * s[1] * s[2] for s in shapes) <= limit
        if on_gpu:
            groups = {}
            for i, shape in enumerate(shapes):
                groups.setdefault(shape, []).append(i)
            staged = []; jobs = []
            for shape, members in groups.items():
                tensor, array = buffer((len(members),) + shape)
                jobs += [pool.submit(copy_frame, array, j, views[i][0]) for j, i in enumerate(members)]
                staged.append((tensor, members))
            stats['gpu_resize_requests'] += 1
        else:
            jobs = [pool.submit(cpu_frame, frame, v, th, tw) for frame, v, (th, tw) in zip(images, views, targets)]
            stats['cpu_resize_requests'] += 1; stats['frames_read_in_parts'] += sum(v is None for v in views)
        # ---- text side, while the threads work
        grids = [[1, th // ip.patch_size, tw // ip.patch_size] for th, tw in targets]
        words = (text or text_side)(prompt, grids)
        # ---- pixels
        uniform = len(set(targets)) == 1
        if on_gpu:
            for job in jobs:
                job.result()
            frames = [None] * len(images)
            for tensor, members in staged:
                th, tw = targets[members[0]]
                resized = resize_gpu(tensor.to('cuda'), th, tw)              # (n, th, tw, 3)
                for j, i in enumerate(members):
                    frames[i] = resized[j]
            if uniform:
                batch = (resized if len(staged) == 1 else torch.stack(frames)).permute(0, 3, 1, 2).contiguous()
            else:
                frames = [f.permute(2, 0, 1).contiguous() for f in frames]
        else:
            results = [job.result() for job in jobs]                         # (1, 3, th, tw) each, on the CPU
            if uniform:
                batch = torch.cat(results).to('cuda').contiguous()
            else:
                frames = [r[0].to('cuda').contiguous() for r in results]
        if uniform:
            batch = ip.rescale_and_normalize(batch, ip.do_rescale, ip.rescale_factor, ip.do_normalize, ip.image_mean, ip.image_std)
            patches, grid_h, grid_w = ip.patchify(batch, patch_size=ip.patch_size, merge_size=ip.merge_size,
                                                  temporal_patch_size=ip.temporal_patch_size)
            pixel_values = patches.reshape(-1, patches.shape[-1]); assert [1, grid_h, grid_w] == grids[0]
            grid = torch.tensor(grids, dtype=torch.long)
        else:
            stats['mixed_size_requests'] += 1
            feats = ip._preprocess(images=frames, **kw)
            pixel_values = feats['pixel_values']; grid = feats['image_grid_thw']; assert grid.tolist() == grids
        return dict(input_ids=words['input_ids'], attention_mask=words['attention_mask'], mm_token_type_ids=words['mm_token_type_ids'],
                    pixel_values=pixel_values, image_grid_thw=grid, position_ids=words['position_ids'], _layout=tuple(map(tuple, grids)))

    def to_device(inputs):
        return {k: (v.to('cuda') if torch.is_tensor(v) else v) for k, v in inputs.items()}

    pipe.preprocess = preprocess; pipe.to_device = to_device; pipe.preprocess_stats = stats; pipe.preprocess_text = text_side


def install_preprocess(pipe):
    """Exact preprocessing v3 = v2 (CPU-thread resize, library normalise/patchify on the GPU) + numpy position ids."""
    from concurrent.futures import ThreadPoolExecutor
    from transformers.image_utils import SizeDict
    torch = pipe.torch; ip = pipe.processor.image_processor; tok = pipe.processor.tokenizer
    image_token = pipe.processor.image_token; merge = ip.merge_size ** 2
    image_token_id = pipe.model.config.image_token_id; spatial_merge = ip.merge_size
    pool = ThreadPoolExecutor(16)

    def one(args):
        image, pixels = args
        tensor = torch.from_numpy(np.array(image)).permute(2, 0, 1)[None]
        return ip.resize(images=tensor, size=SizeDict(shortest_edge=65536, longest_edge=pixels), resample=ip.resample,
                         factor=ip.patch_size * ip.merge_size)[0]

    def preprocess(images, prompt, pixels):
        resized = [r.to('cuda') for r in pool.map(one, [(image, pixels) for image in images])]
        feats = ip._preprocess(images=resized, do_resize=False, size=None, resample=None, do_rescale=ip.do_rescale,
                               rescale_factor=ip.rescale_factor, do_normalize=ip.do_normalize, image_mean=ip.image_mean,
                               image_std=ip.image_std, patch_size=ip.patch_size, temporal_patch_size=ip.temporal_patch_size,
                               merge_size=ip.merge_size, disable_grouping=None, return_tensors='pt')
        grid = feats['image_grid_thw']; grids = grid.tolist()
        parts = prompt.split(image_token); assert len(parts) == len(images) + 1
        text = parts[0] + ''.join(image_token * (g[0] * g[1] * g[2] // merge) + part for g, part in zip(grids, parts[1:]))
        encoded = tok([text], return_tensors='pt', padding=True)
        ids = encoded['input_ids']
        types = (ids[0].numpy() == image_token_id).astype(np.int64)
        positions = torch.from_numpy(rope_positions(types, grids, spatial_merge))[:, None, :]
        return dict(input_ids=ids, attention_mask=encoded['attention_mask'], mm_token_type_ids=torch.from_numpy(types)[None],
                    pixel_values=feats['pixel_values'], image_grid_thw=grid, position_ids=positions,
                    _layout=tuple(map(tuple, grids)))

    def to_device(inputs):
        return {k: (v.to('cuda') if torch.is_tensor(v) else v) for k, v in inputs.items()}

    pipe.preprocess = preprocess; pipe.to_device = to_device


def install_forward(pipe, compile_lm=False, compile_vision=False, graphs=False, bucket=64, fuse_gdn=False, trt_vision=False,
                    trt_attention=False, fuse_attention=False, fold_conv_activation=False, gemm_plan=None, tuned_gemm=None,
                    drop_all=False):
    """graphs=True replays the vision encoder and the language model as CUDA graphs, so the ~200 Triton kernel
    launches and all Python between GPU kernels no longer cost CPU time on each request.

    A graph has fixed shapes. Vision: one graph per image layout. Language model: one graph per sequence-length
    bucket (multiples of `bucket`); the input is padded on the right up to the bucket and the answer is read at the
    true last token. The model is causal, so the padding cannot influence that position.

    fuse_attention: the element-wise work around the 8 full-attention layers' matrix multiplies (query/key norm,
    rotary embedding, output gate) is compiled into a few kernels; the attention call itself is the library's.
    fold_conv_activation: the activation after the linear-attention convolution moves into the compiled glue that follows.
    gemm_plan: a table measured on the target GPU. The time of a matrix multiply does not grow smoothly
    with the padded length: the GPU library switches kernels at certain lengths. For each padded length the table says
    whether projections that read the same input (MLP gate+up; the four linear-attention input projections; attention
    q, k, v) are faster as one wide multiply, and which padded length is cheapest for a request."""
    torch = pipe.torch; F = torch.nn.functional
    arch = pipe.runtime.architecture
    model = pipe.model; base = model.model; lm = base.language_model; visual = base.visual
    head = model.get_output_embeddings(); assert head.bias is None
    head_rows = head.weight[32:48].detach().clone().contiguous()
    image_token_id = model.config.image_token_id
    layers = list(lm.layers); kinds = list(lm.config.layer_types); last = len(layers) - 1
    assert len(layers) == 32 and visual.dtype == torch.bfloat16
    eps = layers[0].input_layernorm.eps
    cache = collections.OrderedDict()
    stats = dict(layouts=0, compiled_vision_calls=0, fallback_vision_calls=0)

    def layout_tensors(grid, key):
        hit = cache.get(key)
        if hit is None:
            indices, weights = arch.get_vision_interpolation_indices_and_weights(
                grid, num_grid_per_side=visual.num_grid_per_side, mode=visual.interpolation_mode,
                align_corners=visual.interpolation_align_corners, spatial_merge_size=visual.config.spatial_merge_size, kwargs={})
            position_ids = arch.get_vision_position_ids(grid, visual.spatial_merge_size, kwargs={})
            cu_seqlens, max_seqlen = arch.get_vision_attention_seqlens(grid, visual.config, kwargs={})
            pos_embeds = (visual.pos_embed(indices) * weights[:, :, None]).sum(1)
            cos, sin = visual.rotary_pos_emb(pos_embeds, position_ids)
            lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
            hit = dict(pos_embeds=pos_embeds.to(visual.dtype), cos=cos, sin=sin, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen,
                       images=len(lengths), uniform=len(set(lengths)) == 1)
            cache[key] = hit; stats['layouts'] += 1
            if len(cache) > 256:
                cache.popitem(last=False)
        return hit

    # ------------------------------------------------------------------ optional compiled pieces
    def rms(x, w):
        o = x.float()
        o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + eps)
        o = o * (1.0 + w.float())
        return o.type_as(x)

    def post(residual, mixed, w_post, wg, wu, wd, w_next):
        h = residual + mixed
        n = rms(h, w_post)
        h = h + F.linear(F.silu(F.linear(n, wg)) * F.linear(n, wu), wd)
        return h, rms(h, w_next)

    def vision_block(h, cos, sin, n, n1w, n1b, qw, qb, pw, pb, n2w, n2b, f1w, f1b, f2w, f2b):
        s = h.shape[0]
        x = F.layer_norm(h, (h.shape[-1],), n1w, n1b, 1e-6)
        q, k, v = F.linear(x, qw, qb).reshape(s, 3, 16, -1).permute(1, 0, 2, 3).unbind(0)
        q, k = arch.apply_rotary_pos_emb_vision(q, k, cos, sin)
        length = s // n
        o = F.scaled_dot_product_attention(q.reshape(n, length, 16, -1).transpose(1, 2), k.reshape(n, length, 16, -1).transpose(1, 2),
                                           v.reshape(n, length, 16, -1).transpose(1, 2))
        h = h + F.linear(o.transpose(1, 2).reshape(s, -1), pw, pb)
        y = F.layer_norm(h, (h.shape[-1],), n2w, n2b, 1e-6)
        return h + F.linear(F.gelu(F.linear(y, f1w, f1b), approximate='tanh'), f2w, f2b)

    if compile_lm:
        rms_c = torch.compile(rms, dynamic=True); post_c = torch.compile(post, dynamic=True)
    if compile_vision:
        assert visual.blocks[0].attn.num_heads == 16
        vision_block_c = torch.compile(vision_block, dynamic=True)
        block_weights = [(b.norm1.weight, b.norm1.bias, b.attn.qkv.weight, b.attn.qkv.bias, b.attn.proj.weight, b.attn.proj.bias,
                          b.norm2.weight, b.norm2.bias, b.mlp.linear_fc1.weight, b.mlp.linear_fc1.bias, b.mlp.linear_fc2.weight,
                          b.mlp.linear_fc2.bias) for b in visual.blocks]
    mlp_weights = [(l.post_attention_layernorm.weight, l.mlp.gate_proj.weight, l.mlp.up_proj.weight, l.mlp.down_proj.weight) for l in layers]

    def vision(pixel_values, grid, key):
        return vision_core(pixel_values, layout_tensors(grid, key))

    def vision_core(pixel_values, st):
        with region('vision.patch_embed'):
            hidden = visual.patch_embed(pixel_values.type(visual.dtype)) + st['pos_embeds']
        with region('vision.blocks'):
            if compile_vision and st['uniform']:
                stats['compiled_vision_calls'] += 1
                for weights in block_weights:
                    hidden = vision_block_c(hidden, st['cos'], st['sin'], st['images'], *weights)
            else:
                stats['fallback_vision_calls'] += 1
                pe = (st['cos'], st['sin'])
                for block in visual.blocks:
                    hidden = block(hidden, cu_seqlens=st['cu_seqlens'], max_seqlen=st['max_seqlen'], position_embeddings=pe)
        with region('vision.merger'):
            return visual.merger(hidden)

    # Linear-attention layer with its element-wise glue compiled. Same operations, in the same order and precision,
    # as Qwen3_5GatedDeltaNet.forward for a prefill without cache; the two Triton kernels are called as before.
    first = layers[0].linear_attn
    key_dim, value_dim, head_k, head_v = first.key_dim, first.value_dim, first.head_k_dim, first.head_v_dim
    repeat = first.num_v_heads // first.num_k_heads; gate_eps = first.norm.variance_epsilon
    assert first.conv1d.bias is None and first.norm.activation == 'silu'

    def gdn_mid(mixed, b, a, a_log, dt_bias):
        mixed = mixed.transpose(1, 2)
        batch, length = mixed.shape[0], mixed.shape[1]
        query, key, value = torch.split(mixed, [key_dim, key_dim, value_dim], dim=-1)
        query = query.reshape(batch, length, -1, head_k); key = key.reshape(batch, length, -1, head_k)
        value = value.reshape(batch, length, -1, head_v)
        beta = b.sigmoid()
        g = -a_log.float().exp() * F.softplus(a.float() + dt_bias)
        if repeat > 1:
            query = query.repeat_interleave(repeat, dim=2); key = key.repeat_interleave(repeat, dim=2)
        return query, key, value, g, beta

    def gdn_post(core, z, norm_weight, out_weight):
        batch, length = core.shape[0], core.shape[1]
        dtype = core.dtype
        h = core.reshape(-1, head_v).to(torch.float32)
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + gate_eps)
        h = norm_weight * h.to(dtype)
        h = (h * F.silu(z.reshape(-1, head_v).to(torch.float32))).to(dtype)
        return F.linear(h.reshape(batch, length, -1), out_weight)

    def gdn_mid_act(mixed, b, a, a_log, dt_bias):                 # gdn_mid with the convolution's activation folded in
        return gdn_mid(F.silu(mixed), b, a, a_log, dt_bias)

    if fuse_gdn:
        gdn_mid_c = torch.compile(gdn_mid_act if fold_conv_activation else gdn_mid, dynamic=True)
        gdn_post_c = torch.compile(gdn_post, dynamic=True)
    assert not fold_conv_activation or (fuse_gdn and first.activation == 'silu')

    # ---- matrix multiplies that share an input: one wide multiply where the table says that is faster
    NO_MERGE = dict(mlp=False, gdn=False, att=False)
    plan = {}; gate_up_w = {}; in_all_w = {}; qkv_w = {}
    attention_ids = [i for i, kind in enumerate(kinds) if kind == 'full_attention']
    gdn_sizes = [first.in_proj_qkv.weight.shape[0], first.in_proj_z.weight.shape[0], first.in_proj_b.weight.shape[0], first.in_proj_a.weight.shape[0]]
    first_attn = layers[attention_ids[0]].self_attn
    att_sizes = [first_attn.q_proj.weight.shape[0], first_attn.k_proj.weight.shape[0], first_attn.v_proj.weight.shape[0]]
    if gemm_plan is not None:
        import json
        from pathlib import Path
        assert compile_lm and fuse_gdn and fuse_attention
        for row in json.loads(Path(gemm_plan).read_text()):
            n = row['length']
            choice = dict(mlp=row['gate_up_m'] < 0.95 * row['gate_up'],               # merge only for a clear gain (over 5 %)
                          gdn=row['inp_m'] + 0.02 * n / 1024 < 0.95 * row['inp'],     # the merged form needs one extra copy
                          att=row['att_m'] < 0.95 * row['att'])
            cost = (31 * ((row['gate_up_m'] if choice['mlp'] else row['gate_up']) + row['down'])
                    + 24 * ((row['inp_m'] if choice['gdn'] else row['inp']) + row['out'])
                    + 8 * ((row['att_m'] if choice['att'] else row['att']) + row['o']) + 0.014 * n)   # 0.014 ms per token: everything else
            plan[n] = dict(choice, cost=cost)
        if any(c['mlp'] for c in plan.values()):
            gate_up_w = {i: torch.cat([l.mlp.gate_proj.weight, l.mlp.up_proj.weight]).contiguous() for i, l in enumerate(layers[:last])}
        if any(c['gdn'] for c in plan.values()):
            in_all_w = {i: torch.cat([l.linear_attn.in_proj_qkv.weight, l.linear_attn.in_proj_z.weight, l.linear_attn.in_proj_b.weight,
                                      l.linear_attn.in_proj_a.weight]).contiguous() for i, l in enumerate(layers) if kinds[i] == 'linear_attention'}
        if any(c['att'] for c in plan.values()):
            qkv_w = {i: torch.cat([layers[i].self_attn.q_proj.weight, layers[i].self_attn.k_proj.weight,
                                   layers[i].self_attn.v_proj.weight]).contiguous() for i in attention_ids}
    stats['merged_multiplies'] = dict(mlp=len(gate_up_w), gdn=len(in_all_w), att=len(qkv_w))

    def post_merged(residual, mixed, w_post, w_gate_up, wd, w_next):
        h = residual + mixed
        n = rms(h, w_post)
        gate, up = F.linear(n, w_gate_up).chunk(2, dim=-1)
        h = h + F.linear(F.silu(gate) * up, wd)
        return h, rms(h, w_next)

    if gate_up_w:
        post_merged_c = torch.compile(post_merged, dynamic=True)

    def gdn_fused(m, normed, i=None, merged=False):
        with region('gdn.in_proj'):
            if merged:
                mixed, z, b, a = F.linear(normed, in_all_w[i]).split(gdn_sizes, dim=-1)
                mixed = mixed.contiguous().transpose(1, 2)        # the convolution kernel reads a dense tensor
            else:
                mixed = F.linear(normed, m.in_proj_qkv.weight).transpose(1, 2)
                z = F.linear(normed, m.in_proj_z.weight); b = F.linear(normed, m.in_proj_b.weight); a = F.linear(normed, m.in_proj_a.weight)
        with region('gdn.conv'):
            mixed = arch.causal_conv1d_fn(mixed, m.conv1d.weight.squeeze(1), m.conv1d.bias,
                                          activation=None if fold_conv_activation else m.activation)
        with region('gdn.mid'):
            query, key, value, g, beta = gdn_mid_c(mixed, b, a, m.A_log, m.dt_bias)
        with region('gdn.kernel'):
            core, _ = arch.torch_chunk_gated_delta_rule(query, key, value, g=g, beta=beta, initial_state=None,
                                                        output_final_state=False, use_qk_l2norm_in_kernel=True, cu_seqlens=None)
        with region('gdn.post'):
            return gdn_post_c(core, z, m.norm.weight, m.out_proj.weight)

    # Full-attention layer with its element-wise glue compiled. Same steps as Qwen3_5Attention.forward for a prefill
    # without cache; the attention itself goes through the library's own call.
    head_dim = first_attn.head_dim
    assert first_attn.q_proj.bias is None and first_attn.k_proj.bias is None and first_attn.v_proj.bias is None and first_attn.o_proj.bias is None
    assert first_attn.q_norm.eps == eps and first_attn.k_norm.eps == eps

    def attn_pre(q_all, k_all, v_all, cos, sin, wq, wk):
        batch, length = q_all.shape[0], q_all.shape[1]
        query, gate = torch.chunk(q_all.reshape(batch, length, -1, head_dim * 2), 2, dim=-1)
        gate = gate.reshape(batch, length, -1)
        query = rms(query, wq).transpose(1, 2)
        key = rms(k_all.reshape(batch, length, -1, head_dim), wk).transpose(1, 2)
        value = v_all.reshape(batch, length, -1, head_dim).transpose(1, 2)
        query, key = arch.apply_rotary_pos_emb(query, key, cos, sin)
        return query, key, value, gate

    def attn_post(mixed, gate, w_out):
        batch, length = mixed.shape[0], mixed.shape[1]
        return F.linear(mixed.reshape(batch, length, -1) * torch.sigmoid(gate), w_out)

    if fuse_attention:
        attn_pre_c = torch.compile(attn_pre, dynamic=True); attn_post_c = torch.compile(attn_post, dynamic=True)
        attention_call = arch.ALL_ATTENTION_FUNCTIONS.get_interface(first_attn.config._attn_implementation, arch.eager_attention_forward)

    def attention_fused(a, normed, pe, i, merged):
        if merged:
            q_all, k_all, v_all = F.linear(normed, qkv_w[i]).split(att_sizes, dim=-1)
        else:
            q_all = F.linear(normed, a.q_proj.weight); k_all = F.linear(normed, a.k_proj.weight); v_all = F.linear(normed, a.v_proj.weight)
        query, key, value, gate = attn_pre_c(q_all, k_all, v_all, pe[0], pe[1], a.q_norm.weight, a.k_norm.weight)
        mixed, _ = attention_call(a, query, key, value, None, dropout=0.0, scaling=a.scaling)
        return attn_post_c(mixed, gate, a.o_proj.weight)

    def mixer(i, layer, normed, pe, choice=NO_MERGE):
        if kinds[i] == 'linear_attention':
            if fuse_gdn:
                return gdn_fused(layer.linear_attn, normed, i, choice['gdn'])
            with region('gdn.module'):
                return layer.linear_attn(hidden_states=normed, cache_params=None, attention_mask=None)
        with region('attention'):
            if fuse_attention:
                return attention_fused(layer.self_attn, normed, pe, i, choice['att'])
            return layer.self_attn(hidden_states=normed, position_embeddings=pe, attention_mask=None, past_key_values=None)[0]

    # ---- tuned matrix multiplies: the language model's large products go to the GPU library directly (ltgemm.py) with
    # the algorithm that tune_gemm.py found fastest for that shape and padded length among those whose result is
    # bit-identical to F.linear. Everything between the products is the same compiled element-wise code as before,
    # only cut at the products. The 8 full-attention layers are left as they are.
    tuned_entries = None
    if tuned_gemm is not None:
        import json
        from pathlib import Path
        from . import ltgemm
        assert compile_lm and fuse_gdn and not fuse_attention and not fold_conv_activation and gemm_plan is None
        tuned_table = json.loads(Path(tuned_gemm).read_text())
        tuned_entries = tuned_table['entries']
        lt = ltgemm.Lt(torch)
        problems = {}
        stats['tuned_multiplies'] = dict(tuned=0, library_choice=0, merged_mlp_lengths=[])

        def tuned_ms(role, rows):
            e = tuned_entries.get(role, {}).get(str(rows))
            return None if e is None else (e['best_ms'] if e['config'] else e['default_ms'])

        def merged_mlp(rows):                     # one wide gate+up product: only where it is bit-identical and clearly faster
            e = tuned_entries.get('mlp_gate_up', {}).get(str(rows))
            separate = tuned_ms('mlp_gate', rows)
            return bool(e and separate and e['merged_identical_to_separate'] and tuned_ms('mlp_gate_up', rows) < 0.97 * 2 * separate)

        gate_up_tuned = {}
        if any(merged_mlp(int(r)) for r in tuned_entries.get('mlp_gate_up', {})):
            gate_up_tuned = {i: torch.cat([l.mlp.gate_proj.weight, l.mlp.up_proj.weight]).contiguous() for i, l in enumerate(layers[:last])}

        def mm(role, x, w):                       # x (1, rows, k) -> (1, rows, n), like F.linear(x, w)
            rows = x.shape[1]; n, k = w.shape
            assert x.is_contiguous() and x.dtype == torch.bfloat16 and x.shape[0] == 1 and x.shape[2] == k, (role, x.shape, x.dtype)
            hit = problems.get((role, rows))
            if hit is None:
                e = tuned_entries.get(role, {}).get(str(rows))
                config = tuple(e['config']) if e and e['config'] else None
                problem = lt.problem(n, k, rows)
                hit = problems[(role, rows)] = (problem,) + tuple(lt.configure(problem, config))
                stats['tuned_multiplies']['tuned' if config else 'library_choice'] += 1
            problem, algo, workspace = hit
            out = torch.empty((1, rows, n), dtype=x.dtype, device=x.device)
            lt.matmul(problem, w, x, out, algo, workspace)
            return out

        # The original compiled function `post` adds residual + mixed + MLP output in 32-bit and rounds once. Cutting it
        # at the products must keep exactly that: the first piece only returns the normed input of the MLP, and the last
        # piece redoes residual + mixed before adding the MLP output for bit-exact equivalence.
        def first_norm(residual, mixed, w):
            return rms(residual + mixed, w)

        def finish(residual, mixed, down, w_next):
            h = residual + mixed
            h = h + down
            return h, rms(h, w_next)

        def silu_mul(gate, up):
            return F.silu(gate) * up

        def gdn_post_pre(core, z, norm_weight):                   # gdn_post without its final product
            batch, length = core.shape[0], core.shape[1]
            dtype = core.dtype
            h = core.reshape(-1, head_v).to(torch.float32)
            h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + gate_eps)
            h = norm_weight * h.to(dtype)
            h = (h * F.silu(z.reshape(-1, head_v).to(torch.float32))).to(dtype)
            return h.reshape(batch, length, -1)

        first_norm_c = torch.compile(first_norm, dynamic=True); finish_c = torch.compile(finish, dynamic=True)
        silu_mul_c = torch.compile(silu_mul, dynamic=True)
        gdn_post_pre_c = torch.compile(gdn_post_pre, dynamic=True)

        def gdn_tuned(m, normed):
            mixed = mm('gdn_qkv', normed, m.in_proj_qkv.weight).transpose(1, 2)
            z = mm('gdn_z', normed, m.in_proj_z.weight)
            b = F.linear(normed, m.in_proj_b.weight); a = F.linear(normed, m.in_proj_a.weight)
            mixed = arch.causal_conv1d_fn(mixed, m.conv1d.weight.squeeze(1), m.conv1d.bias, activation=m.activation)
            query, key, value, g, beta = gdn_mid_c(mixed, b, a, m.A_log, m.dt_bias)
            core, _ = arch.torch_chunk_gated_delta_rule(query, key, value, g=g, beta=beta, initial_state=None,
                                                        output_final_state=False, use_qk_l2norm_in_kernel=True, cu_seqlens=None)
            return mm('proj_out', gdn_post_pre_c(core, z, m.norm.weight).contiguous(), m.out_proj.weight)

        def language_tuned(embeds, position_ids, last_index):
            rows = embeds.shape[1]
            wide = merged_mlp(rows)
            if wide and rows not in stats['tuned_multiplies']['merged_mlp_lengths']:
                stats['tuned_multiplies']['merged_mlp_lengths'].append(rows)
            pe = lm.rotary_emb(embeds, position_ids)
            hidden = embeds
            normed = rms_c(hidden, layers[0].input_layernorm.weight)
            for i in range(last):
                if kinds[i] == 'linear_attention':
                    mixed = gdn_tuned(layers[i].linear_attn, normed)
                else:
                    mixed = layers[i].self_attn(hidden_states=normed, position_embeddings=pe, attention_mask=None, past_key_values=None)[0]
                w_post, w_gate, w_up, w_down = mlp_weights[i]
                n = first_norm_c(hidden, mixed, w_post)
                if wide:
                    gate, up = mm('mlp_gate_up', n, gate_up_tuned[i]).chunk(2, dim=-1)
                else:
                    gate = mm('mlp_gate', n, w_gate); up = mm('mlp_gate', n, w_up)
                down = mm('mlp_down', silu_mul_c(gate, up).contiguous(), w_down)
                hidden, normed = finish_c(hidden, mixed, down, layers[i + 1].input_layernorm.weight)
            layer = layers[last]
            mixed = mixer(last, layer, normed, pe)
            tail = hidden.index_select(1, last_index) + mixed.index_select(1, last_index)
            tail = tail + layer.mlp(layer.post_attention_layernorm(tail))
            return F.linear(lm.norm(tail)[0, 0], head_rows)

        pipe.lean_debug = dict(mm=mm, first_norm_c=first_norm_c, finish_c=finish_c, silu_mul_c=silu_mul_c, post_c=post_c, gdn_tuned=gdn_tuned, gdn_fused=gdn_fused,
                               gdn_post_c=gdn_post_c, gdn_post_pre_c=gdn_post_pre_c, mlp_weights=mlp_weights, layers=layers, kinds=kinds)

    def language(embeds, position_ids, last_index):
        if tuned_entries is not None:
            return language_tuned(embeds, position_ids, last_index)
        choice = plan.get(embeds.shape[1], NO_MERGE)              # fixed per padded length, so fixed per graph
        with region('lm.rotary'):
            pe = lm.rotary_emb(embeds, position_ids)
        hidden = embeds
        if compile_lm:
            with region('lm.first_norm'):
                normed = rms_c(hidden, layers[0].input_layernorm.weight)
            for i in range(last):
                mixed = mixer(i, layers[i], normed, pe, choice)
                with region('lm.norm_mlp'):
                    if choice['mlp']:
                        w_post, _, _, w_down = mlp_weights[i]
                        hidden, normed = post_merged_c(hidden, mixed, w_post, gate_up_w[i], w_down, layers[i + 1].input_layernorm.weight)
                    else:
                        hidden, normed = post_c(hidden, mixed, *mlp_weights[i], layers[i + 1].input_layernorm.weight)
        else:
            for i in range(last):
                hidden = layers[i](hidden, position_embeddings=pe, attention_mask=None, position_ids=None, past_key_values=None)
            normed = layers[last].input_layernorm(hidden)
        layer = layers[last]
        mixed = mixer(last, layer, normed, pe, choice)
        # only the final real token can reach the answer from here on
        with region('lm.tail'):
            tail = hidden.index_select(1, last_index) + mixed.index_select(1, last_index)
            tail = tail + layer.mlp(layer.post_attention_layernorm(tail))
            return F.linear(lm.norm(tail)[0, 0], head_rows)

    # ------------------------------------------------------------------ CUDA graphs
    # Limits of the CUDA graph caches.
    vision_graph_cap = int(os.environ.get('GLANCER_VISION_GRAPHS', '96'))
    default_reserve_gib = float(os.environ.get('GLANCER_RESERVE_GIB', '12'))
    collect_on_drop = os.environ.get('GLANCER_MAKE_ROOM_GC', '1') == '1'

    def make_room(reserve_gib=default_reserve_gib):
        """Every cached graph keeps its own GPU memory. Before capturing another one, drop the graphs used longest ago
        while less than `reserve_gib` is free (the full panel has many more lengths and image layouts than the small set)."""
        import gc
        dropped = False
        if drop_policy == 'all':                    # test only: no partial drops, every cached graph goes at once
            count = len(language_graphs) + len(segment_graphs) + len(vision_graphs) + len(prefix_graphs) + len(suffix_graphs)
            if count and torch.cuda.mem_get_info()[0] < reserve_gib * 2 ** 30:
                language_graphs.clear(); segment_graphs.clear(); vision_graphs.clear(); prefix_graphs.clear(); suffix_graphs.clear()
                gc.collect(); torch.cuda.empty_cache()
                stats['graph_flushes'] = stats.get('graph_flushes', 0) + 1; stats['graphs_dropped'] = stats.get('graphs_dropped', 0) + count
                print(f'TRACE flushed all {count} cached graphs; free now {torch.cuda.mem_get_info()[0] / 2 ** 30:.1f} GiB', flush=True)
                return True
            return False
        while torch.cuda.mem_get_info()[0] < reserve_gib * 2 ** 30:
            before = segments() if trace_drops else None
            if language_graphs:
                key, gone = language_graphs.popitem(last=False); kind = 'language'
                label = f'{key} tokens, capture #{numbered.get(id(gone[0]))}, pool {gone[0].pool()}'
            elif segment_graphs:
                key = next(iter(segment_graphs)); gone = segment_graphs.pop(key); kind = 'segment'; label = f'{key} tokens'
            elif vision_graphs:
                key, gone = vision_graphs.popitem(last=False); kind = 'vision'; label = f'capture #{numbered.get(id(gone[0]))}, pool {gone[0].pool()}'
            else:
                break
            del gone
            stats['graphs_dropped'] = stats.get('graphs_dropped', 0) + 1
            stats['dropped_' + kind] = stats.get('dropped_' + kind, 0) + 1
            if collect_on_drop:
                gc.collect()
            torch.cuda.empty_cache(); dropped = True
            if trace_drops:
                print(f'TRACE dropped one {kind} graph ({label}); free now {torch.cuda.mem_get_info()[0] / 2 ** 30:.1f} GiB', flush=True)
                after = segments()
                for address, (size, pool, kind_of_segment, stream) in sorted(before.items()):
                    if address not in after:
                        print(f'TRACE   released segment {address:#x} +{size / 2 ** 20:.1f} MiB, pool {pool}, {kind_of_segment}, stream {stream}', flush=True)
                replay_all('after the drop')
        return dropped

    def segments():
        return {s['address']: (s['total_size'], tuple(s['segment_pool_id']), s['segment_type'], s['stream']) for s in torch.cuda.memory_snapshot()}

    # drop_all=True (streaming mode): flush all cached graphs together when GPU memory runs low.
    drop_policy = 'all' if drop_all else os.environ.get('GLANCER_DROP_POLICY', 'lru')

    # Debug options (disabled by default).
    trace_drops = os.environ.get('GLANCER_DROP_TRACE') == '1'
    check_inputs = os.environ.get('GLANCER_CHECK_INPUTS') == '1'
    numbered = {}; capture_number = [0]

    def replay_all(when):
        for size, entry in list(language_graphs.items()):
            print(f'TRACE   {when}: replaying language graph {size} tokens (capture #{numbered.get(id(entry[0]))}, pool {entry[0].pool()}, '
                  f'inputs at {entry[1].data_ptr():#x} {entry[2].data_ptr():#x} {entry[3].data_ptr():#x}, output at {entry[4].data_ptr():#x})', flush=True)
            entry[0].replay(); torch.cuda.synchronize()
        for n, entry in enumerate(list(vision_graphs.values())):
            print(f'TRACE   {when}: replaying vision graph {n} (capture #{numbered.get(id(entry[0]))})', flush=True)
            entry[0].replay(); torch.cuda.synchronize()
        print(f'TRACE   {when}: every cached graph replayed without an error ({len(language_graphs)} language, {len(vision_graphs)} vision)', flush=True)

    trace_streams = os.environ.get('GLANCER_STREAM_TRACE') == '1'
    known_shared = set()

    def shared_on_capture_stream(with_traces):
        target = torch.cuda.graph.default_capture_stream.cuda_stream
        snap = torch.cuda.memory._snapshot() if with_traces else dict(segments=torch.cuda.memory_snapshot(), device_traces=[])
        last_alloc = {}
        for trace in snap['device_traces']:
            for e in trace:
                if e.get('action') == 'alloc':
                    last_alloc[e['addr']] = e
        found = []
        for s in snap['segments']:
            if tuple(s.get('segment_pool_id', ())) == (0, 0) and s['stream'] == target:
                for b in s['blocks']:
                    if b['state'] == 'active_allocated':
                        frames = (b.get('frames') or last_alloc.get(b['address'], {}).get('frames') or [])
                        path = ' < '.join(f"{f['filename'].split('/')[-1]}:{f['line']} {f['name']}" for f in frames
                                          if 'site-packages/torch/' not in f['filename'])[:600]
                        found.append((s['address'], s['total_size'], b['address'], b['size'], path))
        return found

    def capture(fn, *static_inputs):
        dropped = make_room()
        side = torch.cuda.Stream(); side.wait_stream(torch.cuda.current_stream())
        same_stream = (trace_streams and torch.cuda.graph.default_capture_stream is not None
                       and side.cuda_stream == torch.cuda.graph.default_capture_stream.cuda_stream)
        if trace_streams:                           # allocation stack traces for everything this capture allocates
            torch.cuda.memory._record_memory_history(enabled='all', context='all', stacks='python', max_entries=3_000_000)
        with torch.cuda.stream(side):
            for _ in range(3):                      # everything lazy (kernel compilation, handles) happens before capture
                fn(*static_inputs)
        torch.cuda.current_stream().wait_stream(side); torch.cuda.synchronize()
        if trace_drops and dropped:
            replay_all('after the warm-up runs of the next capture')
        graph = torch.cuda.CUDAGraph()
        with (torch.cuda.graph(graph, check_input_liveness=True) if check_inputs else torch.cuda.graph(graph)):
            output = fn(*static_inputs)
        capture_number[0] += 1; numbered[id(graph)] = capture_number[0]
        if trace_streams:
            left = shared_on_capture_stream(False)
            fresh = [b for b in left if b[2] not in known_shared]
            if fresh:
                left = shared_on_capture_stream(True); fresh = [b for b in left if b[2] not in known_shared]
            if same_stream or fresh:
                print(f'STREAM capture #{capture_number[0]}: warm-up ran on the capture stream: {same_stream}; blocks allocated in shared memory '
                      f'on the capture stream: {len(left)}, new: {len(fresh)}; free GPU memory {torch.cuda.mem_get_info()[0] / 2 ** 30:.1f} GiB', flush=True)
                for segment, segment_size, address, size, path in fresh[:12]:
                    print(f'STREAM    block {address:#x} {size / 2 ** 20:.3f} MiB in segment {segment:#x} (+{segment_size / 2 ** 20:.0f} MiB)  allocated by: {path}', flush=True)
            known_shared.clear(); known_shared.update(b[2] for b in left)
            torch.cuda.memory._record_memory_history(enabled=None)
        if trace_drops and dropped:
            print(f'TRACE captured graph #{capture_number[0]}', flush=True)
            replay_all('after the next capture')
        return graph, output

    vision_graphs = collections.OrderedDict(); language_graphs = collections.OrderedDict()
    stats.update(vision_graphs=0, language_graphs=0, language_buckets=[], replays=0)

    def vision_replay(pixel_values, grid, key):
        entry = vision_graphs.get(key)
        if entry is None:
            st = layout_tensors(grid, key)
            static = pixel_values.clone()
            graph, output = capture(lambda pv: vision_core(pv, st), static)
            entry = vision_graphs[key] = (graph, static, output); stats['vision_graphs'] += 1
            if drop_policy != 'all' and len(vision_graphs) > vision_graph_cap:
                vision_graphs.popitem(last=False); stats['vision_evicted'] = stats.get('vision_evicted', 0) + 1
        else:
            vision_graphs.move_to_end(key)
        graph, static, output = entry
        static.copy_(pixel_values); graph.replay()
        return output

    def padded_size(length):
        # Pad to the next multiple of `bucket`.
        return max(bucket, -(-length // bucket) * bucket)

    def language_replay(embeds, position_ids, length):
        size = padded_size(length)
        entry = language_graphs.get(size)
        if entry is None:
            static_embeds = torch.zeros(1, size, embeds.shape[-1], dtype=embeds.dtype, device='cuda')
            static_positions = torch.arange(size, device='cuda').view(1, 1, size).expand(3, 1, size).contiguous()
            static_last = torch.zeros(1, dtype=torch.long, device='cuda')
            static_embeds[:, :length].copy_(embeds); static_positions[:, :, :length].copy_(position_ids); static_last.fill_(length - 1)
            graph, output = capture(language, static_embeds, static_positions, static_last)
            entry = language_graphs[size] = (graph, static_embeds, static_positions, static_last, output)
            stats['language_graphs'] += 1; stats['language_buckets'].append(size)
        else:
            language_graphs.move_to_end(size)
        graph, static_embeds, static_positions, static_last, output = entry
        static_embeds[:, :length].copy_(embeds); static_positions[:, :, :length].copy_(position_ids); static_last.fill_(length - 1)
        graph.replay(); stats['replays'] += 1
        return output

    # ------------------------------------------------------------------ split forward for overlapping requests (overlap.py)
    # A request whose leading images are already known: the language model is run ahead of time over the known part
    # (the "prefix": labels + kept images) and its state is kept; when the request arrives only the rest (the "suffix":
    # new images + question) is computed, starting from that state. The operations are those of `language`, cut in two:
    #   linear-attention layer: the suffix starts from the prefix's recurrent state, and its convolution also reads the
    #                           last (kernel - 1) inputs of the prefix;
    #   full-attention layer:   the suffix tokens attend to the prefix's keys and values as well as to their own.
    # The model is causal, so the prefix's state does not depend on what follows it.
    conv_tail = first.conv1d.weight.shape[-1] - 1
    attention_interface = arch.ALL_ATTENTION_FUNCTIONS.get_interface(first_attn.config._attn_implementation, arch.eager_attention_forward)

    def split_gdn(m, normed, i, merged, carry, keep):
        if merged:
            lin, z, b, a = F.linear(normed, in_all_w[i]).split(gdn_sizes, dim=-1)
            lin = lin.contiguous()                             # the convolution kernel reads a dense tensor
        else:
            lin = F.linear(normed, m.in_proj_qkv.weight)
            z = F.linear(normed, m.in_proj_z.weight); b = F.linear(normed, m.in_proj_b.weight); a = F.linear(normed, m.in_proj_a.weight)
        tail = lin[:, -conv_tail:] if keep else None
        if carry is not None:
            lin = torch.cat([carry[0], lin], dim=1)
        mixed = arch.causal_conv1d_fn(lin.transpose(1, 2), m.conv1d.weight.squeeze(1), m.conv1d.bias,
                                      activation=None if fold_conv_activation else m.activation)
        if carry is not None:
            mixed = mixed[:, :, conv_tail:]
        query, key, value, g, beta = gdn_mid_c(mixed, b, a, m.A_log, m.dt_bias)
        core, final = arch.torch_chunk_gated_delta_rule(query, key, value, g=g, beta=beta, initial_state=None if carry is None else carry[1],
                                                        output_final_state=keep, use_qk_l2norm_in_kernel=True, cu_seqlens=None)
        return gdn_post_c(core, z, m.norm.weight, m.out_proj.weight), tail, final

    def split_attention(a, normed, pe, i, merged, carry, keys_only=False):
        shape = normed.shape[:-1]
        if fuse_attention:
            if merged:
                q_all, k_all, v_all = F.linear(normed, qkv_w[i]).split(att_sizes, dim=-1)
            else:
                q_all = F.linear(normed, a.q_proj.weight); k_all = F.linear(normed, a.k_proj.weight); v_all = F.linear(normed, a.v_proj.weight)
            query, key, value, gate = attn_pre_c(q_all, k_all, v_all, pe[0], pe[1], a.q_norm.weight, a.k_norm.weight)
        else:                                                  # the steps of Qwen3_5Attention.forward
            query, gate = torch.chunk(a.q_proj(normed).view(*shape, -1, head_dim * 2), 2, dim=-1)
            gate = gate.reshape(*shape, -1)
            query = a.q_norm(query).transpose(1, 2)
            key = a.k_norm(a.k_proj(normed).view(*shape, -1, head_dim)).transpose(1, 2)
            value = a.v_proj(normed).view(*shape, -1, head_dim).transpose(1, 2)
            query, key = arch.apply_rotary_pos_emb(query, key, pe[0], pe[1])
        if keys_only:
            return None, key, value
        own_key, own_value = key, value
        mask = None
        if carry is not None:
            key = torch.cat([carry[0], key], dim=2); value = torch.cat([carry[1], value], dim=2); mask = carry[2]
        mixed, _ = attention_interface(a, query, key, value, mask, dropout=0.0, scaling=a.scaling)
        if fuse_attention:
            return attn_post_c(mixed, gate, a.o_proj.weight), own_key, own_value
        return a.o_proj(mixed.reshape(*shape, -1).contiguous() * torch.sigmoid(gate)), own_key, own_value

    def split_post(i, hidden, mixed, choice):
        if choice['mlp']:
            w_post, _, _, w_down = mlp_weights[i]
            return post_merged_c(hidden, mixed, w_post, gate_up_w[i], w_down, layers[i + 1].input_layernorm.weight)
        return post_c(hidden, mixed, *mlp_weights[i], layers[i + 1].input_layernorm.weight)

    def language_prefix(embeds, position_ids):
        """State after the prefix: per linear-attention layer the convolution tail and the recurrent state, per
        full-attention layer the keys and values. Returns (tails + [key, value, ...], recurrent states)."""
        choice = plan.get(embeds.shape[1], NO_MERGE)
        pe = lm.rotary_emb(embeds, position_ids)
        hidden = embeds
        normed = rms_c(hidden, layers[0].input_layernorm.weight)
        tails = []; states = []; keys = []
        for i in range(last + 1):
            if kinds[i] == 'linear_attention':
                mixed, tail, final = split_gdn(layers[i].linear_attn, normed, i, choice['gdn'], None, True)
                tails.append(tail); states.append(final)
            else:                                              # the last layer's own output is not needed, only what it leaves behind
                mixed, key, value = split_attention(layers[i].self_attn, normed, pe, i, choice['att'], None, keys_only=i == last)
                keys += [key, value]
            if i < last:
                hidden, normed = split_post(i, hidden, mixed, choice)
        return tails + keys, states

    def language_suffix(embeds, position_ids, last_index, carried, states, mask):
        choice = plan.get(embeds.shape[1], NO_MERGE)
        pe = lm.rotary_emb(embeds, position_ids)
        hidden = embeds
        normed = rms_c(hidden, layers[0].input_layernorm.weight)
        g = 0; a = len(states)                                 # `carried`: one tail per linear-attention layer, then key, value pairs
        for i in range(last + 1):
            if kinds[i] == 'linear_attention':
                mixed, _, _ = split_gdn(layers[i].linear_attn, normed, i, choice['gdn'], (carried[g], states[g]), False); g += 1
            else:
                mixed, _, _ = split_attention(layers[i].self_attn, normed, pe, i, choice['att'], (carried[a], carried[a + 1], mask)); a += 2
            if i < last:
                hidden, normed = split_post(i, hidden, mixed, choice)
        layer = layers[last]
        tail = hidden.index_select(1, last_index) + mixed.index_select(1, last_index)
        tail = tail + layer.mlp(layer.post_attention_layernorm(tail))
        return F.linear(lm.norm(tail)[0, 0], head_rows)

    def suffix_mask(prefix_length, size):
        """True where a suffix token may look: every prefix token, and suffix tokens up to itself."""
        columns = torch.arange(prefix_length + size, device='cuda')[None, :]
        return (columns <= torch.arange(size, device='cuda')[:, None] + prefix_length)[None, None]

    def pack(tensors):
        return torch.cat([t.reshape(-1) for t in tensors])

    def unpack(flat, shapes):
        out = []; at = 0
        for shape in shapes:
            n = int(np.prod(shape)); out.append(flat.narrow(0, at, n).view(shape)); at += n
        return out

    prefix_graphs = collections.OrderedDict(); suffix_graphs = collections.OrderedDict()
    stats.update(prefix_graphs=0, suffix_graphs=0, prefix_replays=0, suffix_replays=0)

    def prefix_replay(embeds, position_ids):
        """Runs the prefix (its exact length, no padding: padding would move the recurrent state on). Returns the state
        as two flat tensors plus their layout. The tensors belong to the graph: copy them before the next call."""
        assert drop_policy == 'all' and graphs and compile_lm and fuse_gdn and tuned_entries is None
        length = embeds.shape[1]; assert length >= conv_tail
        entry = prefix_graphs.get(length)
        if entry is None:
            static_embeds = embeds.clone(); static_positions = position_ids.clone()
            carried, states = language_prefix(static_embeds, static_positions)                # one plain run for the shapes
            shapes = ([tuple(t.shape) for t in carried], [tuple(s.shape) for s in states])
            graph, (flat, flat_states) = capture(lambda e, p: tuple(pack(part) for part in language_prefix(e, p)), static_embeds, static_positions)
            entry = prefix_graphs[length] = (graph, static_embeds, static_positions, flat, flat_states, shapes)
            stats['prefix_graphs'] += 1
        else:
            prefix_graphs.move_to_end(length)
        graph, static_embeds, static_positions, flat, flat_states, shapes = entry
        static_embeds.copy_(embeds); static_positions.copy_(position_ids)
        graph.replay(); stats['prefix_replays'] += 1
        return flat, flat_states, shapes

    def suffix_replay(embeds, position_ids, length, prefix_length, flat, flat_states, shapes):
        size = padded_size(length); key = (prefix_length, size)
        entry = suffix_graphs.get(key)
        if entry is None:
            static_embeds = torch.zeros(1, size, embeds.shape[-1], dtype=embeds.dtype, device='cuda')
            static_positions = torch.arange(size, device='cuda').view(1, 1, size).expand(3, 1, size).contiguous()
            static_last = torch.zeros(1, dtype=torch.long, device='cuda')
            static_flat = flat.clone(); static_states = flat_states.clone(); mask = suffix_mask(prefix_length, size)
            static_embeds[:, :length].copy_(embeds); static_positions[:, :, :length].copy_(position_ids); static_last.fill_(length - 1)
            graph, output = capture(lambda e, p, l, c, s: language_suffix(e, p, l, unpack(c, shapes[0]), unpack(s, shapes[1]), mask),
                                    static_embeds, static_positions, static_last, static_flat, static_states)
            entry = suffix_graphs[key] = (graph, static_embeds, static_positions, static_last, static_flat, static_states, output, mask)
            stats['suffix_graphs'] += 1
        else:
            suffix_graphs.move_to_end(key)
        graph, static_embeds, static_positions, static_last, static_flat, static_states, output, _ = entry
        static_embeds[:, :length].copy_(embeds); static_positions[:, :, :length].copy_(position_ids); static_last.fill_(length - 1)
        static_flat.copy_(flat); static_states.copy_(flat_states)
        graph.replay(); stats['suffix_replays'] += 1
        return output

    # Optional: the 8 full-attention mixers as TensorRT FP16 engines (see trt_attention.py). The language model is then
    # replayed as 9 graph segments (the linear-attention layers and all norm/MLP parts) with an engine call between them.
    # Segment outputs are written at fixed addresses, so engines read and write the graphs' buffers directly.
    attention_engines = None
    attention_layers = [i for i, kind in enumerate(kinds) if kind == 'full_attention']
    if trt_attention:
        assert graphs and compile_lm and attention_layers[-1] == last
        import trt_attention as attention_module
        attention_engines = attention_module.prepare(pipe)
        stats.update(tensorrt_attention_calls=0, segment_graphs=0, tensorrt_attention_fallback_calls=0)

    def segment_first(embeds, position_ids):
        pe = lm.rotary_emb(embeds, position_ids)
        hidden = embeds
        normed = rms_c(hidden, layers[0].input_layernorm.weight)
        for i in range(attention_layers[0]):
            hidden, normed = post_c(hidden, mixer(i, layers[i], normed, pe), *mlp_weights[i], layers[i + 1].input_layernorm.weight)
        return hidden, normed.to(torch.float16), pe[0].to(torch.float16), pe[1].to(torch.float16)

    def segment_middle(a, b):           # finish attention layer a, then the linear-attention layers up to attention layer b
        def run(hidden, mixed16):
            hidden, normed = post_c(hidden, mixed16.to(hidden.dtype), *mlp_weights[a], layers[a + 1].input_layernorm.weight)
            for i in range(a + 1, b):
                hidden, normed = post_c(hidden, mixer(i, layers[i], normed, None), *mlp_weights[i], layers[i + 1].input_layernorm.weight)
            return hidden, normed.to(torch.float16)
        return run

    def segment_last(hidden, mixed16, last_index):
        layer = layers[last]
        tail = hidden.index_select(1, last_index) + mixed16.to(hidden.dtype).index_select(1, last_index)
        tail = tail + layer.mlp(layer.post_attention_layernorm(tail))
        return F.linear(lm.norm(tail)[0, 0], head_rows)

    segment_graphs = {}

    def language_replay_segments(embeds, position_ids, length):
        size = max(bucket, -(-length // bucket) * bucket)
        entry = segment_graphs.get(size)
        fresh = entry is None
        if fresh:
            static_embeds = torch.zeros(1, size, embeds.shape[-1], dtype=embeds.dtype, device='cuda')
            static_positions = torch.arange(size, device='cuda').view(1, 1, size).expand(3, 1, size).contiguous()
            static_last = torch.zeros(1, dtype=torch.long, device='cuda')
            static_embeds[:, :length].copy_(embeds); static_positions[:, :, :length].copy_(position_ids); static_last.fill_(length - 1)
            first, (hidden, normed16, cos16, sin16) = capture(segment_first, static_embeds, static_positions)
            first.replay()                      # a captured graph has not run yet; give the next stage real values
            steps = []; logits = None
            for j, a in enumerate(attention_layers):
                mixed16 = torch.zeros(1, size, embeds.shape[-1], dtype=torch.float16, device='cuda')
                attention_engines[a](normed16, cos16, sin16, mixed16)
                if a != last:
                    graph, (hidden_next, normed_next) = capture(segment_middle(a, attention_layers[j + 1]), hidden, mixed16)
                    graph.replay()
                    steps.append((a, normed16, mixed16, graph)); hidden, normed16 = hidden_next, normed_next
                else:
                    graph, logits = capture(segment_last, hidden, mixed16, static_last)
                    steps.append((a, normed16, mixed16, graph))
            entry = segment_graphs[size] = (static_embeds, static_positions, static_last, first, cos16, sin16, steps, logits)
            stats['segment_graphs'] += 1 + len(steps)
        static_embeds, static_positions, static_last, first, cos16, sin16, steps, logits = entry
        static_embeds[:, :length].copy_(embeds); static_positions[:, :, :length].copy_(position_ids); static_last.fill_(length - 1)
        first.replay()
        for a, normed16, mixed16, graph in steps:
            attention_engines[a](normed16, cos16, sin16, mixed16); graph.replay()
        stats['tensorrt_attention_calls'] += len(steps); stats['replays'] += 1
        return logits

    # Optional: vision encoder as a TensorRT FP16 engine (see trt_vision.py) for requests whose images share one size.
    engine = None
    if trt_vision:
        import trt_vision as trt_module
        engine = trt_module.prepare(pipe)
        stats.update(tensorrt_vision_calls=0, tensorrt_fallback_calls=0)

    def vision_tensorrt(pixel_values, grid, key):
        st = layout_tensors(grid, key)
        if st['uniform'] and st['images'] <= trt_module.MAX_IMAGES:
            n, patches, pos, cos, sin = trt_module.layout_inputs(pipe, st)
            if patches % 4 == 0 and 16 <= patches <= trt_module.MAX_PATCHES:
                stats['tensorrt_vision_calls'] += 1
                return engine(pixel_values.reshape(n, patches, -1), pos, cos, sin).reshape(n * patches // 4, -1)
        stats['tensorrt_fallback_calls'] += 1
        return vision_replay(pixel_values, grid, key) if graphs else vision_core(pixel_values, st)

    def forward(inputs):
        with torch.inference_mode():
            ids = inputs['input_ids']; length = ids.shape[1]
            with region('embed'):
                embeds = lm.embed_tokens(ids)
            if engine is not None:
                merged = vision_tensorrt(inputs['pixel_values'], inputs['image_grid_thw'], inputs['_layout'])
            elif graphs:
                merged = vision_replay(inputs['pixel_values'], inputs['image_grid_thw'], inputs['_layout'])
            else:
                merged = vision(inputs['pixel_values'], inputs['image_grid_thw'], inputs['_layout'])
            with region('scatter'):
                embeds = embeds.masked_scatter((ids == image_token_id).unsqueeze(-1), merged.to(embeds.dtype))
            if attention_engines is not None and padded_size(length) <= attention_module.MAX_TOKENS:
                logits = language_replay_segments(embeds, inputs['position_ids'], length)
            elif graphs:
                if attention_engines is not None:       # prompt longer than the engines accept: the plain lean_graph2 path
                    stats['tensorrt_attention_fallback_calls'] += 1
                logits = language_replay(embeds, inputs['position_ids'], length)
            else:
                logits = language(embeds, inputs['position_ids'], torch.full((1,), length - 1, dtype=torch.long, device='cuda'))
            return logits.float() + pipe.bias

    pipe.forward = forward
    pipe.lean_stats = stats
    pipe.lean_parts = dict(layout_tensors=layout_tensors, vision_core=vision_core, vision_replay=vision_replay,
                           language_replay=language_replay, language=language, language_prefix=language_prefix,
                           language_suffix=language_suffix, suffix_mask=suffix_mask, prefix_replay=prefix_replay, suffix_replay=suffix_replay)
