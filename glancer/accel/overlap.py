"""Reuse between consecutive requests of one camera stream (closed-loop deployment).

In a closed loop the next request repeats most images of the previous one: with 8 images per request, the last 6 come
again, moved to the front, and 2 new ones are appended. The caller still sends all images each time.

What is reused, and when the work is done:
  * image features: the vision encoder handles every image on its own, so the features of repeated images are kept;
  * language model: it reads the prompt left to right, so nothing of the previous request's pass stays valid (the
    dropped images sat in front). But the repeated images are known before the next request arrives, and the GPU is
    idle between requests. In that pause `prepare_next()` runs the language model over the known part of the next
    prompt (labels + repeated images) and keeps its state. When the request arrives, only the new images and the
    question text are computed (`lean.py`, "split forward"). Same model, same inputs, the pass is only cut in two.

A request that does not match what was prepared (first request of a stream, different frames, different labels) takes
the normal path, so the worst case is the latency of the underlying variant.

Recognising repeated frames: the bytes of the incoming frames are compared with a private copy of the expected ones.

Multi-layout streaming support. Three numbers
describe a stream:
    views  v   cameras per time step
    queue  l   frames of every camera in one request. A request holds v x l images, oldest time step first, the
               cameras of one time step next to each other (the order used in training)
    new    n   frames per camera that a request adds, 0 < n <= l; the other l - n are repeated from the request before
               (n = l: nothing is repeated and every request is computed in full)
All three can be set directly: `install(..., views=, queue=, new=)` and, at any time between two requests,
`pipe.overlap_configure(views=, queue=, new=)`. What is not set is read from the request: the cameras from the image
labels ("...; camera: NAME:", no such label = one camera), the queue from the number of images.
`new` is one number when every request adds the same number of frames. If that number changes from request to request
and is not known beforehand, give several numbers, e.g. (1, 2, 3), or 'any' (every n from 1 to l - 1). The pause then
prepares one state per candidate: first the n the last request had, then the other n seen before (most recent first),
then the rest. On arrival the candidates are tried in that order (a candidate that does not fit is dropped at its
first frame) and the one whose frames match is used. Each state is computed exactly as with that n alone, so the
answer does not depend on how many candidates were prepared. The n a request really had is also read off a request
that fitted no candidate, by looking where its first frames sit in the request before, so a stream is followed even
if its n was not among the prepared ones. Cost: one pass over the repeated part per candidate, in the pause;
`prepare_next(limit)` prepares `limit` candidates per call (default `most`), likeliest first, so a service with short
pauses can stop after the first and go on only while it stays idle.
With views or queue set, a request of another size is computed in full and nothing is prepared after it.
Several streams on one model: `pipe.overlap_stream(name)` switches to a stream before its request or its preparation.
Every stream has its own last request, prepared states and n history; the model, the recorded GPU graphs and the kept
texts are shared, and the layout settings hold for all streams. Scheduling is controlled by the caller
(e.g., serve arriving requests first and run background preparations while idle).
By default, `new=2` with views and queue inferred from the request.

Same-question mode (when the question stays fixed across consecutive requests until the
subtask changes). In the trained prompt the question text stands behind the images, so it has to be computed again on
every request, after the new images. With `question_first=True` the question block is moved in front of the images:
        head + images + question + closing   ->   head + question + images + closing
The question then belongs to the part that is prepared in the pause, and on arrival only the new images and the short
closing part are computed. THIS CHANGES THE MODEL'S INPUT: the model was trained with the question behind the images,
so its answers are not expected to match the trained order and the accuracy has to be judged on the panel (or the
model retrained with this order). A request whose question differs from the prepared one does not match the prepared
text and takes the normal route (the whole request, in the same question-first order). Prompts that do not have the
form "images, then one [kind] ... [decision]: block" are left as they are.

Optional exact optimizations (both preserve the model's input and outputs):
  * background_check: comparing the repeated frames byte by byte takes 0.6-2.4 ms, during which the GPU used to wait.
    Now three pixel rows of every repeated frame are compared first (about 5 microseconds a frame); that picks the
    prepared state. The full comparison then runs on a second thread while the new images are already being processed,
    and `forward` waits for its verdict before it hands out the answer. If the frames turn out not to be the prepared
    ones, nothing of that pass is used and the request is computed again the careful way (compare first, then the
    other prepared state or the normal route). The verdict is looked at before the vision pass and before the language
    pass, so a wrong guess normally costs only the preprocessing of the new images (and at most the vision pass); a
    whole pass is lost only if the comparison is still running when the language pass starts.
  * reuse_text: the text behind the prepared part (labels of the new images + the question) is the same from request to
    request while the question does not change. Its token ids and position ids depend only on that text, on the patch
    grids of the new images and on where the prepared part ends, so they are kept (already on the GPU) and looked up
    by exactly those three things instead of being worked out again. The model still computes the question on every
    request; only the conversion of the text is skipped.

    install(pipe, new_images=None, steps=2, slots=2, question_first=False, background_check=False, reuse_text=False,
            views=None, queue=None, new=None, most=3, emulate=None)
        views, queue, new: the stream layout, see above (new=None: `steps`)
        most:       how many candidates one call of `prepare_next()` prepares
        emulate:    the n that `prepare_for` (benchmark) pretends the stream has; None = `new` if that is one number
        new_images: tests only: a fixed number of new images per request, whatever the layout
        slots:      the prepared states of how many pauses are kept (2 covers streams whose requests alternate between two phases)
        question_first: same-question mode, see above
        background_check, reuse_text: the two additions above; both can be switched while running through
                    pipe.overlap_parts['switches'] (the probes compare with and without them on the same requests)

    pipe.preprocess / to_device / forward    the three timed stages, as for every variant
    pipe.prepare_next(limit=None)            the idle-time work after a request (a service calls this between requests)
    pipe.overlap_configure(views=, queue=, new=, most=)   set the layout directly, between two requests
    pipe.prepare_for(images, prompt, pixels) benchmark only: prepare as if the previous request had ended with this
                                             request's leading images (the benchmark's questions are not consecutive)
"""
import collections
import ctypes
import itertools
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np

CAMERA_LABEL = re.compile(r'camera: ([^:\n<]+):')
KEEP = object()


def new_images_for(prompt, steps=2):
    """Images a request adds at its end: `steps` time steps of every camera named in the prompt's image labels."""
    return steps * max(1, len(set(CAMERA_LABEL.findall(prompt))))


def cut_after_images(prompt, image_token, count):
    """Splits the prompt behind its `count`-th image block. Returns (prefix, suffix) or None."""
    at = -1
    for _ in range(count):
        at = prompt.find(image_token, at + 1)
        if at < 0:
            return None
    at += len(image_token)
    end = '<|vision_end|>'
    if prompt.startswith(end, at):
        at += len(end)
    return prompt[:at], prompt[at:]


def move_question_first(prompt):
    """head + images + '\\n[kind] ... option letter.' + '\\n[decision]:' + closing
    -> head + '[kind] ... option letter.\\n' + images + '\\n[decision]:' + closing.   None if the prompt has another form."""
    first = prompt.find('<|vision_start|>'); last = prompt.rfind('<|vision_end|>')
    if first < 0 or last < 0:
        return None
    last += len('<|vision_end|>')
    start = prompt.rfind('\n', 0, first) + 1                    # where the label of the first image begins
    rest = prompt[last:]
    if not rest.startswith('\n[kind] ') or rest.count('\n[decision]:') != 1:
        return None
    cut = rest.index('\n[decision]:')
    return prompt[:start] + rest[1:cut] + '\n' + prompt[start:last] + rest[cut:]


def checked(views, queue, new, most):
    """The layout settings, refused if they cannot describe a stream."""
    for name, value in (('views', views), ('queue', queue)):
        if not (value is None or (isinstance(value, int) and not isinstance(value, bool) and value >= 1)):
            raise ValueError(f'{name} must be a whole number of at least 1, or None to read it from the request: {value!r}')
    numbers = (new,) if isinstance(new, int) and not isinstance(new, bool) else new
    if new != 'any':
        if isinstance(new, str) or not isinstance(numbers, (tuple, list)) or not numbers or not all(isinstance(n, int) and not isinstance(n, bool) and n >= 1 for n in numbers):
            raise ValueError(f"new must be a whole number of at least 1, several such numbers, or 'any': {new!r}")
        if queue is not None and max(numbers) > queue:
            raise ValueError(f'new must not be larger than queue (0 < n <= l): new={new!r}, queue={queue}')
        new = numbers[0] if len(numbers) == 1 else tuple(numbers)
    if not (isinstance(most, int) and most >= 1):
        raise ValueError(f'most must be a whole number of at least 1: {most!r}')
    return dict(views=views, queue=queue, new=new, most=most)


def install(pipe, new_images=None, steps=2, slots=2, question_first=False, background_check=False, reuse_text=False,
            views=None, queue=None, new=None, most=3, emulate=None):
    from . import gpuresize
    from . import lean
    torch = pipe.torch; parts = pipe.lean_parts
    tok = pipe.processor.tokenizer; ip = pipe.processor.image_processor
    image_token = pipe.processor.image_token; image_token_id = pipe.model.config.image_token_id
    merge = ip.merge_size ** 2; spatial_merge = ip.merge_size
    embed = pipe.model.model.language_model.embed_tokens
    base_preprocess, base_to_device, base_forward = pipe.preprocess, pipe.to_device, pipe.forward
    base_text = getattr(pipe, 'preprocess_text', None)          # the text side of the base preprocessing (lean.install_preprocess_frames)
    assert base_text is not None or not reuse_text
    vision_replay, language_replay = parts['vision_replay'], parts['language_replay']
    prefix_replay, suffix_replay = parts['prefix_replay'], parts['suffix_replay']
    memcmp = ctypes.CDLL(None).memcmp                            # a plain C call: the interpreter lock is released while it runs
    memcmp.restype = ctypes.c_int; memcmp.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    prepared = collections.deque()              # pruned in prepare(): the states of the last `slots` pauses
    last = {}
    switches = dict(background_check=bool(background_check), reuse_text=bool(reuse_text))
    settings = dict(checked(views, queue, steps if new is None else new, most), emulate=emulate)
    clock = [0]                                 # requests answered so far; a state carries the count at which it was prepared
    numbering = itertools.count()
    history = []                                # the n of earlier requests, most recent first
    checker = ThreadPoolExecutor(1, thread_name_prefix='overlap-check')          # its thread starts with the first background check
    texts = collections.OrderedDict()           # (arrival text, patch grids of the new images, position offset) -> its text-side tensors
    stats = dict(fast_requests=0, normal_requests=0, prepared=0, prepare_skipped=0, frames_compared=0, question_first=bool(question_first),
                 prompts_left_in_trained_order=0, background_checks=0, guesses_wrong=0, passes_thrown_away=0, texts_converted=0, texts_reused=0,
                 fast_by_new_per_view={}, new_per_view_read_off=0, other_layout=0)

    # ------------------------------------------------------------------ the stream layout: views, queue, new
    def views_of(prompt):
        return settings['views'] or max(1, len(set(CAMERA_LABEL.findall(prompt))))

    def fits(prompt, count):
        """False if views or queue were set and the request has another number of images."""
        if settings['views'] is None and settings['queue'] is None:
            return True
        v = views_of(prompt)
        return v * (settings['queue'] or count // v) == count

    def plan(prompt, count):
        """What the pause after a request prepares for: (n, new images) pairs, likeliest first. n = new frames per view."""
        if new_images is not None:                       # tests: a fixed number of new images, whatever the layout
            return [(None, new_images)]
        if not fits(prompt, count):
            return []
        v = views_of(prompt); wanted = settings['new']
        if wanted == 'any':
            possible = [n for n in range(1, count) if n * v < count]
        else:
            possible = [n for n in ((wanted,) if isinstance(wanted, int) else wanted) if n * v < count]
        seen = [n for n in history if n in possible]
        return [(n, n * v) for n in seen + [n for n in possible if n not in seen]]

    def emulated(prompt):
        """New images of the stream that `prepare_for` pretends to be in: (n, new images)."""
        if new_images is not None:
            return None, new_images
        wanted = settings['new']
        n = settings['emulate'] or (wanted if isinstance(wanted, int) else (history[0] if history else (1 if wanted == 'any' else wanted[0])))
        return n, n * views_of(prompt)

    def remember(n):
        if n in history:
            history.remove(n)
        history.insert(0, n); del history[32:]

    def configure(views=KEEP, queue=KEEP, new=KEEP, most=KEEP):
        """Sets the stream layout directly, between two requests. What is not given stays as it is; views=None or
        queue=None means: read it from the request. Returns the settings now in force."""
        fresh = checked(*(settings[key] if value is KEEP else value for key, value in (('views', views), ('queue', queue), ('new', new), ('most', most))))
        settings.update(fresh)
        if last:                                         # the pause that is under way follows the new settings
            done = {s['step'] for s in prepared if s['round'] == clock[0]}
            last['todo'] = [pair for pair in plan(last['prompt'], len(last['images'])) if pair[0] not in done]
        return dict(settings)

    # ------------------------------------------------------------------ several streams on one model
    streams = {}                                # stream name -> (last request, prepared states, n history, requests answered)
    active = [None]

    def use_stream(name):
        """Switches to the stream `name` (anything that can be a dictionary key). What belongs to one stream is put aside
        and taken up again: its last request, its prepared states, its n history and its request count."""
        if name == active[0]:
            return
        streams[active[0]] = (dict(last), list(prepared), list(history), clock[0])
        mine = streams.pop(name, ({}, [], [], 0))
        last.clear(); last.update(mine[0]); prepared.clear(); prepared.extend(mine[1]); history[:] = mine[2]; clock[0] = mine[3]
        active[0] = name

    def forget_streams():
        """Drops every stream (their prepared states and last requests)."""
        streams.clear(); last.clear(); prepared.clear(); history.clear(); clock[0] = 0; active[0] = None

    def arrange(prompt):
        """The prompt as the model gets it: unchanged, or with the question block in front (same-question mode)."""
        if not question_first:
            return prompt
        moved = move_question_first(prompt)
        if moved is None:
            stats['prompts_left_in_trained_order'] += 1; return prompt
        return moved

    def frame_bytes(frame):
        view = gpuresize.frame_view(frame)
        return view[0] if view is not None else np.ascontiguousarray(np.asarray(frame))

    def same_frame(frame, stored):
        array = frame_bytes(frame); stats['frames_compared'] += 1
        return (array.shape == stored.shape and array.dtype == stored.dtype
                and memcmp(array.ctypes.data, stored.ctypes.data, array.nbytes) == 0)

    def candidates(skip=None):
        """Prepared states in the order in which they are tried: the latest pause first, in it the likeliest first
        (states prepared in the same way: the newest first)."""
        return [s for s in sorted(prepared, key=lambda s: (-s['round'], s['rank'], -s['seq'])) if s is not skip]

    def find(images, prompt, skip=None):
        for state in candidates(skip):
            if (len(images) == state['kept'] + state['new'] and prompt.startswith(state['prefix_text'])
                    and all(same_frame(f, s) for f, s in zip(images, state['frames']))):
                return state
        return None

    # ---- background check: a quick look picks the prepared state, the full comparison runs beside the GPU work
    def glance(array, stored):
        """Three pixel rows of a frame against its stored copy."""
        if array.shape != stored.shape or array.dtype != stored.dtype:
            return False
        rows = array.shape[0]; width = array.strides[0]
        a = array.ctypes.data; s = stored.ctypes.data
        return all(memcmp(a + row * width, s + row * width, width) == 0 for row in (rows // 4, rows // 2, 3 * rows // 4))

    def all_same(spots, keep):
        """Every byte of the repeated frames against the stored copies. Runs on the checking thread; `keep` holds the
        frames so that their memory cannot go away before the comparison has finished."""
        return all(memcmp(a, s, n) == 0 for a, s, n in spots)

    def guess(images, prompt):
        """(state, pending verdict) for the first prepared state, in the order of `candidates`, whose frames pass the
        quick look, else (None, None). A state that would pass the full comparison always passes the quick look."""
        views = {}

        def view(i):                                    # a frame is looked up once, however many candidates are tried
            if i not in views:
                views[i] = frame_bytes(images[i])
            return views[i]

        for state in candidates():
            if len(images) == state['kept'] + state['new'] and prompt.startswith(state['prefix_text']):
                if all(glance(view(i), s) for i, s in enumerate(state['frames'])):       # stops at the first frame that does not fit
                    arrays = [view(i) for i in range(state['kept'])]
                    spots = [(a.ctypes.data, s.ctypes.data, a.nbytes) for a, s in zip(arrays, state['frames'])]
                    stats['frames_compared'] += len(arrays); stats['background_checks'] += 1
                    return state, checker.submit(all_same, spots, (arrays, images, state['frames']))
        return None, None

    def read_off(images, prompt):
        """The n of a request that fitted no prepared state, if it continues the request before: the number of time steps
        after which that request's frames reappear at the front of this one (a quick look at one time step is enough:
        the result only decides what is prepared first). Looked at only when several n are possible."""
        if not last or isinstance(settings['new'], int) or new_images is not None or len(last['images']) != len(images):
            return None
        v = views_of(prompt); before = last['images']
        try:
            front = [frame_bytes(f) for f in images[:v]]
            for n in range(1, len(images) // v):
                if all(glance(a, frame_bytes(b)) for a, b in zip(front, before[n * v:(n + 1) * v])):
                    return n
        except Exception:                               # frames of the request before that can no longer be read
            return None
        return None

    # ---- text reuse: the text side of an unchanged arrival text is looked up instead of being worked out again
    def kept_text(offset):
        def text(suffix, grids):
            key = (suffix, tuple(map(tuple, grids)), offset)
            hit = texts.get(key)
            if hit is None:
                made = base_text(suffix, grids)
                hit = dict(made, input_ids=made['input_ids'].to('cuda'), position_ids=(made['position_ids'] + offset).to('cuda'))
                texts[key] = hit; stats['texts_converted'] += 1
                if len(texts) > 256:
                    texts.popitem(last=False)
            else:
                texts.move_to_end(key); stats['texts_reused'] += 1
            return hit
        return text

    def arrival_inputs(state, images, prompt, pixels):
        """Only the new images, and the text behind the prepared part on its own."""
        suffix = prompt[len(state['prefix_text']):]
        if switches['reuse_text']:
            return base_preprocess(images[state['kept']:], suffix, pixels, text=kept_text(state['position_offset']))
        inputs = base_preprocess(images[state['kept']:], suffix, pixels)
        inputs['position_ids'] = inputs['position_ids'] + state['position_offset']
        return inputs

    def settle(images, prompt, pixels, skip=None):
        """The request's inputs with the repeated frames compared in full before anything else is done."""
        state = find(images, prompt, skip)
        inputs = base_preprocess(images, prompt, pixels) if state is None else arrival_inputs(state, images, prompt, pixels)
        inputs['_state'] = state; inputs['_check'] = None; inputs['_request'] = (images, prompt, pixels)
        return inputs

    # ------------------------------------------------------------------ the three timed stages
    def preprocess(images, prompt, pixels):
        prompt = arrange(prompt)
        if not switches['background_check']:
            return settle(images, prompt, pixels)
        state, check = guess(images, prompt)
        inputs = base_preprocess(images, prompt, pixels) if state is None else arrival_inputs(state, images, prompt, pixels)
        inputs['_state'] = state; inputs['_check'] = check; inputs['_request'] = (images, prompt, pixels)
        return inputs

    def to_device(inputs):
        if switches['reuse_text']:                  # the two masks are not read by `forward` below: they stay where they are
            return {k: (v.to('cuda') if torch.is_tensor(v) and k not in ('attention_mask', 'mm_token_type_ids') else v) for k, v in inputs.items()}
        return base_to_device(inputs)

    def per_image(merged, grids):
        return list(merged.split([g[0] * g[1] * g[2] // merge for g in grids]))

    def refuted(check):
        """True once the background comparison has finished and found a difference. Never waits."""
        return check is not None and check.done() and not check.result()

    def compute(inputs, check=None):
        """The GPU passes of one request. With a pending `check` it gives up (returns None) as soon as the comparison is
        known to have failed: before the vision pass, or before the language pass."""
        state = inputs['_state']
        if refuted(check):
            return None
        ids = inputs['input_ids']; length = ids.shape[1]; grids = [tuple(g) for g in inputs['_layout']]
        embeds = embed(ids)
        merged = vision_replay(inputs['pixel_values'], inputs['image_grid_thw'], inputs['_layout'])
        embeds = embeds.masked_scatter((ids == image_token_id).unsqueeze(-1), merged.to(embeds.dtype))
        if refuted(check):
            return None
        if state is None:
            logits = language_replay(embeds, inputs['position_ids'], length)
        else:
            logits = suffix_replay(embeds, inputs['position_ids'], length, state['length'], state['flat'], state['flat_states'], state['shapes'])
        return logits, merged, grids

    def forward(inputs):
        images, prompt, pixels = inputs['_request']
        with torch.inference_mode():
            check = inputs.get('_check')
            done = compute(inputs, check)
            if done is None or (check is not None and not check.result()):     # not the prepared frames after all: nothing of that pass is used
                stats['guesses_wrong'] += 1; stats['passes_thrown_away'] += done is not None
                inputs = to_device(settle(images, prompt, pixels, skip=inputs['_state']))
                done = compute(inputs)
            logits, merged, grids = done
            state = inputs['_state']
            if state is None:
                features = [f.clone() for f in per_image(merged, grids)]; stats['normal_requests'] += 1
                n = read_off(images, prompt)
                if n is not None:
                    remember(n); stats['new_per_view_read_off'] += 1
            else:
                features = state['features'] + [f.clone() for f in per_image(merged, grids)]
                grids = state['grids'] + grids; stats['fast_requests'] += 1
                if state['step'] is not None:
                    remember(state['step'])
                    stats['fast_by_new_per_view'][state['step']] = stats['fast_by_new_per_view'].get(state['step'], 0) + 1
            clock[0] += 1
            todo = plan(prompt, len(images))
            stats['other_layout'] += new_images is None and not fits(prompt, len(images))
            last.update(images=images, prompt=prompt, features=features, grids=grids, todo=todo, ranked=0, copies={})
            return logits.float() + pipe.bias

    # ------------------------------------------------------------------ idle-time work
    def prepare(prefix_text, frames, features, grids, new, step=None, rank=0, stored=None):
        """Language-model state after `prefix_text`, whose image blocks hold `features`. step: the n this state is for;
        rank: its place among the candidates of one pause; stored: private copies of `frames`, if already made."""
        with torch.inference_mode():
            short = tok([prefix_text], return_tensors='np')['input_ids'][0]
            where = np.flatnonzero(short == image_token_id); assert len(where) == len(frames) == len(features)
            repeats = np.ones(len(short), dtype=np.int64)
            repeats[where] = [g[0] * g[1] * g[2] // merge for g in grids]
            ids = np.repeat(short, repeats)
            types = (ids == image_token_id).astype(np.int64)
            positions = torch.from_numpy(lean.rope_positions(types, grids, spatial_merge))[:, None, :].to('cuda')
            # where the position counter stands behind the prefix: one per text token, one image side per image block
            offset = int(len(short) - len(where) + sum(max(g[1], g[2]) // spatial_merge for g in grids))
            ids = torch.from_numpy(ids)[None].to('cuda')
            embeds = embed(ids)
            embeds = embeds.masked_scatter((ids == image_token_id).unsqueeze(-1), torch.cat(features).to(embeds.dtype))
            flat, flat_states, shapes = prefix_replay(embeds, positions)
            recent = [s for s in prepared if s['round'] > clock[0] - slots]      # the states of the last `slots` pauses stay
            prepared.clear(); prepared.extend(recent)
            prepared.append(dict(prefix_text=prefix_text, kept=len(frames), new=new, step=step, rank=rank, round=clock[0], seq=next(numbering),
                                 length=int(ids.shape[1]), position_offset=offset,
                                 frames=stored if stored is not None else [np.array(frame_bytes(f)) for f in frames], features=list(features),
                                 grids=list(grids), flat=flat.clone(), flat_states=flat_states.clone(), shapes=shapes))
            stats['prepared'] += 1

    def prepare_next(limit=None):
        """Call between requests, while idle: prepares for a next request that repeats the last request's trailing images,
        one state per candidate n, likeliest first (`plan`). limit: how many candidates this call prepares (default
        `most`). Returns how many it prepared; 0 = nothing is left to prepare."""
        if not last:
            return 0
        images = last['images']; todo = last['todo']; copies = last['copies']; done = 0
        budget = settings['most'] if limit is None else limit
        while todo and done < budget:
            step, new = todo.pop(0); kept = len(images) - new
            cut = cut_after_images(last['prompt'], image_token, kept) if kept >= 1 else None
            if cut is None:
                stats['prepare_skipped'] += 1; continue
            for i in range(new, len(images)):            # one private copy of a repeated frame serves every candidate
                if i not in copies:
                    copies[i] = np.array(frame_bytes(images[i]))
            prepare(cut[0], images[new:], last['features'][new:], last['grids'][new:], new, step=step, rank=last['ranked'],
                    stored=[copies[i] for i in range(new, len(images))])
            last['ranked'] += 1; done += 1
        return done

    def prepare_for(images, prompt, pixels):
        """Benchmark only. The leading images are encoded in groups of `new`, as they would have arrived."""
        prompt = arrange(prompt)
        step, new = emulated(prompt); kept = len(images) - new
        cut = cut_after_images(prompt, image_token, kept) if kept >= 1 else None
        prepared.clear()
        if cut is None:
            stats['prepare_skipped'] += 1; return False
        features = []; grids = []
        with torch.inference_mode():
            for start in range(0, kept, new):
                group = images[start:min(start + new, kept)]
                inputs = base_to_device(base_preprocess(group, ('<|vision_start|>' + image_token + '<|vision_end|>') * len(group), pixels))
                merged = vision_replay(inputs['pixel_values'], inputs['image_grid_thw'], inputs['_layout'])
                layout = [tuple(g) for g in inputs['_layout']]
                features += [f.clone() for f in per_image(merged, layout)]; grids += layout
        prepare(cut[0], images[:kept], features, grids, new, step=step)
        return True

    pipe.preprocess = preprocess; pipe.to_device = to_device; pipe.forward = forward
    pipe.prepare_next = prepare_next; pipe.prepare_for = prepare_for; pipe.overlap_configure = configure
    pipe.overlap_stream = use_stream; pipe.overlap_forget_streams = forget_streams
    pipe.overlap_stats = stats
    pipe.overlap_parts = dict(base_preprocess=base_preprocess, base_to_device=base_to_device, base_forward=base_forward,
                              prepared=prepared, last=last, find=find, arrange=arrange, switches=switches, texts=texts, guess=guess,
                              settle=settle, arrival_inputs=arrival_inputs, compute=compute, candidates=candidates, plan=plan,
                              settings=settings, history=history, configure=configure)
