"""Targeted backports of high-value upstream vLLM correctness fixes onto pinned vLLM `7f302bd`.

All patches are opt-out via ``EXL3_UPSTREAM_FIXES=0`` and verify exact source matches before patching:
  1. Upstream #70439 (9cd47f57): add missing ``tl.debug_barrier()`` between load and in-place store
     in multi-module MTP ``_shift_input_ids_kernel`` / ``_shift_input_embeds_kernel``.
  2. Upstream #63851 (ca0459e0): order freed hybrid KV blocks across all managers by token prefix
     position so LRU evictions peel off the tail in lockstep across GDN + QSA + draft groups.
  3. Upstream #75342 (e4ea001a): guard QSA ring state reads against null block 0 in vLLM's fallback
     AMD QSA kernels (`qsa.py`, `qsa_prepare.py`) in addition to our fused `qsa_indexer_fused.py`.
  4. Shared helper ``patch_triton_kernel_source`` also used by ``dflash.py`` for upstream #71874.
  5. Local fix: ``SamplingParams.update_from_generation_config`` adds generation_config.json's extra EOS ids to
     ``stop_token_ids`` but not to the frozen ``_stop_token_ids_set`` that ``check_stop`` reads, so a model whose
     turn ends on a non-tokenizer EOS (Muse Glimmer's ``<|eot|>``, 200008) never stops.
"""

from __future__ import annotations

import functools
import inspect
import linecache
import logging
import os
import textwrap

logger = logging.getLogger("vllm.exl3rocm")

ENV = "EXL3_UPSTREAM_FIXES"


def patch_triton_kernel_source(
    mod,
    kernel_name: str,
    old: str,
    new: str,
    *,
    tag: str,
) -> bool:
    """Recompile a module-level ``@triton.jit`` kernel with an asserted textual replacement.

    Registers the patched source in ``linecache`` so Triton's AST inspector reads the exact patched
    source cleanly. Returns True if patched (or already patched), False if already absent/mismatched.
    """
    fn = getattr(mod, kernel_name, None)
    if fn is None:
        return False
    if getattr(fn, "_exl3_patched_tag", None) == tag:
        return True
    try:
        src_fn = getattr(fn, "fn", fn)
        src = textwrap.dedent(inspect.getsource(src_fn))
    except Exception as e:  # noqa: BLE001
        logger.debug("exl3rocm: %s: cannot inspect %s.%s (%s)", tag, mod.__name__, kernel_name, e)
        return False
    if new in src:
        return True
    if src.count(old) != 1:
        logger.debug("exl3rocm: %s: expected 1 match in %s.%s, found %d", tag, mod.__name__, kernel_name, src.count(old))
        return False
    patched = src.replace(old, new, 1)
    # Re-apply @triton.jit decorator if inspect.getsource stripped or kept it
    if not patched.lstrip().startswith("@"):
        patched = "@triton.jit\n" + patched
    vfile = f"<exl3rocm:{tag}:{mod.__name__}.{kernel_name}>"
    lines = patched.splitlines(keepends=True)
    linecache.cache[vfile] = (len(patched), None, lines, vfile)
    ns = dict(mod.__dict__)
    exec(compile(patched, vfile, "exec"), ns)
    new_fn = ns[kernel_name]
    new_fn._exl3_patched_tag = tag
    setattr(mod, kernel_name, new_fn)
    return True


def _patch_mtp_shift_barriers() -> bool:
    """Backport upstream #70439 (9cd47f57): barrier between in-place load and shifted store."""
    try:
        from vllm.v1.worker.gpu.spec_decode.multi_module_mtp import speculator as mtp_spec
    except Exception:
        return False
    ok1 = patch_triton_kernel_source(
        mtp_spec,
        "_shift_input_ids_kernel",
        "        input_ids = tl.load(input_ids_ptr + query_start + block, mask=mask)\n"
        "        tl.store(input_ids_ptr + query_start + block - 1, input_ids, mask=mask)",
        "        input_ids = tl.load(input_ids_ptr + query_start + block, mask=mask)\n"
        "        tl.debug_barrier()\n"
        "        tl.store(input_ids_ptr + query_start + block - 1, input_ids, mask=mask)",
        tag="mtp_shift_ids_barrier",
    )
    ok2 = patch_triton_kernel_source(
        mtp_spec,
        "_shift_input_embeds_kernel",
        "            mask=mask,\n"
        "        )\n"
        "        tl.store(\n"
        "            input_embeds_ptr",
        "            mask=mask,\n"
        "        )\n"
        "        tl.debug_barrier()\n"
        "        tl.store(\n"
        "            input_embeds_ptr",
        tag="mtp_shift_embeds_barrier",
    )
    if ok1 and ok2:
        logger.info_once("exl3rocm: %s=1: patched MTP in-place shift kernels with tl.debug_barrier() (#70439)", ENV)
    return ok1 and ok2


def _patch_hybrid_eviction_order() -> bool:
    """Backport upstream #63851 (ca0459e0): interleave freed hybrid KV blocks by token prefix end
    position so ``block_pool.free_blocks(reversed(blocks))`` evicts tail blocks across all KV cache
    groups together instead of wiping group 0's prefix before group 1's tail."""
    try:
        from vllm.v1.core import kv_cache_coordinator as kcc
    except Exception:
        return False
    cls = kcc.KVCacheCoordinator
    if getattr(cls, "_exl3_hybrid_evict_order", False):
        return True

    def _order_blocks_for_free(self, tables):
        if len(tables) <= 1:
            return tables[0] if tables else []
        # Pair each non-null block with its token end-position `(idx + 1) * block_size` in
        # ascending prefix order (earliest prefix first, tail last). Callers reverse this list
        # when handing it to `block_pool.free_blocks` (evict-first order), so tail blocks of all
        # groups are evicted in lockstep while the shared prefix remains hittable by every group.
        keyed = []
        for m_idx, (manager, blks) in enumerate(zip(self.single_type_managers, tables)):
            bs = int(getattr(manager, "block_size", 1))
            for b_idx, blk in enumerate(blks):
                if blk.is_null:
                    continue
                keyed.append(((b_idx + 1) * bs, m_idx, blk))
        keyed.sort(key=lambda item: (item[0], item[1]))
        return [item[2] for item in keyed]

    def pop_blocks_for_free(self, request):
        tables = []
        for manager in self.single_type_managers:
            manager.cache_blocks_on_free(request)
            tables.append(manager.pop_blocks_for_free(request.request_id))
        return self._order_blocks_for_free(tables)

    def free(self, request):
        blocks = self.pop_blocks_for_free(request)
        if blocks:
            self.block_pool.free_blocks(reversed(blocks))

    cls._order_blocks_for_free = _order_blocks_for_free
    cls.pop_blocks_for_free = pop_blocks_for_free
    cls.free = free
    cls._exl3_hybrid_evict_order = True
    logger.info_once(
        "exl3rocm: %s=1: hybrid KV prefix-cache eviction order aligned across groups (#63851)", ENV
    )
    return True


def _patch_qsa_fallback_null_block() -> bool:
    """Backport upstream #75342 (e4ea001a) to vLLM's fallback AMD QSA kernels (`qsa.py`, `qsa_prepare.py`)."""
    ok = False
    try:
        from vllm.models.qwen4_exp.amd.ops import qsa_prepare

        ok |= patch_triton_kernel_source(
            qsa_prepare,
            "_qsa_prepare_kernel",
            "state_block_valid = (state_block >= 0) & (state_block < num_state_blocks)",
            "state_block_valid = (state_block > 0) & (state_block < num_state_blocks)",
            tag="qsa_prepare_null_block",
        )
    except Exception:
        pass
    try:
        from vllm.models.qwen4_exp.amd.ops import qsa as amd_qsa

        ok |= patch_triton_kernel_source(
            amd_qsa,
            "_compress_qsa_groups_kernel",
            "valid_compressor_state_block = (compressor_state_block >= 0) & (",
            "valid_compressor_state_block = (compressor_state_block > 0) & (",
            tag="qsa_compress_null_block",
        )
    except Exception:
        pass
    return ok


def _patch_generation_config_stop_set() -> bool:
    from vllm.sampling_params import SamplingParams

    orig = SamplingParams.update_from_generation_config
    if getattr(orig, "_exl3_patched", False):
        return True
    if "_stop_token_ids_set" in inspect.getsource(orig):  # fixed upstream
        return False

    @functools.wraps(orig)
    def update_from_generation_config(self, *args, **kwargs):
        orig(self, *args, **kwargs)
        if self.stop_token_ids is not None:
            self._stop_token_ids_set = frozenset(self.stop_token_ids)

    update_from_generation_config._exl3_patched = True
    SamplingParams.update_from_generation_config = update_from_generation_config
    return True


def install() -> None:
    if os.environ.get(ENV, "1") == "0":
        return
    _patch_generation_config_stop_set()
    _patch_mtp_shift_barriers()
    _patch_hybrid_eviction_order()
    _patch_qsa_fallback_null_block()
