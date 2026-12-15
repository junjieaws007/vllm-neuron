# SPDX-License-Identifier: Apache-2.0
"""Per-group KV block pools for row-group-local KV (VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_KV_POOLS).

With row-group-local KV a rank writes and reads the KV of its own row group's requests only
(model_bf16.Qwen3_5MoeAttention._group_local_slots), but the blocks of those requests can be anywhere in the pool, so
every rank still allocates all of it. These pools split the scheduler's N blocks into G ranges of M = N // G blocks and
give each request all its blocks from the range of its row group: scheduler block g * M + j is local block j of group
g, and a rank allocates only M blocks. Local block 0 of every group is reserved (group 0's is vLLM's null block),
because the model sends padding and masked slots (PAD_SLOT_ID) to local block 0.

The scheduler picks a request's group at its first KV allocation: the least-loaded group (by requests holding a group)
that has a free decode row and the blocks, the lowest such group on ties. The request keeps the group through
preemption (the worker keeps its pinned decode row) and gives it back when it finishes. The worker reads the group off
the block ids (row_group_rows.group_of_block_ids) and pins the request's decode row in it.

Under KV pressure vLLM preempts the last running request, which may hold blocks of another group and free none of
this one; it then preempts on until the allocation fits. That is correct but can preempt more than one shared pool.
"""
import logging
from collections.abc import Iterable
from contextlib import contextmanager

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import FreeKVCacheBlockQueue, KVCacheBlock

logger = logging.getLogger(__name__)


class RowGroupBlockPool(BlockPool):
    """A BlockPool whose free blocks are split by row group. Allocations and free-block counts are those of the group
    set by in_group(); frees go back to each block's own group. Prefix caching must be off."""

    num_groups: int
    blocks_per_group: int

    @classmethod
    def convert(cls, pool: BlockPool, num_groups: int) -> "RowGroupBlockPool":
        """Turn a fresh BlockPool into a RowGroupBlockPool in place, so the KV managers that hold it (and its null
        block) keep their references."""
        assert not pool.enable_caching, "per-group KV block pools need prefix caching off"
        M = pool.num_gpu_blocks // num_groups
        assert M >= 2, f"per-group KV block pools: {pool.num_gpu_blocks} blocks for {num_groups} groups"
        assert pool.get_num_free_blocks() == pool.num_gpu_blocks - 1, "convert the pool before any allocation"
        pool.__class__ = cls
        pool.num_groups = num_groups
        pool.blocks_per_group = M
        # Local block 0 of each group stays out of the queues; the blocks past num_groups * M are never used.
        pool._group_queues = [FreeKVCacheBlockQueue(pool.blocks[g * M + 1:(g + 1) * M]) for g in range(num_groups)]
        pool._group = None
        del pool.__dict__["free_block_queue"]  # the class property below takes its place
        return pool

    @property
    def free_block_queue(self) -> FreeKVCacheBlockQueue:
        assert self._group is not None, "RowGroupBlockPool: a free-queue access outside in_group()"
        return self._group_queues[self._group]

    @contextmanager
    def in_group(self, group: int):
        prev, self._group = self._group, group
        try:
            yield
        finally:
            self._group = prev

    def group_of_block(self, block_id: int) -> int:
        return block_id // self.blocks_per_group

    def get_new_blocks(self, num_blocks: int) -> list[KVCacheBlock]:
        assert self._group is not None, "RowGroupBlockPool: an allocation outside in_group()"
        return super().get_new_blocks(num_blocks)

    def get_num_free_blocks(self) -> int:
        """The free blocks of the current group, or of all groups outside in_group()."""
        if self._group is None:
            return sum(q.num_free_blocks for q in self._group_queues)
        return self._group_queues[self._group].num_free_blocks

    def _by_group(self, blocks: Iterable[KVCacheBlock]) -> dict[int, list[KVCacheBlock]]:
        out: dict[int, list[KVCacheBlock]] = {}
        for b in blocks:
            out.setdefault(self.group_of_block(b.block_id), []).append(b)
        return out

    def free_blocks(self, ordered_blocks: Iterable[KVCacheBlock]) -> None:
        for g, blocks in self._by_group(ordered_blocks).items():
            with self.in_group(g):
                super().free_blocks(blocks)

    def unpin_blocks(self, blocks: Iterable[KVCacheBlock], on_reuse) -> None:
        for g, group_blocks in self._by_group(blocks).items():
            with self.in_group(g):
                super().unpin_blocks(group_blocks, on_reuse)

    def reset_prefix_cache(self) -> bool:
        # No prefix caching (asserted in convert): nothing is cached; report whether every block is free, as BlockPool.
        used = self.num_groups * (self.blocks_per_group - 1) - self.get_num_free_blocks()
        if used:
            logger.warning("Failed to reset prefix cache because some blocks (%d) are not freed yet", used)
        return used == 0


class RowGroupKVPools:
    """The scheduler side: every request's row group, chosen at its first KV allocation (KVCacheManager.allocate_slots
    is wrapped) and kept until release() at the request's finish."""

    def __init__(self, kv_cache_manager, num_groups: int, rows_per_group: int):
        self.pool = RowGroupBlockPool.convert(kv_cache_manager.block_pool, num_groups)
        assert all(m.block_pool is self.pool for m in kv_cache_manager.coordinator.single_type_managers)
        self.num_groups = num_groups
        self.rows_per_group = rows_per_group
        self.group_of: dict[str, int] = {}
        self._allocate_slots = kv_cache_manager.allocate_slots
        kv_cache_manager.allocate_slots = self.allocate_slots
        logger.info("Per-group KV block pools: %d groups of %d blocks (%d rows each)", num_groups,
                    self.pool.blocks_per_group, rows_per_group)

    def max_full_length_requests(self, max_model_len: int, block_size: int) -> int:
        """Requests at max_model_len the pools hold at once: each group's pool has blocks_per_group - 1 usable blocks
        (local block 0 is reserved), and least-loaded admission keeps every group at or below its share while the total
        stays at or below this cap (the scheduler's KV concurrency cap, NeuronScheduler._max_kv_concurrent)."""
        per_group = (self.pool.blocks_per_group - 1) * block_size // max_model_len
        assert per_group > 0, f"per-group KV block pools: a row group's pool can't hold a request of {max_model_len} tokens"
        return self.num_groups * per_group

    def load(self) -> list[int]:
        """Requests per group."""
        n = [0] * self.num_groups
        for g in self.group_of.values():
            n[g] += 1
        return n

    def allocate_slots(self, request, *args, **kwargs):
        g = self.group_of.get(request.request_id)
        if g is not None:
            with self.pool.in_group(g):
                return self._allocate_slots(request, *args, **kwargs)
        load = self.load()
        for g in sorted(range(self.num_groups), key=lambda g: (load[g], g)):
            if load[g] >= self.rows_per_group:
                continue
            # A failed allocation of a request without blocks changes nothing (no prefix caching), so try the next.
            with self.pool.in_group(g):
                blocks = self._allocate_slots(request, *args, **kwargs)
            if blocks is not None:
                self.group_of[request.request_id] = g
                return blocks
        return None

    def release(self, request_id: str) -> None:
        self.group_of.pop(request_id, None)
