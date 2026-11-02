# SPDX-License-Identifier: Apache-2.0
"""Static expert placement with redundant experts for the Qwen3.5 W4A4 prefill MoE (VLLM_NEURON_BACKEND_QWEN35_PREFILL_
EPLB_MAP). A few generalist experts take most tokens in many layers (up to ~90% in layer 0), so with the contiguous EP
placement (rank r holds experts 4r..4r+3) the rank that holds them runs several times the routed blocks of the mean
rank, and the MoE reduce-scatter waits for it.

The placement is vLLM's EPLB policy (vllm/distributed/eplb/policy/default.py, from DeepSeek's EPLB) applied once to a
calibration histogram of per-expert token counts: give each redundant slot to the expert with the largest load per
replica, then pack the replicas onto the ranks (largest first onto the least-loaded rank with a free slot, the same
number of slots per rank). A token routed to an expert with n replicas goes to replica (token index mod n), so every
rank derives the same split from the routing all ranks hold (no communication).

Map file (json): {"num_ranks": R, "num_experts": E, "slots_per_rank": S, "layers": [[R * S logical expert ids] or null
per layer], "source": ...}; rank r holds slots r * S .. r * S + S - 1 of each layer; null: the contiguous placement. An id of -1 is an empty slot (no tokens; its
weights are a placeholder): the block-mapping kernel (find_nonzero_indices) needs an even local expert count, so a map
with an odd count per rank is padded with one empty slot each (pad_even)."""
import heapq
import json


def eplb_place(counts, num_ranks, num_redundant):
    """vLLM's EPLB policy on one layer's per-expert loads: replica counts by greedy load-per-replica, then LPT packing
    with (num_experts + num_redundant) / num_ranks slots per rank. Returns the rank-major list of logical expert ids
    (one per physical slot; a rank's slots sorted by expert id)."""
    n_log = len(counts)
    total = n_log + num_redundant
    assert total % num_ranks == 0, "physical experts must divide evenly over the ranks"
    cap = total // num_ranks
    cnt = [1] * n_log
    for _ in range(num_redundant):
        e = max(range(n_log), key=lambda i: (counts[i] / cnt[i], -i))
        cnt[e] += 1
    items = sorted(((counts[e] / cnt[e], e) for e in range(n_log) for _ in range(cnt[e])), key=lambda x: (-x[0], x[1]))
    heap = [(0.0, r) for r in range(num_ranks)]
    heapq.heapify(heap)
    place = [[] for _ in range(num_ranks)]
    for load, e in items:
        popped = []
        while True:
            l, r = heapq.heappop(heap)
            if len(place[r]) < cap:
                break
            popped.append((l, r))
        place[r].append(e)
        heapq.heappush(heap, (l + load, r))
        for x in popped:
            heapq.heappush(heap, x)
    return [e for r in range(num_ranks) for e in sorted(place[r])]


def eplb_place_keep(counts, num_ranks, num_redundant):
    """EPLB with the contiguous placement kept: rank r keeps its experts (E / R of them, r * E / R first) as its first
    slots, and the num_redundant / num_ranks extra slots per rank take replicas. Replica counts as eplb_place (greedy load
    per replica); the extra replicas go largest first to the least-loaded rank with a free extra slot, preferring a rank
    that does not hold that expert yet. For bf16 experts, where a second full expert set does not fit in HBM: the decode
    path keeps using the first E / R slots (a contiguous prefix of the same weights). Returns the rank-major slot list."""
    n_log = len(counts)
    assert n_log % num_ranks == 0 and num_redundant % num_ranks == 0
    own, extra = n_log // num_ranks, num_redundant // num_ranks
    cnt = [1] * n_log
    for _ in range(num_redundant):
        e = max(range(n_log), key=lambda i: (counts[i] / cnt[i], -i))
        cnt[e] += 1
    place = [list(range(r * own, (r + 1) * own)) for r in range(num_ranks)]
    load = [sum(counts[e] / cnt[e] for e in place[r]) for r in range(num_ranks)]
    items = sorted(((counts[e] / cnt[e], e) for e in range(n_log) for _ in range(cnt[e] - 1)), key=lambda x: (-x[0], x[1]))
    for share, e in items:
        free = [r for r in range(num_ranks) if len(place[r]) < own + extra]
        best = min(free, key=lambda r: (e in place[r], load[r], r))
        place[best].append(e)
        load[best] += share
    return [e for r in range(num_ranks) for e in place[r]]


def pad_even(slots, num_ranks):
    """Rank-major slots with an odd count per rank -> one empty slot (-1) appended to each rank's slots."""
    S = len(slots) // num_ranks
    if S % 2 == 0:
        return list(slots)
    return [e for r in range(num_ranks) for e in slots[r * S:(r + 1) * S] + [-1]]


def load_map(path):
    """A map file; a layer entry of null keeps the contiguous placement in that layer (a partial map, e.g. replicas only
    in the most skewed layers when HBM is short)."""
    with open(path) as f:
        m = json.load(f)
    R, E, S = m["num_ranks"], m["num_experts"], m["slots_per_rank"]
    for slots in m["layers"]:
        if slots is not None:
            assert len(slots) == R * S and set(slots) - {-1} == set(range(E)), "every expert needs a slot"
    return m


def load_perm_map(path):
    """An expert permutation map (VLLM_NEURON_BACKEND_QWEN35_EXPERT_PERM_MAP): the map format above with
    slots_per_rank = num_experts / num_ranks and no replicas, so each layer entry is a permutation of the experts (slot
    j holds expert layers[l][j]: rank j // slots_per_rank, local expert j % slots_per_rank), e.g. eplb_place(counts,
    num_ranks, 0), the LPT packing of one layer's loads onto the ranks; null keeps the contiguous placement. The model
    applies it at load time by permuting the router's expert columns the same way, so the routing picks the same
    experts and nothing changes at run time (decode included); only which rank computes each expert does."""
    m = load_map(path)
    R, E, S = m["num_ranks"], m["num_experts"], m["slots_per_rank"]
    assert R * S == E, "an expert permutation has num_experts / num_ranks slots per rank"
    for perm in m["layers"]:
        if perm is not None:
            assert sorted(perm) == list(range(E)), "a permutation of the experts"
    return m


def rank_tables(layer_slots, rank, slots_per_rank, num_experts):
    """One rank's tables for one layer: onehot [num_experts, S] fp32 (column j selects the logical expert of slot j; all
    zeros for an empty slot), rep_idx [S] int32 (which replica of its expert slot j is, in slot order over all ranks) and
    n_rep [S] int32. Also returns the slots' expert ids for the weight loader (an empty slot loads expert 0, unused)."""
    import torch

    seen, rep = {}, []
    for e in layer_slots:
        rep.append(seen.get(e, 0))
        seen[e] = seen.get(e, 0) + 1
    lo = rank * slots_per_rank
    ids = layer_slots[lo:lo + slots_per_rank]
    onehot = torch.zeros(num_experts, slots_per_rank, dtype=torch.float32)
    for j, e in enumerate(ids):
        if e >= 0:
            onehot[e, j] = 1.0
    rep_idx = torch.tensor(rep[lo:lo + slots_per_rank], dtype=torch.int32)
    n_rep = torch.tensor([seen[e] if e >= 0 else 1 for e in ids], dtype=torch.int32)
    return [max(e, 0) for e in ids], onehot, rep_idx, n_rep


EPLB_T_MAX = 16384  # rows of the precomputed replica mask (a b128L step has 8192, b1 2176)


def replica_mask(rep_idx, n_rep, t_max=EPLB_T_MAX):
    """[t_max, S] bf16: 1 where token row t is slot j's share of its expert (t mod n_rep[j] == rep_idx[j]), the mask of
    local_affinities precomputed per layer at load: XLA lowers torch.remainder on [T, S] int32 to a sign / float chain
    (~29K PE instructions + 4.6K GpSimd ops, ~0.5 ms per layer at T = 8192 on trn3)."""
    import torch

    t = torch.arange(t_max, dtype=torch.int64).unsqueeze(1)
    return (torch.remainder(t, n_rep.long().unsqueeze(0)) == rep_idx.long().unsqueeze(0)).to(torch.bfloat16)


def local_affinities(affinities, onehot, rep_idx, n_rep, mine=None):
    """This rank's slot affinities [T, S] from the global ones [T, E]: slot j takes its expert's weight for the tokens t
    with t mod n_rep[j] == rep_idx[j] (0 elsewhere). The one-hot matmul selects columns exactly (one nonzero term, fp32
    accumulation) in bf16, the precision the MoE path rounds the affinities to next (an fp32 matmul lowered to ~36K PE
    instructions plus GpSimd work per step on trn3, ~0.5 ms per layer). mine: replica_mask's rows (T at most its length),
    else the mask is computed here."""
    import torch

    T = affinities.shape[0]
    a = (affinities.to(torch.bfloat16) @ onehot.to(torch.bfloat16)).float()
    if mine is not None and T <= mine.shape[0]:  # replica_mask, precomputed (same mask)
        return a * mine[:T].to(a.dtype)
    t = torch.arange(T, device=affinities.device, dtype=torch.int32).unsqueeze(1)
    mine = torch.remainder(t, n_rep.unsqueeze(0)) == rep_idx.unsqueeze(0)
    return a * mine.to(a.dtype)
