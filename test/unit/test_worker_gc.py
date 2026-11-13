# SPDX-License-Identifier: Apache-2.0
"""The worker GC policy (``VLLM_NEURON_WORKER_GC_POLICY``, vllm/worker/worker_gc.py).

Each mode runs in a fresh Python process (the GC state is process-wide): after the warm-up hook the process has the
intended GC state, knob off leaves it as Python set it, ``sync:N`` collects on every N-th step, and the log line
comes on its period. The worker test checks that NeuronWorker.execute_model calls the per-step hook only when a
policy is on.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
MODULE = ROOT / "vllm_neuron" / "vllm" / "worker" / "worker_gc.py"

# Load worker_gc by path (stdlib only), apply the policy as after the warm-up, run steps, print the GC state.
PROBE = r"""
import gc, importlib.util, json, logging, sys
logging.basicConfig(level=logging.INFO, stream=sys.stderr)
spec = importlib.util.spec_from_file_location("worker_gc", sys.argv[1])
wg = importlib.util.module_from_spec(spec); spec.loader.exec_module(wg)
before = {"enabled": gc.isenabled(), "threshold": list(gc.get_threshold()), "frozen": gc.get_freeze_count()}
w = wg.WorkerGc(rank=3)
w.after_warmup()
for _ in range(int(sys.argv[2])):
    w.on_step()
print(json.dumps({"before": before, "enabled": gc.isenabled(), "threshold": list(gc.get_threshold()),
                  "frozen": gc.get_freeze_count(), "mode": w.mode, "every": w.every, "active": w.active,
                  "sync_collects": w.sync_collects}))
"""


def probe(env: dict, steps: int = 0):
    clean = {
        k: v for k, v in os.environ.items() if not k.startswith("VLLM_NEURON_WORKER_GC")
    }
    proc = subprocess.run(
        [sys.executable, "-c", PROBE, str(MODULE), str(steps)],
        env={**clean, **env},
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1]), proc.stderr


def _load():
    import importlib.util

    spec = importlib.util.spec_from_file_location("worker_gc_t", MODULE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_parse_policy():
    wg = _load()
    assert wg.parse_policy("") == ("", 0) and wg.parse_policy("off") == ("", 0)
    assert wg.parse_policy("freeze") == ("freeze", 0)
    assert wg.parse_policy("RAISE") == ("raise", 0)
    assert wg.parse_policy("threshold") == ("threshold", 0)
    assert wg.parse_policy("disable") == ("disable", 0)
    assert wg.parse_policy("sync:500") == ("sync", 500)
    for bad in ("sync", "sync:0", "sync:x", "raise:5", "threshold:5", "maybe"):
        with pytest.raises(ValueError, match=wg.POLICY_ENV):
            wg.parse_policy(bad)
    assert wg.policy_from_env({wg.FREEZE_ENV: "1"}) == ("freeze", 0)
    assert wg.policy_from_env({wg.FREEZE_ENV: "1", wg.POLICY_ENV: "disable"}) == (
        "disable",
        0,
    )


def test_knob_off_leaves_the_gc_as_python_set_it():
    out, err = probe({}, steps=50)
    assert not out["active"] and out["mode"] == ""
    assert out["enabled"] == out["before"]["enabled"] is True
    assert out["threshold"] == out["before"]["threshold"]
    assert out["frozen"] == out["before"]["frozen"]
    assert "worker GC" not in err


@pytest.mark.parametrize(
    "env,enabled,young",
    [
        ({"VLLM_NEURON_WORKER_GC_FREEZE": "1"}, True, None),
        ({"VLLM_NEURON_WORKER_GC_POLICY": "freeze"}, True, None),
        ({"VLLM_NEURON_WORKER_GC_POLICY": "raise"}, True, 100_000),
        (
            {
                "VLLM_NEURON_WORKER_GC_POLICY": "raise",
                "VLLM_NEURON_WORKER_GC_THRESHOLD": "250000",
            },
            True,
            250_000,
        ),
        ({"VLLM_NEURON_WORKER_GC_POLICY": "disable"}, False, None),
        ({"VLLM_NEURON_WORKER_GC_POLICY": "sync:7"}, False, None),
    ],
    ids=["old-freeze", "freeze", "raise", "raise-250k", "disable", "sync"],
)
def test_each_mode_sets_its_gc_state(env, enabled, young):
    out, err = probe(env)
    assert out["active"] and out["frozen"] > out["before"]["frozen"]
    assert out["enabled"] is enabled
    if young is None:
        assert out["threshold"] == out["before"]["threshold"]
    else:
        assert out["threshold"] == [young, 50, 1000]
    assert "worker GC policy" in err and "rank 3" in err


@pytest.mark.parametrize("extra,young", [({}, 100_000), ({"VLLM_NEURON_WORKER_GC_THRESHOLD": "250000"}, 250_000)],
                         ids=["default", "250k"])
def test_threshold_sets_the_raise_thresholds_without_a_freeze(extra, young):
    """threshold = raise minus its collect + freeze: same thresholds, GC on, nothing frozen, no freeze log line."""
    out, err = probe({"VLLM_NEURON_WORKER_GC_POLICY": "threshold", **extra}, steps=20)
    assert out["active"] and out["mode"] == "threshold"
    assert out["frozen"] == out["before"]["frozen"]  # nothing frozen by the policy (the interpreter starts with a few)
    assert out["enabled"] is True and out["threshold"] == [young, 50, 1000]
    assert out["sync_collects"] == 0
    assert "worker GC policy threshold on rank 3" in err and "heap frozen" not in err


def test_threshold_runs_no_collect_at_the_warm_up():
    """The warm-up collect belongs to the freeze: threshold must not run it (no full collection in after_warmup)."""
    # full (generation-2) collections only: an automatic young collection may run inside after_warmup's logging
    src = PROBE.replace("w.after_warmup()", "c0 = gc.get_stats()[2]['collections']; w.after_warmup(); "
                        "c1 = gc.get_stats()[2]['collections']; print('COLL', c0 == c1, file=sys.stderr)")
    clean = {k: v for k, v in os.environ.items() if not k.startswith("VLLM_NEURON_WORKER_GC")}
    proc = subprocess.run([sys.executable, "-c", src, str(MODULE), "0"],
                          env={**clean, "VLLM_NEURON_WORKER_GC_POLICY": "threshold"},
                          capture_output=True, text=True, timeout=120, check=True)
    assert "COLL True" in proc.stderr, proc.stderr[-400:]
    proc = subprocess.run([sys.executable, "-c", src, str(MODULE), "0"],
                          env={**clean, "VLLM_NEURON_WORKER_GC_POLICY": "raise"},
                          capture_output=True, text=True, timeout=120, check=True)
    assert "COLL False" in proc.stderr, proc.stderr[-400:]  # control: raise collects before its freeze


def test_sync_collects_on_every_nth_step_on_every_rank():
    out, _ = probe({"VLLM_NEURON_WORKER_GC_POLICY": "sync:7"}, steps=50)
    assert out["sync_collects"] == 50 // 7
    assert out["enabled"] is False  # automatic collections stay off


def test_the_log_line_reports_rss_and_pauses():
    out, err = probe(
        {
            "VLLM_NEURON_WORKER_GC_POLICY": "sync:2",
            "VLLM_NEURON_WORKER_GC_LOG_S": "0.000001",
        },
        steps=4,
    )
    lines = [line for line in err.splitlines() if "worker GC rank 3 step" in line]
    assert lines and "rss" in lines[-1] and "sync collects 2" in lines[-1]


def test_the_worker_calls_the_step_hook_only_with_a_policy(monkeypatch):
    from vllm_neuron.vllm.worker import neuron_worker, worker_gc

    calls = []

    class Fake:
        active = True

        def on_step(self):
            calls.append(1)

    worker = neuron_worker.NeuronWorker.__new__(neuron_worker.NeuronWorker)
    worker.rank = 0
    worker._profiler = None
    worker.model_runner = SimpleNamespace(execute_model=lambda so: "out")
    monkeypatch.setattr(worker_gc, "_WORKER_GC", Fake())
    assert worker.execute_model(None) == "out" and calls == [1]
    off = neuron_worker.NeuronWorker.__new__(neuron_worker.NeuronWorker)
    off.rank, off._profiler = 0, None
    off.model_runner = SimpleNamespace(execute_model=lambda so: "out")
    Fake.active = False
    calls.clear()
    assert off.execute_model(None) == "out" and calls == []


FROZEN_PROBE = r"""
import gc, importlib.util, json, os, sys
spec = importlib.util.spec_from_file_location("worker_gc", sys.argv[1])
wg = importlib.util.module_from_spec(spec); spec.loader.exec_module(wg)
# long-lived state as after a warm-up: containers, a cycle, a closure, a class instance
weights = {f"layer{i}": [float(j) for j in range(64)] for i in range(200)}
ring = [1, 2]; ring.append(ring)
class Box:
    def __init__(self, v): self.v = v
boxes = [Box(i) for i in range(100)]
add = (lambda k: (lambda x: x + k))(5)
os.environ[wg.POLICY_ENV] = sys.argv[2]
w = wg.WorkerGc(rank=1)
w.after_warmup()
frozen = gc.get_freeze_count()
# serving: new garbage, collections, and the frozen objects still read and write
junk = [[i] * 10 for i in range(20000)]; del junk
gc.collect()
ok = (sum(weights["layer7"]) == sum(range(64)) and ring[2] is ring and sum(b.v for b in boxes) == sum(range(100))
      and add(1) == 6)
weights["layer7"].append(1.0); boxes[3].v = -1
ok = ok and len(weights["layer7"]) == 65 and boxes[3].v == -1
gc.unfreeze()
print(json.dumps({"frozen": frozen, "ok": ok, "after_unfreeze": gc.get_freeze_count()}))
"""


@pytest.mark.parametrize("policy", ["freeze", "raise", "disable", "sync:3"])
def test_frozen_objects_stay_valid(policy):
    """After the freeze, the warm-up's objects (dicts, lists, a reference cycle, instances, closures) keep their values,
    can be read and written while serving makes garbage and collects, and gc.unfreeze() releases them again."""
    clean = {k: v for k, v in os.environ.items() if not k.startswith("VLLM_NEURON_WORKER_GC")}
    proc = subprocess.run([sys.executable, "-c", FROZEN_PROBE, str(MODULE), policy], env=clean, capture_output=True,
                          text=True, timeout=120, check=True)
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["frozen"] > 1000 and out["ok"] and out["after_unfreeze"] == 0


def test_the_warm_up_collect_is_not_logged_as_a_pause():
    """The policy's own collect + freeze runs before the pause callback is attached, so the first log line reports no
    pause from it; a serving collection afterwards is counted."""
    probe_src = PROBE.replace("w.after_warmup()", "w.after_warmup(); w._log()")
    clean = {k: v for k, v in os.environ.items() if not k.startswith("VLLM_NEURON_WORKER_GC")}
    env = {**clean, "VLLM_NEURON_WORKER_GC_POLICY": "freeze", "VLLM_NEURON_WORKER_GC_LOG_S": "1000"}
    proc = subprocess.run([sys.executable, "-c", probe_src, str(MODULE), "0"], env=env, capture_output=True, text=True,
                          timeout=120, check=True)
    lines = [line for line in proc.stderr.splitlines() if "worker GC rank 3 step" in line]
    assert lines and "pauses 0 " in lines[0], lines
    probe_src2 = PROBE.replace("w.after_warmup()", "w.after_warmup(); gc.collect(); w._log()")
    proc = subprocess.run([sys.executable, "-c", probe_src2, str(MODULE), "0"], env=env, capture_output=True, text=True,
                          timeout=120, check=True)
    lines = [line for line in proc.stderr.splitlines() if "worker GC rank 3 step" in line]
    assert lines and "pauses 1 " in lines[0], lines
