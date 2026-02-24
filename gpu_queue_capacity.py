#!/usr/bin/env python3
"""Estimate user-relevant GPU queue capacity by model on Slurm.

This script reports, per GPU model:
1) Estimated max capacity right now
2) Estimated max capacity within a horizon (default 5 minutes)
3) Priority-adjusted capacity based on higher-priority pending demand
4) Free GPU, CPU, and memory totals used to compute those capacities

Compared to raw free-GPU counting, it accounts for:
- partition/user access controls
- CPU and memory headroom per GPU model (gfree-style soft limits)
- currently running jobs ending before the horizon
- pending jobs with higher priority than your current pending jobs
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import math
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Sequence, Set


UNSCHEDULABLE_NODE_STATES = {
    "DOWN",
    "DRAIN",
    "DRAINING",
    "FAIL",
    "FAILING",
    "UNKNOWN",
    "INVAL",
    "MAINT",
    "FUTURE",
    "POWER_DOWN",
    "POWERING_DOWN",
    "REBOOT",
    "REBOOT_REQUESTED",
    "NO_RESPOND",
}

PENDING_REASONS_THAT_CAN_BLOCK = {"PRIORITY", "RESOURCES", "NONE"}

# Soft resource targets per GPU model (matching gfree guidance).
MODEL_POLICIES: Dict[str, Dict[str, float | str]] = {
    "a100_80gb": {
        "label": "80 GB A100",
        "cores_per_gpu": 12.0,
        "mem_gb_per_gpu": 240.0,
        "sbatch_hint": "--constraint=gpu80",
    },
    "a100_40gb": {
        "label": "40 GB A100",
        "cores_per_gpu": 64.0,
        "mem_gb_per_gpu": 360.0,
        "sbatch_hint": "--constraint='nomig&gpu40'",
    },
    "a100_mig_40gb": {
        "label": "40 GB MIG A100",
        "cores_per_gpu": 6.0,
        "mem_gb_per_gpu": 120.0,
        "sbatch_hint": "--constraint='intel&gpu40'",
    },
    "a100_mig_10gb": {
        "label": "10 GB MIG A100",
        "cores_per_gpu": 1.0,
        "mem_gb_per_gpu": 32.0,
        "sbatch_hint": "--constraint=mig",
    },
    "gh200_96gb": {
        "label": "96 GB Grace Hopper",
        "cores_per_gpu": 72.0,
        "mem_gb_per_gpu": 525.0,
        "sbatch_hint": "--partition=grace",
    },
    "h200_141gb": {
        "label": "141 GB H200",
        "cores_per_gpu": 8.0,
        "mem_gb_per_gpu": 185.0,
        "sbatch_hint": "--partition=ailab",
    },
    "h100_80gb": {
        "label": "80 GB H100",
        "cores_per_gpu": 12.0,
        "mem_gb_per_gpu": 120.0,
        "sbatch_hint": "--constraint=h100",
    },
}

DEFAULT_POLICY = {"label": "GPU", "cores_per_gpu": 1.0, "mem_gb_per_gpu": 1.0, "sbatch_hint": "(none)"}


@dataclass
class PartitionInfo:
    name: str
    state: str
    allow_groups: Set[str]
    allow_accounts: Set[str]


@dataclass
class NodeInfo:
    name: str
    model_id: str
    model_label: str
    cfg_gpu: int
    alloc_gpu: int
    free_gpu_now: int
    cpu_tot: int
    cpu_alloc: int
    free_cpu_now: int
    mem_tot_gb: float
    mem_alloc_gb: float
    free_mem_now_gb: float
    partitions: Set[str]
    features: Set[str]
    state: str
    is_planned: bool


@dataclass
class PendingJob:
    job_id: str
    user: str
    partition: str
    priority: int
    reason: str
    features: str
    tres_per_node: str
    cpu_total: int
    mem_spec: str
    nodes: int


def run_cmd(args: Sequence[str]) -> str:
    proc = subprocess.run(args, text=True, capture_output=True)
    if proc.returncode != 0:
        cmd = " ".join(args)
        err = proc.stderr.strip() or proc.stdout.strip() or "unknown error"
        raise RuntimeError(f"Command failed: {cmd}\n{err}")
    return proc.stdout


def parse_csv_tokens(raw: str) -> List[str]:
    return [x.strip().lower() for x in raw.split(",") if x.strip()]


def parse_keyvals(line: str) -> Dict[str, str]:
    return dict(re.findall(r"(\S+?)=([^ ]+)", line))


def parse_list_field(raw: str) -> Set[str]:
    if not raw or raw == "(null)":
        return set()
    out = set()
    for tok in raw.split(","):
        tok = tok.strip().rstrip("*")
        if tok:
            out.add(tok)
    return out


def has_token_match(values: Iterable[str], tokens: Sequence[str]) -> bool:
    lowered = [v.lower() for v in values]
    for tok in tokens:
        for v in lowered:
            if tok in v:
                return True
    return False


def base_state(raw: str) -> str:
    return re.split(r"[+*]", raw, maxsplit=1)[0].upper()


def state_tokens(raw: str) -> Set[str]:
    toks = re.split(r"[^A-Za-z_]+", raw.upper())
    return {t for t in toks if t}


def memory_to_gb(quantity: float, unit: str) -> float:
    unit = unit.upper()
    scale = {
        "K": 1.0 / (1000.0 * 1000.0),
        "M": 1.0 / 1000.0,
        "G": 1.0,
        "T": 1000.0,
        "P": 1000.0 * 1000.0,
    }
    return quantity * scale.get(unit, 1.0 / 1000.0)


def parse_mem_spec_total_gb(spec: str, cpu_total: int, nodes: int) -> float:
    if not spec or spec in {"N/A", "(null)"}:
        return 0.0
    s = spec.strip()
    mode = "n"
    if s[-1].lower() in {"c", "n"}:
        mode = s[-1].lower()
        s = s[:-1]
    m = re.match(r"(?P<num>\d+(?:\.\d+)?)(?P<unit>[KMGTP]?)$", s, flags=re.IGNORECASE)
    if not m:
        return 0.0
    num = float(m.group("num"))
    unit = m.group("unit") or "M"
    per = memory_to_gb(num, unit)
    if mode == "c":
        return per * max(cpu_total, 0)
    return per * max(nodes, 1)


def parse_gpu_model_and_cfg(gres: str) -> tuple[str, int] | None:
    if not gres or gres == "(null)":
        return None
    counts: Dict[str, int] = collections.defaultdict(int)
    for part in gres.split(","):
        part = part.strip()
        m = re.match(r"gpu:(?:(?P<model>[^:(),]+):)?(?P<count>\d+)", part)
        if not m:
            continue
        model = m.group("model") or "gpu"
        counts[model] += int(m.group("count"))
    if not counts or len(counts) != 1:
        return None
    model, count = next(iter(counts.items()))
    return model, count


def parse_alloc_gpu(alloc_tres: str) -> int:
    if not alloc_tres:
        return 0
    vals = re.findall(r"gres/gpu(?::[^=,]+)?=(\d+)", alloc_tres)
    return sum(int(v) for v in vals) if vals else 0


def parse_gpu_per_node_from_tres_per_node(tres_per_node: str) -> int:
    if not tres_per_node:
        return 0
    vals = re.findall(r"gres/gpu(?::[^:|,]+)?:(\d+)", tres_per_node)
    return sum(int(v) for v in vals) if vals else 0


def parse_features(raw: str) -> Set[str]:
    return parse_list_field(raw)


def model_id_from_node(gres_model: str, features: Set[str]) -> str:
    f = {x.lower() for x in features}
    m = gres_model.lower()
    if m == "a100":
        if "gpu80" in f and "nomig" in f:
            return "a100_80gb"
        if "gpu40" in f and "nomig" in f:
            return "a100_40gb"
        return "a100_80gb"
    if m == "3g.40gb":
        return "a100_mig_40gb"
    if m == "1g.10gb":
        return "a100_mig_10gb"
    if m == "h200":
        return "h200_141gb"
    if m == "gh200":
        return "gh200_96gb"
    if m == "h100":
        return "h100_80gb"
    return m


def label_for_model(model_id: str) -> str:
    return str(MODEL_POLICIES.get(model_id, DEFAULT_POLICY)["label"])


def user_groups() -> Set[str]:
    out = run_cmd(["id", "-Gn"]).strip()
    return {x.strip() for x in out.split() if x.strip()}


def user_accounts(user: str) -> Set[str]:
    try:
        out = run_cmd(
            [
                "sacctmgr",
                "-n",
                "-P",
                "show",
                "associations",
                f"user={user}",
                "format=account",
            ]
        )
    except RuntimeError:
        return set()
    accounts = set()
    for line in out.splitlines():
        account = line.strip().split("|")[0].strip()
        if account:
            accounts.add(account)
    return accounts


def parse_partition_blocks(text: str) -> List[PartitionInfo]:
    blocks = [b for b in text.split("\n\n") if b.strip()]
    out: List[PartitionInfo] = []
    for block in blocks:
        kv: Dict[str, str] = {}
        for line in block.splitlines():
            kv.update(parse_keyvals(line))
        name = kv.get("PartitionName")
        if not name:
            continue
        st = base_state(kv.get("State", "UNKNOWN"))
        out.append(
            PartitionInfo(
                name=name,
                state=st,
                allow_groups={x.lower() for x in parse_list_field(kv.get("AllowGroups", "ALL"))},
                allow_accounts={x.lower() for x in parse_list_field(kv.get("AllowAccounts", "ALL"))},
            )
        )
    return out


def collect_allowed_partitions(
    user: str,
    exclude_partition_tokens: Sequence[str],
    include_partition_tokens: Sequence[str],
) -> Set[str]:
    parts_raw = run_cmd(["scontrol", "show", "partition"])
    parts = parse_partition_blocks(parts_raw)
    groups = {g.lower() for g in user_groups()}
    accounts = {a.lower() for a in user_accounts(user)}
    if not accounts:
        env_account = os.environ.get("SLURM_ACCOUNT", "").strip().lower()
        if env_account:
            accounts = {env_account}

    include_names = {x.lower() for x in include_partition_tokens if x}
    allowed: Set[str] = set()
    for p in parts:
        pname = p.name.lower()
        if p.state != "UP":
            continue
        if has_token_match([p.name], exclude_partition_tokens):
            continue
        if include_names and pname not in include_names:
            continue

        if "all" not in p.allow_groups and not (groups & p.allow_groups):
            continue
        if "all" not in p.allow_accounts and accounts and not (accounts & p.allow_accounts):
            continue
        allowed.add(p.name)
    return allowed


def collect_nodes(
    allowed_partitions: Set[str],
    exclude_feature_tokens: Sequence[str],
) -> Dict[str, NodeInfo]:
    out = run_cmd(["scontrol", "show", "node", "-o"])
    nodes: Dict[str, NodeInfo] = {}
    for line in out.splitlines():
        kv = parse_keyvals(line)
        name = kv.get("NodeName")
        if not name:
            continue

        parsed = parse_gpu_model_and_cfg(kv.get("Gres", ""))
        if parsed is None:
            continue
        gres_model, cfg_gpu = parsed
        features = parse_features(kv.get("AvailableFeatures", ""))
        if has_token_match(features, exclude_feature_tokens):
            continue

        partitions = parse_list_field(kv.get("Partitions", ""))
        partitions = {p for p in partitions if p in allowed_partitions}
        if not partitions:
            continue

        state_raw = kv.get("State", "")
        stoks = state_tokens(state_raw)
        state = base_state(state_raw or "UNKNOWN")
        if stoks & UNSCHEDULABLE_NODE_STATES:
            continue

        cpu_tot = int(kv.get("CPUTot", "0"))
        cpu_alloc = int(kv.get("CPUAlloc", "0"))
        free_cpu = max(cpu_tot - cpu_alloc, 0)

        real_mem_mb = float(kv.get("RealMemory", "0"))
        alloc_mem_mb = float(kv.get("AllocMem", "0"))
        mem_tot_gb = real_mem_mb / 1000.0
        mem_alloc_gb = alloc_mem_mb / 1000.0
        free_mem_gb = max(mem_tot_gb - mem_alloc_gb, 0.0)

        alloc_gpu = parse_alloc_gpu(kv.get("AllocTRES", ""))
        free_gpu = max(cfg_gpu - alloc_gpu, 0)

        model_id = model_id_from_node(gres_model, features)
        nodes[name] = NodeInfo(
            name=name,
            model_id=model_id,
            model_label=label_for_model(model_id),
            cfg_gpu=cfg_gpu,
            alloc_gpu=alloc_gpu,
            free_gpu_now=free_gpu,
            cpu_tot=cpu_tot,
            cpu_alloc=cpu_alloc,
            free_cpu_now=free_cpu,
            mem_tot_gb=mem_tot_gb,
            mem_alloc_gb=mem_alloc_gb,
            free_mem_now_gb=free_mem_gb,
            partitions=partitions,
            features=features,
            state=state,
            is_planned=("PLANNED" in stoks),
        )
    return nodes


def expand_nodelist(nodelist: str, cache: Dict[str, List[str]]) -> List[str]:
    if nodelist in cache:
        return cache[nodelist]
    if not nodelist or nodelist in {"(null)", "N/A"}:
        cache[nodelist] = []
        return []
    try:
        out = run_cmd(["scontrol", "show", "hostnames", nodelist])
        hosts = [x.strip() for x in out.splitlines() if x.strip()]
    except RuntimeError:
        hosts = []
    cache[nodelist] = hosts
    return hosts


def parse_iso_ts(raw: str) -> dt.datetime | None:
    if not raw or raw in {"N/A", "Unknown"}:
        return None
    try:
        return dt.datetime.fromisoformat(raw)
    except ValueError:
        return None


def collect_releases_within_horizon(
    tracked_nodes: Set[str],
    cutoff: dt.datetime,
) -> Dict[str, Dict[str, float]]:
    out = run_cmd(["squeue", "-h", "-t", "RUNNING", "-o", "%e|%N|%b|%C|%m|%D"])
    host_cache: Dict[str, List[str]] = {}
    release: Dict[str, Dict[str, float]] = collections.defaultdict(
        lambda: {"gpu": 0.0, "cpu": 0.0, "mem_gb": 0.0}
    )

    for line in out.splitlines():
        parts = line.split("|")
        if len(parts) != 6:
            continue
        end_raw, nodelist, tres_per_node, cpu_total_raw, mem_spec, nodes_raw = parts
        end_ts = parse_iso_ts(end_raw)
        if end_ts is None or end_ts > cutoff:
            continue

        gpu_per_node = parse_gpu_per_node_from_tres_per_node(tres_per_node)
        if gpu_per_node <= 0:
            continue

        try:
            cpu_total = int(cpu_total_raw)
        except ValueError:
            cpu_total = 0
        try:
            num_nodes = max(int(nodes_raw), 1)
        except ValueError:
            num_nodes = 1

        hosts = [h for h in expand_nodelist(nodelist, host_cache) if h in tracked_nodes]
        if not hosts:
            continue

        cpu_per_node = math.ceil(cpu_total / max(num_nodes, 1))
        mem_total_gb = parse_mem_spec_total_gb(mem_spec, cpu_total=cpu_total, nodes=num_nodes)
        mem_per_node_gb = mem_total_gb / max(num_nodes, 1)

        for host in hosts:
            release[host]["gpu"] += float(gpu_per_node)
            release[host]["cpu"] += float(cpu_per_node)
            release[host]["mem_gb"] += float(mem_per_node_gb)
    return release


def collect_pending_jobs() -> List[PendingJob]:
    out = run_cmd(["squeue", "-h", "-t", "PENDING", "-o", "%i|%u|%P|%Q|%r|%f|%b|%C|%m|%D"])
    jobs: List[PendingJob] = []
    for line in out.splitlines():
        parts = line.split("|")
        if len(parts) != 10:
            continue
        jid, user, part, prio_raw, reason, features, tres_per_node, cpu_raw, mem_spec, nodes_raw = parts
        try:
            prio = int(prio_raw)
        except ValueError:
            prio = 0
        try:
            cpu_total = int(cpu_raw)
        except ValueError:
            cpu_total = 0
        try:
            nodes = max(int(nodes_raw), 1)
        except ValueError:
            nodes = 1

        jobs.append(
            PendingJob(
                job_id=jid,
                user=user,
                partition=part,
                priority=prio,
                reason=reason.upper(),
                features=features if features != "(null)" else "",
                tres_per_node=tres_per_node,
                cpu_total=cpu_total,
                mem_spec=mem_spec,
                nodes=nodes,
            )
        )
    return jobs


def model_tokens_for_matching(model_id: str) -> Set[str]:
    mapping = {
        "a100_80gb": {"a100", "gpu80"},
        "a100_40gb": {"a100", "gpu40", "nomig"},
        "a100_mig_40gb": {"3g.40gb", "gpu40"},
        "a100_mig_10gb": {"1g.10gb", "mig"},
        "gh200_96gb": {"gh200", "grace"},
        "h200_141gb": {"h200"},
        "h100_80gb": {"h100"},
    }
    return mapping.get(model_id, {model_id})


def parse_feature_tokens(expr: str) -> Set[str]:
    if not expr:
        return set()
    toks = re.split(r"[^A-Za-z0-9_.-]+", expr.lower())
    return {t for t in toks if t}


def model_ids_from_gpu_token(token: str) -> Set[str]:
    t = token.lower()
    mapping = {
        "a100": {"a100_80gb", "a100_40gb"},
        "h100": {"h100_80gb"},
        "h200": {"h200_141gb"},
        "gh200": {"gh200_96gb"},
        "3g.40gb": {"a100_mig_40gb"},
        "1g.10gb": {"a100_mig_10gb"},
    }
    return set(mapping.get(t, {t}))


def pending_job_specific_models(job: PendingJob) -> Set[str]:
    tres = job.tres_per_node or ""
    specific: Set[str] = set()

    explicit = re.findall(r"gres/gpu:([^:|,]+):(\d+)", tres)
    for tok, _ in explicit:
        specific.update(model_ids_from_gpu_token(tok))
    if specific:
        return specific

    ftoks = parse_feature_tokens(job.features)
    if not ftoks:
        return set()

    if "h200" in ftoks:
        return {"h200_141gb"}
    if "h100" in ftoks:
        return {"h100_80gb"}
    if "gh200" in ftoks or "grace" in ftoks:
        return {"gh200_96gb"}
    if "mig" in ftoks:
        return {"a100_mig_10gb", "a100_mig_40gb"}
    if "gpu40" in ftoks and "nomig" in ftoks:
        return {"a100_40gb"}
    if "gpu40" in ftoks and "intel" in ftoks:
        return {"a100_mig_40gb"}
    if "gpu80" in ftoks and "a100" in ftoks:
        return {"a100_80gb"}
    if "a100" in ftoks:
        return {"a100_80gb", "a100_40gb"}
    return set()


def pending_job_match_kind(job: PendingJob, model_id: str) -> str:
    if parse_gpu_per_node_from_tres_per_node(job.tres_per_node) <= 0:
        return "none"
    specific = pending_job_specific_models(job)
    if specific:
        return "explicit" if model_id in specific else "none"
    return "generic"


def capacity_for_resources(
    free_gpu: float,
    free_cpu: float,
    free_mem_gb: float,
    cores_per_gpu: float,
    mem_gb_per_gpu: float,
) -> int:
    if free_gpu <= 0:
        return 0
    by_gpu = int(math.floor(free_gpu))
    by_cpu = int(math.floor(free_cpu / max(cores_per_gpu, 1e-9)))
    by_mem = int(math.floor(free_mem_gb / max(mem_gb_per_gpu, 1e-9)))
    return max(min(by_gpu, by_cpu, by_mem), 0)


def pending_job_gpu_equiv_for_model(job: PendingJob, model_id: str) -> int:
    policy = MODEL_POLICIES.get(model_id, DEFAULT_POLICY)
    cores_per_gpu = float(policy["cores_per_gpu"])
    mem_gb_per_gpu = float(policy["mem_gb_per_gpu"])

    gpu_per_node = parse_gpu_per_node_from_tres_per_node(job.tres_per_node)
    total_gpu = gpu_per_node * max(job.nodes, 1)
    mem_total_gb = parse_mem_spec_total_gb(job.mem_spec, cpu_total=job.cpu_total, nodes=job.nodes)

    by_gpu = total_gpu
    by_cpu = int(math.ceil(job.cpu_total / max(cores_per_gpu, 1e-9)))
    by_mem = int(math.ceil(mem_total_gb / max(mem_gb_per_gpu, 1e-9)))
    return max(by_gpu, by_cpu, by_mem, 0)


def build_rows(
    nodes: Mapping[str, NodeInfo],
    releases: Mapping[str, Mapping[str, float]],
    pending_jobs: Sequence[PendingJob],
    user: str,
    horizon_minutes: int,
    include_planned: bool,
) -> List[Dict[str, object]]:
    user_pending = [j for j in pending_jobs if j.user == user]
    user_prio_by_partition: Dict[str, int] = {}
    for j in user_pending:
        user_prio_by_partition[j.partition] = max(user_prio_by_partition.get(j.partition, 0), j.priority)
    global_user_prio = max([j.priority for j in user_pending], default=0)

    grouped: Dict[str, Dict[str, object]] = {}
    for node in nodes.values():
        model_id = node.model_id
        st = grouped.setdefault(
            model_id,
            {
                "model_id": model_id,
                "model": node.model_label,
                "nodes": 0,
                "gpu_per_node": set(),
                "partitions": set(),
                "right_now_free_cpu_total": 0,
                "right_now_free_mem_gb_total": 0.0,
                "right_now_total_fit": 0,
                "right_now_single_node_fit_max": 0,
                "within_horizon_free_cpu_total_est": 0,
                "within_horizon_free_mem_gb_total_est": 0.0,
                "within_horizon_total_fit_est": 0,
                "within_horizon_single_node_fit_max_est": 0,
                "right_now_raw_gpu_total": 0,
                "within_horizon_raw_gpu_total_est": 0,
            },
        )
        policy = MODEL_POLICIES.get(model_id, DEFAULT_POLICY)
        cores_per_gpu = float(policy["cores_per_gpu"])
        mem_gb_per_gpu = float(policy["mem_gb_per_gpu"])

        rel = releases.get(node.name, {"gpu": 0.0, "cpu": 0.0, "mem_gb": 0.0})
        free_gpu_now = float(node.free_gpu_now)
        free_cpu_now = float(node.free_cpu_now)
        free_mem_now = float(node.free_mem_now_gb)

        future_gpu = min(float(node.cfg_gpu), free_gpu_now + float(rel.get("gpu", 0.0)))
        future_cpu = min(float(node.cpu_tot), free_cpu_now + float(rel.get("cpu", 0.0)))
        future_mem = min(float(node.mem_tot_gb), free_mem_now + float(rel.get("mem_gb", 0.0)))

        # PLANNED means resources are reserved for higher-priority work.
        if node.is_planned and not include_planned:
            free_gpu_now = 0.0
            free_cpu_now = 0.0
            free_mem_now = 0.0
            future_gpu = 0.0
            future_cpu = 0.0
            future_mem = 0.0

        cap_now = capacity_for_resources(
            free_gpu=free_gpu_now,
            free_cpu=free_cpu_now,
            free_mem_gb=free_mem_now,
            cores_per_gpu=cores_per_gpu,
            mem_gb_per_gpu=mem_gb_per_gpu,
        )
        cap_future = capacity_for_resources(
            free_gpu=future_gpu,
            free_cpu=future_cpu,
            free_mem_gb=future_mem,
            cores_per_gpu=cores_per_gpu,
            mem_gb_per_gpu=mem_gb_per_gpu,
        )

        st["nodes"] = int(st["nodes"]) + 1
        st["gpu_per_node"].add(node.cfg_gpu)
        st["partitions"].update(node.partitions)
        st["right_now_free_cpu_total"] = int(st["right_now_free_cpu_total"]) + int(math.floor(free_cpu_now))
        st["right_now_free_mem_gb_total"] = float(st["right_now_free_mem_gb_total"]) + free_mem_now
        st["right_now_total_fit"] = int(st["right_now_total_fit"]) + cap_now
        st["within_horizon_free_cpu_total_est"] = int(st["within_horizon_free_cpu_total_est"]) + int(
            math.floor(future_cpu)
        )
        st["within_horizon_free_mem_gb_total_est"] = float(
            st["within_horizon_free_mem_gb_total_est"]
        ) + future_mem
        st["within_horizon_total_fit_est"] = int(st["within_horizon_total_fit_est"]) + cap_future
        st["right_now_single_node_fit_max"] = max(int(st["right_now_single_node_fit_max"]), cap_now)
        st["within_horizon_single_node_fit_max_est"] = max(
            int(st["within_horizon_single_node_fit_max_est"]), cap_future
        )
        st["right_now_raw_gpu_total"] = int(st["right_now_raw_gpu_total"]) + int(math.floor(free_gpu_now))
        st["within_horizon_raw_gpu_total_est"] = int(st["within_horizon_raw_gpu_total_est"]) + int(
            math.floor(future_gpu)
        )

    rows: List[Dict[str, object]] = []
    for model_id, st in grouped.items():
        model_partitions = set(st["partitions"])
        policy = MODEL_POLICIES.get(model_id, DEFAULT_POLICY)

        priority_ahead_explicit_gpu_equiv = 0
        priority_ahead_generic_gpu_equiv = 0
        competing_jobs = 0
        for j in pending_jobs:
            if j.partition not in model_partitions:
                continue
            if j.reason and j.reason not in PENDING_REASONS_THAT_CAN_BLOCK:
                continue
            threshold = user_prio_by_partition.get(j.partition, global_user_prio)
            if j.priority <= threshold:
                continue
            kind = pending_job_match_kind(j, model_id)
            if kind == "none":
                continue
            demand = pending_job_gpu_equiv_for_model(j, model_id)
            if kind == "explicit":
                priority_ahead_explicit_gpu_equiv += demand
            else:
                priority_ahead_generic_gpu_equiv += demand
            competing_jobs += 1

        now_adj_opt = max(int(st["right_now_total_fit"]) - priority_ahead_explicit_gpu_equiv, 0)
        future_adj_opt = max(
            int(st["within_horizon_total_fit_est"]) - priority_ahead_explicit_gpu_equiv, 0
        )
        now_adj_strict = max(now_adj_opt - priority_ahead_generic_gpu_equiv, 0)
        future_adj_strict = max(future_adj_opt - priority_ahead_generic_gpu_equiv, 0)

        rows.append(
            {
                "model_id": model_id,
                "model": st["model"],
                "sbatch_hint": str(policy.get("sbatch_hint", "(none)")),
                "nodes": st["nodes"],
                "gpu_per_node": ",".join(str(x) for x in sorted(st["gpu_per_node"])),
                "partitions": ",".join(sorted(model_partitions)),
                "right_now_raw_gpu_total": st["right_now_raw_gpu_total"],
                "right_now_free_cpu_total": st["right_now_free_cpu_total"],
                "right_now_free_mem_gb_total": round(float(st["right_now_free_mem_gb_total"]), 1),
                "right_now_total_fit": st["right_now_total_fit"],
                "right_now_single_node_fit_max": st["right_now_single_node_fit_max"],
                "within_horizon_raw_gpu_total_est": st["within_horizon_raw_gpu_total_est"],
                "within_horizon_free_cpu_total_est": st["within_horizon_free_cpu_total_est"],
                "within_horizon_free_mem_gb_total_est": round(
                    float(st["within_horizon_free_mem_gb_total_est"]), 1
                ),
                "within_horizon_total_fit_est": st["within_horizon_total_fit_est"],
                "within_horizon_single_node_fit_max_est": st["within_horizon_single_node_fit_max_est"],
                "priority_ahead_explicit_gpu_equiv_est": priority_ahead_explicit_gpu_equiv,
                "priority_ahead_generic_gpu_equiv_est": priority_ahead_generic_gpu_equiv,
                "priority_competing_jobs_est": competing_jobs,
                "priority_adjusted_now_fit_opt_est": now_adj_opt,
                "priority_adjusted_now_fit_strict_est": now_adj_strict,
                "priority_adjusted_within_horizon_fit_opt_est": future_adj_opt,
                "priority_adjusted_within_horizon_fit_strict_est": future_adj_strict,
            }
        )

    rows.sort(key=lambda x: str(x["model"]))
    return rows


def render_table(headers: Sequence[str], data: Sequence[Sequence[str]]) -> None:
    widths = [len(h) for h in headers]
    for row in data:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    fmt = "  ".join(f"{{:{w}}}" for w in widths)
    print(fmt.format(*headers))
    print(fmt.format(*["-" * w for w in widths]))
    for row in data:
        print(fmt.format(*row))


def print_compact_table(rows: Sequence[Mapping[str, object]]) -> None:
    if not rows:
        print("No eligible GPU nodes found after filters.")
        return

    rows_sorted = sorted(
        rows,
        key=lambda r: (
            -int(r.get("right_now_total_fit", 0)),
            -int(r.get("right_now_raw_gpu_total", 0)),
            str(r.get("model", "")),
        ),
    )

    headers = [
        "MODEL",
        "NOW_GPU",
        "NOW_FREE_CPU",
        "NOW_FREE_MEM_GB",
        "NOW_FIT",
        "SBATCH_HINT",
    ]
    data = []
    for r in rows_sorted:
        data.append(
            [
                str(r["model"]),
                str(r["right_now_raw_gpu_total"]),
                str(r["right_now_free_cpu_total"]),
                str(r["right_now_free_mem_gb_total"]),
                str(r["right_now_total_fit"]),
                str(r["sbatch_hint"]),
            ]
        )
    render_table(headers, data)


def print_detailed_table(rows: Sequence[Mapping[str, object]], horizon_minutes: int) -> None:
    if not rows:
        print("No eligible GPU nodes found after filters.")
        return

    headers = [
        "MODEL",
        "NODES",
        "GPU/NODE",
        "NOW_FREE_GPU",
        "NOW_FREE_CPU",
        "NOW_FREE_MEM_GB",
        "NOW_FIT",
        "NOW_SINGLE",
        f"WITHIN_{horizon_minutes}M_FREE_GPU",
        f"WITHIN_{horizon_minutes}M_FREE_CPU",
        f"WITHIN_{horizon_minutes}M_FREE_MEM_GB",
        f"WITHIN_{horizon_minutes}M_FIT",
        "PRIO_EXP_AHEAD",
        "PRIO_GEN_AHEAD",
        f"PRIO_OPT_{horizon_minutes}M",
        f"PRIO_STRICT_{horizon_minutes}M",
        "PARTITIONS",
    ]
    data = []
    for r in rows:
        data.append(
            [
                str(r["model"]),
                str(r["nodes"]),
                str(r["gpu_per_node"]),
                str(r["right_now_raw_gpu_total"]),
                str(r["right_now_free_cpu_total"]),
                str(r["right_now_free_mem_gb_total"]),
                str(r["right_now_total_fit"]),
                str(r["right_now_single_node_fit_max"]),
                str(r["within_horizon_raw_gpu_total_est"]),
                str(r["within_horizon_free_cpu_total_est"]),
                str(r["within_horizon_free_mem_gb_total_est"]),
                str(r["within_horizon_total_fit_est"]),
                str(r["priority_ahead_explicit_gpu_equiv_est"]),
                str(r["priority_ahead_generic_gpu_equiv_est"]),
                str(r["priority_adjusted_within_horizon_fit_opt_est"]),
                str(r["priority_adjusted_within_horizon_fit_strict_est"]),
                str(r["partitions"]),
            ]
        )

    render_table(headers, data)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Estimate max GPU resources you can get now/soon by model, "
            "including CPU+mem fitting and priority queue pressure."
        )
    )
    p.add_argument(
        "--horizon-minutes",
        type=int,
        default=5,
        help="Minutes ahead for the near-term estimate (default: 5).",
    )
    p.add_argument(
        "--exclude-partitions",
        default="pli,pli-lc,cryoem,grace,all",
        help="Comma-separated partition-name substrings to exclude.",
    )
    p.add_argument(
        "--exclude-features",
        default="pli,cryoem",
        help="Comma-separated node-feature substrings to exclude.",
    )
    p.add_argument(
        "--include-partitions",
        default="gpu,ailab,mig",
        help="Optional comma-separated partition names to include.",
    )
    p.add_argument(
        "--include-planned",
        action="store_true",
        help="Include resources on nodes in *PLANNED state (default: excluded).",
    )
    p.add_argument(
        "--detailed",
        action="store_true",
        help="Show full detailed table (default is compact now-free view).",
    )
    p.add_argument("--json", action="store_true", help="Emit JSON.")
    return p


def main(argv: Sequence[str]) -> int:
    args = build_parser().parse_args(argv)
    if args.horizon_minutes < 0:
        print("--horizon-minutes must be >= 0", file=sys.stderr)
        return 2

    user = os.environ.get("USER", "").strip() or run_cmd(["id", "-un"]).strip()
    now = dt.datetime.now()
    cutoff = now + dt.timedelta(minutes=args.horizon_minutes)

    exclude_partitions = parse_csv_tokens(args.exclude_partitions)
    exclude_features = parse_csv_tokens(args.exclude_features)
    include_partitions = parse_csv_tokens(args.include_partitions)

    try:
        allowed_parts = collect_allowed_partitions(
            user=user,
            exclude_partition_tokens=exclude_partitions,
            include_partition_tokens=include_partitions,
        )
        nodes = collect_nodes(
            allowed_partitions=allowed_parts,
            exclude_feature_tokens=exclude_features,
        )
        releases = collect_releases_within_horizon(set(nodes), cutoff)
        pending = collect_pending_jobs()
        rows = build_rows(
            nodes=nodes,
            releases=releases,
            pending_jobs=pending,
            user=user,
            horizon_minutes=args.horizon_minutes,
            include_planned=args.include_planned,
        )
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    total_now_fit = sum(int(r.get("right_now_total_fit", 0)) for r in rows)
    total_within_fit = sum(int(r.get("within_horizon_total_fit_est", 0)) for r in rows)
    status_now = (
        "NO_GPU_AVAILABLE_RIGHT_NOW"
        if total_now_fit <= 0
        else f"GPU_AVAILABLE_RIGHT_NOW (estimated bundles={total_now_fit})"
    )

    payload = {
        "generated_at": now.isoformat(timespec="seconds"),
        "user": user,
        "horizon_minutes": args.horizon_minutes,
        "cutoff": cutoff.isoformat(timespec="seconds"),
        "allowed_partitions": sorted(allowed_parts),
        "exclude_partitions": exclude_partitions,
        "exclude_features": exclude_features,
        "include_partitions": include_partitions,
        "include_planned": args.include_planned,
        "status_now": status_now,
        "total_now_fit_bundles": total_now_fit,
        "total_within_horizon_fit_bundles_est": total_within_fit,
        "models": rows,
        "notes": [
            "Default table is compact (now-free resources only). Use --detailed for full view.",
            "NOW_FIT/WITHIN_*_FIT use per-model CPU+memory-per-GPU soft limits (gfree-style).",
            "PRIO_EXP_AHEAD is higher-priority demand explicitly constrained to that model.",
            "PRIO_GEN_AHEAD is higher-priority generic GPU demand that can also consume that model.",
            "PRIO_OPT_* subtracts explicit demand only; PRIO_STRICT_* subtracts explicit+generic demand.",
        ],
    }

    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    print(
        f"Generated at {payload['generated_at']} (user={user}, cutoff={payload['cutoff']}, "
        f"horizon={args.horizon_minutes}m)"
    )
    print("Allowed partitions:", ",".join(payload["allowed_partitions"]) or "(none)")
    print("Excluded partition tokens:", ",".join(exclude_partitions) or "(none)")
    print("Excluded feature tokens:", ",".join(exclude_features) or "(none)")
    print("Include planned nodes:", "yes" if args.include_planned else "no")
    print("Status now:", payload["status_now"])
    if total_now_fit <= 0:
        print("No GPU available at this moment under combined GPU+CPU+memory constraints.")
    if args.detailed:
        print_detailed_table(rows, args.horizon_minutes)
    else:
        print_compact_table(rows)
    print("\nNotes:")
    for n in payload["notes"]:
        print(f"- {n}")
    return 0


def main_entry() -> None:
    raise SystemExit(main(sys.argv[1:]))


if __name__ == "__main__":
    main_entry()
