from __future__ import annotations

import argparse
import csv
import gc
import glob
import importlib
import inspect
import json
import math
import os
import platform
import random
import sys
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch_geometric.data import Data

from src.sim.sim_config import SimConfig
from src.models.priority_power_gnn import PriorityPowerGNN
from src.baselines.baseline1 import (
    init_topL_clustering,
    rb_matching_capacity,
)
from src.phy.common import (
    local_lmmse_combining,
    effective_coupling,
    wmmse_power,
)


@dataclass
class Sample:
    beta: np.ndarray      # [A,U]
    pilot: np.ndarray     # [U]
    ue_pos: np.ndarray    # [U,3]
    ap_pos: np.ndarray    # [A,3]
    H: np.ndarray         # [A,U,M]
    Hhat: np.ndarray      # [A,U,M]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        print("[WARN] CUDA unavailable; fallback to CPU.")
        return torch.device("cpu")
    return torch.device(name)


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def resolve_files(npz: str | None, prefix: str | None) -> list[str]:
    if npz:
        if not os.path.isfile(npz):
            raise FileNotFoundError(f"NPZ not found: {npz}")
        return [npz]

    if not prefix:
        raise ValueError("Provide --npz or --prefix.")

    if any(ch in prefix for ch in "*?["):
        files = sorted(glob.glob(prefix))
    else:
        files = sorted(glob.glob(prefix + ".part*.npz"))

    if not files:
        raise FileNotFoundError(f"No part files found for prefix: {prefix}")
    return files


def flatten_tail(arr: np.ndarray, tail_dims: int) -> np.ndarray:
    if arr.ndim < tail_dims:
        raise ValueError(f"Cannot flatten shape {arr.shape} with tail_dims={tail_dims}")
    if arr.ndim == tail_dims:
        return arr.reshape((1,) + arr.shape)
    leading = int(np.prod(arr.shape[:-tail_dims]))
    return arr.reshape((leading,) + arr.shape[-tail_dims:])


def flatten_channel(arr: np.ndarray, n_ap: int, n_ue: int, name: str) -> np.ndarray:
    """
    支援：
      [..., A,U,M]
      [..., A,U,M,F]，取中心子載波
    """
    if arr.ndim < 3:
        raise ValueError(f"Unsupported {name} shape: {arr.shape}")

    if arr.shape[-3] == n_ap and arr.shape[-2] == n_ue:
        return flatten_tail(arr, 3).astype(np.complex64)

    if arr.ndim >= 4 and arr.shape[-4] == n_ap and arr.shape[-3] == n_ue:
        flat = flatten_tail(arr, 4)
        center = int(flat.shape[-1] // 2)
        return flat[..., center].astype(np.complex64)

    raise ValueError(
        f"Unsupported {name} shape: {arr.shape}; "
        f"expected [...,{n_ap},{n_ue},M] or [...,{n_ap},{n_ue},M,F]"
    )


def flatten_positions(
    beta: np.ndarray,
    ue_pos: np.ndarray,
    ap_pos: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    beta_flat = flatten_tail(beta, 2)
    n_samples, n_ap, n_ue = beta_flat.shape

    # UE positions
    if ue_pos.ndim == 2:
        ue_flat = np.repeat(ue_pos[None, ...], n_samples, axis=0)
    elif beta.ndim == 4 and ue_pos.ndim == 3 and ue_pos.shape[0] == beta.shape[0]:
        # [N,U,3] -> broadcast over T
        n_drop, n_time = beta.shape[:2]
        ue_flat = np.repeat(ue_pos[:, None, :, :], n_time, axis=1).reshape(
            n_drop * n_time, n_ue, 3
        )
    else:
        ue_flat = flatten_tail(ue_pos, 2)

    # AP positions
    if ap_pos.ndim == 2:
        ap_flat = np.repeat(ap_pos[None, ...], n_samples, axis=0)
    elif beta.ndim == 4 and ap_pos.ndim == 3 and ap_pos.shape[0] == beta.shape[0]:
        # [N,A,3] -> broadcast over T
        n_drop, n_time = beta.shape[:2]
        ap_flat = np.repeat(ap_pos[:, None, :, :], n_time, axis=1).reshape(
            n_drop * n_time, n_ap, 3
        )
    else:
        ap_flat = flatten_tail(ap_pos, 2)

    if len(ue_flat) != n_samples or len(ap_flat) != n_samples:
        raise ValueError(
            "Position/sample mismatch: "
            f"beta={beta_flat.shape}, ue={ue_flat.shape}, ap={ap_flat.shape}"
        )
    return ue_flat.astype(np.float32), ap_flat.astype(np.float32)


def load_samples(files: list[str]) -> list[Sample]:
    samples: list[Sample] = []

    for path in files:
        with np.load(path) as d:
            required = ["beta", "pilot", "ue_pos", "ap_pos", "H", "Hhat"]
            missing = [key for key in required if key not in d.files]
            if missing:
                raise KeyError(
                    f"{path} missing {missing}. Runtime Baseline must use data "
                    "that retain H and Hhat; reading stored A/S/p is not a Baseline timing."
                )

            beta = d["beta"]
            pilot = d["pilot"]
            ue_pos = d["ue_pos"]
            ap_pos = d["ap_pos"]
            H = d["H"]
            Hhat = d["Hhat"]

            beta_flat = flatten_tail(beta, 2).astype(np.float32)
            pilot_flat = flatten_tail(pilot, 1).astype(np.int64)

            n_ap, n_ue = int(beta_flat.shape[-2]), int(beta_flat.shape[-1])
            H_flat = flatten_channel(H, n_ap, n_ue, "H")
            Hhat_flat = flatten_channel(Hhat, n_ap, n_ue, "Hhat")
            ue_flat, ap_flat = flatten_positions(beta, ue_pos, ap_pos)

            count = len(beta_flat)
            if not all(
                len(x) == count
                for x in [pilot_flat, H_flat, Hhat_flat, ue_flat, ap_flat]
            ):
                raise ValueError(f"Flattened sample count mismatch in {path}")

            for i in range(count):
                samples.append(
                    Sample(
                        beta=beta_flat[i],
                        pilot=pilot_flat[i],
                        ue_pos=ue_flat[i],
                        ap_pos=ap_flat[i],
                        H=H_flat[i],
                        Hhat=Hhat_flat[i],
                    )
                )

    return samples


def load_stats(path: str) -> tuple[float, float]:
    with np.load(path) as d:
        if "beta_mu_db" in d.files and "beta_sigma_db" in d.files:
            mu = float(d["beta_mu_db"])
            sigma = float(d["beta_sigma_db"])
        else:
            beta = d["beta"].astype(np.float32)
            beta_db = 10.0 * np.log10(beta + 1e-12)
            mu = float(np.mean(beta_db))
            sigma = float(np.std(beta_db))
    return mu, max(sigma, 1e-6)


def build_graph(
    sample: Sample,
    mu: float,
    sigma: float,
    topL_edges: int,
    tau_p: int,
) -> Data:
    beta = sample.beta
    n_ap, n_ue = beta.shape
    num_nodes = n_ap + n_ue

    x = np.zeros((num_nodes, 5), dtype=np.float32)
    x[:n_ap, 0] = 0.0
    x[:n_ap, 1:4] = sample.ap_pos / 1000.0
    x[:n_ap, 4] = 0.0

    x[n_ap:, 0] = 1.0
    x[n_ap:, 1:4] = sample.ue_pos / 1000.0
    x[n_ap:, 4] = sample.pilot.astype(np.float32) / max(int(tau_p) - 1, 1)

    beta_db = 10.0 * np.log10(beta + 1e-12)
    z = (beta_db - float(mu)) / max(float(sigma), 1e-6)
    beta_w = 1.0 / (1.0 + np.exp(-z))
    beta_w = np.clip(beta_w, 1e-4, 1.0).astype(np.float32)

    topL = max(1, min(int(topL_edges), n_ap))
    edge_indices: list[list[int]] = []
    edge_weights: list[float] = []

    for u in range(n_ue):
        ap_idx = np.argsort(-beta[:, u])[:topL]
        ue_idx = n_ap + u
        for a in ap_idx:
            w = float(beta_w[a, u])
            edge_indices.append([int(a), int(ue_idx)])
            edge_indices.append([int(ue_idx), int(a)])
            edge_weights.extend([w, w])

    edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
    edge_weight = torch.tensor(edge_weights, dtype=torch.float32)
    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    train_mask[n_ap:] = True

    return Data(
        x=torch.tensor(x, dtype=torch.float32),
        edge_index=edge_index,
        edge_weight=edge_weight,
        train_mask=train_mask,
    )


def load_model(
    checkpoint: str,
    device: torch.device,
    hidden: int,
    pmax: float,
    residual_scale: float,
) -> PriorityPowerGNN:
    model = PriorityPowerGNN(
        in_channels=5,
        hidden_channels=int(hidden),
        pmax=float(pmax),
        residual_scale=float(residual_scale),
    ).to(device)

    obj = torch.load(checkpoint, map_location=device)
    if isinstance(obj, dict) and "state_dict" in obj:
        state = obj["state_dict"]
    elif isinstance(obj, dict) and "model_state_dict" in obj:
        state = obj["model_state_dict"]
    else:
        state = obj

    if not isinstance(state, dict):
        raise TypeError(f"Unsupported checkpoint format: {type(state)}")

    state = {
        (k[7:] if k.startswith("module.") else k): v
        for k, v in state.items()
    }
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def build_base_power(
    num_nodes: int,
    ue_mask: torch.Tensor,
    pmax: float,
    mode: str,
    const_ratio: float,
    device: torch.device,
) -> torch.Tensor:
    base = torch.zeros(num_nodes, dtype=torch.float32, device=device)
    if mode == "half":
        value = 0.5 * pmax
    elif mode == "full":
        value = pmax
    elif mode == "const":
        value = const_ratio * pmax
    else:
        raise ValueError(f"Unknown base power mode: {mode}")
    base[ue_mask] = float(value)
    return base


def build_proxy_kappa(beta: np.ndarray, A_mat: np.ndarray) -> np.ndarray:
    return A_mat.astype(np.float64) @ beta.astype(np.float64)


def pair_cost(
    u: int,
    v: int,
    pilot: np.ndarray,
    kappa: np.ndarray,
    lambda_I: float,
    lambda_pc: float,
) -> float:
    base = float(kappa[u, v] + kappa[v, u])
    return float(lambda_I) * base + (
        float(lambda_pc) * base if int(pilot[u]) == int(pilot[v]) else 0.0
    )


def schedule_score(
    S: np.ndarray,
    priority: np.ndarray,
    pilot: np.ndarray,
    kappa: np.ndarray,
    lambda_I: float,
    lambda_pc: float,
) -> float:
    total = 0.0
    scheduled = S.sum(axis=1) > 0
    total += float(priority[scheduled].sum())

    for k in range(S.shape[1]):
        users = np.where(S[:, k] > 0)[0]
        for i in range(len(users)):
            for j in range(i + 1, len(users)):
                total -= pair_cost(
                    int(users[i]), int(users[j]), pilot, kappa, lambda_I, lambda_pc
                )
    return total


def internal_priority_decoder(
    beta: np.ndarray,
    pilot: np.ndarray,
    A_mat: np.ndarray,
    priority: np.ndarray,
    K: int,
    Q: int,
    lambda_I: float,
    lambda_pc: float,
    use_repair: bool,
    repair_passes: int,
    repair_top_unscheduled: int,
) -> np.ndarray:
    n_ue = len(priority)
    S = np.zeros((n_ue, int(K)), dtype=np.int32)
    loads = np.zeros(int(K), dtype=np.int32)
    kappa = build_proxy_kappa(beta, A_mat)

    # Greedy：依 Priority 由高至低，選擇增量干擾成本最低的合法 RB。
    order = np.argsort(-priority)
    for u in order:
        candidates = np.where(loads < int(Q))[0]
        if len(candidates) == 0:
            break

        best_k = None
        best_cost = None
        for k in candidates:
            users = np.where(S[:, k] > 0)[0]
            cost = sum(
                pair_cost(int(u), int(v), pilot, kappa, lambda_I, lambda_pc)
                for v in users
            )
            if best_cost is None or cost < best_cost:
                best_cost = cost
                best_k = int(k)

        S[int(u), int(best_k)] = 1
        loads[int(best_k)] += 1

    if not use_repair:
        return S

    # 與論文流程一致的插入／移動／交換局部修正。
    current = schedule_score(S, priority, pilot, kappa, lambda_I, lambda_pc)

    for _ in range(max(0, int(repair_passes))):
        improved = False

        # 1) 插入高 Priority 未排程 UE
        unscheduled = np.where(S.sum(axis=1) == 0)[0]
        unscheduled = unscheduled[np.argsort(-priority[unscheduled])]
        unscheduled = unscheduled[: max(0, int(repair_top_unscheduled))]

        for u in unscheduled:
            for k in range(int(K)):
                if S[:, k].sum() >= int(Q):
                    continue
                cand = S.copy()
                cand[int(u), k] = 1
                score = schedule_score(
                    cand, priority, pilot, kappa, lambda_I, lambda_pc
                )
                if score > current + 1e-12:
                    S, current = cand, score
                    improved = True

        # 2) 將已排程 UE 移動至其他 RB
        scheduled_users = np.where(S.sum(axis=1) > 0)[0]
        for u in scheduled_users:
            old_k = int(np.argmax(S[int(u)]))
            for new_k in range(int(K)):
                if new_k == old_k or S[:, new_k].sum() >= int(Q):
                    continue
                cand = S.copy()
                cand[int(u), old_k] = 0
                cand[int(u), new_k] = 1
                score = schedule_score(
                    cand, priority, pilot, kappa, lambda_I, lambda_pc
                )
                if score > current + 1e-12:
                    S, current = cand, score
                    improved = True
                    old_k = new_k

        # 3) 未排程高 Priority UE 與較低 Priority 已排程 UE 交換
        unscheduled = np.where(S.sum(axis=1) == 0)[0]
        unscheduled = unscheduled[np.argsort(-priority[unscheduled])]
        unscheduled = unscheduled[: max(0, int(repair_top_unscheduled))]
        scheduled_users = np.where(S.sum(axis=1) > 0)[0]
        scheduled_users = scheduled_users[np.argsort(priority[scheduled_users])]

        for u_in in unscheduled:
            for u_out in scheduled_users:
                old_k = int(np.argmax(S[int(u_out)]))
                cand = S.copy()
                cand[int(u_out), old_k] = 0
                cand[int(u_in), old_k] = 1
                score = schedule_score(
                    cand, priority, pilot, kappa, lambda_I, lambda_pc
                )
                if score > current + 1e-12:
                    S, current = cand, score
                    improved = True
                    break

        if not improved:
            break

    return S


def load_external_decoder(module_name: str | None) -> Callable[..., Any] | None:
    if not module_name:
        return None

    module = importlib.import_module(module_name)
    for name in [
        "priority_greedy_schedule_v2",
        "priority_greedy_schedule",
    ]:
        if hasattr(module, name):
            fn = getattr(module, name)
            print(f">>> decoder: {module_name}.{name}")
            return fn

    raise AttributeError(
        f"{module_name} has no priority_greedy_schedule_v2/priority_greedy_schedule"
    )


def call_external_decoder(
    fn: Callable[..., Any],
    sample: Sample,
    A_mat: np.ndarray,
    priority: np.ndarray,
    cfg: SimConfig,
    args: argparse.Namespace,
) -> np.ndarray:
    all_kwargs = {
        "beta": sample.beta,
        "pilot_id": sample.pilot,
        "pilot": sample.pilot,
        "A_mat": A_mat,
        "A": A_mat,
        "priority": priority,
        "K": int(cfg.K),
        "Q": int(cfg.Q),
        "lambda_I": float(cfg.lambda_I),
        "lambda_pc": float(cfg.lambda_pc),
        "max_passes": int(args.repair_passes),
        "repair_passes": int(args.repair_passes),
        "top_unscheduled": int(args.repair_top_unscheduled),
        "repair_top_unscheduled": int(args.repair_top_unscheduled),
    }

    signature = inspect.signature(fn)
    kwargs = {
        name: all_kwargs[name]
        for name in signature.parameters
        if name in all_kwargs
    }

    result = fn(**kwargs)
    if isinstance(result, tuple):
        result = result[0]
    S = np.asarray(result, dtype=np.int32)
    if S.shape != (len(priority), int(cfg.K)):
        raise ValueError(f"External decoder returned unexpected shape: {S.shape}")
    return S


def gnn_online_once(
    sample: Sample,
    model: PriorityPowerGNN,
    device: torch.device,
    cfg: SimConfig,
    mu: float,
    sigma: float,
    args: argparse.Namespace,
    external_decoder: Callable[..., Any] | None,
) -> tuple[float, float, float, float]:
    # 1. Graph construction（CPU）
    t0 = time.perf_counter_ns()
    graph = build_graph(
        sample=sample,
        mu=mu,
        sigma=sigma,
        topL_edges=int(args.topL_edges),
        tau_p=int(cfg.tau_p),
    )
    t1 = time.perf_counter_ns()

    # 2. H2D + model forward + D2H
    sync_device(device)
    t2 = time.perf_counter_ns()

    graph = graph.to(device)
    base_power = build_base_power(
        num_nodes=int(graph.x.shape[0]),
        ue_mask=graph.train_mask,
        pmax=float(args.pmax),
        mode=args.base_power_mode,
        const_ratio=float(args.base_power_value),
        device=device,
    )

    with torch.inference_mode():
        pred_priority, pred_power = model(
            graph.x,
            graph.edge_index,
            graph.edge_weight,
            base_power=base_power,
        )

    sync_device(device)
    priority = pred_priority[graph.train_mask].detach().cpu().numpy().reshape(-1)
    power = pred_power[graph.train_mask].detach().cpu().numpy().reshape(-1)
    sync_device(device)
    t3 = time.perf_counter_ns()

    # 3. Top-L AP clustering + structured RB decoder + repair（CPU）
    t4 = time.perf_counter_ns()
    A_mat = init_topL_clustering(sample.beta, cfg)

    if external_decoder is not None:
        S = call_external_decoder(
            external_decoder, sample, A_mat, priority, cfg, args
        )
    else:
        S = internal_priority_decoder(
            beta=sample.beta,
            pilot=sample.pilot,
            A_mat=A_mat,
            priority=priority,
            K=int(cfg.K),
            Q=int(cfg.Q),
            lambda_I=float(cfg.lambda_I),
            lambda_pc=float(cfg.lambda_pc),
            use_repair=bool(args.use_repair),
            repair_passes=int(args.repair_passes),
            repair_top_unscheduled=int(args.repair_top_unscheduled),
        )

    # 將未排程 UE 的功率歸零，使 GNN 計時終點為完整 (S, p) 資源配置。
    if S.shape != (sample.beta.shape[1], int(cfg.K)):
        raise RuntimeError(
            f"Invalid decoded schedule shape: {S.shape}; "
            f"expected {(sample.beta.shape[1], int(cfg.K))}"
        )

    scheduled = (S.sum(axis=1) > 0).astype(np.float32)
    p_online = np.clip(
        power.astype(np.float32, copy=False),
        0.0,
        float(args.pmax),
    ) * scheduled

    if p_online.shape != (sample.beta.shape[1],):
        raise RuntimeError(f"Invalid online power shape: {p_online.shape}")

    _ = float(p_online.sum())
    t5 = time.perf_counter_ns()

    graph_ms = (t1 - t0) / 1e6
    forward_ms = (t3 - t2) / 1e6
    decoder_ms = (t5 - t4) / 1e6
    total_ms = graph_ms + forward_ms + decoder_ms
    return graph_ms, forward_ms, decoder_ms, total_ms


def baseline_allocation_only(
    sample: Sample,
    cfg: SimConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    與 Baseline-1 相同的線上配置流程，但計時終點停在 (A_mat, S, p)。

    包含：Top-L、Greedy RB、Local LMMSE、effective coupling、WMMSE。
    不包含：更新功率後的再次接收器重算，以及最終 Sum-rate 計算。
    """
    A_mat = init_topL_clustering(sample.beta, cfg)
    p = np.full(
        (cfg.n_ue,),
        0.5 * float(cfg.pmax),
        dtype=np.float32,
    )
    S = rb_matching_capacity(
        sample.beta,
        sample.pilot,
        A_mat,
        p,
        cfg,
        rng=rng,
    )
    V = local_lmmse_combining(
        sample.Hhat,
        A_mat,
        S,
        p,
        cfg,
    )
    C, n_eff = effective_coupling(
        sample.H,
        V,
        A_mat,
        cfg,
    )
    p = wmmse_power(
        C,
        n_eff,
        S,
        p,
        cfg,
        iters=cfg.wmmse_iters,
    )

    scheduled = (S.sum(axis=1) > 0).astype(np.float32)
    p = np.clip(
        np.asarray(p, dtype=np.float32),
        0.0,
        float(cfg.pmax),
    ) * scheduled

    return (
        A_mat.astype(np.int32, copy=False),
        S.astype(np.int32, copy=False),
        p.astype(np.float32, copy=False),
    )


def baseline_online_once(
    sample: Sample,
    cfg: SimConfig,
    seed: int,
) -> float:
    rng = np.random.default_rng(int(seed))
    t0 = time.perf_counter_ns()
    A_mat, S, p = baseline_allocation_only(
        sample=sample,
        cfg=cfg,
        rng=rng,
    )
    t1 = time.perf_counter_ns()

    if A_mat.shape != (cfg.n_ue, cfg.n_ap):
        raise RuntimeError(f"Invalid A_mat shape: {A_mat.shape}")
    if S.shape != (cfg.n_ue, cfg.K):
        raise RuntimeError(f"Invalid S shape: {S.shape}")
    if p.shape != (cfg.n_ue,):
        raise RuntimeError(f"Invalid p shape: {p.shape}")

    _ = int(S.sum()) + float(p.sum())
    return (t1 - t0) / 1e6


def median(values: list[float]) -> float:
    return float(statistics.median(values))


def summarize(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Baseline-1 vs Priority-Power GNN online runtime benchmark."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--npz", type=str)
    source.add_argument("--prefix", type=str)

    parser.add_argument("--scenario", required=True, choices=["Static", "Trajectory"])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--stats_from", required=True)
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--out_json", required=True)

    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--topL_edges", type=int, default=8)
    parser.add_argument("--pmax", type=float, default=0.1)
    parser.add_argument("--residual_scale", type=float, default=0.35)
    parser.add_argument(
        "--base_power_mode",
        choices=["half", "full", "const"],
        default="half",
    )
    parser.add_argument("--base_power_value", type=float, default=0.5)

    parser.add_argument("--use_repair", action="store_true")
    parser.add_argument("--repair_passes", type=int, default=3)
    parser.add_argument("--repair_top_unscheduled", type=int, default=8)
    parser.add_argument(
        "--decoder_module",
        type=str,
        default=None,
        help=(
            "Module containing priority_greedy_schedule_v2. "
            "Use grep -R to find the exact project module."
        ),
    )

    parser.add_argument(
        "--max_samples",
        type=int,
        default=0,
        help="0 means all available samples.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Each sample is repeated; its median is recorded.",
    )
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="cuda")
    parser.add_argument(
        "--cpu_threads",
        type=int,
        default=1,
        help="CPU-only benchmark thread count; use 1 for strict fairness.",
    )
    args = parser.parse_args()

    if int(args.cpu_threads) <= 0:
        raise ValueError("--cpu_threads must be positive.")

    torch.set_num_threads(int(args.cpu_threads))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    set_seed(int(args.seed))
    device = resolve_device(args.device)
    print(f">>> device: {device}")
    print(f">>> torch CPU threads: {torch.get_num_threads()}")
    print(f">>> processor: {platform.processor() or platform.machine()}")
    print(f">>> PyTorch: {torch.__version__}")

    files = resolve_files(args.npz, args.prefix)
    print(f">>> files: {len(files)}")
    for path in files:
        print(f"    {path}")

    samples = load_samples(files)
    if int(args.max_samples) > 0:
        samples = samples[: int(args.max_samples)]
    if not samples:
        raise RuntimeError("No samples loaded.")
    print(f">>> benchmark samples: {len(samples)}")

    mu, sigma = load_stats(args.stats_from)
    print(f">>> stats: mu={mu:.3f}, sigma={sigma:.3f}")

    cfg = SimConfig(seed=int(args.seed))
    model = load_model(
        checkpoint=args.checkpoint,
        device=device,
        hidden=int(args.hidden),
        pmax=float(args.pmax),
        residual_scale=float(args.residual_scale),
    )

    if device.type == "cpu":
        for name, parameter in model.named_parameters():
            if parameter.device.type != "cpu":
                raise RuntimeError(
                    f"Model parameter {name} is on {parameter.device}, not CPU."
                )

    external_decoder = load_external_decoder(args.decoder_module)
    if external_decoder is None:
        print(">>> decoder: internal Greedy + Local Repair fallback")

    # Baseline 與 GNN 使用相同次數暖機，不寫入統計。
    warm_sample = samples[0]
    print(f">>> warmup per method: {args.warmup}")
    for i in range(max(0, int(args.warmup))):
        baseline_online_once(
            sample=warm_sample,
            cfg=cfg,
            seed=int(args.seed) + i,
        )
        gnn_online_once(
            sample=warm_sample,
            model=model,
            device=device,
            cfg=cfg,
            mu=mu,
            sigma=sigma,
            args=args,
            external_decoder=external_decoder,
        )
    sync_device(device)

    rows: list[dict[str, Any]] = []
    repeats = max(1, int(args.repeats))
    gc.disable()

    try:
        for idx, sample in enumerate(samples):
            baseline_runs: list[float] = []
            graph_runs: list[float] = []
            forward_runs: list[float] = []
            decoder_runs: list[float] = []
            gnn_runs: list[float] = []

            for rep in range(repeats):
                run_seed = int(args.seed) + idx * 1009 + rep

                # 交替執行順序，降低固定先後順序造成的快取偏差。
                if rep % 2 == 0:
                    baseline_ms_rep = baseline_online_once(
                        sample=sample,
                        cfg=cfg,
                        seed=run_seed,
                    )
                    graph_ms_rep, forward_ms_rep, decoder_ms_rep, gnn_ms_rep = (
                        gnn_online_once(
                            sample=sample,
                            model=model,
                            device=device,
                            cfg=cfg,
                            mu=mu,
                            sigma=sigma,
                            args=args,
                            external_decoder=external_decoder,
                        )
                    )
                else:
                    graph_ms_rep, forward_ms_rep, decoder_ms_rep, gnn_ms_rep = (
                        gnn_online_once(
                            sample=sample,
                            model=model,
                            device=device,
                            cfg=cfg,
                            mu=mu,
                            sigma=sigma,
                            args=args,
                            external_decoder=external_decoder,
                        )
                    )
                    baseline_ms_rep = baseline_online_once(
                        sample=sample,
                        cfg=cfg,
                        seed=run_seed,
                    )

                baseline_runs.append(baseline_ms_rep)
                graph_runs.append(graph_ms_rep)
                forward_runs.append(forward_ms_rep)
                decoder_runs.append(decoder_ms_rep)
                gnn_runs.append(gnn_ms_rep)

            baseline_ms = median(baseline_runs)
            graph_ms = median(graph_runs)
            forward_ms = median(forward_runs)
            decoder_ms = median(decoder_runs)
            gnn_ms = median(gnn_runs)
            speedup = baseline_ms / max(gnn_ms, 1e-12)

            rows.append(
                {
                    "scenario": args.scenario,
                    "sample_id": idx,
                    "baseline_time_ms": baseline_ms,
                    "graph_time_ms": graph_ms,
                    "forward_time_ms": forward_ms,
                    "decoder_time_ms": decoder_ms,
                    "gnn_time_ms": gnn_ms,
                    "speedup": speedup,
                }
            )

            if (idx + 1) % 25 == 0 or idx + 1 == len(samples):
                print(
                    f"[{idx + 1}/{len(samples)}] "
                    f"baseline={baseline_ms:.3f} ms | "
                    f"gnn={gnn_ms:.3f} ms | speedup={speedup:.2f}x"
                )
    finally:
        gc.enable()

    baseline_values = [float(row["baseline_time_ms"]) for row in rows]
    graph_values = [float(row["graph_time_ms"]) for row in rows]
    forward_values = [float(row["forward_time_ms"]) for row in rows]
    decoder_values = [float(row["decoder_time_ms"]) for row in rows]
    gnn_values = [float(row["gnn_time_ms"]) for row in rows]
    speedup_values = [float(row["speedup"]) for row in rows]

    baseline_summary = summarize(baseline_values)
    graph_summary = summarize(graph_values)
    forward_summary = summarize(forward_values)
    decoder_summary = summarize(decoder_values)
    gnn_summary = summarize(gnn_values)
    speedup_summary = summarize(speedup_values)

    # 論文主要加速比應使用兩方法平均時間之比。
    ratio_of_means = baseline_summary["mean"] / max(gnn_summary["mean"], 1e-12)

    summary = {
        "scenario": args.scenario,
        "num_samples": len(rows),
        "repeats_per_sample": repeats,
        "warmup_per_method": int(args.warmup),
        "device": str(device),
        "cpu_threads": int(torch.get_num_threads()),
        "numeric_precision": {
            "real": "float32",
            "complex": "complex64",
        },
        "hardware_software": {
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "python": sys.version,
            "pytorch": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
        },
        "timing_scope": {
            "baseline": (
                "Top-L + Greedy RB + Local LMMSE + effective coupling "
                "+ WMMSE + unscheduled-power masking; outputs S and p"
            ),
            "gnn": (
                "Graph build + transfer/forward + Top-L + structured "
                "decoder/repair + unscheduled-power masking; outputs S and p"
            ),
            "excluded": (
                "NPZ I/O, model loading, CSV/JSON output, post-allocation "
                "Local LMMSE/effective-coupling recomputation, and Sum-rate"
            ),
        },
        # make_result_tables.py 可直接辨識的鍵
        "baseline_time_ms_mean": baseline_summary["mean"],
        "baseline_time_ms_std": baseline_summary["std"],
        "pred_time_ms_mean": gnn_summary["mean"],
        "pred_time_ms_std": gnn_summary["std"],
        "speedup": ratio_of_means,
        # 額外拆解
        "baseline_time_ms": baseline_summary,
        "graph_time_ms": graph_summary,
        "forward_time_ms": forward_summary,
        "decoder_time_ms": decoder_summary,
        "gnn_time_ms": gnn_summary,
        "per_sample_speedup": speedup_summary,
    }

    out_csv = Path(args.out_csv)
    out_json = Path(args.out_json)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with out_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n>>> Runtime summary")
    print(
        f"Baseline: {baseline_summary['mean']:.3f} ± "
        f"{baseline_summary['std']:.3f} ms/sample"
    )
    print(
        f"GNN online: {gnn_summary['mean']:.3f} ± "
        f"{gnn_summary['std']:.3f} ms/sample"
    )
    print(f"Speedup (ratio of means): {ratio_of_means:.2f}x")
    print(f">>> CSV : {out_csv}")
    print(f">>> JSON: {out_json}")


if __name__ == "__main__":
    main()