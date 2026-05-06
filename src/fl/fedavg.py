from collections import OrderedDict

import numpy as np
import torch


def fedavg(state_dicts, weights):
    """
    Federated Averaging。

    Args:
        state_dicts:
            list of model.state_dict()
        weights:
            list of sample numbers or client weights

    Returns:
        averaged state_dict
    """
    if len(state_dicts) == 0:
        raise ValueError("state_dicts must not be empty")

    if len(state_dicts) != len(weights):
        raise ValueError("state_dicts and weights must have the same length")

    total_weight = float(np.sum(weights))

    if total_weight <= 0:
        raise ValueError("Sum of client weights must be positive")

    avg_state = OrderedDict()
    keys = state_dicts[0].keys()

    for k in keys:
        avg_param = None

        for sd, w in zip(state_dicts, weights):
            t = sd[k].detach().float() * (float(w) / total_weight)

            if avg_param is None:
                avg_param = t.clone()
            else:
                avg_param += t

        avg_state[k] = avg_param

    return avg_state


def federated_averaging(
    global_model: torch.nn.Module,
    client_states,
    client_samples,
):
    """
    直接把 FedAvg 後的 state_dict load 回 global_model。

    Args:
        global_model:
            server-side global model
        client_states:
            list of local client state_dict
        client_samples:
            list of sample counts

    Returns:
        updated global_model
    """
    new_state = fedavg(client_states, client_samples)
    global_model.load_state_dict(new_state)

    return global_model