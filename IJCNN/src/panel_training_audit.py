"""Instrumented independent copy of the frozen fitter; preserves original artifacts."""
from __future__ import annotations
import time
import numpy as np
import torch
from industry_panel import ParallelMLP

def fit_audited(inputs, targets, offsets, split, seeds, max_epochs=80, patience=12, batch_dates=256, learning_rate=.01, allow_initial=False):
    """inputs [models, dates, nodes, features]; checkpoint each model independently."""
    started = time.monotonic()
    train, val, test = split
    members, _, nodes, features = inputs.shape
    if members != len(seeds):
        raise ValueError('One seed per independent model required')
    model = ParallelMLP(seeds, features)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    tensor = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32)
    tx, vx = tensor(inputs[:, train]), tensor(inputs[:, val].reshape(members, -1, features))
    ty = tensor(np.log(targets[train]))
    vy = tensor(np.log(targets[val]).reshape(1, -1))
    to = tensor(np.log(offsets[train]))
    vo = tensor(np.log(offsets[val]).reshape(1, -1))
    with torch.no_grad():
        initial_d = vy-model(vx, vo)
        initial_values = (torch.expm1(initial_d)-initial_d).mean(1).numpy()
        initial_train_d = ty.reshape(1, -1)-model(tx.reshape(members, -1, features), to.reshape(1, -1))
        initial_train = (torch.expm1(initial_train_d)-initial_train_d).mean(1).numpy()
    best = initial_values.copy() if allow_initial else np.full(members, np.inf)
    stale, epochs = np.zeros(members, dtype=int), np.zeros(members, dtype=int)
    active = np.ones(members, dtype=bool)
    histories = [[float(v)] for v in initial_values]
    train_histories = [[float(v)] for v in initial_train]
    states = {k: v.detach().clone() for k, v in model.state_dict().items()}
    rng = np.random.default_rng(62026)
    for epoch in range(1, max_epochs+1):
        for indices in np.array_split(rng.permutation(len(train)), int(np.ceil(len(train)/batch_dates))):
            optimizer.zero_grad()
            pred = model(tx[:, indices].reshape(members, -1, features), to[indices].reshape(1, -1))
            d = ty[indices].reshape(1, -1)-pred
            member_losses = (torch.expm1(d)-d).mean(dim=1)
            if not torch.isfinite(member_losses).all():
                raise ValueError('Nonfinite neural training loss')
            (member_losses * tensor(active)).sum().backward()
            # Per-member clipping preserves equivalence with independently trained models.
            norm = torch.sqrt(sum((p.grad.reshape(members, -1)**2).sum(1) for p in model.parameters()))
            multiplier = torch.clamp(10/(norm+1e-12), max=1)
            for p in model.parameters():
                p.grad.mul_(multiplier.reshape(members, *([1]*(p.ndim-1))))
            optimizer.step()
        with torch.no_grad():
            d = vy-model(vx, vo)
            values = (torch.expm1(d)-d).mean(1).numpy()
            td = ty.reshape(1, -1)-model(tx.reshape(members, -1, features), to.reshape(1, -1))
            train_values = (torch.expm1(td)-td).mean(1).numpy()
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite neural validation loss')
        for i in range(members):
            if not active[i]:
                continue
            histories[i].append(float(values[i]))
            train_histories[i].append(float(train_values[i]))
            if values[i] < best[i]:
                best[i], epochs[i], stale[i] = values[i], epoch, 0
                for key, value in model.state_dict().items():
                    states[key][i] = value[i]
            else:
                stale[i] += 1
                if stale[i] >= patience:
                    active[i] = False
        if not active.any():
            break
    model.load_state_dict(states)
    with torch.no_grad():
        p = model(tensor(inputs[:, test].reshape(members, -1, features)), tensor(np.log(offsets[test]).reshape(1, -1))).numpy().astype(float)
    correction = p-np.log(offsets[test]).reshape(1, -1)
    forecasts = np.exp(p).reshape(members, len(test), nodes)
    info = [{'seed': seed, 'best_epoch': int(epochs[i]), 'epochs_run': len(histories[i])-1,
             'best_at_epoch_limit': bool(epochs[i] == max_epochs),
             'validation_qlike': float(best[i]), 'validation_history': histories[i],
             'training_history': train_histories[i], 'initial_eligible': allow_initial,
             'learning_rate': learning_rate, 'maximum_epochs': max_epochs,
             'saturation_fraction': float((np.abs(correction[i]) > 5.9).mean())} for i, seed in enumerate(seeds)]
    return forecasts, info, {'seconds': time.monotonic()-started, 'parameters_per_model': sum(p.numel() for p in model.parameters())//members}

