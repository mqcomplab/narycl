import itertools
import numpy as np
import time
import torch
from nary_contrast.loss import (
    precalc_nary_msd_loss,
    simple_nary_msd_loss,
    # parallel_msd_loss,
    supcon_cos_loss,
)


# 8 classes beats supcon (barely)
classes = 20
batch_size = 10000
runs_num = 100
feat_num = 2048
warm_up_percent = 0.1


for fn, device in itertools.product(
    # (supcon_loss, parallel_msd_loss, precalc_msd_loss, simple_msd_loss), ("cuda",)
    (supcon_cos_loss, precalc_nary_msd_loss, simple_nary_msd_loss),
    ("cuda",),
):
    for _ in range(int(runs_num * warm_up_percent)):
        z = torch.randn((batch_size, feat_num), requires_grad=True, device=device)
        labels = torch.randint(low=0, high=classes, size=(batch_size,), device=device)
        loss = fn(z, labels)
        loss.backward()
    times = []
    mems = []
    for _ in range(runs_num):
        z = torch.randn((batch_size, feat_num), requires_grad=True, device=device)
        labels = torch.randint(low=0, high=classes, size=(batch_size,), device=device)

        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        _start = time.perf_counter()
        loss = fn(z, labels)
        loss.backward()
        torch.cuda.synchronize()
        mems.append(torch.cuda.max_memory_allocated())

        times.append(time.perf_counter() - _start)
    median_time = np.median(times)
    max_mem_alloc = np.max(mems) / 1024**2
    parts = [
        f"loss={fn.__name__}",
        f"{device=}",
        f"{runs_num=}",
        f"{batch_size=}",
        f"{feat_num=}",
        f"{classes=}",
        f"{median_time=:.5f} (s)",
        f"{max_mem_alloc=:.5f} (MiB)",
    ]
    print(", ".join(parts))
