"""Start a low-rank adapter from the data instead of from a random direction.

lora_B starts at zero, so lora_A gets no gradient at first and stays close to its random start (cosine 0.91 between our
port and DPO adapters of one seed, 0.00 between two seeds): each layer then reads an arbitrary direction of its input.
Here lora_A starts as the input direction in which the loss gradient of the layer's weight is largest, the idea of
LoRA-GA (arXiv 2407.05000) and LoRA-One (arXiv 2502.01235). lora_B is zero afterwards, so the model is unchanged.

The top direction of G = dLoss/dW comes from power iteration, and the adapter itself supplies the products:
with B = 0 the gradient of B is G A^T; with A = 0 the gradient of A is B^T G. Either way B A = 0, so every pass sees the
plain model.
"""

from __future__ import annotations

from typing import Callable

import torch


def start_from_data(adapters: dict, backward: Callable[[], None], rounds: int = 4) -> None:
    """backward() adds the gradient of the training loss on a fixed sample. Costs 2 * rounds such calls."""
    ads = list(adapters.values())

    def grads(which: str) -> list[torch.Tensor]:
        for ad in ads:
            ad.lora_A.grad = ad.lora_B.grad = None
        backward()
        got = [getattr(ad, which).grad for ad in ads]
        return got

    def orthonormal(m: torch.Tensor) -> torch.Tensor:
        return torch.linalg.qr(m.float()).Q

    for _ in range(rounds):
        with torch.no_grad():
            for ad in ads:
                ad.lora_B.zero_()
        left = grads("lora_B")
        with torch.no_grad():
            for ad, g in zip(ads, left):
                if g is None or not torch.isfinite(g).all() or float(g.norm()) == 0.0:
                    raise RuntimeError("no usable gradient to start the adapter from")
                ad.lora_B.copy_(orthonormal(g))
                ad.lora_A.zero_()
        right = grads("lora_A")
        with torch.no_grad():
            for ad, g in zip(ads, right):
                if g is None or not torch.isfinite(g).all() or float(g.norm()) == 0.0:
                    raise RuntimeError("no usable gradient to start the adapter from")
                ad.lora_A.copy_(orthonormal(g.t()).t())  # rows of length 1, the expected length of the random start
    with torch.no_grad():
        for ad in ads:
            ad.lora_B.zero_()
            ad.lora_A.grad = ad.lora_B.grad = None


def sample(lengths: list[int], n: int = 64) -> list[int]:
    """n answers spread evenly over the lengths, so every method starts from a comparable sample."""
    order = sorted(range(len(lengths)), key=lambda i: (lengths[i], i))
    return order if len(order) <= n else [order[int((k + 0.5) * len(order) / n)] for k in range(n)]
