from functools import lru_cache

import torch

DEFAULT_BOXES = (
    (0.65, 1.1, 0.1, 0.40, 0.894118, 0.184314, 0.184314),
    (1.35, 1.4, 0.1, 0.40, 0.933333, 0.792157, 0.141176),
    (2.05, 1.1, 0.1, 0.40, 0.141176, 0.709804, 0.282353),
)


@lru_cache(maxsize=8)
def sole_points(device, dtype):
    # Endpoints and interior of the four MJCF sole capsules in each ankle frame.
    xc = torch.tensor([-0.017, -0.0272, -0.0272, -0.017], device=device, dtype=dtype)
    radius = torch.tensor(
        [[0.065, 0.0765, 0.077, 0.065], [0.065, 0.077, 0.0765, 0.065]],
        device=device,
        dtype=dtype,
    )
    lateral = torch.tensor([-0.025, -0.009, 0.009, 0.025], device=device, dtype=dtype)
    x = xc[None, :, None] + radius[:, :, None] * torch.linspace(
        -1, 1, 17, device=device, dtype=dtype
    )
    return torch.stack(
        (x, lateral[None, :, None].expand_as(x), torch.full_like(x, -0.04)), -1
    ).view(2, -1, 3)
