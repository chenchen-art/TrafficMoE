import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed import get_rank


def rank0_print(*args, **kwargs):
    try:
        if get_rank() == 0:
            print(*args, **kwargs)
    except Exception:
        print(*args, **kwargs)


class Router(nn.Module):
    def __init__(self, input_dim, out_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, out_dim, bias=True)
        self.softmax = nn.Softmax(dim=-1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        previous_dtype = x.dtype

        x = x.to(self.fc1.weight.dtype)
        x = self.fc1(x)
        x = self.softmax(x)

        return x.to(previous_dtype)


class RouterV2(nn.Module):
    pass
