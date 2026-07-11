# coding=utf-8
# Copyright 2023-present the HuggingFace Inc. team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import math
import warnings
from typing import Optional, Tuple, Union
import itertools
from itertools import chain

import torch
import torch.nn as nn
import torch.nn.functional as F

from peft.tuners.tuners_utils import BaseTunerLayer
from peft.utils.other import transpose
from .utils import rank0_print


class LoraLayer(BaseTunerLayer):
    # List all names of layers that may contain adapter weights
    adapter_layer_names = ["lora_A", "lora_B", "lora_embedding_A", "lora_embedding_B"]

    def __init__(self, in_features: int, out_features: int, **kwargs):
        self.r = {}
        self.lora_alpha = {}
        self.scaling = {}
        self.lora_dropout = nn.ModuleDict({})
        self.lora_A = nn.ModuleDict({})
        self.lora_B = nn.ModuleDict({})
        # For Embedding layer
        self.lora_embedding_A = nn.ParameterDict({})
        self.lora_embedding_B = nn.ParameterDict({})
        # Mark the weight as unmerged
        self.merged = False
        self._disable_adapters = False
        self.merged_adapters = []
        self.in_features = in_features
        self.out_features = out_features
        self.kwargs = kwargs

    def _init_empty_weights(self, cls, *args, **kwargs) -> None:
        # A helper method that allows to initialize the layer of the given class without spending time to initialize the
        # model weights. The implementation is inspired by
        # https://pytorch.org/docs/stable/generated/torch.nn.utils.skip_init.html but this function cannot be used
        # directly.
        # Instead of this approach, it would be possible to bypass the __init__ of the class but that runs the risk of
        # omitting important logic inside that __init__.
        kwargs = kwargs.copy()
        final_device = kwargs.pop("device", "cpu")
        cls.__init__(self, *args, device="meta", **kwargs)
        self.to_empty(device=final_device)

    def update_layer(self, adapter_name, r, lora_alpha, lora_dropout, init_lora_weights):
        if r <= 0:
            raise ValueError(f"`r` should be a positive integer value but the value passed is {r}")
        self.r[adapter_name] = r
        self.lora_alpha[adapter_name] = lora_alpha
        if lora_dropout > 0.0:
            lora_dropout_layer = nn.Dropout(p=lora_dropout)
        else:
            lora_dropout_layer = nn.Identity()

        self.lora_dropout.update(nn.ModuleDict({adapter_name: lora_dropout_layer}))
        # Actual trainable parameters
        if r > 0:
            self.lora_A[adapter_name] = nn.Linear(self.in_features, r, bias=False)
            self.lora_B[adapter_name] = nn.Linear(r, self.out_features, bias=False)
            self.scaling[adapter_name] = lora_alpha / r
        if init_lora_weights:
            self.reset_lora_parameters(adapter_name)

        weight = getattr(self, "weight", None)
        if weight is not None:
            # the layer is already completely initialized, this is an update
            if weight.dtype.is_floating_point or weight.dtype.is_complex:
                self.to(weight.device, dtype=weight.dtype)
            else:
                self.to(weight.device)
        
        # 针对QLoRA
        if not hasattr(self, "experts"):
            self.experts = None

        if self.experts is None:
            setattr(self, "experts", [adapter_name])
            self.set_adapter(self.experts)
        else:
            self.experts.append(adapter_name)
            self.set_adapter(self.experts)


    def update_layer_conv2d(self, adapter_name, r, lora_alpha, lora_dropout, init_lora_weights):
        if r <= 0:
            raise ValueError(f"`r` should be a positive integer value but the value passed is {r}")
        self.r[adapter_name] = r
        self.lora_alpha[adapter_name] = lora_alpha
        if lora_dropout > 0.0:
            lora_dropout_layer = nn.Dropout(p=lora_dropout)
        else:
            lora_dropout_layer = nn.Identity()

        self.lora_dropout[adapter_name] = lora_dropout_layer
        # Actual trainable parameters
        if r > 0:
            kernel_size = self.kwargs["kernel_size"]
            stride = self.kwargs["stride"]
            padding = self.kwargs["padding"]
            self.lora_A[adapter_name] = nn.Conv2d(self.in_features, r, kernel_size, stride, padding, bias=False)
            self.lora_B[adapter_name] = nn.Conv2d(r, self.out_features, (1, 1), (1, 1), bias=False)
            self.scaling[adapter_name] = lora_alpha / r
        if init_lora_weights:
            self.reset_lora_parameters(adapter_name)

        weight = getattr(self, "weight", None)
        if weight is not None:
            # the layer is already completely initialized, this is an update
            self.to(self.weight.device, dtype=weight.dtype)

    def update_layer_embedding(self, adapter_name, r, lora_alpha, lora_dropout, init_lora_weights):
        if r <= 0:
            raise ValueError(f"`r` should be a positive integer value but the value passed is {r}")
        self.r[adapter_name] = r
        self.lora_alpha[adapter_name] = lora_alpha
        if lora_dropout > 0.0:
            lora_dropout_layer = nn.Dropout(p=lora_dropout)
        else:
            lora_dropout_layer = nn.Identity()

        self.lora_dropout[adapter_name] = lora_dropout_layer
        # Actual trainable parameters
        if r > 0:
            weight_A = torch.randn((r, self.in_features))
            weight_B = torch.randn((self.out_features, r))
            self.lora_embedding_A[adapter_name] = nn.Parameter(weight_A)
            self.lora_embedding_B[adapter_name] = nn.Parameter(weight_B)
            self.scaling[adapter_name] = lora_alpha / r
        if init_lora_weights:
            self.reset_lora_parameters(adapter_name)

        weight = getattr(self, "weight", None)
        if weight is not None:
            # the layer is already completely initialized, this is an update
            self.to(self.weight.device, dtype=weight.dtype)

    def reset_lora_parameters(self, adapter_name):
        if adapter_name in self.lora_A.keys():
            # initialize A the same way as the default for nn.Linear and B to zero
            nn.init.kaiming_uniform_(self.lora_A[adapter_name].weight, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B[adapter_name].weight)
        if adapter_name in self.lora_embedding_A.keys():
            # initialize a the same way as the default for nn.linear and b to zero
            nn.init.zeros_(self.lora_embedding_A[adapter_name])
            nn.init.normal_(self.lora_embedding_B[adapter_name])

    def scale_layer(self, scale_factor: float) -> None:
        if scale_factor != 1:
            for active_adapter in self.active_adapters:
                alpha = self.lora_alpha[active_adapter]
                r = self.r[active_adapter]
                self.scaling[active_adapter] = (alpha / r) * scale_factor

    def unscale_layer(self) -> None:
        for active_adapter in self.active_adapters:
            alpha = self.lora_alpha[active_adapter]
            r = self.r[active_adapter]
            self.scaling[active_adapter] = alpha / r


# Below code is based on https://github.com/microsoft/LoRA/blob/main/loralib/layers.py
# and modified to work with PyTorch FSDP


#  ------------------------------------------------------------------------------------------
#  Copyright (c) Microsoft Corporation. All rights reserved.
#  Licensed under the MIT License (MIT). See LICENSE in the repo root for license information.
#  ------------------------------------------------------------------------------------------


class Linear(nn.Linear, LoraLayer):
    # Lora implemented in a dense layer
    def __init__(
        self,
        adapter_name: str,
        in_features: int,
        out_features: int,
        r: int = 0,
        lora_alpha: int = 1,
        lora_dropout: float = 0.0,
        fan_in_fan_out: bool = False,  # Set this to True if the layer to replace stores weight like (fan_in, fan_out)
        is_target_conv_1d_layer: bool = False,
        **kwargs,
    ) -> None:
        init_lora_weights = kwargs.pop("init_lora_weights", True)
        # this gets the init from nn.Linear's super perspective, i.e.
        # nn.Module.__init__, which should always be called
        super(nn.Linear, self).__init__()
        # Note that we don't use self._init_empty_weights() for Linear because it is a bit slower and the benefit of
        # added robustness is not big enough for Linear.

        LoraLayer.__init__(self, in_features=in_features, out_features=out_features)
        # Freezing the pre-trained weight matrix

        self.fan_in_fan_out = fan_in_fan_out

        # 创建lora_A和lora_B，并在参数字典内记录r，alpha等值
        self.update_layer(adapter_name, r, lora_alpha, lora_dropout, init_lora_weights)
        self.is_target_conv_1d_layer = is_target_conv_1d_layer
        self.set_adapter(adapter_name)

    def merge(self) -> None:
        if self.merged:
            warnings.warn(
                f"Already following adapters were merged {','.join(self.merged_adapters)}. "
                f"You are now additionally merging {','.join(self.active_adapters)}."
            )
        for active_adapter in self.active_adapters:
            # self.lora_A是一个ModuleDict，key是adapter名称，value是lora_A的Linear层
            if active_adapter in self.lora_A.keys():
                self.weight.data += self.get_delta_weight(active_adapter)
                self.merged_adapters.append(active_adapter)
                self.merged = True

    def unmerge(self) -> None:
        # 去掉全部的DeltaW
        if not self.merged:
            warnings.warn("Already unmerged. Nothing to do.")
            return
        while len(self.merged_adapters) > 0:
            active_adapter = self.merged_adapters.pop()
            if active_adapter in self.lora_A.keys():
                self.weight.data -= self.get_delta_weight(active_adapter)
                self.merged = False

    def get_delta_weight(self, adapter) -> torch.Tensor:
        return (
            transpose(
                self.lora_B[adapter].weight @ self.lora_A[adapter].weight,
                self.fan_in_fan_out,
            )
            * self.scaling[adapter]
        )

    def _linear(self, input: torch.Tensor) -> torch.Tensor:
        return F.linear(input, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        previous_dtype = x.dtype

        if self.disable_adapters:
            if self.merged:
                self.unmerge()
            result = self._linear(x) * 2.0
        elif self.merged:
            result = self._linear(x) * 2.0
        else:
            result = self._linear(x) * 2.0
            for active_adapter in self.active_adapters:
                if active_adapter not in self.lora_A.keys():
                    continue
                lora_A = self.lora_A[active_adapter]
                lora_B = self.lora_B[active_adapter]
                dropout = self.lora_dropout[active_adapter]
                scaling = self.scaling[active_adapter]
                x = x.to(lora_A.weight.dtype)
                result += lora_B(lora_A(dropout(x))) * scaling

        result = result.to(previous_dtype)
        return result


class Embedding(nn.Embedding, LoraLayer):
    # LoRA implemented in a Embedding layer
    def __init__(
        self,
        adapter_name: str,
        num_embeddings: int,
        embedding_dim: int,
        r: int = 0,
        lora_alpha: int = 1,
        lora_dropout: float = 0.0,
        **kwargs,
    ) -> None:
        init_lora_weights = kwargs.pop("init_lora_weights", True)
        self._init_empty_weights(nn.Embedding, num_embeddings, embedding_dim, **kwargs)
        LoraLayer.__init__(self, in_features=num_embeddings, out_features=embedding_dim)
        self.update_layer_embedding(adapter_name, r, lora_alpha, lora_dropout, init_lora_weights)
        self.set_adapter(adapter_name)

    def merge(self) -> None:
        if self.merged:
            warnings.warn(
                f"Already following adapters were merged {','.join(self.merged_adapters)}. "
                f"You are now additionally merging {','.join(self.active_adapters)}."
            )
        for active_adapter in self.active_adapters:
            if active_adapter in self.lora_embedding_A.keys():
                self.weight.data += self.get_delta_weight(active_adapter)
                self.merged_adapters.append(active_adapter)
                self.merged = True

    def unmerge(self) -> None:
        if not self.merged:
            warnings.warn("Already unmerged. Nothing to do.")
            return
        while len(self.merged_adapters) > 0:
            active_adapter = self.merged_adapters.pop()
            if active_adapter in self.lora_embedding_A.keys():
                self.weight.data -= self.get_delta_weight(active_adapter)
                self.merged = False

    def get_delta_weight(self, adapter) -> torch.Tensor:
        return transpose(self.lora_embedding_B[adapter] @ self.lora_embedding_A[adapter], True) * self.scaling[adapter]

    def _embed(self, input: torch.Tensor, weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        weight = self.weight if weight is None else weight
        return F.embedding(
            input,
            weight,
            padding_idx=self.padding_idx,
            max_norm=self.max_norm,
            norm_type=self.norm_type,
            scale_grad_by_freq=self.scale_grad_by_freq,
            sparse=self.sparse,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO: no dtype conversion here, unlike in Linear, is that correct?
        if self.disable_adapters:
            if self.merged:
                self.unmerge()
            result = self._embed(x)
        elif self.merged:
            result = self._embed(x)
        else:
            result = self._embed(x)
            for active_adapter in self.active_adapters:
                if active_adapter not in self.lora_embedding_A:
                    continue
                embedding_A = self.lora_embedding_A[active_adapter].T
                embedding_B = self.lora_embedding_B[active_adapter].T
                scaling = self.scaling[active_adapter]
                after_A = self._embed(x, embedding_A)
                result += (after_A @ embedding_B) * scaling

        return result


class Conv2d(nn.Conv2d, LoraLayer):
    # Lora implemented in a conv2d layer
    def __init__(
        self,
        adapter_name: str,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, Tuple[int]],
        stride: Union[int, Tuple[int]] = 1,
        padding: Union[int, Tuple[int]] = 0,
        r: int = 0,
        lora_alpha: int = 1,
        lora_dropout: float = 0.0,
        **kwargs,
    ) -> None:
        init_lora_weights = kwargs.pop("init_lora_weights", True)
        self._init_empty_weights(nn.Conv2d, in_channels, out_channels, kernel_size, stride=stride, padding=padding)

        LoraLayer.__init__(
            self,
            in_features=in_channels,
            out_features=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
        )

        self.update_layer_conv2d(adapter_name, r, lora_alpha, lora_dropout, init_lora_weights)
        self.set_adapter(adapter_name)

    def merge(self) -> None:
        if self.merged:
            warnings.warn(
                f"Already following adapters were merged {','.join(self.merged_adapters)}. "
                f"You are now additionally merging {','.join(self.active_adapters)}."
            )
        for active_adapter in self.active_adapters:
            if active_adapter in self.lora_A.keys():
                self.weight.data += self.get_delta_weight(active_adapter)
                self.merged_adapters.append(active_adapter)
                self.merged = True

    def unmerge(self) -> None:
        if not self.merged:
            warnings.warn("Already unmerged. Nothing to do.")
            return
        while len(self.merged_adapters) > 0:
            active_adapter = self.merged_adapters.pop()
            if active_adapter in self.lora_A.keys():
                self.weight.data -= self.get_delta_weight(active_adapter)
                self.merged = False

    def get_delta_weight(self, adapter) -> torch.Tensor:
        # https://github.com/bmaltais/kohya_ss/blob/feb6728762a8f463d15ba936d189d4c3abfaa1ab/networks/lora.py#L117
        if self.weight.size()[2:4] == (1, 1):
            # conv2d 1x1
            return (
                self.lora_B[adapter].weight.squeeze(3).squeeze(2) @ self.lora_A[adapter].weight.squeeze(3).squeeze(2)
            ).unsqueeze(2).unsqueeze(3) * self.scaling[adapter]
        else:
            # conv2d 3x3
            return (
                F.conv2d(
                    self.lora_A[adapter].weight.permute(1, 0, 2, 3),
                    self.lora_B[adapter].weight,
                ).permute(1, 0, 2, 3)
                * self.scaling[adapter]
            )

    def _conv2d(self, input: torch.Tensor) -> torch.Tensor:
        return F.conv2d(
            input,
            self.weight,
            bias=self.bias,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        previous_dtype = x.dtype

        if self.disable_adapters:
            if self.merged:
                self.unmerge()
            result = self._conv2d(x)
        elif self.merged:
            result = self._conv2d(x)
        else:
            result = self._conv2d(x)
            for active_adapter in self.active_adapters:
                if active_adapter not in self.lora_A.keys():
                    continue
                lora_A = self.lora_A[active_adapter]
                lora_B = self.lora_B[active_adapter]
                dropout = self.lora_dropout[active_adapter]
                scaling = self.scaling[active_adapter]
                x = x.to(lora_A.weight.dtype)
                result += lora_B(lora_A(dropout(x))) * scaling

        result = result.to(previous_dtype)
        return result



class MoELinear(nn.Linear, LoraLayer):
    # MoE-Lora implemented in a dense layer
    def __init__(
        self,
        adapter_name: str,
        in_features: int,
        out_features: int,
        r: int = 0,
        lora_alpha: int = 1,
        lora_dropout: float = 0.0,
        fan_in_fan_out: bool = False,  # Set this to True if the layer to replace stores weight like (fan_in, fan_out)
        is_target_conv_1d_layer: bool = False,
        **kwargs,
    ) -> None:
        init_lora_weights = kwargs.pop("init_lora_weights", True)
        # this gets the init from nn.Linear's super perspective, i.e.
        # nn.Module.__init__, which should always be called
        # Note that we don't use self._init_empty_weights() for Linear because it is a bit slower and the benefit of
        # added robustness is not big enough for Linear.
        super(nn.Linear, self).__init__()
        LoraLayer.__init__(self, in_features=in_features, out_features=out_features)
        # Freezing the pre-trained weight matrix

        self.fan_in_fan_out = fan_in_fan_out

        # 创建lora_A和lora_B，并在参数字典内记录r，alpha等值
        self.update_layer(adapter_name, r, lora_alpha, lora_dropout, init_lora_weights)
        
        self.is_target_conv_1d_layer = is_target_conv_1d_layer
        self.router = None
        if self.router is None:
            self.router = nn.Sequential(
                nn.Linear(input_dim, 8, bias=True),
                nn.LeakyReLU(),
                nn.Linear(8, len(self.experts), bias=True),
            ).to(self.weight.device)
    
    def _gating(self, x, *kwargs):
        weights = self.router(x)  # [batch_size, seq_len, experts_num]
        weights = F.softmax(weights, dim=-1).unsqueeze(dim=-2)  # [batch_size, seq_len, experts_num]

        return weights  # [batch_size, seq_len, 1, experts_num]
    
    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        # rank0_print(x.shape)
        # rank0_print(self.experts)

        input_dim = x.shape[-1]

        previous_dtype = x.dtype
        gating_distribution = self._gating(x, **kwargs)

        if self.merged:
            result = self._linear(x)
        else:
            result = self._linear(x)
            # rank0_print("using adapters: {}".format(", ".join(self.experts)))
            for active_adapter in self.experts[:1]:
                
                lora_A = self.lora_A[active_adapter]
                lora_B = self.lora_B[active_adapter]
                dropout = self.lora_dropout[active_adapter]
                scaling = self.scaling[active_adapter]
                x = x.to(lora_A.weight.dtype)
                expert_forward_all = lora_B(lora_A(dropout(x))) * scaling  # [batch_size, seq_len, emb_dim]
            
            expert_forward_all = expert_forward_all.unsqueeze(dim=-2)  # [batch_size, seq_len, 1, emb_dim]
            for active_adapter in self.experts[1:]:

                lora_A = self.lora_A[active_adapter]
                lora_B = self.lora_B[active_adapter]
                dropout = self.lora_dropout[active_adapter]
                scaling = self.scaling[active_adapter]
                x = x.to(lora_A.weight.dtype)
                # result += lora_B(lora_A(dropout(x))) * scaling
                current_expert_forward = (lora_B(lora_A(dropout(x))) * scaling).unsqueeze(dim=-2)
                expert_forward_all = torch.cat((expert_forward_all, current_expert_forward), dim=-2)
            # expert_forward_all.shape == [batch_size, seq_len, expert_nums, emb_dim]

            result = torch.matmul(gating_distribution, expert_forward_all).squeeze(dim=-2)
        result = result.to(previous_dtype)
        return result

    def merge(self) -> None:
        if self.merged:
            warnings.warn(
                f"Already following adapters were merged {','.join(self.merged_adapters)}. "
                f"You are now additionally merging {','.join(self.active_adapters)}."
            )
        for active_adapter in self.active_adapters:
            # self.lora_A是一个ModuleDict，key是adapter名称，value是lora_A的Linear层
            if active_adapter in self.lora_A.keys():
                self.weight.data += self.get_delta_weight(active_adapter)
                self.merged_adapters.append(active_adapter)
                self.merged = True

    def unmerge(self) -> None:
        # 去掉全部的DeltaW
        if not self.merged:
            warnings.warn("Already unmerged. Nothing to do.")
            return
        while len(self.merged_adapters) > 0:
            active_adapter = self.merged_adapters.pop()
            if active_adapter in self.lora_A.keys():
                self.weight.data -= self.get_delta_weight(active_adapter)
                self.merged = False

    def get_delta_weight(self, adapter) -> torch.Tensor:
        return (
            transpose(
                self.lora_B[adapter].weight @ self.lora_A[adapter].weight,
                self.fan_in_fan_out,
            )
            * self.scaling[adapter]
        )

    def _linear(self, input: torch.Tensor) -> torch.Tensor:
        return F.linear(input, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)


class MultilingualMoELinearV1(nn.Linear, LoraLayer):
    # MoE-Lora implemented in a dense layer
    def __init__(
        self,
        adapter_name: str,
        in_features: int,
        out_features: int,
        lora_dropout: float = 0.0,
        fan_in_fan_out: bool = False,  # Set this to True if the layer to replace stores weight like (fan_in, fan_out)
        is_target_conv_1d_layer: bool = False,
        peft_config=None,
        **kwargs,
    ) -> None:

        init_lora_weights = kwargs.pop("init_lora_weights", True)
        # this gets the init from nn.Linear's super perspective, i.e.
        # nn.Module.__init__, which should always be called
        # Note that we don't use self._init_empty_weights() for Linear because it is a bit slower and the benefit of
        # added robustness is not big enough for Linear.
        # super(nn.Linear, self).__init__()
        super(MultilingualMoELinearV1, self).__init__(in_features=in_features, out_features=out_features)
        LoraLayer.__init__(self, in_features=in_features, out_features=out_features)
        # Freezing the pre-trained weight matrix

        self.fan_in_fan_out = fan_in_fan_out

        # 创建lora_A和lora_B，并在参数字典内记录r，alpha等
        self.experts = sorted(list(set(peft_config.expert_names)) + [adapter_name])
        self.update_layer(
            adapter_name, 
            lora_dropout, init_lora_weights, peft_config
        )
        
        self.is_target_conv_1d_layer = is_target_conv_1d_layer

        self.router = nn.Linear(self.weight.shape[-1], len(set(peft_config.expert_names)) + 1, bias=True).to(self.weight.data.device)
        for p in self.router.parameters():
            p.data = p.data.to("cuda")
        
        self.current_training_part = None
        self.training_adapter_or_router = False
        if self.current_training_part is not None:
            assert self.current_training_part in self.experts
    
    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        previous_dtype = x.dtype
        previous_device = x.device

        if self.current_training_part == "router" or not self.training_adapter_or_router:
            # gating_distribution = self._gating(x.to(self.router.weight.device), **kwargs)
            gating_distribution = F.softmax(self.router(x.to(self.router.weight.dtype)), dim=-1).unsqueeze(dim=-2)
            # rank0_print("gating_distribution:", gating_distribution)
            # gating_distribution = gating_distribution.to(previous_device)

        result = self._linear(x)

        if self.training_adapter_or_router and self.current_training_part != "router":
            # 当 training_adapter_or_router 为 True 且 current_training_part 不是 "router"
            lora_A = self.lora_A[self.current_training_part]
            lora_B = self.lora_B[self.current_training_part]
            dropout = self.lora_dropout[self.current_training_part]
            scaling = self.scaling[self.current_training_part]
            result += lora_B(lora_A(dropout(x.to(lora_A.weight.dtype)))) * scaling
            result = result.to(previous_dtype)
        else:
            # 当 training_adapter_or_router 为 False 或 current_training_part 是 "router"
            expert_forward_all = torch.cat([
                (self.lora_B[expert_name](self.lora_A[expert_name](self.lora_dropout[expert_name](x.to(self.lora_A[expert_name].weight.dtype)))) * self.scaling[expert_name]).unsqueeze(dim=-2)
                for expert_name in self.experts
            ], dim=-2)
            result += torch.matmul(gating_distribution, expert_forward_all).squeeze(dim=-2)
            result = result.to(previous_dtype)

        return result

    def merge(self) -> None:
        raise NotImplementedError

    def unmerge(self) -> None:
        raise NotImplementedError

    def get_delta_weight(self, adapter) -> torch.Tensor:
        raise NotImplementedError

    def _linear(self, input: torch.Tensor) -> torch.Tensor:
        return F.linear(input, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)

    def update_layer(
        self,
        adapter_name,
        lora_dropout, 
        init_lora_weights, 
        peft_config
    ):

        if peft_config.r_universal <= 0 or peft_config.r_specific <= 0:
            raise ValueError(f"`r` should be a positive integer value but the values passed are r_universal={peft_config.r_universal} and r_specific={peft_config.r_specific}")
        
        self.r[adapter_name] = peft_config.r_universal
        for expert_name in set(peft_config.expert_names):
            self.r[expert_name] = peft_config.r_specific
        self.lora_alpha[adapter_name] = peft_config.lora_alpha_universal
        for expert_name in set(peft_config.expert_names):
            self.lora_alpha[expert_name] = peft_config.lora_alpha_specific
        if lora_dropout > 0.0:
            lora_dropout_layer = nn.Dropout(p=lora_dropout)
        else:
            lora_dropout_layer = nn.Identity()

        self.lora_dropout.update(nn.ModuleDict({expert_name: lora_dropout_layer for expert_name in self.experts}))
        # Actual trainable parameters
        if peft_config.r_universal > 0 and peft_config.r_specific > 0:
            for expert_name in self.experts:
                self.lora_A[expert_name] = nn.Linear(self.in_features, self.r[expert_name], bias=False)
                self.lora_B[expert_name] = nn.Linear(self.r[expert_name], self.out_features, bias=False)
                self.scaling[expert_name] = self.lora_alpha[expert_name] / self.r[expert_name]
        if init_lora_weights:
            for expert_name in self.experts:
                self.reset_lora_parameters(expert_name)
            # self.reset_lora_parameters(adapter_name)

        weight = getattr(self, "weight", None)
        if weight is not None:
            # the layer is already completely initialized, this is an update
            if weight.dtype.is_floating_point or weight.dtype.is_complex:
                self.to(weight.device, dtype=weight.dtype)
            else:
                self.to(weight.device)


class MultitaskMoELinearV1(nn.Linear, LoraLayer):
    # MoE-Lora implemented in a dense layer
    def __init__(
        self,
        adapter_name: str,
        in_features: int,
        out_features: int,
        lora_dropout: float = 0.0,
        fan_in_fan_out: bool = False,  # Set this to True if the layer to replace stores weight like (fan_in, fan_out)
        is_target_conv_1d_layer: bool = False,
        peft_config=None,
        **kwargs,
    ) -> None:

        init_lora_weights = kwargs.pop("init_lora_weights", True)
        # this gets the init from nn.Linear's super perspective, i.e.
        # nn.Module.__init__, which should always be called
        # Note that we don't use self._init_empty_weights() for Linear because it is a bit slower and the benefit of
        # added robustness is not big enough for Linear.
        # super(nn.Linear, self).__init__()
        super(MultitaskMoELinearV1, self).__init__(in_features=in_features, out_features=out_features)
        LoraLayer.__init__(self, in_features=in_features, out_features=out_features)
        # Freezing the pre-trained weight matrix

        self.fan_in_fan_out = fan_in_fan_out

        # 创建lora_A和lora_B，并在参数字典内记录r，alpha等
        self.experts = sorted(set(peft_config.expert_names))
        self.universal = adapter_name

        self.update_layer(
            adapter_name, 
            lora_dropout, init_lora_weights, peft_config
        )
        
        self.is_target_conv_1d_layer = is_target_conv_1d_layer

        self.router = nn.Linear(self.weight.shape[-1], len(set(peft_config.expert_names)), bias=True)
        self.router = self.router.to(self.weight.data.device)
        for p in self.router.parameters():
            p.data = p.data.to(self.lora_A[adapter_name].weight.data.device)
        
        self.current_training_part = None
        self.training_adapter_or_router = False
        if self.current_training_part is not None:
            assert self.current_training_part in self.experts

        self.activation = nn.LeakyReLU(negative_slope=0.05)
    
    def _lora_forward(self, name, x):
        lora_A = self.lora_A[name]
        lora_B = self.lora_B[name]
        dropout = self.lora_dropout[name]
        scaling = self.scaling[name]
        x_converted = x.to(lora_A.weight.dtype)
        
        if name == "universal":
            output = lora_B(lora_A(dropout(x_converted))) * scaling
        else:
            output = lora_B(self.activation(lora_A(dropout(x_converted)))) * scaling
        # output = lora_B(lora_A(dropout(x_converted))) * scaling
        
        return output
    
    def softmax_top2(self, tsr, temperature=7.5) -> torch.Tensor:
        values, indices = torch.topk(tsr, 2, dim=-1)
        modified_tensor = torch.full_like(tsr, -float("inf"))
        modified_tensor.scatter_(-1, indices, values)
        return torch.softmax(modified_tensor * temperature, dim=-1)
    
    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        previous_dtype = x.dtype
        previous_device = x.device

        result = self._linear(x)
        
        if not self.training_adapter_or_router or self.current_training_part == "router":
            # gating_distribution = self._gating(x.to(self.router.weight.device), **kwargs)
            gating_distribution = self.softmax_top2(self.router(x.to(self.router.weight.dtype))).unsqueeze(dim=-2)
            # gating_distribution = torch.softmax(self.router(x.to(self.router.weight.dtype)), dim=-1).unsqueeze(dim=-2)
            
            x_universal = self._lora_forward(self.universal, x)
            experts_forward = [
                (
                    self._lora_forward(expert_name, x_universal)
                ).unsqueeze(dim=-2)
                for expert_name in self.experts
            ]
            # RESIDUAL CONNECTION
            expert_forward_all = torch.cat(experts_forward, dim=-2)
            result += torch.matmul(gating_distribution, expert_forward_all).squeeze(dim=-2)
            result += x_universal
        
        else:
            if self.current_training_part == self.universal:
                result += self._lora_forward(self.universal, x)
            else:
                x_universal = self._lora_forward(self.universal, x)
                result += self._lora_forward(self.current_training_part, x_universal)
                # residual connection
                result += x_universal

        result = result.to(previous_dtype)
                
        return result

    def merge(self) -> None:
        raise NotImplementedError

    def unmerge(self) -> None:
        raise NotImplementedError

    def get_delta_weight(self, adapter) -> torch.Tensor:
        raise NotImplementedError

    def _linear(self, input: torch.Tensor) -> torch.Tensor:
        return F.linear(input, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)

    def update_layer(
        self,
        adapter_name,
        lora_dropout, 
        init_lora_weights, 
        peft_config
    ):

        if peft_config.r_universal <= 0 or peft_config.r_specific <= 0:
            raise ValueError(f"`r` should be a positive integer value but the values passed are r_universal={peft_config.r_universal} and r_specific={peft_config.r_specific}")
        
        self.r[adapter_name] = peft_config.r_universal
        for expert_name in set(peft_config.expert_names):
            self.r[expert_name] = peft_config.r_specific
        self.lora_alpha[adapter_name] = peft_config.lora_alpha_universal
        for expert_name in set(peft_config.expert_names):
            self.lora_alpha[expert_name] = peft_config.lora_alpha_specific
        if lora_dropout > 0.0:
            lora_dropout_layer = nn.Dropout(p=lora_dropout)
        else:
            lora_dropout_layer = nn.Identity()

        self.lora_dropout.update(nn.ModuleDict({expert_name: lora_dropout_layer for expert_name in chain(self.experts, [adapter_name])}))
        # Actual trainable parameters
        if peft_config.r_universal > 0 and peft_config.r_specific > 0:
            for expert_name in chain(self.experts, [adapter_name]):
                self.lora_A[expert_name] = nn.Linear(self.in_features if expert_name == adapter_name else self.out_features, self.r[expert_name], bias=False)
                self.lora_B[expert_name] = nn.Linear(self.r[expert_name], self.out_features, bias=False)
                self.scaling[expert_name] = self.lora_alpha[expert_name] / self.r[expert_name]
        if init_lora_weights:
            for expert_name in chain(self.experts, [adapter_name]):
                self.reset_lora_parameters(expert_name)

        weight = getattr(self, "weight", None)
        if weight is not None:
            # the layer is already completely initialized, this is an update
            if weight.dtype.is_floating_point or weight.dtype.is_complex:
                self.to(weight.device, dtype=weight.dtype)
            else:
                self.to(weight.device)


class MoLoRALinear(nn.Linear, LoraLayer):
    # MoE-Lora implemented in a dense layer
    def __init__(
        self,
        adapter_name: str,
        in_features: int,
        out_features: int,
        lora_dropout: float = 0.0,
        fan_in_fan_out: bool = False,  # Set this to True if the layer to replace stores weight like (fan_in, fan_out)
        is_target_conv_1d_layer: bool = False,
        peft_config=None,
        **kwargs,
    ) -> None:

        init_lora_weights = kwargs.pop("init_lora_weights", True)
        # this gets the init from nn.Linear's super perspective, i.e.
        # nn.Module.__init__, which should always be called
        # Note that we don't use self._init_empty_weights() for Linear because it is a bit slower and the benefit of
        # added robustness is not big enough for Linear.
        # super(nn.Linear, self).__init__()
        super(MoLoRALinear, self).__init__(in_features=in_features, out_features=out_features)
        LoraLayer.__init__(self, in_features=in_features, out_features=out_features)
        # Freezing the pre-trained weight matrix

        self.fan_in_fan_out = fan_in_fan_out

        # 创建lora_A和lora_B，并在参数字典内记录r，alpha等
        self.experts = sorted(list(set(peft_config.expert_names)) + [adapter_name])
        self.update_layer(
            adapter_name, 
            lora_dropout, init_lora_weights, peft_config
        )
        
        self.is_target_conv_1d_layer = is_target_conv_1d_layer

        self.router = nn.Linear(self.weight.shape[-1], len(set(peft_config.expert_names)) + 1, bias=True).to(self.weight.data.device)
        for p in self.router.parameters():
            p.data = p.data.to("cuda")
        
    
    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        previous_dtype = x.dtype
        previous_device = x.device

        # gating_distribution = self._gating(x.to(self.router.weight.device), **kwargs)
        gating_distribution = F.softmax(self.router(x.to(self.router.weight.dtype)), dim=-1).unsqueeze(dim=-2)
        # gating_distribution = torch.full_like(gating_distribution, 0.5)
        # rank0_print("gating_distribution:", gating_distribution)
        # gating_distribution = gating_distribution.to(previous_device)

        result = self._linear(x)

        # 当 training_adapter_or_router 为 False 或 current_training_part 是 "router"
        expert_forward_all = torch.cat([
            (self.lora_B[expert_name](self.lora_A[expert_name](self.lora_dropout[expert_name](x.to(self.lora_A[expert_name].weight.dtype)))) * self.scaling[expert_name]).unsqueeze(dim=-2)
            for expert_name in self.experts
        ], dim=-2)
        result += torch.matmul(gating_distribution, expert_forward_all).squeeze(dim=-2)
        result = result.to(previous_dtype)

        return result

    def merge(self) -> None:
        raise NotImplementedError

    def unmerge(self) -> None:
        raise NotImplementedError

    def get_delta_weight(self, adapter) -> torch.Tensor:
        raise NotImplementedError

    def _linear(self, input: torch.Tensor) -> torch.Tensor:
        return F.linear(input, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)

    def update_layer(
        self,
        adapter_name,
        lora_dropout, 
        init_lora_weights, 
        peft_config
    ):

        if peft_config.r_universal <= 0 or peft_config.r_specific <= 0:
            raise ValueError(f"`r` should be a positive integer value but the values passed are r_universal={peft_config.r_universal} and r_specific={peft_config.r_specific}")
        
        self.r[adapter_name] = peft_config.r_universal
        for expert_name in set(peft_config.expert_names):
            self.r[expert_name] = peft_config.r_specific
        self.lora_alpha[adapter_name] = peft_config.lora_alpha_universal
        for expert_name in set(peft_config.expert_names):
            self.lora_alpha[expert_name] = peft_config.lora_alpha_specific
        if lora_dropout > 0.0:
            lora_dropout_layer = nn.Dropout(p=lora_dropout)
        else:
            lora_dropout_layer = nn.Identity()

        self.lora_dropout.update(nn.ModuleDict({expert_name: lora_dropout_layer for expert_name in self.experts}))
        # Actual trainable parameters
        if peft_config.r_universal > 0 and peft_config.r_specific > 0:
            for expert_name in self.experts:
                self.lora_A[expert_name] = nn.Linear(self.in_features, self.r[expert_name], bias=False)
                self.lora_B[expert_name] = nn.Linear(self.r[expert_name], self.out_features, bias=False)
                self.scaling[expert_name] = self.lora_alpha[expert_name] / self.r[expert_name]
        if init_lora_weights:
            for expert_name in self.experts:
                self.reset_lora_parameters(expert_name)
            # self.reset_lora_parameters(adapter_name)

        weight = getattr(self, "weight", None)
        if weight is not None:
            # the layer is already completely initialized, this is an update
            if weight.dtype.is_floating_point or weight.dtype.is_complex:
                self.to(weight.device, dtype=weight.dtype)
            else:
                self.to(weight.device)
