# flake8: noqa
# There's no way to ignore "F401 '...' imported but unused" warnings in this
# module, but to preserve other warnings. So, don't check this module at all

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

from .adaption_prompt import AdaptionPromptConfig, AdaptionPromptModel
from .lora import (
    LoraConfig, 
    MultilingualMoELoraConfigV1,
    MultitaskMoELoraConfigV1,
    LoraModel, 
    MoELoraModel, 
    MoELoraModelV2, 
    MoELoraModelV3, 
    MoELoraModelV4, 
    MoELoraModelV5, 
    MoELoraModelV6, 
    MoELoraModelV8, 
    MoELoraModelV9, 
    MoELoraModelV10, 
    MoELoraModelV11, 
    MoELoraModelV12, 
    MoELoraModelV13,
    MultilingualMoELoraModelV1,
    MultilingualMoELinearV1,
    MultitaskMoELinearV1,
    MultitasklMoELoraModelV1,
    MoLoRALinear,
    MoLoRAModel,
)
from .ia3 import IA3Config, IA3Model
from .adalora import AdaLoraConfig, AdaLoraModel
from .p_tuning import PromptEncoder, PromptEncoderConfig, PromptEncoderReparameterizationType
from .prefix_tuning import PrefixEncoder, PrefixTuningConfig
from .prompt_tuning import PromptEmbedding, PromptTuningConfig, PromptTuningInit
from .multitask_prompt_tuning import MultitaskPromptEmbedding, MultitaskPromptTuningConfig, MultitaskPromptTuningInit

# Mapping of tuners that support direct plugging
TUNERS_MAPPING = {
    "LORA": LoraModel,
    "IA3": IA3Model,
    "ADALORA": AdaLoraModel,
    "MoELORA": MoELoraModel
}
