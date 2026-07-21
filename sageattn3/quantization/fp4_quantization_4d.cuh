/*
 * Copyright (c) 2025 by SageAttention team.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <torch/all.h>

// FP4 quantization kernels used by the SM100 fixed-mean attention entry point.
// These are implemented in sageattn3/quantization/fp4_quantization_4d.cu.

void scaled_fp4_quant(torch::Tensor const& input,
                      torch::Tensor const& output,
                      torch::Tensor const& output_sf,
                      int tensor_layout);

void scaled_fp4_quant_permute(torch::Tensor const& input,
                              torch::Tensor const& output,
                              torch::Tensor const& output_sf,
                              int tensor_layout);

void scaled_fp4_quant_trans(torch::Tensor const& input,
                            torch::Tensor const& output,
                            torch::Tensor const& output_sf,
                            int tensor_layout);

// SM120 -> SM100 scale-factor repack helper.
// See fp4_quantization_4d.cu for axis semantics.
at::Tensor repack_sf_alloc(at::Tensor const& sf_in,
                             int64_t mn_len_in, int64_t k_len_in,
                             int64_t n_head_in, int64_t n_batch_in);
