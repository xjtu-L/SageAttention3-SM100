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

// ======================================================================
// SM100 TMEM utility helpers.
//
// All code in this file is BORROWED — primarily from CUTLASS example 77
// (sm100_fmha_fwd_mainloop_tma_warpspecialized.hpp). Each function carries
// an inline citation. Nothing here is novel; it is collected into one file
// so mainloop_sm100.h stays readable.
//
// Sources:
//   * correction_rescale : example 77 lines 880-963
//   * TMEM load/store atoms : example 77 lines 538-545
//   * fence_view_async_tmem_load/store : cutlass/arch/barrier.h:923,936
// ======================================================================

#pragma once

#include <cutlass/cutlass.h>
#include "cute/tensor.hpp"
#include "cute/arch/copy_sm100.hpp"
#include "cutlass/arch/barrier.h"

namespace flash {

using namespace cute;

// ----------------------------------------------------------------------
// TMEM load/store copy atoms.
// Borrowed from: example 77 sm100_fmha_fwd_mainloop_tma_warpspecialized.hpp:538-545
//   SM100_TMEM_LOAD_32dp32b32x  — 4 warps (128 threads), 128 cols of 32-bit
//   SM100_TMEM_STORE_32dp32b32x — 4 warps, 128 cols of 8-bit
//   SM100_TMEM_LOAD_32dp32b16x  — 4 warps, 64 cols of 32-bit (for rescale)
//   SM100_TMEM_STORE_32dp32b16x — 4 warps, 64 cols of 32-bit (for rescale)
// ----------------------------------------------------------------------

// ======================================================================
// correction_rescale — O *= scale in TMEM.
//
// Borrowed VERBATIM from: example 77
//   sm100_fmha_fwd_mainloop_tma_warpspecialized.hpp lines 880-963
//
// Loads O from TMEM into registers in kCorrectionTileSize-column tiles,
// multiplies by `scale` (== exp2((old_max - new_max) * softmax_scale_log2)),
// stores back to TMEM. Used between N-tiles to rescale the running PV
// accumulator before the next PV UMMA (which uses accumulate=One).
//
// Template params:
//   TiledMmaPV  — the PV TiledMma (for partition_fragment_C)
//   TileShapePV — shape with mode-0 = M (128), mode-1 = N (kHeadDim)
//   ElementPV   — accumulator element (float)
// ======================================================================
template <typename TiledMmaPV, typename TileShapePV, typename ElementPV = float>
struct CorrectionRescaleSm100 {

    using TMEM_LOAD  = SM100_TMEM_LOAD_32dp32b16x;   // 4x32 threads, 64 cols of 32b
    using TMEM_STORE = SM100_TMEM_STORE_32dp32b16x;  // 4x32 threads, 64 cols of 32b

    static constexpr int kCorrectionTileSize = 16;

    // Borrowed from: example 77 correction_rescale() lines 880-963.
    // Adapted only in that we take the TMEM base address as a parameter and
    // the PV TiledMma / TileShape are passed as template args instead of
    // being read from a collective.
    CUTLASS_DEVICE static void
    apply(float scale, uint32_t tmem_O) {
        int thread_idx = threadIdx.x % (4 * cutlass::NumThreadsPerWarp);

        TiledMmaPV mma;
        Tensor cO = make_identity_tensor(select<0,1>(TileShapePV{}));
        Tensor tOtO = partition_fragment_C(mma, select<0,1>(TileShapePV{}));
        Tensor tOcO = mma.get_slice(0).partition_C(cO);

        Tensor tOtO_i = tOtO.compose(make_layout(make_shape(_128{}, Int<kCorrectionTileSize>{})));
        Tensor tOcO_i = tOcO.compose(make_layout(make_shape(_128{}, Int<kCorrectionTileSize>{})));

        tOtO_i.data() = tOtO_i.data().get() + tmem_O;

        auto tiled_tmem_load = make_tmem_copy(TMEM_LOAD{}, tOtO_i);
        auto thr_tmem_load   = tiled_tmem_load.get_slice(thread_idx);
        auto tiled_tmem_store = make_tmem_copy(TMEM_STORE{}, tOtO_i);
        auto thr_tmem_store   = tiled_tmem_store.get_slice(thread_idx);

        Tensor tTMEM_LOADtO = thr_tmem_load.partition_S(tOtO_i);
        Tensor tTMEM_LOADcO = thr_tmem_load.partition_D(tOcO_i);
        Tensor tTMEM_STOREtO = thr_tmem_store.partition_D(tOtO_i);
        Tensor tTMEM_STOREcO = thr_tmem_store.partition_S(tOcO_i);
        static_assert(shape(tTMEM_STOREcO) == shape(tTMEM_LOADcO));

        float2 scale_f32x2 = make_float2(scale, scale);

        Tensor tTMrO = make_tensor<ElementPV>(make_shape(shape(tTMEM_LOADcO), Int<128 / kCorrectionTileSize>{}));

        auto copy_in = [&](int i) {
            Tensor tTMEM_LOADtO_i = tTMEM_LOADtO;
            tTMEM_LOADtO_i.data() = tTMEM_LOADtO_i.data().get() + uint32_t(i * kCorrectionTileSize);
            Tensor tTMrO_i = tTMrO(_, i).compose(make_layout(shape<0>(tTMrO)));
            copy(tiled_tmem_load, tTMEM_LOADtO_i, tTMrO_i);
        };

        auto copy_out = [&](int i) {
            Tensor tTMEM_STOREtO_i = tTMEM_STOREtO;
            tTMEM_STOREtO_i.data() = tTMEM_STOREtO_i.data().get() + uint32_t(i * kCorrectionTileSize);
            Tensor tTMrO_i = tTMrO(_, i).compose(make_layout(shape<0>(tTMrO)));
            copy(tiled_tmem_store, tTMrO_i, tTMEM_STOREtO_i);
        };

        // sequence: LLMSLMSLMSS  (borrowed from example 77)
        copy_in(0);

        int count = get<1>(TileShapePV{}) / kCorrectionTileSize;

        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < count; i++) {
            if (i != count - 1) {
                copy_in(i+1);
            }

            Tensor tTMrO_i = tTMrO(_, i).compose(make_layout(shape<0>(tTMrO)));

            if (scale != 1.0f) {
                CUTLASS_PRAGMA_UNROLL
                for (int j = 0; j < size(tTMrO_i); j += 2) {
                    float2 in = make_float2(tTMrO_i(j), tTMrO_i(j+1));
                    float2 out;
                    cute::mul(out, scale_f32x2, in);
                    tTMrO_i(j) = out.x;
                    tTMrO_i(j+1) = out.y;
                }
            }

            copy_out(i);
        }

        // Wait for the TMEM stores (from copy_out) to complete before the
        // next UMMA reads O. Borrowed from: example 77 line 1039
        // (fence_view_async_tmem_store after correction_rescale).
        cutlass::arch::fence_view_async_tmem_store();
    }
};

// ======================================================================
// load_s_from_tmem — read the QK accumulator S from TMEM into registers.
//
// Borrowed from: example 77 softmax_step() lines 547-573.
//
// Returns the register tensor holding S (float) so the caller can run
// online softmax + quantization on it. The caller MUST have already waited
// for the QK UMMA to complete (via pipeline_s.consumer_wait) before calling.
//
// After the copy, the caller must call fence_view_async_tmem_load() before
// reading the register tensor (borrowed from example 77 pattern).
// ======================================================================
template <typename TiledMmaQK, typename TileShapeQK, typename ElementQK = float>
struct LoadSFromTmemSm100 {

    using TMEM_LOAD = SM100_TMEM_LOAD_32dp32b32x;  // 4x32 threads, 128 cols of 32b

    // Borrowed from: example 77 softmax_step() lines 547-573.
    // Returns (tTMEM_LOADrS, tTMEM_LOADcS) — the register tensor and the
    // coordinate tensor (for masking).
    template <class TmemTensorS, class CoordTensor>
    CUTLASS_DEVICE static auto
    load(TmemTensorS const& tStS, CoordTensor const& tScS, uint32_t tmem_S, int thread_idx) {
        auto tStS_addr = tStS;
        tStS_addr.data() = tStS_addr.data().get() + tmem_S;

        auto tiled_tmem_load = make_tmem_copy(TMEM_LOAD{}, tStS_addr);
        auto thr_tmem_load   = tiled_tmem_load.get_slice(thread_idx);

        Tensor tTMEM_LOADtS = thr_tmem_load.partition_S(tStS_addr);
        Tensor tTMEM_LOADcS = thr_tmem_load.partition_D(tScS);

        Tensor tTMEM_LOADrS = make_tensor<ElementQK>(shape(tTMEM_LOADcS));
        copy(tiled_tmem_load, tTMEM_LOADtS, tTMEM_LOADrS);

        // Wait for TMEM load to complete. Borrowed from:
        // cutlass/arch/barrier.h:923 (tcgen05.wait::ld.sync.aligned).
        cutlass::arch::fence_view_async_tmem_load();

        return cute::make_tuple(tTMEM_LOADrS, tTMEM_LOADcS);
    }
};

} // namespace flash
