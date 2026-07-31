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
// SM100 (B200, sm_100) NVFP4 attention epilogue.
//
// Differences from SM120 epilogue_tma_ws.h:
//   * O lives in TMEM (PV UMMA accumulator), NOT in registers. So mma_store
//     must first load O from TMEM into registers.
//   * finalize (O /= row_sum) happens HERE, not in softmax_fused, because O
//     is in TMEM and row_sum is a per-thread scalar from the softmax block.
//
// Borrowed from:
//   * Arguments / Params / TMA_O / tma_store / store_tail / store_zero:
//       SM120 epilogue_tma_ws.h (verbatim, TMA is identical on SM100).
//   * TMEM load of O: example 77 softmax_step TMEM_LOAD pattern
//       (sm100_fmha_fwd_mainloop_tma_warpspecialized.hpp:547-573).
// ======================================================================

#pragma once

#include <cutlass/cutlass.h>
#include "cute/tensor.hpp"
#include "cute/arch/copy_sm100.hpp"
#include "cutlass/arch/barrier.h"
#include "cutlass/numeric_conversion.h"

#include "../named_barrier.h"
#include "../utils.h"
#include "tmem_utils_sm100.h"

namespace flash {

using namespace cute;

template <typename Ktraits>
struct CollectiveEpilogueFwdSm100 {

    using Element = typename Ktraits::ElementOut;          // bfloat16_t
    using ElementAccum = typename Ktraits::ElementAccum;   // float
    static constexpr int kBlockM = Ktraits::kBlockM;
    static constexpr int kBlockN = Ktraits::kBlockN;
    static constexpr int kHeadDim = Ktraits::kHeadDim;
    // PV output is chunked for d=512 (kPVChunkN=128, kNumPVChunks=4); for d<=256
    // kPVChunkN==kHeadDim so the O tile is the full head_dim. The epilogue
    // loads/stores one kPVChunkN-wide O chunk at a time (d=512: 4 chunks).
    static constexpr int kPVChunkN = Ktraits::kPVChunkN;
    static constexpr int kNumPVChunks = Ktraits::kNumPVChunks;
    using TileShape_MNK = Shape<Int<kBlockM>, Int<kBlockN>, Int<kHeadDim>>;
    static constexpr int kNWarps = Ktraits::kNWarps;
    static constexpr int kNThreads = kNWarps * cutlass::NumThreadsPerWarp;
    // Consumer WG = 4 warps = 128 threads (matches SM100 TMEM copy atom width).
    static constexpr int NumMmaThreads = cutlass::NumThreadsPerWarpGroup;

    using GmemTiledCopyOTMA = cute::SM90_TMA_STORE;

    // --- Non-TMA fallback for store_zero (borrowed verbatim from SM120) ---
    static constexpr int kGmemElemsPerLoad = sizeof(cute::uint128_t) / sizeof(Element);
    static_assert(kHeadDim % kGmemElemsPerLoad == 0, "kHeadDim must be a multiple of kGmemElemsPerLoad");
    static constexpr int kGmemThreadsPerRow = kHeadDim / kGmemElemsPerLoad;
    static_assert(NumMmaThreads % kGmemThreadsPerRow == 0, "NumMmaThreads must be a multiple of kGmemThreadsPerRow");
    using GmemLayoutAtom = Layout<Shape <Int<NumMmaThreads / kGmemThreadsPerRow>, Int<kGmemThreadsPerRow>>,
                                  Stride<Int<kGmemThreadsPerRow>, _1>>;
    using GmemTiledCopyO = decltype(
        make_tiled_copy(Copy_Atom<DefaultCopy, Element>{},
                        GmemLayoutAtom{},
                        Layout<Shape<_1, Int<kGmemElemsPerLoad>>>{}));

    using SmemLayoutO = typename Ktraits::SmemLayoutO;
    using SmemCopyAtomO = Copy_Atom<SM90_U32x2_STSM_N, Element>;

    using ShapeO = cute::Shape<int32_t, int32_t, int32_t, int32_t>;  // (seqlen_q, d, head, batch)
    using StrideO = cute::Stride<int64_t, _1, int64_t, int64_t>;

    // Borrowed from: SM120 epilogue_tma_ws.h:65-70 (TMA_O construction).
    // O tile = (kBlockM, kPVChunkN): one head_dim chunk. For d<=256
    // kPVChunkN==kHeadDim so this is the original full-head_dim O tile.
    using TMA_O = decltype(make_tma_copy(
        GmemTiledCopyOTMA{},
        make_tensor(make_gmem_ptr(static_cast<Element*>(nullptr)), repeat_like(StrideO{}, int32_t(0)), StrideO{}),
        SmemLayoutO{},
        make_shape(Int<kBlockM>{}, Int<kPVChunkN>{}),
        _1{}));

    // ------------------------------------------------------------------
    // Host-side arguments — borrowed verbatim from SM120 epilogue_tma_ws.h.
    // ------------------------------------------------------------------
    struct Arguments {
        Element* ptr_O;
        ShapeO const shape_O;
        StrideO const stride_O;
        float* ptr_LSE;
        cute::Stride<_1, int64_t, int64_t> const stride_LSE;
    };

    // ------------------------------------------------------------------
    // Device-side params — borrowed verbatim from SM120 epilogue_tma_ws.h.
    // ------------------------------------------------------------------
    struct Params {
        Element* ptr_O;
        ShapeO const shape_O;
        StrideO const stride_O;
        float* ptr_LSE;
        cute::Stride<_1, int64_t, int64_t> const stride_LSE;
        TMA_O tma_store_O;
    };

    // Borrowed from: SM120 epilogue_tma_ws.h:91-101.
    static Params
    to_underlying_arguments(Arguments const& args) {
        Tensor mO = make_tensor(make_gmem_ptr(args.ptr_O), args.shape_O, args.stride_O);
        TMA_O tma_store_O = make_tma_copy(
            GmemTiledCopyOTMA{}, mO, SmemLayoutO{},
            make_shape(Int<kBlockM>{}, Int<kPVChunkN>{}), _1{});
        return {args.ptr_O, args.shape_O, args.stride_O, args.ptr_LSE, args.stride_LSE, tma_store_O};
    }

    CUTLASS_DEVICE
    static void prefetch_tma_descriptors(Params const& epilogue_params) {
        cute::prefetch_tma_descriptor(epilogue_params.tma_store_O.get_tma_descriptor());
    }

    // ==================================================================
    // mma_store — load O from TMEM, finalize (÷ row_sum), convert to bf16,
    // store to SMEM.
    //
    // Borrowed from:
    //   * TMEM load pattern: example 77 softmax_step:547-573
    //       (SM100_TMEM_LOAD_32dp32b32x + make_tmem_copy + partition_S/D).
    //   * float→bf16 SMEM store: SM120 epilogue_tma_ws.h:117-128
    //       (make_tiled_copy_C + NumericArrayConverter).
    //
    // NEW (vs SM120): O is in TMEM, so we load it first. finalize (÷row_sum)
    // is folded into the conversion: each element is divided by the thread's
    // row_sum before bf16 conversion.
    //
    // row_sum_source: a callable giving the per-thread row_sum.
    // For the TMEM-load layout (each thread owns one M row), row_sum is a
    // single float per thread. We accept it as a SoftmaxFused-like object
    // exposing .row_sum(0).
    // ==================================================================
    template <typename SharedStorage, typename TiledMmaPV, typename RowSumSource>
    CUTLASS_DEVICE void
    mma_store(
        SharedStorage& shared_storage,
        TiledMmaPV tiled_mma_pv,
        uint32_t tmem_O_base,
        RowSumSource const& row_sum_source,
        int thread_idx
        ){
        // DUCC-FIX: this kernel's consumer WG lives at global threadIdx.x
        // 128..255, but the 128-thread TMEM/MMA atoms expect local id 0..127.
        const int local_tid = thread_idx % NumMmaThreads;
        // --- TMEM load O → registers ---
        // Borrowed from: example 77 softmax_step:547-573 (same pattern as
        // LoadSFromTmemSm100, but for the PV accumulator).
        using TMEM_LOAD_O = SM100_TMEM_LOAD_32dp32b32x;  // 4x32 threads, 128 cols of 32b

        // O chunk accumulator: (kBlockM, kPVChunkN) at tmem_O_base. For d=512
        // this is ONE head_dim chunk (kPVChunkN=128); for d<=256 it is the full
        // head_dim (kPVChunkN==kHeadDim), byte-identical to the original.
        Tensor tOtO = partition_fragment_C(tiled_mma_pv, make_shape(Int<kBlockM>{}, Int<kPVChunkN>{}));
        tOtO.data() = tmem_O_base;

        auto tiled_tmem_load = make_tmem_copy(TMEM_LOAD_O{}, tOtO);
        auto thr_tmem_load   = tiled_tmem_load.get_slice(local_tid);
        Tensor tTMEM_LOADtO = thr_tmem_load.partition_S(tOtO);
        // coordinate tensor (identity over (M, D)) — used for shape + OOB.
        // Must be partitioned through TiledMmaPV first (to match the
        // rank-3 accumulator layout), then through the TMEM load atom.
        // Borrowed from: LoadSFromTmemSm100 in tmem_utils_sm100.h, which
        // takes tScS = tiled_mma.get_slice(tid).partition_C(cS) as input.
        Tensor cO = make_identity_tensor(make_shape(Int<kBlockM>{}, Int<kPVChunkN>{}));
        Tensor tOcO = tiled_mma_pv.get_slice(local_tid).partition_C(cO);
        Tensor tTMEM_LOADcO = thr_tmem_load.partition_D(tOcO);
        Tensor tTMEM_LOADrO = make_tensor<ElementAccum>(shape(tTMEM_LOADcO));
        copy(tiled_tmem_load, tTMEM_LOADtO, tTMEM_LOADrO);
        cutlass::arch::fence_view_async_tmem_load();  // wait for TMEM load

        // --- finalize: O /= row_sum ---
        // Adapted from: SM120 softmax_fused.h:139-156 (finalize).
        // DIFFERENCE: row_sum is a per-thread scalar (TMEM-load layout),
        // already final — the SM120 RowReductionThr quad-shuffle is NOT
        // applied here. It must have been done in the softmax block if the
        // layout requires it.
        float rs = row_sum_source(0);
        float inv_sum = (rs == 0.f || rs != rs) ? 0.f : 1.f / rs;
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < size(tTMEM_LOADrO); ++i) {
            tTMEM_LOADrO(i) *= inv_sum;
        }

        // --- float → bf16, store to SMEM ---
        // The TMEM-load register layout (from SM100_TMEM_LOAD_32dp32b32x)
        // differs from SM120's MMA C-fragment layout, so the SM120 pattern
        // of make_tiled_copy_C(SmemCopyAtomO{}, tiled_mma_pv) does NOT apply.
        // Instead, use the coordinate tensor tTMEM_LOADcO to directly index
        // sO for each register element. This is functionally correct; a
        // vectorized SMEM store can be added later once the layout is
        // validated.
        Tensor sO = cute::as_position_independent_swizzle_tensor(
            make_tensor(make_smem_ptr(shared_storage.smem_o.begin()), SmemLayoutO{}));

        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < size(tTMEM_LOADrO); ++i) {
            int row = int(get<0>(tTMEM_LOADcO(i)));
            int col = int(get<1>(tTMEM_LOADcO(i)));
            if (row < kBlockM && col < kPVChunkN) {
                sO(row, col) = Element(tTMEM_LOADrO(i));
            }
        }
        cutlass::arch::fence_view_async_shared();  // ensure SMEM writes visible to TMA
    }

    // ------------------------------------------------------------------
    // tma_store — borrowed verbatim from SM120 epilogue_tma_ws.h:131-179.
    // (TMA store is architecturally identical on SM100.)
    // ------------------------------------------------------------------
    template<typename SharedStorage, typename WorkTileInfo, typename SchedulerParams>
    CUTLASS_DEVICE void
    tma_store(
        SharedStorage& shared_storage,
        Params const& epilogue_params,
        WorkTileInfo work_tile_info,
        SchedulerParams const& scheduler_params,
        int thread_idx,
        int d_chunk = 0
    ) {
        auto [m_block, bidh, bidb] = work_tile_info.get_block_coord(scheduler_params);
        Tensor sO = cute::as_position_independent_swizzle_tensor(make_tensor(make_smem_ptr(shared_storage.smem_o.begin()), SmemLayoutO{}));
        Tensor mO = epilogue_params.tma_store_O.get_tma_tensor(epilogue_params.shape_O);
        // gO tile = (kBlockM, kPVChunkN) at head_dim chunk d_chunk. For d<=256
        // kPVChunkN==kHeadDim (1 chunk), d_chunk==0 → original full-head_dim tile.
        Tensor gO = local_tile(mO(_, _, bidh, bidb),
            make_shape(Int<kBlockM>{}, Int<kPVChunkN>{}), make_coord(m_block, d_chunk));
        auto block_tma_O = epilogue_params.tma_store_O.get_slice(_0{});
        Tensor tOgO = block_tma_O.partition_D(gO);
        Tensor tOsO = block_tma_O.partition_S(sO);
        cute::copy(epilogue_params.tma_store_O, tOsO, tOgO);
        tma_store_arrive();
    }

    CUTLASS_DEVICE void
    store_tail() {
        tma_store_wait<0>();
    }

    // ------------------------------------------------------------------
    // store_zero — borrowed verbatim from SM120 epilogue_tma_ws.h:187-218.
    // Writes 0 to gO and +inf to gLSE for early-exit / empty tiles.
    // ------------------------------------------------------------------
    CUTLASS_DEVICE void
    store_zero(
         Params const& epilogue_params,
         int thread_idx,
         cute::tuple<int32_t, int32_t, int32_t> const& block_coord
         ) {
        auto [m_block, bidh, bidb] = block_coord;
        Tensor mO = make_tensor(make_gmem_ptr(epilogue_params.ptr_O), epilogue_params.shape_O, epilogue_params.stride_O);
        Tensor gO = local_tile(mO(_, _, bidh, bidb), select<0, 2>(TileShape_MNK{}), make_coord(m_block, _0{}));
        auto shape_LSE = select<0, 2, 3>(epilogue_params.shape_O);
        Tensor mLSE = make_tensor(make_gmem_ptr(epilogue_params.ptr_LSE), shape_LSE, epilogue_params.stride_LSE);
        Tensor gLSE = local_tile(mLSE(_, bidh, bidb), Shape<Int<kBlockM>>{}, make_coord(m_block));

        GmemTiledCopyO gmem_tiled_copy_O;
        auto gmem_thr_copy_O = gmem_tiled_copy_O.get_thread_slice(thread_idx);
        Tensor tOgO = gmem_thr_copy_O.partition_D(gO);
        Tensor tOrO = make_fragment_like(tOgO);
        clear(tOrO);
        Tensor cO = cute::make_identity_tensor(select<0, 2>(TileShape_MNK{}));
        Tensor tOcO = gmem_thr_copy_O.partition_D(cO);
        Tensor tOpO = make_tensor<bool>(make_shape(size<2>(tOgO)));
        #pragma unroll
        for (int k = 0; k < size(tOpO); ++k) { tOpO(k) = get<1>(tOcO(_0{}, _0{}, k)) < get<1>(epilogue_params.shape_O); }
        flash::copy</*Is_even_MN=*/false, /*Is_even_K=*/false, /*Clear_OOB_MN=*/false, /*Clear_OOB_K=*/false>(
            gmem_tiled_copy_O, tOrO, tOgO, tOcO, tOpO, get<0>(epilogue_params.shape_O) - m_block * kBlockM
        );
        static_assert(kBlockM <= NumMmaThreads);
        if (thread_idx < get<0>(shape_LSE) - m_block * kBlockM) { gLSE(thread_idx) = INFINITY; }
    }
};

} // namespace flash
