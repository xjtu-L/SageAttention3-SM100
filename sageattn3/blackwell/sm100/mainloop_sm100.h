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
// SM100 (B200, sm_100) NVFP4 attention mainloop.
//
// This file implements the UMMA-based mainloop for NVFP4 attention on
// SM100. It combines patterns from several sources:
//
//   * TMA load logic:  Borrowed from SM120 mainloop_tma_ws.h::load()
//   * UMMA gemm call:  Borrowed from CUTLASS sm100_blockscaled_mma_
//                      warpspecialized.hpp (MXF4_SS pattern)
//   * UTCCP (SF SMEM→TMEM): Borrowed from same blockscaled GEMM mainloop
//   * TMEM load/store: Borrowed from example 77
//                      (sm100_fmha_fwd_mainloop_tma_warpspecialized.hpp)
//   * O rescale:       Borrowed from example 77::correction_rescale()
//   * Softmax + P quant: Adapted from SM120 softmax_fused.h + utils.h
//   * delta_s add:     Adapted from SM120 mainloop_tma_ws.h::add_delta_s
//
// Key difference from SM120: SM100 uses asynchronous UMMA (tcgen05.mma)
// with SMEM operands (SS mode) and TMEM accumulators, whereas SM120 uses
// synchronous mma.sync with register operands.
//
// Key difference from example 77: We use MXF4_SS (FP4) atoms, so P (softmax
// output) must be written to SMEM (not TMEM) for the PV MMA's A operand.
// P's scale factors go to TMEM via UTCCP.
//
// Status: Phase 3 — structural implementation. May need debugging.
// ======================================================================

#pragma once

#include <cutlass/cutlass.h>
#include <cutlass/array.h>
#include <cutlass/numeric_types.h>
#include <cutlass/numeric_conversion.h>
#include "cutlass/pipeline/pipeline.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/detail/sm100_tmem_helper.hpp"

#include "cute/tensor.hpp"
#include "cute/arch/tmem_allocator_sm100.hpp"
#include "cute/atom/copy_traits_sm100.hpp"        // make_utccp_copy, SM100_UTCCP_*
#include "cute/atom/copy_traits_sm100_tma.hpp"    // make_tma_atom_A/B_sm100
#include "cute/atom/mma_traits_sm100.hpp"          // get_utccp_smem_desc_tensor, UMMA::smem_desc
#include "cutlass/detail/sm100_tmem_helper.hpp"    // find_tmem_tensor_col_offset
#include "cutlass/arch/barrier.h"                  // fence_view_async_tmem_*, umma_arrive

#include "../utils.h"
#include "../named_barrier.h"
#include "../softmax_fused.h"
#include "tmem_utils_sm100.h"
#include "epilogue_sm100.h"

namespace flash {

using namespace cute;

// ======================================================================
// TMEM load/store copy atoms.
// Borrowed from: example 77 sm100_fmha_fwd_mainloop_tma_warpspecialized.hpp
//   SM100_TMEM_LOAD_32dp32b32x  — 4 warps (128 threads) load 128 cols of 32-bit
//   SM100_TMEM_STORE_32dp32b32x — 4 warps store 128 cols of 8-bit
//   SM100_TMEM_STORE_32dp32b16x — 4 warps store 64 cols of 32-bit
// ======================================================================

template <typename Ktraits, bool Is_causal>
struct CollectiveMainloopFwdSm100 {

    // ------------------------------------------------------------------
    // Type aliases — mostly borrowed from SM120 mainloop_tma_ws.h
    // ------------------------------------------------------------------
    using Element = typename Ktraits::Element;            // float_e2m1_t (4-bit FP)
    using ElementQMma = typename Ktraits::ElementQMma;     // float_e2m1_unpacksmem_t (TMA internal)
    using ElementSF = typename Ktraits::ElementSF;         // float_ue4m3_t (8-bit SF)
    using ElementAccum = typename Ktraits::ElementAccum;   // float
    using ElementOut = typename Ktraits::ElementOut;       // bfloat16_t
    using TileShape_MNK = typename Ktraits::TileShape_MNK;
    using ClusterShape = typename Ktraits::ClusterShape_MNK;

    static constexpr int kStages = Ktraits::kStages;
    static constexpr int kHeadDim = Ktraits::kHeadDim;
    static constexpr int kBlockM = Ktraits::kBlockM;
    static constexpr int kBlockN = Ktraits::kBlockN;
    static constexpr int BlockMean = Ktraits::BlockMean;
    static constexpr int SFVectorSize = Ktraits::SFVectorSize;

    // SMEM layouts
    using SmemLayoutQ = typename Ktraits::SmemLayoutQ;
    using SmemLayoutK = typename Ktraits::SmemLayoutK;
    using SmemLayoutV = typename Ktraits::SmemLayoutV;
    using SmemLayoutVt = typename Ktraits::SmemLayoutVt;
    using SmemLayoutDS = typename Ktraits::SmemLayoutDS;
    using SmemLayoutP = typename Ktraits::SmemLayoutP;       // P data (kBlockM, kBlockN)
    using SmemLayoutAtomP = typename Ktraits::SmemLayoutAtomP; // 2D swizzled P atom
    using SmemLayoutSFQ = typename Ktraits::SmemLayoutSFQ;
    using SmemLayoutSFK = typename Ktraits::SmemLayoutSFK;
    using SmemLayoutSFV = typename Ktraits::SmemLayoutSFV;
    using SmemLayoutSFVt = typename Ktraits::SmemLayoutSFVt;
    using SmemLayoutSFP = typename Ktraits::SmemLayoutSFP;   // P's SF

    // SF SMEM atom layouts — used for TMEM SF tensor shapes.
    // Borrowed from: blockscaled GEMM pattern (make_tensor<FrgTypeSFA>(shape(SmemLayoutAtomSFA{}))).
    using SmemLayoutAtomSFQ = typename Ktraits::SmemLayoutAtomSFQ;
    using SmemLayoutAtomSFK = typename Ktraits::SmemLayoutAtomSFK;
    using SmemLayoutAtomSFP = typename Ktraits::SmemLayoutAtomSFP;
    using SmemLayoutAtomSFV = typename Ktraits::SmemLayoutAtomSFV;

    // Gmem TMA copy atoms
    using GmemTiledCopy = typename Ktraits::GmemTiledCopy;
    using GmemTiledCopySF = typename Ktraits::GmemTiledCopySF;

    // MMA types — SM100 MXF4_SS atoms
    using TiledMmaQK = typename Ktraits::TiledMmaQK;
    using TiledMmaPV = typename Ktraits::TiledMmaPV;
    // SF-specific TiledMMA for SFB TMA construction.
    // Borrowed from: sm100_blockscaled_mma_warpspecialized.hpp:116-118.
    //   using TiledMMA_SF = TiledMMA<MMA_Atom<typename TiledMma::MMA_ScaleFactor>, ...>;
    // MMA_ScaleFactor rounds N up to 128 (mma_traits_sm100.hpp:3333-3335).
    // This is REQUIRED for make_tma_atom_B_sm100 to pass the
    // "TMA requires CTA_Tile and SLayout top-level size equivalence" assertion.
    // SFA (A-operand SF) TMA uses the regular TiledMma + TileShape; only
    // SFB (B-operand SF) needs TiledMMA_SF + TileShape_SF.
    using TiledMMA_SF_QK = typename Ktraits::TiledMMA_SF_QK;
    using TiledMMA_SF_PV = typename Ktraits::TiledMMA_SF_PV;
    using TileShape_SF_QK = typename Ktraits::TileShape_SF_QK;
    using TileShape_SF_PV = typename Ktraits::TileShape_SF_PV;

    // BlockScaled config for SF layout
    using BlkScaledConfig = typename Ktraits::Sm1xxBlkScaledConfig;
    using LayoutSF = typename Ktraits::LayoutSF;
    using SfAtom = typename Ktraits::SfAtom;

    // Pipelines
    using MainloopPipeline = typename Ktraits::MainloopPipeline;
    using PipelineParams = typename MainloopPipeline::Params;
    using PipelineState = typename MainloopPipeline::PipelineState;
    using MainloopPipelineQ = typename Ktraits::MainloopPipelineQ;
    using PipelineParamsQ = typename Ktraits::PipelineParamsQ;
    using PipelineStateQ = typename Ktraits::PipelineStateQ;
    // pipeline_s: UMMA-producer → softmax-consumer. Borrowed from example 77.
    using MainloopPipelineS = typename Ktraits::MainloopPipelineS;
    using PipelineStateS = typename Ktraits::PipelineStateS;
    // pipeline_o: PV UMMA → O-rescale/epilogue. Borrowed from example 77.
    using MainloopPipelineO = typename Ktraits::MainloopPipelineO;
    using PipelineStateO = typename Ktraits::PipelineStateO;
    using EpilogueBarrier = typename Ktraits::EpilogueBarrier;

    // TMEM allocator
    using TmemAllocator = typename Ktraits::TmemAllocator;

    // ------------------------------------------------------------------
    // Shape / stride types — borrowed from SM120 mainloop_tma_ws.h
    // ------------------------------------------------------------------
    using ShapeQKV = cute::Shape<int32_t, int32_t, int32_t, int32_t>;
    using StrideQKV = cute::Stride<int64_t, _1, int64_t, int64_t>;
    using ShapeSF = cute::Shape<int32_t, int32_t, int32_t>;  // (M, K, L) where L = Head * Batch
    using LayoutDS = decltype(
        blocked_product(
            typename Ktraits::SmemLayoutAtomDS{},
            make_layout(
                make_shape(int32_t(0), int32_t(0), int32_t(0), int32_t(0)),
                make_stride(int32_t(0), _1{}, int32_t(0), int32_t(0)))
        )
    );

    // ------------------------------------------------------------------
    // TMA types — SM100 uses make_tma_atom_A/B_sm100 (MMA-aware TMA construction)
    // for Q/K/V because the SMEM layouts are in UMMA::tile_to_mma_shape form
    // (rank 4: ((MMA_TILE_M, MMA_TILE_K), MMA_M, MMA_K, PIPE)). Plain
    // make_tma_copy cannot handle this hierarchical layout.
    // Borrowed from: sm100_blockscaled_mma_warpspecialized.hpp:406-422.
    //
    // The TMA internal element is ElementQMma (float_e2m1_unpacksmem_t) which
    // tells the TMA hardware to unpack 4-bit gmem data to 8-bit SMEM. The gmem
    // pointer is recast to ElementQMma* (same size as Element*, no stride
    // adjustment needed since sizeof_bits is still 4).
    // Borrowed from: sm100_blockscaled_umma_builder.inl:259-260.
    // ------------------------------------------------------------------
    using ClusterLayout_VMNK_QK = decltype(
        tiled_divide(make_layout(ClusterShape{}), make_tile(typename TiledMmaQK::AtomThrID{})));
    using ClusterLayout_VMNK_PV = decltype(
        tiled_divide(make_layout(ClusterShape{}), make_tile(typename TiledMmaPV::AtomThrID{})));

    // Q: A-operand of QK MMA. SmemLayoutQ has PIPE=1 — slice for TMA.
    using TMA_Q = decltype(make_tma_atom_A_sm100<ElementQMma>(
        GmemTiledCopy{},
        make_tensor(static_cast<ElementQMma const*>(nullptr), repeat_like(StrideQKV{}, int32_t(0)), StrideQKV{}),
        SmemLayoutQ{}(_,_,_,cute::Int<0>{}),
        TileShape_MNK{},
        TiledMmaQK{},
        ClusterLayout_VMNK_QK{}));

    // K: B-operand of QK MMA. SmemLayoutK has PIPE=kStages — slice for TMA.
    using TMA_KV = decltype(make_tma_atom_B_sm100<ElementQMma>(
        GmemTiledCopy{},
        make_tensor(static_cast<ElementQMma const*>(nullptr), repeat_like(StrideQKV{}, int32_t(0)), StrideQKV{}),
        SmemLayoutK{}(_,_,_,cute::Int<0>{}),
        TileShape_MNK{},
        TiledMmaQK{},
        ClusterLayout_VMNK_QK{}));

    // V: B-operand of PV MMA. PV tile shape: (M=kBlockM, N=kHeadDim, K=kBlockN).
    using TileShape_MNK_PV = typename Ktraits::TileShape_MNK_PV;
    using TMA_Vt = decltype(make_tma_atom_B_sm100<ElementQMma>(
        GmemTiledCopy{},
        make_tensor(static_cast<ElementQMma const*>(nullptr), repeat_like(StrideQKV{}, int32_t(0)), StrideQKV{}),
        SmemLayoutVt{}(_,_,_,cute::Int<0>{}),
        TileShape_MNK_PV{},
        TiledMmaPV{},
        ClusterLayout_VMNK_PV{}));

    // DS: delta_s (float), NOT an MMA operand. Plain make_tma_copy works.
    using TMA_DS = decltype(make_tma_copy(
        GmemTiledCopy{},
        make_tensor(make_gmem_ptr(static_cast<float const*>(nullptr)), LayoutDS{}),
        take<0, 2>(SmemLayoutDS{}),
        make_shape(shape<0>(TileShape_MNK{}), shape<1>(TileShape_MNK{})),
        _1{}));

    // SF TMA types — use make_tma_atom_A/B_sm100 (MMA-aware TMA construction)
    // because the Sm1xxBlockScaledConfig SMEM atom layout has a nested structure
    // that plain make_tma_copy cannot handle ("TMA requires CTA_Tile and SLayout
    // top-level size equivalence" assertion).
    // Borrowed from: sm100_blockscaled_mma_warpspecialized.hpp:424-440.
    // The 3D gmem layout (M, K, L) is compatible — matches the blockscaled GEMM.
    // make_tma_atom_A/B_sm100 returns a Copy_Atom (NOT a TiledCopy), so we must
    // use tma_partition() instead of get_slice()/partition_S/D() in load().
    // SFB cluster layout uses TiledMMA_SF::AtomThrID (NOT TiledMma::AtomThrID).
    // Borrowed from: sm100_blockscaled_mma_warpspecialized.hpp:402-404.
    using ClusterLayoutSfb_VMNK_QK = decltype(
        tiled_divide(make_layout(ClusterShape{}), make_tile(typename TiledMMA_SF_QK::AtomThrID{})));
    using ClusterLayoutSfb_VMNK_PV = decltype(
        tiled_divide(make_layout(ClusterShape{}), make_tile(typename TiledMMA_SF_PV::AtomThrID{})));

    // SFQ = SFA for QK MMA (Q is the A operand).
    // SmemLayoutSFQ is the atom shape (no PIPE) — pass directly.
    using TMA_SFQ = decltype(make_tma_atom_A_sm100<uint16_t>(
        GmemTiledCopySF{},
        make_tensor(static_cast<ElementSF const*>(nullptr), LayoutSF{}),
        SmemLayoutSFQ{},
        TileShape_MNK{},
        TiledMmaQK{},
        ClusterLayout_VMNK_QK{}));

    // SFK = SFB for QK MMA (K is the B operand).
    // SmemLayoutSFK has a PIPE dimension — slice to atom for TMA construction.
    // SFB TMA uses TileShape_SF_QK + TiledMMA_SF_QK (NOT TileShape_MNK +
    // TiledMmaQK). Borrowed from:
    //   sm100_blockscaled_mma_warpspecialized.hpp:433-440 (TMA_SFB definition).
    using TMA_SFKV = decltype(make_tma_atom_B_sm100<uint16_t>(
        GmemTiledCopySF{},
        make_tensor(static_cast<ElementSF const*>(nullptr), LayoutSF{}),
        SmemLayoutSFK{}(_,_,_,cute::Int<0>{}),
        TileShape_SF_QK{},
        TiledMMA_SF_QK{},
        ClusterLayoutSfb_VMNK_QK{}));

    // SFV = SFB for PV MMA (V is the B operand).
    // SFB TMA uses TileShape_SF_PV + TiledMMA_SF_PV (NOT TileShape_MNK_PV +
    // TiledMmaPV). Borrowed from:
    //   sm100_blockscaled_mma_warpspecialized.hpp:433-440 (TMA_SFB definition).
    using TMA_SFVt = decltype(make_tma_atom_B_sm100<uint16_t>(
        GmemTiledCopySF{},
        make_tensor(static_cast<ElementSF const*>(nullptr), LayoutSF{}),
        SmemLayoutSFVt{}(_,_,_,cute::Int<0>{}),
        TileShape_SF_PV{},
        TiledMMA_SF_PV{},
        ClusterLayoutSfb_VMNK_PV{}));

    // SMEM copy atoms
    using SmemCopyAtomQ = typename Ktraits::SmemCopyAtomQ;
    using SmemCopyAtomKV = typename Ktraits::SmemCopyAtomKV;
    using SmemCopyAtomSF = typename Ktraits::SmemCopyAtomSF;
    using SmemCopyAtomDS = typename Ktraits::SmemCopyAtomDS;

    // NumMmaThreads: for SM100 1SM MXF4, the TiledMma has 1 warp (32 threads)
    static constexpr int NumMmaThreads = size(TiledMmaQK{});

    // TMA transaction bytes — the armed expect-tx MUST equal the bytes the TMA
    // copy actually delivers. The producer copies the full per-stage tile via
    // group_modes<0,3>(sX) (modes 0,1,2 = atom + M/N_MMAs + K_MMAs), leaving
    // PIPE (mode 3) as the staging "rest". So expect-tx = cosize(take<0,3>(..)):
    // drop ONLY the PIPE mode. This exactly mirrors the reference blockscaled
    // GEMM (sm100_blockscaled_mma_warpspecialized.hpp:291-296:
    //   cosize(take<0,3>(SmemLayoutA/B/SFA/SFB))).
    //
    // BUG HISTORY: K/V previously used size(take<0,2>(..)) which drops BOTH
    // K_MMAs (mode 2) and PIPE (mode 3). For kHeadDim=128 (atom K=64) that is
    // K_MMAs=2, so it armed HALF the real byte count. The TMA then delivered
    // the full tile → the mbarrier pending-tx underflowed → phase corruption →
    // every consumer hung forever at consumer_wait(pipeline_k). Q happened to
    // be correct only because SmemLayoutQ has PIPE=1 (size==cosize(take<0,3>)).
    //
    // DS (delta_s) is NOT loaded on pipeline_k: Step 5 (delta_s add) was removed
    // (see mma() Step 5 comment), so sDS/SmemLayoutDS are unused and no DS term
    // appears here — pipeline_k carries only K + SFK.
    static constexpr uint32_t TmaTransactionBytesQ = static_cast<uint32_t>(
        cutlass::bits_to_bytes(cosize(take<0,3>(SmemLayoutSFQ{})) * cute::sizeof_bits_v<ElementSF>) +
        cutlass::bits_to_bytes(cosize(take<0,3>(SmemLayoutQ{})) * cute::sizeof_bits_v<Element>));

    static constexpr uint32_t TmaTransactionBytesK = static_cast<uint32_t>(
        cutlass::bits_to_bytes(cosize(take<0,3>(SmemLayoutSFK{})) * cute::sizeof_bits_v<ElementSF>) +
        cutlass::bits_to_bytes(cosize(take<0,3>(SmemLayoutK{})) * cute::sizeof_bits_v<Element>) +
        cutlass::bits_to_bytes(cosize(take<0,2>(SmemLayoutDS{})) * cute::sizeof_bits_v<float>));

    static constexpr uint32_t TmaTransactionBytesV = static_cast<uint32_t>(
        cutlass::bits_to_bytes(cosize(take<0,3>(SmemLayoutSFVt{})) * cute::sizeof_bits_v<ElementSF>) +
        cutlass::bits_to_bytes(cosize(take<0,3>(SmemLayoutVt{})) * cute::sizeof_bits_v<Element>));

    // ------------------------------------------------------------------
    // Host-side kernel arguments — borrowed from SM120 mainloop_tma_ws.h
    // ------------------------------------------------------------------
    struct Arguments {
        Element const* ptr_Q;
        ShapeQKV const shape_Q;
        StrideQKV const stride_Q;
        Element const* ptr_K;
        ShapeQKV const shape_K;
        StrideQKV const stride_K;
        ShapeQKV const unpadded_shape_K;
        Element const* ptr_Vt;
        ShapeQKV const shape_Vt;
        StrideQKV const stride_Vt;
        ElementSF const* ptr_SFQ{nullptr};
        ShapeSF const shape_SFQ{};
        ElementSF const* ptr_SFK{nullptr};
        ShapeSF const shape_SFK{};
        ElementSF const* ptr_SFVt{nullptr};
        ShapeSF const shape_SFVt{};
        float const* ptr_ds;
        ShapeQKV const shape_ds;
        StrideQKV const stride_ds;
        float const softmax_scale_log2;
        int h_h_k_ratio;  // GQA: Q heads per KV head (1 for MHA)
        // Attention sink: per-Q-head scalar [H_q] (float), in scaled-score
        // (natural-e) domain. Folded into the softmax denominator at the
        // epilogue call site as a virtual sink key (score=attn_sink, V=0).
        // nullptr / has_sink=false disables.
        float const* ptr_attn_sink{nullptr};
        bool has_sink{false};
        // Sparse gather mask: optional int8 bool [B, seqlen_k] (1 = valid,
        // 0 = ignore). When non-null, the d=512 Phase A path forces score=-inf
        // for invalid positions to handle topk_idxs padding (-1) in CSA.
        int8_t const* ptr_topk_mask{nullptr};
        int64_t topk_mask_row_stride{0};
    };

    // Device-side kernel params — borrowed from SM120 mainloop_tma_ws.h
    struct Params {
        ShapeQKV const shape_Q;
        LayoutSF const layout_SFQ;
        ShapeQKV const shape_K;
        ShapeQKV const unpadded_shape_K;
        LayoutSF const layout_SFK;
        ShapeQKV const shape_Vt;
        LayoutSF const layout_SFVt;
        LayoutDS const layout_DS;
        TMA_Q tma_load_Q;
        TMA_SFQ tma_load_SFQ;
        TMA_KV tma_load_K;
        TMA_SFKV tma_load_SFK;
        TMA_Vt tma_load_Vt;
        TMA_SFVt tma_load_SFVt;
        TMA_DS tma_load_DS;
        float const softmax_scale_log2;
        // GQA: Q heads per KV head. load() maps Q-head index bidh -> KV-head
        // index bidh_kv = bidh / h_h_k_ratio for K/V/SF_K/SF_Vt indexing.
        // delta_s stays indexed by bidh (organized per Q head).
        int h_h_k_ratio;
        // Attention sink (see Arguments). Read by the kernel epilogue call
        // site (kernel_sm100.h) to correct the softmax denominator.
        float const* ptr_attn_sink = nullptr;
        bool has_sink = false;
        // Sparse gather mask (see Arguments). Read by d=512 Phase A to mask
        // invalid gathered positions to -inf.
        int8_t const* ptr_topk_mask = nullptr;
        int64_t topk_mask_row_stride = 0;
        // DUCC debug trace: GMEM scratch for per-warp progress markers (hang
        // diagnosis). nullptr disables. Written under blockIdx==(0,0,0) only.
        int * dbg_ptr = nullptr;
    };

    // ------------------------------------------------------------------
    // to_underlying_arguments — borrowed from SM120 mainloop_tma_ws.h
    // (identical TMA setup, just different pipeline type at kernel level)
    //
    // SM100 difference: Q/K/V TMA uses make_tma_atom_A/B_sm100 (NOT
    // make_tma_copy) because the SMEM layouts are in tile_to_mma_shape form.
    // The gmem pointer is recast to ElementQMma (float_e2m1_unpacksmem_t)
    // which tells the TMA hardware to unpack 4-bit gmem → 8-bit SMEM.
    // Borrowed from: sm100_blockscaled_mma_warpspecialized.hpp:511-538.
    // ------------------------------------------------------------------
    static Params
    to_underlying_arguments(Arguments const& args) {
        auto ptr_Q = recast_ptr<ElementQMma>(args.ptr_Q);
        Tensor mQ = make_tensor(make_gmem_ptr(ptr_Q), args.shape_Q, args.stride_Q);
        TMA_Q tma_load_Q = make_tma_atom_A_sm100<ElementQMma>(
            GmemTiledCopy{}, mQ, SmemLayoutQ{}(_,_,_,cute::Int<0>{}),
            TileShape_MNK{}, TiledMmaQK{}, ClusterLayout_VMNK_QK{});

        auto ptr_K = recast_ptr<ElementQMma>(args.ptr_K);
        Tensor mK = make_tensor(make_gmem_ptr(ptr_K), args.shape_K, args.stride_K);
        TMA_KV tma_load_K = make_tma_atom_B_sm100<ElementQMma>(
            GmemTiledCopy{}, mK, SmemLayoutK{}(_,_,_,cute::Int<0>{}),
            TileShape_MNK{}, TiledMmaQK{}, ClusterLayout_VMNK_QK{});

        auto ptr_Vt = recast_ptr<ElementQMma>(args.ptr_Vt);
        Tensor mVt = make_tensor(make_gmem_ptr(ptr_Vt), args.shape_Vt, args.stride_Vt);
        TMA_Vt tma_load_Vt = make_tma_atom_B_sm100<ElementQMma>(
            GmemTiledCopy{}, mVt, SmemLayoutVt{}(_,_,_,cute::Int<0>{}),
            TileShape_MNK_PV{}, TiledMmaPV{}, ClusterLayout_VMNK_PV{});

        auto [Seqlen_Q, Seqlen_K, HeadNum, Batch] = args.shape_ds;
        LayoutDS layout_ds = tile_to_shape(typename Ktraits::SmemLayoutAtomDS{},
            make_shape(Seqlen_Q, Seqlen_K, HeadNum, Batch), Step<_2,_1,_3,_4>{});
        Tensor mDS = make_tensor(make_gmem_ptr(args.ptr_ds), layout_ds);
        TMA_DS tma_load_ds = make_tma_copy(
            GmemTiledCopy{}, mDS, SmemLayoutDS{}(_, _, _0{}),
            make_shape(shape<0>(TileShape_MNK{}), shape<1>(TileShape_MNK{})), _1{});

        // SF gmem layouts — 3D (M, K, L) where L = Head * Batch.
        // Borrowed from: sm100_blockscaled_mma_warpspecialized.hpp:543-567
        //   (Sm1xxBlockScaledConfig::tile_atom_to_shape_SFA/SFB pattern).
        // Uses make_tma_atom_A/B_sm100 (MMA-aware TMA construction) because
        // the Sm1xxBlockScaledConfig SMEM atom layout is too complex for
        // plain make_tma_copy.
        //
        // args.shape_SFQ is 3D (M=Seqlen_Q, K=HeadDim, L=Head*Batch).
        // args.shape_SFK is 3D (N=Seqlen_K, K=HeadDim, L=Head_K*Batch).
        // args.shape_SFVt is 3D (N=HeadDim, K=Seqlen_K, L=Head_K*Batch).
        LayoutSF layout_sfq = tile_to_shape(SfAtom{}, args.shape_SFQ, Step<_2,_1,_3>{});
        Tensor mSFQ = make_tensor(make_gmem_ptr(args.ptr_SFQ), layout_sfq);
        TMA_SFQ tma_load_sfq = make_tma_atom_A_sm100<uint16_t>(
            GmemTiledCopySF{}, mSFQ, SmemLayoutSFQ{},
            TileShape_MNK{}, TiledMmaQK{}, ClusterLayout_VMNK_QK{});

        LayoutSF layout_sfk = tile_to_shape(SfAtom{}, args.shape_SFK, Step<_2,_1,_3>{});
        Tensor mSFK = make_tensor(make_gmem_ptr(args.ptr_SFK), layout_sfk);
        TMA_SFKV tma_load_sfk = make_tma_atom_B_sm100<uint16_t>(
            GmemTiledCopySF{}, mSFK, SmemLayoutSFK{}(_,_,_,cute::Int<0>{}),
            TileShape_SF_QK{}, TiledMMA_SF_QK{}, ClusterLayoutSfb_VMNK_QK{});

        LayoutSF layout_sfvt = tile_to_shape(SfAtom{}, args.shape_SFVt, Step<_2,_1,_3>{});
        Tensor mSFVt = make_tensor(make_gmem_ptr(args.ptr_SFVt), layout_sfvt);
        TMA_SFVt tma_load_sfvt = make_tma_atom_B_sm100<uint16_t>(
            GmemTiledCopySF{}, mSFVt, SmemLayoutSFVt{}(_,_,_,cute::Int<0>{}),
            TileShape_SF_PV{}, TiledMMA_SF_PV{}, ClusterLayoutSfb_VMNK_PV{});

        return {args.shape_Q, layout_sfq,
                args.shape_K, args.unpadded_shape_K, layout_sfk,
                args.shape_Vt, layout_sfvt,
                layout_ds,
                tma_load_Q, tma_load_sfq,
                tma_load_K, tma_load_sfk,
                tma_load_Vt, tma_load_sfvt,
                tma_load_ds,
                args.softmax_scale_log2,
                args.h_h_k_ratio,
                args.ptr_attn_sink,
                args.has_sink,
                args.ptr_topk_mask,
                args.topk_mask_row_stride};
    }

    CUTLASS_DEVICE
    static void prefetch_tma_descriptors(Params const& mainloop_params) {
        cute::prefetch_tma_descriptor(mainloop_params.tma_load_Q.get_tma_descriptor());
        cute::prefetch_tma_descriptor(mainloop_params.tma_load_K.get_tma_descriptor());
        cute::prefetch_tma_descriptor(mainloop_params.tma_load_Vt.get_tma_descriptor());
        cute::prefetch_tma_descriptor(mainloop_params.tma_load_SFQ.get_tma_descriptor());
        cute::prefetch_tma_descriptor(mainloop_params.tma_load_SFK.get_tma_descriptor());
        cute::prefetch_tma_descriptor(mainloop_params.tma_load_SFVt.get_tma_descriptor());
        cute::prefetch_tma_descriptor(mainloop_params.tma_load_DS.get_tma_descriptor());
    }

    // ------------------------------------------------------------------
    // get_n_block_max — borrowed from SM120 mainloop_tma_ws.h
    // ------------------------------------------------------------------
    CUTLASS_DEVICE
    int get_n_block_max(Params const& mainloop_params, int m_block) {
        int const seqlen_q = get<0>(mainloop_params.shape_Q);
        int const seqlen_k = get<0>(mainloop_params.shape_K);
        constexpr int kBM = Ktraits::kBlockM;
        constexpr int kBN = Ktraits::kBlockN;
        int n_block_max = cute::ceil_div(seqlen_k, kBN);
        if constexpr (Is_causal) {
            n_block_max = std::min(n_block_max,
                cute::ceil_div((m_block + 1) * kBM + seqlen_k - seqlen_q, kBN));
        }
        return n_block_max;
    }

    // ------------------------------------------------------------------
    // SF partition helpers — borrowed from SM120 mainloop_tma_ws.h
    // (thrfrg_SFA, thrfrg_SFB, partition_fragment_SFA, etc.)
    // These are needed for the register-based SF layout used during
    // SMEM→register copies. On SM100, the MXF4 UMMA reads SF from TMEM
    // (not registers), so these are used only for the initial SMEM load
    // of SF data that will subsequently be UTCCP'd to TMEM.
    // ------------------------------------------------------------------
    template <class SFATensor, class Atom, class TiledThr, class TiledPerm>
    CUTE_HOST_DEVICE constexpr
    auto thrfrg_SFA(SFATensor&& sfatensor, TiledMMA<Atom, TiledThr, TiledPerm>& mma) {
        CUTE_STATIC_ASSERT_V(rank(sfatensor) >= Int<2>{});
        using AtomShape_MNK  = typename Atom::Shape_MNK;
        using AtomLayoutSFA_TV = typename Atom::Traits::SFALayout;
        auto permutation_mnk = TiledPerm{};
        auto thr_layout_vmnk = mma.get_thr_layout_vmnk();
        auto t_tile = make_tile(get<0>(permutation_mnk), get<2>(permutation_mnk));
        auto t_tensor = logical_divide(sfatensor, t_tile);
        auto a_tile = make_tile(make_layout(size<0>(AtomShape_MNK{})),
                                make_layout(size<2>(AtomShape_MNK{})));
        auto a_tensor = zipped_divide(t_tensor, a_tile);
        auto tv_tensor = a_tensor.compose(AtomLayoutSFA_TV{},_);
        auto thr_tile = make_tile(_,
                                  make_tile(make_layout(size<1>(thr_layout_vmnk)),
                                            make_layout(size<3>(thr_layout_vmnk))));
        auto thr_tensor = zipped_divide(tv_tensor, thr_tile);
        return thr_tensor;
    }

    template <class SFBTensor, class Atom, class TiledThr, class TiledPerm>
    CUTE_HOST_DEVICE constexpr
    auto thrfrg_SFB(SFBTensor&& sfbtensor, TiledMMA<Atom, TiledThr, TiledPerm>& mma) {
        CUTE_STATIC_ASSERT_V(rank(sfbtensor) >= Int<2>{});
        using AtomShape_MNK  = typename Atom::Shape_MNK;
        using AtomLayoutSFB_TV = typename Atom::Traits::SFBLayout;
        auto permutation_mnk = TiledPerm{};
        auto thr_layout_vmnk = mma.get_thr_layout_vmnk();
        auto t_tile = make_tile(get<1>(permutation_mnk), get<2>(permutation_mnk));
        auto t_tensor = logical_divide(sfbtensor, t_tile);
        auto a_tile = make_tile(make_layout(size<1>(AtomShape_MNK{})),
                                make_layout(size<2>(AtomShape_MNK{})));
        auto a_tensor = zipped_divide(t_tensor, a_tile);
        auto tv_tensor = a_tensor.compose(AtomLayoutSFB_TV{},_);
        auto thr_tile = make_tile(_,
                                  make_tile(make_layout(size<2>(thr_layout_vmnk)),
                                            make_layout(size<3>(thr_layout_vmnk))));
        auto thr_tensor = zipped_divide(tv_tensor, thr_tile);
        return thr_tensor;
    }

    template <class SFATensor, class ThrMma>
    CUTE_HOST_DEVICE constexpr
    auto partition_fragment_SFA(SFATensor&& sfatensor, ThrMma& thread_mma) {
        using ValTypeSF = typename ThrMma::Atom::Traits::ValTypeSF;
        auto thr_tensor = make_tensor(static_cast<SFATensor&&>(sfatensor).data(), thrfrg_SFA(sfatensor.layout(),thread_mma));
        auto thr_vmnk = thread_mma.thr_vmnk_;
        auto thr_vmk = make_coord(get<0>(thr_vmnk), make_coord(get<1>(thr_vmnk), get<3>(thr_vmnk)));
        auto partition_SFA =  thr_tensor(thr_vmk, make_coord(_, repeat<rank<1,1>(thr_tensor)>(_)));
        return make_fragment_like<ValTypeSF>(partition_SFA);
    }

    template <class SFBTensor, class ThrMma>
    CUTE_HOST_DEVICE constexpr
    auto partition_fragment_SFB(SFBTensor&& sfbtensor, ThrMma& thread_mma) {
        using ValTypeSF = typename ThrMma::Atom::Traits::ValTypeSF;
        auto thr_tensor = make_tensor(static_cast<SFBTensor&&>(sfbtensor).data(), thrfrg_SFB(sfbtensor.layout(),thread_mma));
        auto thr_vmnk = thread_mma.thr_vmnk_;
        auto thr_vnk = make_coord(get<0>(thr_vmnk), make_coord(get<2>(thr_vmnk), get<3>(thr_vmnk)));
        auto partition_SFB =  thr_tensor(thr_vnk, make_coord(_, repeat<rank<1,1>(thr_tensor)>(_)));
        return make_fragment_like<ValTypeSF>(partition_SFB);
    }

    template<class TiledMma>
    CUTE_HOST_DEVICE constexpr
    auto get_layoutSFA_TV(TiledMma& mma) {
        auto tile_shape_mnk = tile_shape(mma);
        auto ref_A = make_layout(make_shape(size<0>(tile_shape_mnk), size<2>(tile_shape_mnk)));
        auto thr_layout_vmnk = mma.get_thr_layout_vmnk();
        auto atile = make_tile(_,
                              make_tile(make_layout(make_shape (size<1>(thr_layout_vmnk), size<2>(thr_layout_vmnk)),
                                                    make_stride(               Int<1>{} ,                Int<0>{} )),
                                        _));
        auto thridx_2_thrid = right_inverse(thr_layout_vmnk);
        return thrfrg_SFA(ref_A, mma).compose(atile, _).compose(thridx_2_thrid, _);
    }

    template<class TiledMma>
    CUTE_HOST_DEVICE constexpr
    auto get_layoutSFB_TV(TiledMma& mma) {
        auto tile_shape_mnk = tile_shape(mma);
        auto ref_B = make_layout(make_shape(size<1>(tile_shape_mnk), size<2>(tile_shape_mnk)));
        auto thr_layout_vmnk = mma.get_thr_layout_vmnk();
        auto btile = make_tile(_,
                              make_tile(make_layout(make_shape (size<1>(thr_layout_vmnk), size<2>(thr_layout_vmnk)),
                                                    make_stride(               Int<0>{} ,                Int<1>{} )),
                                        _));
        auto thridx_2_thrid = right_inverse(thr_layout_vmnk);
        return thrfrg_SFB(ref_B, mma).compose(btile, _).compose(thridx_2_thrid, _);
    }

    // ==================================================================
    // PRODUCER: TMA load
    // Borrowed from: SM120 mainloop_tma_ws.h::load()
    // Adapted for PipelineTmaUmmaAsync (SM100 pipeline type).
    // The TMA load logic is architecturally identical between SM120 and
    // SM100 — TMA is the same instruction. The only difference is the
    // pipeline barrier type used for producer/consumer synchronization.
    // ==================================================================
    template <typename SchedulerParams, typename SharedStorage, typename WorkTileInfo>
    CUTLASS_DEVICE void
    load(Params const& mainloop_params,
         SchedulerParams const& scheduler_params,
         MainloopPipelineQ pipeline_q,
         MainloopPipeline pipeline_k,
         MainloopPipeline pipeline_v,
         PipelineStateQ& smem_pipe_write_q,
         PipelineState& smem_pipe_write_k,
         PipelineState& smem_pipe_write_v,
         SharedStorage &shared_storage,
         WorkTileInfo work_tile_info,
         int& work_idx,
         int& tile_count_semaphore
         ) {

        auto [m_block, bidh, bidb] = work_tile_info.get_block_coord(scheduler_params);
        // GQA: map Q-head index bidh -> KV-head index bidh_kv for K/V/SF_K/SF_Vt.
        // Q (gQ/gSFQ) and delta_s stay indexed by bidh: Q has H_q heads, and
        // delta_s is organized per Q head (each has its own q_mean).
        int bidh_kv = bidh / mainloop_params.h_h_k_ratio;
        int n_block_max = get_n_block_max(mainloop_params, m_block);

        Tensor sQ = make_tensor(make_smem_ptr(shared_storage.smem_q.begin()), SmemLayoutQ{});
        Tensor sK = make_tensor(make_smem_ptr(shared_storage.smem_k.begin()), SmemLayoutK{});
        Tensor sVt = make_tensor(make_smem_ptr(shared_storage.smem_v.begin()), SmemLayoutVt{});
        Tensor sSFQ = make_tensor(make_smem_ptr(shared_storage.smem_SFQ.begin()), SmemLayoutSFQ{});
        Tensor sSFK = make_tensor(make_smem_ptr(shared_storage.smem_SFK.begin()), SmemLayoutSFK{});
        Tensor sSFVt = make_tensor(make_smem_ptr(shared_storage.smem_SFV.begin()), SmemLayoutSFVt{});
        Tensor sDS = make_tensor(make_smem_ptr(shared_storage.smem_ds.begin()), SmemLayoutDS{});

        Tensor mQ = mainloop_params.tma_load_Q.get_tma_tensor(mainloop_params.shape_Q);
        Tensor mK = mainloop_params.tma_load_K.get_tma_tensor(mainloop_params.shape_K);
        Tensor mVt = mainloop_params.tma_load_Vt.get_tma_tensor(mainloop_params.shape_Vt);
        Tensor mDS = mainloop_params.tma_load_DS.get_tma_tensor(shape(mainloop_params.layout_DS));

        // SF gmem tensors — 3D (M, K, L) where L = Head * Batch.
        // Borrowed from: sm100_blockscaled_mma_warpspecialized.hpp:718
        //   (observed_tma_load_sfa_->get_tma_tensor(shape(layout_SFA_))).
        // The SF TMA is a Copy_Atom (from make_tma_atom_A/B_sm100), which has
        // get_tma_tensor but NOT get_slice/partition_S/partition_D. We use
        // tma_partition() instead — see below.
        Tensor mSFQ  = mainloop_params.tma_load_SFQ.get_tma_tensor(shape(mainloop_params.layout_SFQ));
        Tensor mSFK  = mainloop_params.tma_load_SFK.get_tma_tensor(shape(mainloop_params.layout_SFK));
        Tensor mSFVt = mainloop_params.tma_load_SFVt.get_tma_tensor(shape(mainloop_params.layout_SFVt));

        Tensor gQ = local_tile(mQ(_, _, bidh, bidb), select<0, 2>(TileShape_MNK{}), make_coord(m_block, _0{}));
        Tensor gK = local_tile(mK(_, _, bidh_kv, bidb), select<1, 2>(TileShape_MNK{}), make_coord(_, _0{}));
        Tensor gVt = local_tile(mVt(_, _, bidh_kv, bidb),
            make_shape(Int<Ktraits::kPVChunkN>{}, Int<kBlockN>{}), make_coord(_0{}, _));
        Tensor gDS = [&] {
            if constexpr (BlockMean) {
                return local_tile(mDS(_, _, bidh, bidb), select<0, 1>(TileShape_MNK{}), make_coord(m_block, _));
            } else {
                return local_tile(mDS(_, _, bidh, bidb), select<0, 1>(TileShape_MNK{}), make_coord(_0{}, _));
            }
        }();

        // SF gmem tile selection — select L slice (bidhb) then tile for m_block/n_block.
        // L = Head * Batch, linearized as bidhb = bidh * batch + bidb.
        // TODO(sm100): the L linearization order must match the quantization
        // kernel's gmem SF layout. Currently bidh-outer, bidb-inner.
        int batch_count_q  = get<3>(mainloop_params.shape_Q);
        int batch_count_k  = get<3>(mainloop_params.shape_K);
        int bidhb_q  = bidh * batch_count_q  + bidb;
        int bidhb_kv = bidh_kv * batch_count_k  + bidb;
        // SFQ: SFA for QK MMA (A operand). Tile (M=kBlockM, K=kHeadDim).
        // SFA uses regular TileShape_MNK (NOT TileShape_SF).
        Tensor gSFQ = local_tile(mSFQ(_, _, bidhb_q), select<0, 2>(TileShape_MNK{}), make_coord(m_block, _0{}));
        // SFK: SFB for QK MMA (B operand). Tile (N=CTA_N_SF_QK, K=kHeadDim).
        // SFB uses TileShape_SF_QK (N rounded up to 128). Borrowed from:
        //   sm100_blockscaled_mma_warpspecialized.hpp:744
        //   local_tile(mSFB_nkl, TileShape_SF{}, ..., Step<X,_1,_1>{}).
        Tensor gSFK = local_tile(mSFK(_, _, bidhb_kv), select<1, 2>(TileShape_SF_QK{}), make_coord(_, _0{}));
        // SFVt: SFB for PV MMA (B operand). Tile (N=CTA_N_SF_PV, K=kBlockN).
        // SFB uses TileShape_SF_PV (N rounded up to 128).
        Tensor gSFVt = local_tile(mSFVt(_, _, bidhb_kv),
            select<1, 2>(TileShape_SF_PV{}), make_coord(_0{}, _));

        // Q/K/V/DS TMA partitions.
        //
        // Q/K/V: make_tma_atom_A/B_sm100 returns a Copy_Atom (NOT a
        // TiledCopy), so we use tma_partition() instead of
        // get_slice/partition_S/partition_D. Borrowed from:
        //   sm100_blockscaled_mma_warpspecialized.hpp:746-788.
        // Pattern: partition_A/B via ThrMMA → group_modes<0,3> → tma_partition.
        // group_modes<0,3> groups (MMA, MMA_M, MMA_K) into the TMA tile,
        // leaving PIPE (for SMEM) / tile-iter (for GMEM) as "Rest" modes.
        //
        // DS: NOT an MMA operand, so it uses make_tma_copy → get_slice.
        // Borrowed from SM120 mainloop_tma_ws.h.
        auto cta_mma_qk    = TiledMmaQK{}.get_slice(0);
        auto cta_mma_pv    = TiledMmaPV{}.get_slice(0);
        Tensor tCgQ  = cta_mma_qk.partition_A(gQ);
        Tensor tCgK  = cta_mma_qk.partition_B(gK);
        Tensor tCgVt = cta_mma_pv.partition_B(gVt);
        auto [tQgQ, tQsQ] = tma_partition(mainloop_params.tma_load_Q,
            group_modes<0, 3>(sQ), group_modes<0, 3>(tCgQ));
        auto [tKgK, tKsK] = tma_partition(mainloop_params.tma_load_K,
            group_modes<0, 3>(sK), group_modes<0, 3>(tCgK));
        auto [tVgVt, tVsVt] = tma_partition(mainloop_params.tma_load_Vt,
            group_modes<0, 3>(sVt), group_modes<0, 3>(tCgVt));

        auto block_tma_ds = mainloop_params.tma_load_DS.get_slice(_0{});
        Tensor tDSgDS = group_modes<0, 3>(block_tma_ds.partition_S(gDS));
        Tensor tDSsDS = group_modes<0, 3>(block_tma_ds.partition_D(sDS));

        // SF TMA partitions — same Copy_Atom + tma_partition pattern as Q/K/V.
        // SFA (A-operand SF) uses regular TiledMma; SFB (B-operand SF) uses
        // TiledMMA_SF. Borrowed from:
        //   sm100_blockscaled_mma_warpspecialized.hpp:747,755
        //   (cta_mma for SFA, cta_mma_sfb for SFB).
        auto cta_mma_sf_qk = TiledMMA_SF_QK{}.get_slice(0);
        auto cta_mma_sf_pv = TiledMMA_SF_PV{}.get_slice(0);
        Tensor tCgSFQ  = cta_mma_qk.partition_A(gSFQ);       // SFA: regular TiledMma
        Tensor tCgSFK  = cta_mma_sf_qk.partition_B(gSFK);    // SFB: TiledMMA_SF
        Tensor tCgSFVt = cta_mma_sf_pv.partition_B(gSFVt);   // SFB: TiledMMA_SF

        auto [tQgSFQ, tQsSFQ] = tma_partition(mainloop_params.tma_load_SFQ,
            group_modes<0, 3>(sSFQ), group_modes<0, 3>(tCgSFQ));
        auto [tKgSFK, tKsSFK] = tma_partition(mainloop_params.tma_load_SFK,
            group_modes<0, 3>(sSFK), group_modes<0, 3>(tCgSFK));
        auto [tVgSFVt, tVsSFVt] = tma_partition(mainloop_params.tma_load_SFVt,
            group_modes<0, 3>(sSFVt), group_modes<0, 3>(tCgSFVt));

        int n_block = n_block_max - 1;
        int lane_predicate = cute::elect_one_sync();
        // DUCC trace helper (producer mainloop warp, lane 0, block 0 only).
        auto tprod = [&](int slot, int val) {
            if (mainloop_params.dbg_ptr != nullptr && blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0) {
                mainloop_params.dbg_ptr[slot] = val;
            }
        };
        tprod(0, 1);  // entered load()

        // d=512 single-softmax producer: decoupled Phase A (Q + K/SFK/DS loads)
        // then Phase B (V/SFV loads per d_chunk × n_step). V SMEM holds only
        // kPVChunkN=128 head_dim cols, so gmem V (head_dim=512) is tiled into
        // kNumPVChunks=4 chunks. The consumer (mma() Phase A/B) drains K then
        // V in the same order via pipeline_k / pipeline_v. d=128 takes the
        // original interleaved K+V path below.
        if constexpr (kHeadDim == 512) {
            if (lane_predicate) {
                // Phase A: Q + SFQ (once).
                pipeline_q.producer_acquire(smem_pipe_write_q);
                copy(mainloop_params.tma_load_Q.with(*pipeline_q.producer_get_barrier(smem_pipe_write_q), 0),
                    tQgQ, tQsQ(_, smem_pipe_write_q.index()));
                copy(mainloop_params.tma_load_SFQ.with(*pipeline_q.producer_get_barrier(smem_pipe_write_q), 0),
                    tQgSFQ, tQsSFQ);
                ++smem_pipe_write_q;
                // Phase A: K + SFK + DS per n_step (high→low n_block, matching
                // the consumer's n_block = n_block_count-1-n_step iteration).
                #pragma unroll 1
                for (int n_step = 0; n_step < n_block_max; ++n_step) {
                    int nb = n_block_max - 1 - n_step;
                    pipeline_k.producer_acquire(smem_pipe_write_k);
                    copy(mainloop_params.tma_load_K.with(*pipeline_k.producer_get_barrier(smem_pipe_write_k), 0),
                        tKgK(_, nb), tKsK(_, smem_pipe_write_k.index()));
                    copy(mainloop_params.tma_load_SFK.with(*pipeline_k.producer_get_barrier(smem_pipe_write_k), 0),
                        tKgSFK(_, nb), tKsSFK(_, smem_pipe_write_k.index()));
                    copy(mainloop_params.tma_load_DS.with(*pipeline_k.producer_get_barrier(smem_pipe_write_k), 0),
                        tDSgDS(_, nb), tDSsDS(_, smem_pipe_write_k.index()));
                    ++smem_pipe_write_k;
                }
                // Phase B: V + SFV per d_chunk × n_step. The V gmem tile
                // origin shifts by d_chunk*kPVChunkN in head_dim; SFV's N
                // (head_dim) mode shifts by d_chunk*CTA_N_SF_PV.
                #pragma unroll 1
                for (int d_chunk = 0; d_chunk < Ktraits::kNumPVChunks; ++d_chunk) {
                    Tensor gVt_c = local_tile(mVt(_, _, bidh_kv, bidb),
                        make_shape(Int<Ktraits::kPVChunkN>{}, Int<kBlockN>{}),
                        make_coord(d_chunk, _));
                    Tensor gSFVt_c = local_tile(mSFVt(_, _, bidhb_kv),
                        select<1, 2>(TileShape_SF_PV{}), make_coord(d_chunk, _));
                    Tensor tCgVt_c  = cta_mma_pv.partition_B(gVt_c);
                    Tensor tCgSFVt_c = cta_mma_sf_pv.partition_B(gSFVt_c);
                    auto [tVgVt_c,  tVsVt_c]  = tma_partition(mainloop_params.tma_load_Vt,
                        group_modes<0, 3>(sVt),  group_modes<0, 3>(tCgVt_c));
                    auto [tVgSFVt_c, tVsSFVt_c] = tma_partition(mainloop_params.tma_load_SFVt,
                        group_modes<0, 3>(sSFVt), group_modes<0, 3>(tCgSFVt_c));
                    #pragma unroll 1
                    for (int n_step = 0; n_step < n_block_max; ++n_step) {
                        int nb = n_block_max - 1 - n_step;
                        pipeline_v.producer_acquire(smem_pipe_write_v);
                        copy(mainloop_params.tma_load_Vt.with(*pipeline_v.producer_get_barrier(smem_pipe_write_v), 0),
                            tVgVt_c(_, nb), tVsVt_c(_, smem_pipe_write_v.index()));
                        copy(mainloop_params.tma_load_SFVt.with(*pipeline_v.producer_get_barrier(smem_pipe_write_v), 0),
                            tVgSFVt_c(_, nb), tVsSFVt_c(_, smem_pipe_write_v.index()));
                        ++smem_pipe_write_v;
                    }
                }
            }
            tprod(4, 1);  // producer finished all loads (Phase A + B)
            ++work_idx;
            return;
        }

        if (lane_predicate) {
            // Load Q + SFQ (once per m_block)
            // SFQ: no PIPE stage (loaded once), no n_block indexing — just copy whole.
            // Q: SMEM has PIPE=1 mode (from tile_to_mma_shape); index it by the
            // current write stage so src/dst ranks match (both rank-1 TMA tile).
            // Borrowed from blockscaled GEMM copy pattern:
            //   sm100_blockscaled_mma_warpspecialized.hpp tAgA(_,k)/tAsA(_,stage).
            pipeline_q.producer_acquire(smem_pipe_write_q);
            copy(mainloop_params.tma_load_Q.with(*pipeline_q.producer_get_barrier(smem_pipe_write_q), 0),
                tQgQ, tQsQ(_, smem_pipe_write_q.index()));
            copy(mainloop_params.tma_load_SFQ.with(*pipeline_q.producer_get_barrier(smem_pipe_write_q), 0), tQgSFQ, tQsSFQ);
            ++smem_pipe_write_q;
            tprod(1, 1);  // Q+SFQ TMA issued

            // Load K + SFK + delta_s for first N-tile
            // SFK: tKgSFK(_, n_block) selects N-tile, tKsSFK(_, stage) selects PIPE stage.
            // Borrowed from: sm100_blockscaled_mma_warpspecialized.hpp:917-918.
            pipeline_k.producer_acquire(smem_pipe_write_k);
            copy(mainloop_params.tma_load_K.with(*pipeline_k.producer_get_barrier(smem_pipe_write_k), 0),
                tKgK(_, n_block), tKsK(_, smem_pipe_write_k.index()));
            copy(mainloop_params.tma_load_SFK.with(*pipeline_k.producer_get_barrier(smem_pipe_write_k), 0),
                tKgSFK(_, n_block), tKsSFK(_, smem_pipe_write_k.index()));
            copy(mainloop_params.tma_load_DS.with(*pipeline_k.producer_get_barrier(smem_pipe_write_k), 0),
                tDSgDS(_, n_block), tDSsDS(_, smem_pipe_write_k.index()));
            ++smem_pipe_write_k;
            tprod(2, 1);  // K[0]+SFK TMA issued

            // Load V + SFV for first N-tile
            // SFVt: tVgSFVt(_, n_block) selects K-tile, tVsSFVt(_, stage) selects PIPE stage.
            pipeline_v.producer_acquire(smem_pipe_write_v);
            copy(mainloop_params.tma_load_Vt.with(*pipeline_v.producer_get_barrier(smem_pipe_write_v), 0),
                tVgVt(_, n_block), tVsVt(_, smem_pipe_write_v.index()));
            copy(mainloop_params.tma_load_SFVt.with(*pipeline_v.producer_get_barrier(smem_pipe_write_v), 0),
                tVgSFVt(_, n_block), tVsSFVt(_, smem_pipe_write_v.index()));
            ++smem_pipe_write_v;
            tprod(3, 1);  // V[0]+SFVt TMA issued
        }

        n_block--;
        if (lane_predicate) {
            #pragma unroll 2
            for (; n_block >= 0; --n_block) {
                pipeline_k.producer_acquire(smem_pipe_write_k);
                copy(mainloop_params.tma_load_K.with(*pipeline_k.producer_get_barrier(smem_pipe_write_k), 0),
                    tKgK(_, n_block), tKsK(_, smem_pipe_write_k.index()));
                copy(mainloop_params.tma_load_SFK.with(*pipeline_k.producer_get_barrier(smem_pipe_write_k), 0),
                    tKgSFK(_, n_block), tKsSFK(_, smem_pipe_write_k.index()));
                copy(mainloop_params.tma_load_DS.with(*pipeline_k.producer_get_barrier(smem_pipe_write_k), 0),
                    tDSgDS(_, n_block), tDSsDS(_, smem_pipe_write_k.index()));
                ++smem_pipe_write_k;
                pipeline_v.producer_acquire(smem_pipe_write_v);
                copy(mainloop_params.tma_load_Vt.with(*pipeline_v.producer_get_barrier(smem_pipe_write_v), 0),
                    tVgVt(_, n_block), tVsVt(_, smem_pipe_write_v.index()));
                copy(mainloop_params.tma_load_SFVt.with(*pipeline_v.producer_get_barrier(smem_pipe_write_v), 0),
                    tVgSFVt(_, n_block), tVsSFVt(_, smem_pipe_write_v.index()));
                ++smem_pipe_write_v;
            }
        }
        tprod(4, 1);  // producer mainloop finished all loads
        ++work_idx;
    }

    // ------------------------------------------------------------------
    // load_tail — borrowed from SM120 mainloop_tma_ws.h::load_tail()
    // ------------------------------------------------------------------
    CUTLASS_DEVICE void
    load_tail(MainloopPipelineQ pipeline_q,
              MainloopPipeline pipeline_k,
              MainloopPipeline pipeline_v,
              PipelineStateQ& smem_pipe_write_q,
              PipelineState& smem_pipe_write_k,
              PipelineState& smem_pipe_write_v) {
        int lane_predicate = cute::elect_one_sync();
        if (lane_predicate) {
            pipeline_q.producer_tail(smem_pipe_write_q);
            pipeline_k.producer_tail(smem_pipe_write_k);
            pipeline_v.producer_tail(smem_pipe_write_v);
        }
    }

    // ==================================================================
    // CONSUMER: MMA + softmax + P quantization + O rescale
    //
    // This is the core new code for SM100. It combines:
    //   * UMMA QK gemm     — borrowed from blockscaled GEMM mainloop
    //   * TMEM load of S   — borrowed from example 77::softmax_step
    //   * delta_s add      — adapted from SM120::add_delta_s
    //   * Online softmax   — adapted from SM120 softmax_fused.h
    //   * P quantization   — adapted from SM120::quantize()
    //   * P write to SMEM  — NEW (SM120 keeps P in registers, SM100 needs SMEM)
    //   * UTCCP SF to TMEM — borrowed from blockscaled GEMM mainloop
    //   * O rescale        — borrowed from example 77::correction_rescale
    //   * UMMA PV gemm     — borrowed from blockscaled GEMM mainloop
    //
    // Warp structure within the consumer WG (4 warps = 128 threads):
    //   Warp 0 (MMA warp): issues UTCCP + UMMA (elect_one_sync)
    //   Warps 0-3: all participate in TMEM load/store for S/O read/write
    //
    // SYNCHRONIZATION MODEL (corrected — no wg_fence, which does not exist
    // in this CUTLASS version):
    //   * QK UMMA completion  → softmax reads S : via pipeline_s
    //     (PipelineUmmaAsync<1>, producer_commit=umma_arrive, consumer_wait)
    //   * PV UMMA completion  → O rescale reads O: via pipeline_o
    //   * TMEM load completion : fence_view_async_tmem_load  (tcgen05.wait::ld)
    //   * TMEM store/UTCCP done: fence_view_async_tmem_store (tcgen05.wait::st)
    //   * K/V SMEM reuse      : pipeline_k/v.consumer_release (umma_arrive on
    //     the TMA empty_barrier — signals UMMA is done consuming SMEM)
    // ==================================================================
    template <typename SharedStorage, typename SoftmaxFused, typename EpilogueBarrier>
    CUTLASS_DEVICE void
    mma(Params const& mainloop_params,
        MainloopPipelineQ pipeline_q,
        MainloopPipeline pipeline_k,
        MainloopPipeline pipeline_v,
        MainloopPipelineS pipeline_s,
        MainloopPipelineO pipeline_o,
        PipelineStateQ& smem_pipe_read_q,
        PipelineState& smem_pipe_read_k,
        PipelineState& smem_pipe_read_v,
        PipelineStateS& pipe_s_consumer_state,
        PipelineStateS& pipe_s_producer_state,
        PipelineStateO& pipe_o_consumer_state,
        PipelineStateO& pipe_o_producer_state,
        uint32_t& tmem_base_ptr,
        SoftmaxFused& softmax_fused,
        int n_block_count,
        int thread_idx,
        int work_idx,
        int m_block,
        int bidh,
        int bidb,
        EpilogueBarrier& barrier_o,
        SharedStorage& shared_storage
        ) {
        // DUCC-FIX: this kernel's consumer WG lives at global threadIdx.x
        // 128..255, but the 128-thread TMEM/MMA tile copy atoms expect local
        // thread id 0..127. The O-rescale helper already does this reduction
        // (threadIdx.x % 128); apply it consistently to all TMEM partition ops.
        const int local_tid = thread_idx % cutlass::NumThreadsPerWarpGroup;

        // SMEM tensor views
        Tensor sQ = make_tensor(make_smem_ptr(shared_storage.smem_q.begin()), SmemLayoutQ{});
        Tensor sK = make_tensor(make_smem_ptr(shared_storage.smem_k.begin()), SmemLayoutK{});
        Tensor sVt = make_tensor(make_smem_ptr(shared_storage.smem_v.begin()), SmemLayoutVt{});
        Tensor sDS = make_tensor(make_smem_ptr(shared_storage.smem_ds.begin()), SmemLayoutDS{});
        Tensor sSFQ = make_tensor(make_smem_ptr(shared_storage.smem_SFQ.begin()), SmemLayoutSFQ{});
        Tensor sSFK = make_tensor(make_smem_ptr(shared_storage.smem_SFK.begin()), SmemLayoutSFK{});
        Tensor sSFVt = make_tensor(make_smem_ptr(shared_storage.smem_SFV.begin()), SmemLayoutSFVt{});
        Tensor sP = make_tensor(make_smem_ptr(shared_storage.smem_p.begin()), SmemLayoutP{});
        Tensor sSFP = make_tensor(make_smem_ptr(shared_storage.smem_SFP.begin()), SmemLayoutSFP{});

        // MMA setup
        TiledMmaQK tiled_mma_qk;
        TiledMmaPV tiled_mma_pv;

        // --------------------------------------------------------------
        // TMEM accumulator tensors.
        // Borrowed from: example 77 mma() TMEM partitioning pattern
        //   (sm100_fmha_fwd_mainloop_tma_warpspecialized.hpp:293-312).
        // S = QK accumulator: (128, kBlockN) float in TMEM at S_BASE.
        // O = PV accumulator: (128, kPVChunkN) float in TMEM at O_BASE.
        // For d=128 kPVChunkN==kHeadDim==128, so this is byte-identical to the
        // original select<0,2>(TileShape_MNK{})=(kBlockM,kHeadDim). For d=512
        // the PV accumulator is a single head_dim-chunk (kPVChunkN=128), NOT
        // the full kHeadDim=512 — the chunked O must fit TMEM alongside S+SF.
        Tensor tStS = partition_fragment_C(tiled_mma_qk, select<0, 1>(TileShape_MNK{}));
        Tensor tOtO = partition_fragment_C(tiled_mma_pv, make_shape(Int<kBlockM>{}, Int<Ktraits::kPVChunkN>{}));
        tStS.data() = tmem_base_ptr + uint32_t(Ktraits::S_BASE);
        tOtO.data() = tmem_base_ptr + uint32_t(Ktraits::O_BASE);

        // MMA fragment descriptors for SMEM operands (SS mode).
        // Borrowed from: blockscaled GEMM mma_init() lines 815-816.
        //   tCrA = TiledMma::make_fragment_A(sA)  → (MMA, MMA_M, MMA_K)
        //   tCrB = TiledMma::make_fragment_B(sB)  → (MMA, MMA_N, MMA_K, PIPE)
        // These produce the SMEM descriptor tensors that the UMMA atom expects.
        Tensor tCrQ = TiledMmaQK::make_fragment_A(sQ);   // (MMA, MMA_M, MMA_K)
        Tensor tCrK = TiledMmaQK::make_fragment_B(sK);   // (MMA, MMA_N, MMA_K, PIPE)
        Tensor tCrP = TiledMmaPV::make_fragment_A(sP);   // (MMA, MMA_M, MMA_K)
        Tensor tCrV = TiledMmaPV::make_fragment_B(sVt);  // (MMA, MMA_N, MMA_K, PIPE)

        // Coordinate tensors for masking (identity layout over the tile).
        // Borrowed from: SM120 mainloop_tma_ws.h:735-749 masking pattern.
        Tensor cS = make_identity_tensor(select<0, 1>(TileShape_MNK{}));
        Tensor tScS = tiled_mma_qk.get_slice(local_tid).partition_C(cS);

        // --------------------------------------------------------------
        // TMEM SF tensors + address layout.
        // Borrowed from: blockscaled GEMM
        //   sm100_blockscaled_mma_warpspecialized.hpp:654-681 (init_tmem_tensors
        //   + set_tmem_offsets). SF TMEM addresses are chained via
        //   find_tmem_tensor_col_offset (cutlass/detail/sm100_tmem_helper.hpp:44).
        //
        // Layout (sequential, after O):
        //   SFA_QK (Q's SF, for QK MMA A operand)   at sf_base
        //   SFB_QK (K's SF, for QK MMA B operand)   at sf_base + off(SFA_QK)
        //   SFA_PV (P's SF, for PV MMA A operand)   at ... + off(SFB_QK)
        //   SFB_PV (V's SF, for PV MMA B operand)   at ... + off(SFA_PV)
        // --------------------------------------------------------------
        using FrgTypeSFA_QK = typename TiledMmaQK::FrgTypeSFA;
        using FrgTypeSFB_QK = typename TiledMmaQK::FrgTypeSFB;
        using FrgTypeSFA_PV = typename TiledMmaPV::FrgTypeSFA;
        using FrgTypeSFB_PV = typename TiledMmaPV::FrgTypeSFB;

        Tensor tCtSFA_QK = make_tensor<FrgTypeSFA_QK>(shape(SmemLayoutAtomSFQ{}));
        Tensor tCtSFB_QK = make_tensor<FrgTypeSFB_QK>(shape(SmemLayoutAtomSFK{}));
        Tensor tCtSFA_PV = make_tensor<FrgTypeSFA_PV>(shape(SmemLayoutAtomSFP{}));
        Tensor tCtSFB_PV = make_tensor<FrgTypeSFB_PV>(shape(SmemLayoutAtomSFV{}));

        uint32_t sf_base = tmem_base_ptr + uint32_t(Ktraits::SF_BASE);
        tCtSFA_QK.data() = sf_base;
        tCtSFB_QK.data() = tCtSFA_QK.data().get()
            + cutlass::detail::find_tmem_tensor_col_offset(tCtSFA_QK);
        tCtSFA_PV.data() = tCtSFB_QK.data().get()
            + cutlass::detail::find_tmem_tensor_col_offset(tCtSFB_QK);
        tCtSFB_PV.data() = tCtSFA_PV.data().get()
            + cutlass::detail::find_tmem_tensor_col_offset(tCtSFA_PV);

        // --------------------------------------------------------------
        // UTCCP setup (SMEM → TMEM SF copy).
        // Borrowed from: blockscaled GEMM mma_init()
        //   sm100_blockscaled_mma_warpspecialized.hpp:803-869.
        //
        // For each SF tensor we build: make_utccp_copy → get_slice(0) →
        // partition_S (smem) → get_utccp_smem_desc_tensor → partition_D (tmem).
        // The actual copy is issued per-tile by elect_one_sync.
        // --------------------------------------------------------------
        using AtomThrID_QK = typename TiledMmaQK::AtomThrID;
        using AtomThrID_PV = typename TiledMmaPV::AtomThrID;
        // 1-CTA cluster → 1cta UTCCP variant. Borrowed from:
        //   sm100_blockscaled_mma_warpspecialized.hpp:837-839.
        using UtccpOp = cute::conditional_t<
            (decltype(cute::size(AtomThrID_QK{}) == Int<2>{})::value),
            SM100_UTCCP_4x32dp128bit_2cta, SM100_UTCCP_4x32dp128bit_1cta>;

        // SFQ (Q's SF) — loaded once per m_block, UTCCP'd once.
        auto tCsSFQ = make_tensor(sSFQ.data(), filter_zeros(sSFQ.layout()));
        auto tCtSFQ = make_tensor(tCtSFA_QK.data(), filter_zeros(tCtSFA_QK.layout()));
        auto tiled_copy_s2t_SFQ = make_utccp_copy(UtccpOp{}, tCtSFQ);
        auto thr_copy_s2t_SFQ = tiled_copy_s2t_SFQ.get_slice(0);
        auto thr_tCsSFQ_s2t_raw = thr_copy_s2t_SFQ.partition_S(tCsSFQ);
        auto thr_tCsSFQ_s2t = get_utccp_smem_desc_tensor<UtccpOp>(thr_tCsSFQ_s2t_raw);
        auto thr_tCtSFQ_s2t = thr_copy_s2t_SFQ.partition_D(tCtSFQ);

        // SFK (K's SF) — per N-tile, indexed by smem_pipe_read_k.index().
        auto tCsSFK = make_tensor(sSFK.data(), filter_zeros(sSFK.layout()));
        auto tCtSFK = make_tensor(tCtSFB_QK.data(), filter_zeros(tCtSFB_QK.layout()));
        auto tiled_copy_s2t_SFK = make_utccp_copy(UtccpOp{}, tCtSFK);
        auto thr_copy_s2t_SFK = tiled_copy_s2t_SFK.get_slice(0);
        auto thr_tCsSFK_s2t_raw = thr_copy_s2t_SFK.partition_S(tCsSFK);
        auto thr_tCsSFK_s2t = get_utccp_smem_desc_tensor<UtccpOp>(thr_tCsSFK_s2t_raw);
        auto thr_tCtSFK_s2t = thr_copy_s2t_SFK.partition_D(tCtSFK);

        // SFP (P's SF) — produced by softmax, UTCCP'd before PV MMA.
        auto tCsSFP = make_tensor(sSFP.data(), filter_zeros(sSFP.layout()));
        auto tCtSFP = make_tensor(tCtSFA_PV.data(), filter_zeros(tCtSFA_PV.layout()));
        auto tiled_copy_s2t_SFP = make_utccp_copy(UtccpOp{}, tCtSFP);
        auto thr_copy_s2t_SFP = tiled_copy_s2t_SFP.get_slice(0);
        auto thr_tCsSFP_s2t_raw = thr_copy_s2t_SFP.partition_S(tCsSFP);
        auto thr_tCsSFP_s2t = get_utccp_smem_desc_tensor<UtccpOp>(thr_tCsSFP_s2t_raw);
        auto thr_tCtSFP_s2t = thr_copy_s2t_SFP.partition_D(tCtSFP);

        // SFV (V's SF) — per N-tile, indexed by smem_pipe_read_v.index().
        auto tCsSFV = make_tensor(sSFVt.data(), filter_zeros(sSFVt.layout()));
        auto tCtSFV = make_tensor(tCtSFB_PV.data(), filter_zeros(tCtSFB_PV.layout()));
        auto tiled_copy_s2t_SFV = make_utccp_copy(UtccpOp{}, tCtSFV);
        auto thr_copy_s2t_SFV = tiled_copy_s2t_SFV.get_slice(0);
        auto thr_tCsSFV_s2t_raw = thr_copy_s2t_SFV.partition_S(tCsSFV);
        auto thr_tCsSFV_s2t = get_utccp_smem_desc_tensor<UtccpOp>(thr_tCsSFV_s2t_raw);
        auto thr_tCtSFV_s2t = thr_copy_s2t_SFV.partition_D(tCtSFV);

        // --------------------------------------------------------------
        // Consumer wait helper — borrowed from SM120 mainloop_tma_ws.h
        // --------------------------------------------------------------
        auto consumer_wait = [](auto& pipeline, auto& smem_pipe_read) {
            auto barrier_token = pipeline.consumer_try_wait(smem_pipe_read);
            pipeline.consumer_wait(smem_pipe_read, barrier_token);
        };

        int const seqlen_q = get<0>(mainloop_params.shape_Q);
        int const seqlen_k = get<0>(mainloop_params.shape_K);
        int const unpadded_seqlen_k = get<0>(mainloop_params.unpadded_shape_K);
        int n_block = n_block_count - 1;

        // Optional sparse gather mask for d=512 Phase A. Loaded once per CTA
        // into a small SMEM buffer (1 byte per KV position). Invalid positions
        // (mask==0) are forced to -inf in Step 6; a null pointer disables.
        uint8_t const* smem_topk_mask = nullptr;
        if constexpr (kHeadDim == 512) {
            if (mainloop_params.ptr_topk_mask != nullptr) {
                smem_topk_mask = shared_storage.smem_topk_mask.begin();
                const int mask_len = seqlen_k;
                uint8_t* smem_mask_write = shared_storage.smem_topk_mask.begin();
                const int8_t* gmem_mask_row =
                    mainloop_params.ptr_topk_mask + bidb * mainloop_params.topk_mask_row_stride;
                #pragma unroll 1
                for (int i = local_tid; i < mask_len; i += cutlass::NumThreadsPerWarpGroup) {
                    smem_mask_write[i] = static_cast<uint8_t>(gmem_mask_row[i]);
                }
                cutlass::arch::NamedBarrier::sync(cutlass::NumThreadsPerWarpGroup, 15);
            }
        }

        // --------------------------------------------------------------
        // MMA-warp gating (CRITICAL for liveness).
        //
        // mma() runs on ALL 128 consumer-WG threads (4 warps), because the
        // softmax + TMEM S/O load/store use all 4 warps
        // (SM100_TMEM_LOAD_32dp32b32x is a 128-thread tiled copy).
        //
        // BUT the UMMA-driven pipeline arrivals (pipeline_s/o producer_commit
        // and pipeline_q/k/v consumer_release) go through cutlass::arch::
        // umma_arrive → tcgen05.commit, which is gated by elect_one_sync()
        // *per warp*. Executed by all 4 warps that would produce 4 arrivals on
        // barriers whose arrival count is 1 → phase over-flips → deadlock.
        //
        // So: the tcgen05.mma issue, the UTCCP SF copies, all producer-side
        // pipeline ops (pipeline_s/o), and the K/V/Q consumer_release (which
        // are umma_arrive) are done by a SINGLE warp (warp 0 of the consumer
        // WG). The softmax / S-load / O-rescale / consumer_wait /
        // consumer_release(pipeline_s/o) stay on all 4 warps. A WG-wide
        // NamedBarrier bridges the P→SMEM handoff (all warps write P) to the
        // MMA warp (issues the PV UMMA that reads P).
        // Borrowed from: example 77's dedicated MMA warp (WarpRole::MMA, warp
        // 12) — same single-warp-issues-UMMA principle, collapsed into warp 0
        // of the single consumer WG.
        const bool is_mma_warp = ((thread_idx % cutlass::NumThreadsPerWarpGroup) / cutlass::NumThreadsPerWarp) == 0;

        // DUCC trace helpers (block 0 only). MMA-warp slot=16+step, non-mma
        // warp (thr 160..255) slot=48+step. Each warp writes its own progress.
        auto tcd_mma = [&](int step) {
            if (is_mma_warp && mainloop_params.dbg_ptr != nullptr && blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0 && (threadIdx.x % 32) == 0) {
                mainloop_params.dbg_ptr[16 + step] = 1;
            }
        };
        auto tcd_all = [&](int step) {
            if (mainloop_params.dbg_ptr != nullptr && blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0 && threadIdx.x == 160) {
                mainloop_params.dbg_ptr[48 + step] = 1;
            }
        };

        // --------------------------------------------------------------
        // d=512 single-softmax path: PV head_dim-chunk P-buffer decoupling.
        //
        // The 4×128 independent-softmax approximation (cos ~0.65 on randn) is
        // replaced by a K-tiling single softmax: the QK k_block loop above
        // already accumulates the full 512 head_dim into one S tile before
        // softmax (size<2>(tCrQ)=kHeadDim/64=8). The hard wall is PV/O: a
        // full-512 O accumulator cannot coexist with S+SF in the 512-col TMEM
        // budget (and the MXF4_SS atom caps PV-N at 256). So PV is split into
        // kNumPVChunks=4 passes over a 128-col O_chunk.
        //
        // Because 4 O_chunks cannot be resident in TMEM at once, the mainloop
        // is DECOUPLED into two phases sharing a P-buffer in SMEM:
        //   Phase A (here, B2): for each N-tile, QK + online softmax + FP4
        //     P-quant, writing P (e2m1) and P's SF (ue4m3) into the per-tile
        //     P-buffer slots (smem_pbuf[n_step] / smem_sfpbuf[n_step]) and the
        //     per-tile O-rescale factor into a register-local scalebuf[n_step].
        //     No PV, no V load/consume. row_max/row_sum are finalized here.
        //   Phase B (B3): outer d_chunk loop × inner N-tile loop, replaying the
        //     P-buffer through PV UMMA into O_chunk + CorrectionRescale, then
        //     chunk-store via the epilogue (B4).
        // d=128 takes the original single-N-tile-interleaved path below.
        //
        // B2 only implements Phase A. The d=512 branch is not instantiated
        // until B5 (launch.h), so this is compile-checked + hand-reviewed now;
        // it returns without computing O (Phase B replaces the return in B3).
        // --------------------------------------------------------------
        if constexpr (kHeadDim == 512) {
            float scalebuf[Ktraits::kMaxNTiles] = {};

            // Step 1: Q-wait + SFQ UTCCP to TMEM (once per m_block).
            consumer_wait(pipeline_q, smem_pipe_read_q);
            if (is_mma_warp) {
                if (cute::elect_one_sync()) {
                    cute::copy(tiled_copy_s2t_SFQ, thr_tCsSFQ_s2t, thr_tCtSFQ_s2t);
                }
                cutlass::arch::fence_view_async_tmem_store();
                pipeline_q.consumer_release(smem_pipe_read_q);
            }
            ++smem_pipe_read_q;

            bool is_first_tile = true;
            #pragma unroll 1
            for (int n_step = 0; n_step < n_block_count; ++n_step, --n_block) {
                // Step 2: K-wait + SFK UTCCP (MMA warp).
                consumer_wait(pipeline_k, smem_pipe_read_k);
                int read_stage_k = smem_pipe_read_k.index();
                if (is_mma_warp) {
                    if (cute::elect_one_sync()) {
                        cute::copy(tiled_copy_s2t_SFK,
                             thr_tCsSFK_s2t(_,_,_,_,read_stage_k),
                             thr_tCtSFK_s2t);
                    }
                    cutlass::arch::fence_view_async_tmem_store();

                    // Step 3: QK UMMA — full 512-dim accumulate into S (8 k_blocks).
                    tiled_mma_qk.accumulate_ = UMMA::ScaleOut::Zero;
                    pipeline_s.producer_acquire(pipe_s_producer_state);
                    CUTLASS_PRAGMA_UNROLL
                    for (int k_block = 0; k_block < size<2>(tCrQ); ++k_block) {
                        auto mma_with = tiled_mma_qk.with(tiled_mma_qk.accumulate_,
                                                          tCtSFA_QK(_,_,k_block),
                                                          tCtSFB_QK(_,_,k_block));
                        cute::gemm(mma_with,
                                   tCrQ(_,_,k_block,0),
                                   tCrK(_,_,k_block,read_stage_k),
                                   tStS);
                        tiled_mma_qk.accumulate_ = UMMA::ScaleOut::One;
                    }
                    pipeline_s.producer_commit(pipe_s_producer_state);
                    ++pipe_s_producer_state;
                    pipeline_k.consumer_release(smem_pipe_read_k);
                }
                ++smem_pipe_read_k;

                // Step 4: S load TMEM → registers (all 4 consumer warps).
                pipeline_s.consumer_wait(pipe_s_consumer_state);
                auto [tTMEM_LOADrS, tTMEM_LOADcS] =
                    LoadSFromTmemSm100<TiledMmaQK, TileShape_MNK, ElementAccum>::
                        load(tStS, tScS, uint32_t(Ktraits::S_BASE), local_tid);

                // Step 5: delta_s add (one vector per N-tile, broadcast over rows).
                {
                    auto sDS_stage = sDS(_, _, read_stage_k);
                    #pragma unroll
                    for (int i = 0; i < size(tTMEM_LOADrS); ++i) {
                        int col = int(get<1>(tTMEM_LOADcS(i)));
                        tTMEM_LOADrS(i) += sDS_stage(make_coord(_0{}, col));
                    }
                }

                // Step 6: causal / varlen masking on tTMEM_LOADrS.
                if constexpr (Is_causal) {
                    auto col_limit_causal = [&](int row) {
                        return row + 1 + seqlen_k - n_block * kBlockN - seqlen_q
                               + m_block * kBlockM;
                    };
                    #pragma unroll
                    for (int i = 0; i < size(tTMEM_LOADrS); ++i) {
                        if (int(get<1>(tTMEM_LOADcS(i))) >=
                            std::min(seqlen_k - n_block * kBlockN,
                                     col_limit_causal(int(get<0>(tTMEM_LOADcS(i)))))) {
                            tTMEM_LOADrS(i) = -INFINITY;
                        }
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < size(tTMEM_LOADrS); ++i) {
                        if (int(get<1>(tTMEM_LOADcS(i))) >=
                            int(unpadded_seqlen_k - n_block * kBlockN)) {
                            tTMEM_LOADrS(i) = -INFINITY;
                        }
                    }
                }
                // Sparse gather mask (Phase 1b): force invalid positions to -inf.
                // Only enabled for d=512 Phase A with a non-null topk_mask_ptr.
                if (smem_topk_mask != nullptr) {
                    #pragma unroll
                    for (int i = 0; i < size(tTMEM_LOADrS); ++i) {
                        int col = int(get<1>(tTMEM_LOADcS(i)));
                        int pos = n_block * kBlockN + col;
                        if (pos < seqlen_k && smem_topk_mask[pos] == 0) {
                            tTMEM_LOADrS(i) = -INFINITY;
                        }
                    }
                }

                // Step 7: online softmax + FP4 P-quant → P-buffer[n_step].
                // Numerics are identical to the d=128 Step 7; only the P/SFP
                // store target changes: per-tile P-buffer slot instead of the
                // single smem_p/smem_SFP. Each slot has the SAME layout as
                // SmemLayoutP / SmemLayoutSFP, so Phase B's make_fragment_A
                // over a slot reads P with the swizzle the PV MMA expects.
                {
                    constexpr int kNSF = kBlockN / 16;
                    const float scale_log2 = mainloop_params.softmax_scale_log2;
                    const float old_row_max = softmax_fused.row_max(0);
                    const int nS = size(tTMEM_LOADrS);

                    float grp[kNSF];
                    CUTLASS_PRAGMA_UNROLL
                    for (int g = 0; g < kNSF; ++g) grp[g] = -INFINITY;
                    CUTLASS_PRAGMA_UNROLL
                    for (int i = 0; i < nS; ++i) {
                        int col = int(get<1>(tTMEM_LOADcS(i)));
                        grp[col >> 4] = fmaxf(grp[col >> 4], tTMEM_LOADrS(i));
                    }
                    float row_max = old_row_max;
                    CUTLASS_PRAGMA_UNROLL
                    for (int g = 0; g < kNSF; ++g) row_max = fmaxf(row_max, grp[g]);
                    float row_max_safe = (row_max == -INFINITY) ? 0.f : row_max;

                    float scores_scale = is_first_tile ? 1.f
                        : flash::ptx_exp2((old_row_max - row_max_safe) * scale_log2);
                    scalebuf[n_step] = scores_scale;

                    const float max_scaled =
                        row_max_safe * scale_log2 + softmax_fused.fp8_scalexfp4_scale_log2;
                    float row_sum = (is_first_tile ? 0.f : softmax_fused.row_sum(0)) * scores_scale;
                    CUTLASS_PRAGMA_UNROLL
                    for (int i = 0; i < nS; ++i) {
                        float e = flash::ptx_exp2(tTMEM_LOADrS(i) * scale_log2 - max_scaled);
                        tTMEM_LOADrS(i) = e;
                        row_sum += e;
                    }
                    softmax_fused.row_max(0) = row_max;
                    softmax_fused.row_sum(0) = row_sum;

                    CUTLASS_PRAGMA_UNROLL
                    for (int g = 0; g < kNSF; ++g)
                        grp[g] = flash::ptx_exp2(grp[g] * scale_log2 - max_scaled
                                                 + softmax_fused.fp4_scale_log2);
                    CUTLASS_PRAGMA_UNROLL
                    for (int i = 0; i < nS; ++i) {
                        int col = int(get<1>(tTMEM_LOADcS(i)));
                        tTMEM_LOADrS(i) /= grp[col >> 4];
                    }

                    // Write P (e2m1) + SFP (ue4m3) to this tile's P-buffer slot.
                    int row = int(get<0>(tTMEM_LOADcS(0)));
                    auto pLayout2D = tile_to_shape(
                        SmemLayoutAtomP{},
                        make_shape(Int<kBlockM>{}, Int<kBlockN>{}), Step<_1, _2>{});
                    Tensor sP2d = make_tensor(
                        make_smem_ptr(shared_storage.smem_pbuf.begin()
                                      + n_step * cute::cosize_v<SmemLayoutP>),
                        pLayout2D);
                    CUTLASS_PRAGMA_UNROLL
                    for (int i = 0; i < nS; ++i) {
                        int col = int(get<1>(tTMEM_LOADcS(i)));
                        sP2d(row, col) = cutlass::float_e2m1_t(tTMEM_LOADrS(i));
                    }
                    auto tCsSFP_flat = make_tensor(
                        make_smem_ptr(shared_storage.smem_sfpbuf.begin()
                                      + n_step * cute::cosize_v<SmemLayoutSFP>),
                        flatten(filter_zeros(SmemLayoutSFP{})));
                    CUTLASS_PRAGMA_UNROLL
                    for (int g = 0; g < kNSF; ++g) {
                        tCsSFP_flat(g * kBlockM + row) = cutlass::float_ue4m3_t(grp[g]);
                    }
                    cutlass::arch::fence_view_async_shared();
                }

                pipeline_s.consumer_release(pipe_s_consumer_state);
                ++pipe_s_consumer_state;

                is_first_tile = false;
            }
            // Phase A complete: row_max/row_sum finalized, every N-tile's
            // P/SFP/scale buffered. WG barrier so all 4 consumer warps see the
            // completed P-buffer writes before Phase B reads them.
            cutlass::arch::NamedBarrier::sync(
                cutlass::NumThreadsPerWarpGroup,
                static_cast<uint32_t>(FP4NamedBarriers::WarpSpecializedConsumer));

            // ----------------------------------------------------------
            // Phase B: outer d_chunk × inner n_step PV → O_chunk + rescale,
            // then per-chunk epilogue (TMEM O_chunk → SMEM → gmem via barrier_o
            // handshake with the producer epilogue warp). P-buffer (Phase A)
            // supplies P/SFP per n_step; V is loaded per d_chunk × n_step by
            // the producer (load() Phase B).
            //
            // Pipeline balance per tile (kNumPVChunks=4, n_block_count=N):
            //   acquires   = 4N  (one PV per (d_chunk,n_step))
            //   commits    = 4N  (full)
            //   waits      = 4N  (4(N-1) rescale + 4 chunk-end)
            //   releases   = 4N  (4(N-1) rescale + 4 chunk-end)  ← balanced
            // ----------------------------------------------------------
            CollectiveEpilogueFwdSm100<Ktraits> collective_epilogue;
            auto row_sum_src = [&softmax_fused, &mainloop_params, bidh](int) -> float {
                float rs = softmax_fused.row_sum(0);
                if (mainloop_params.has_sink) {
                    constexpr float kLog2E = 1.4426950408889634f;
                    float max_scaled = softmax_fused.row_max(0)
                                     * mainloop_params.softmax_scale_log2
                                     + softmax_fused.fp8_scalexfp4_scale_log2;
                    float sink_term = exp2f(mainloop_params.ptr_attn_sink[bidh] * kLog2E
                                            - max_scaled);
                    rs += sink_term;
                }
                return rs;
            };
            constexpr int kPBufTileElems   = cute::cosize_v<SmemLayoutP>;
            constexpr int kSFPBufTileElems = cute::cosize_v<SmemLayoutSFP>;
            // O-chunk shape for the rescale helper (matches tOtO / kSizeO).
            using OChunkShape = decltype(make_shape(Int<kBlockM>{}, Int<Ktraits::kPVChunkN>{}));

            #pragma unroll 1
            for (int d_chunk = 0; d_chunk < Ktraits::kNumPVChunks; ++d_chunk) {
                bool is_first_n = true;
                #pragma unroll 1
                for (int n_step = 0; n_step < n_block_count; ++n_step) {
                    // Step 10: V-wait + SFV UTCCP (MMA warp).
                    consumer_wait(pipeline_v, smem_pipe_read_v);
                    int read_stage_v = smem_pipe_read_v.index();
                    if (is_mma_warp) {
                        if (cute::elect_one_sync()) {
                            cute::copy(tiled_copy_s2t_SFV,
                                 thr_tCsSFV_s2t(_,_,_,_,read_stage_v),
                                 thr_tCtSFV_s2t);
                        }
                        cutlass::arch::fence_view_async_tmem_store();
                    }

                    // Step 8: SFP[n_step] UTCCP → TMEM (PV A-operand SF).
                    // Rebuild the SMEM source descriptor over the n_step slot
                    // (same layout as SmemLayoutSFP, just a shifted base ptr).
                    if (is_mma_warp) {
                        auto sSFP_n = make_tensor(
                            make_smem_ptr(shared_storage.smem_sfpbuf.begin()
                                          + n_step * kSFPBufTileElems),
                            filter_zeros(SmemLayoutSFP{}));
                        auto thr_tCtSFPr_raw = thr_copy_s2t_SFP.partition_S(sSFP_n);
                        auto thr_tCtSFPr = get_utccp_smem_desc_tensor<UtccpOp>(thr_tCtSFPr_raw);
                        if (cute::elect_one_sync()) {
                            cute::copy(tiled_copy_s2t_SFP, thr_tCtSFPr, thr_tCtSFP_s2t);
                        }
                        cutlass::arch::fence_view_async_tmem_store();
                    }

                    // Step 9: O_chunk rescale (if not first n) by scalebuf[n_step].
                    if (!is_first_n) {
                        pipeline_o.consumer_wait(pipe_o_consumer_state);
                        float scores_scale = scalebuf[n_step];
                        bool do_correction = __any_sync(0xFFFFFFFFu, scores_scale != 1.0f);
                        if (do_correction) {
                            CorrectionRescaleSm100<TiledMmaPV, OChunkShape, ElementAccum>::
                                apply(scores_scale, tOtO.data().get());
                        }
                        pipeline_o.consumer_release(pipe_o_consumer_state);
                        ++pipe_o_consumer_state;
                    }

                    // WG barrier: SFV/SFP UTCCP + rescale visible before PV UMMA.
                    cutlass::arch::NamedBarrier::sync(
                        cutlass::NumThreadsPerWarpGroup,
                        static_cast<uint32_t>(FP4NamedBarriers::WarpSpecializedConsumer));

                    // Step 11: PV UMMA — P[n_step] @ V_chunk → O_chunk (MMA warp).
                    if (is_mma_warp) {
                        pipeline_o.producer_acquire(pipe_o_producer_state);
                        tiled_mma_pv.accumulate_ = is_first_n
                            ? UMMA::ScaleOut::Zero : UMMA::ScaleOut::One;
                        auto sP_n = make_tensor(
                            make_smem_ptr(shared_storage.smem_pbuf.begin()
                                          + n_step * kPBufTileElems),
                            SmemLayoutP{});
                        Tensor tCrP_n = TiledMmaPV::make_fragment_A(sP_n);
                        CUTLASS_PRAGMA_UNROLL
                        for (int k_block = 0; k_block < size<2>(tCrP_n); ++k_block) {
                            cute::gemm(tiled_mma_pv.with(tiled_mma_pv.accumulate_,
                                                          tCtSFA_PV(_,_,k_block),
                                                          tCtSFB_PV(_,_,k_block)),
                                       tCrP_n(_,_,k_block,0),
                                       tCrV(_,_,k_block,read_stage_v),
                                       tOtO);
                            tiled_mma_pv.accumulate_ = UMMA::ScaleOut::One;
                        }
                        pipeline_o.producer_commit(pipe_o_producer_state);
                        ++pipe_o_producer_state;
                        pipeline_v.consumer_release(smem_pipe_read_v);
                    }
                    ++smem_pipe_read_v;
                    is_first_n = false;
                }

                // Chunk end: wait last PV complete, then epilogue handshake.
                pipeline_o.consumer_wait(pipe_o_consumer_state);
                barrier_o.wait();
                collective_epilogue.mma_store(shared_storage, tiled_mma_pv,
                                              tmem_base_ptr + uint32_t(Ktraits::O_BASE),
                                              row_sum_src, thread_idx);
                barrier_o.arrive();
                pipeline_o.consumer_release(pipe_o_consumer_state);
                ++pipe_o_consumer_state;
                // Next d_chunk's first PV (accumulate=Zero) overwrites TMEM O,
                // safe: mma_store already loaded it (fence_view_async_tmem_load
                // inside mma_store) before this point.
            }
            return;
        }

        // --------------------------------------------------------------
        // Step 1: Wait for Q, UTCCP SFQ to TMEM (once per m_block).
        // Borrowed from: blockscaled GEMM mma() first-iteration UTCCP.
        // --------------------------------------------------------------
        consumer_wait(pipeline_q, smem_pipe_read_q);
        tcd_all(1);  // reached Step1 Q-wait
        if (is_mma_warp) {
            if (cute::elect_one_sync()) {
                cute::copy(tiled_copy_s2t_SFQ, thr_tCsSFQ_s2t, thr_tCtSFQ_s2t);
            }
            cutlass::arch::fence_view_async_tmem_store();  // wait for UTCCP
            pipeline_q.consumer_release(smem_pipe_read_q);
        }
        ++smem_pipe_read_q;

        // --------------------------------------------------------------
        // Main loop over N-tiles
        // --------------------------------------------------------------
        bool is_first_tile = true;

        #pragma unroll 1
        for (int n_step = 0; n_step < n_block_count; ++n_step, --n_block) {

            // ----------------------------------------------------------
            // Step 2: Wait for K + SFK + delta_s
            // ----------------------------------------------------------
            consumer_wait(pipeline_k, smem_pipe_read_k);
            tcd_all(2);  // reached Step2 K-wait
            int read_stage_k = smem_pipe_read_k.index();

            // Steps 2-UTCCP + 3 (UMMA QK) are PRODUCER-side + UMMA-issue work:
            // MMA warp (warp 0 of the consumer WG) only. All producer pipeline
            // ops (pipeline_s producer_acquire/commit) and the umma_arrive-based
            // pipeline_k.consumer_release must be issued by a single warp — see
            // the is_mma_warp rationale above.
            if (is_mma_warp) {
                // UTCCP SFK → TMEM. Borrowed from blockscaled GEMM mma()
                //   (elect_one copy of thr_tCsSFK_s2t indexed by read_stage).
                if (cute::elect_one_sync()) {
                    cute::copy(tiled_copy_s2t_SFK,
                         thr_tCsSFK_s2t(_,_,_,_,read_stage_k),
                         thr_tCtSFK_s2t);
                }
                cutlass::arch::fence_view_async_tmem_store();  // DUCC-FIX: ensure SFK landed in TMEM before QK UMMA reads SFB addr

                // ------------------------------------------------------
                // Step 3: UMMA QK gemm — Q * K^T → S in TMEM.
                // Borrowed from: blockscaled GEMM mma() gemm() pattern
                //   (sm100_blockscaled_mma_warpspecialized.hpp:1029-1037).
                //
                // MXF4_SS: A=Q (SMEM), B=K (SMEM), C=S (TMEM).
                // accumulate=Zero each N-tile (S is per-tile, not accumulated
                // across N). K mode is unrolled internally by the atom (K=64).
                // ------------------------------------------------------
                tiled_mma_qk.accumulate_ = UMMA::ScaleOut::Zero;
                // Acquire pipeline_s (wait for previous S read to finish before
                // we commit a new UMMA into S). Stage 0 is free on first tile.
                pipeline_s.producer_acquire(pipe_s_producer_state);
                // DUCC-FIX: the UMMA gemm MUST run on all 32 lanes of the MMA
                // warp, NOT inside elect_one_sync(). cute::gemm for tcgen05.mma
                // contains within-warp collective barriers (R15=0xffffffff) in
                // its descriptor setup; gating with elect_one makes only lane 0
                // reach them → within-warp deadlock → producer_commit never runs
                // → pipe_s stays unsatisfied → all warps hang. Matches ex77
                // (sm100_fmha_gen_mainloop:338 calls gemm_zero_acc ungated) and
                // blockscaled GEMM (gemm loop outside elect_one, :1029).
                // Unroll the K mode manually — K=64 per atom, kHeadDim/64
                // K-iterations per QK tile.
                CUTLASS_PRAGMA_UNROLL
                for (int k_block = 0; k_block < size<2>(tCrQ); ++k_block) {
                    auto mma_with = tiled_mma_qk.with(tiled_mma_qk.accumulate_,
                                                      tCtSFA_QK(_,_,k_block),
                                                      tCtSFB_QK(_,_,k_block));
                    cute::gemm(mma_with,
                               tCrQ(_,_,k_block,0),
                               tCrK(_,_,k_block,read_stage_k),
                               tStS);
                    tiled_mma_qk.accumulate_ = UMMA::ScaleOut::One;
                }
                // Signal that the QK UMMA is committed. producer_commit calls
                // umma_arrive (tcgen05.commit) on pipeline_s's full barrier.
                pipeline_s.producer_commit(pipe_s_producer_state);
                ++pipe_s_producer_state;

                // Release K SMEM buffer: umma_arrive on pipeline_k's empty
                // barrier — K SMEM can be refilled once UMMA consumed it.
                pipeline_k.consumer_release(smem_pipe_read_k);
                tcd_mma(3);  // Step3 QK UMMA committed + K released
            }
            ++smem_pipe_read_k;

            // ----------------------------------------------------------
            // Step 4: Wait for QK UMMA completion, load S TMEM → registers.
            // Borrowed from: example 77 softmax_step() lines 547-573
            //   (via LoadSFromTmemSm100 in tmem_utils_sm100.h).
            // All 4 consumer warps participate in the TMEM S load.
            // ----------------------------------------------------------
            pipeline_s.consumer_wait(pipe_s_consumer_state);
            tcd_all(4);  // reached Step4 pipeline_s wait
            auto [tTMEM_LOADrS, tTMEM_LOADcS] =
                LoadSFromTmemSm100<TiledMmaQK, TileShape_MNK, ElementAccum>::
                    load(tStS, tScS, uint32_t(Ktraits::S_BASE), local_tid);

            // ----------------------------------------------------------
            // Step 5: Add delta_s to S (in registers).
            // sDS has a stride-zero row dimension, so one delta_s vector per
            // N-tile is broadcast over all query rows. The TMEM-loaded S
            // layout gives each thread a full row, so we index by column.
            // ----------------------------------------------------------
            {
                auto sDS_stage = sDS(_, _, read_stage_k);
                #pragma unroll
                for (int i = 0; i < size(tTMEM_LOADrS); ++i) {
                    int col = int(get<1>(tTMEM_LOADcS(i)));
                    tTMEM_LOADrS(i) += sDS_stage(make_coord(_0{}, col));
                }
            }

            // ----------------------------------------------------------
            // Step 6: Causal masking on tTMEM_LOADrS.
            // Adapted from: SM120 mainloop_tma_ws.h:735-749.
            // The coordinate tensor tTMEM_LOADcS gives (row, col) per
            // register element; mask = -INFINITY where col >= col_limit.
            // ----------------------------------------------------------
            if constexpr (Is_causal) {
                auto col_limit_causal = [&](int row) {
                    return row + 1 + seqlen_k - n_block * kBlockN - seqlen_q
                           + m_block * kBlockM;
                };
                #pragma unroll
                for (int i = 0; i < size(tTMEM_LOADrS); ++i) {
                    if (int(get<1>(tTMEM_LOADcS(i))) >=
                        std::min(seqlen_k - n_block * kBlockN,
                                 col_limit_causal(int(get<0>(tTMEM_LOADcS(i)))))) {
                        tTMEM_LOADrS(i) = -INFINITY;
                    }
                }
            } else {
                #pragma unroll
                for (int i = 0; i < size(tTMEM_LOADrS); ++i) {
                    if (int(get<1>(tTMEM_LOADcS(i))) >=
                        int(unpadded_seqlen_k - n_block * kBlockN)) {
                        tTMEM_LOADrS(i) = -INFINITY;
                    }
                }
            }

            // ----------------------------------------------------------
            // Step 7: Online softmax + FP4 P quantization + P→SMEM write.
            //
            // Register layout (from SM100_TMEM_LOAD_32dp32b32x): "each
            // thread owns a single row" — thread `t` (0..127) holds the
            // full kBlockN-column row `t` of S in tTMEM_LOADrS. This is
            // MUCH simpler than SM120's split-row fragment: all row_max /
            // row_sum / per-16-group AbsMax reductions are WITHIN-THREAD,
            // no warp shuffles needed.
            //
            // Numerics borrowed VERBATIM from SM120 softmax_fused.h
            //   online_softmax_with_quant() (constants fp8_scalexfp4_scale
            //   _log2, fp4_scale_log2; the P_fp4 = rS/groupSF decomposition
            //   with rS = exp2(s*scale - max_scaled)). Only the reduction
            //   layout changes (within-thread instead of quad-shuffle).
            // Pack PTX borrowed from utils.h packed_float_to_e2m1 /
            //   packed_float_to_ue4m3.
            // ----------------------------------------------------------
            {
                constexpr int kNSF = kBlockN / 16;   // # of FP4 SF groups per row
                const float scale_log2 = mainloop_params.softmax_scale_log2;
                const float old_row_max = softmax_fused.row_max(0);
                const int nS = size(tTMEM_LOADrS);

                // (1) per-16-group raw-score AbsMax + running row_max (within-thread)
                float grp[kNSF];
                CUTLASS_PRAGMA_UNROLL
                for (int g = 0; g < kNSF; ++g) grp[g] = -INFINITY;
                CUTLASS_PRAGMA_UNROLL
                for (int i = 0; i < nS; ++i) {
                    int col = int(get<1>(tTMEM_LOADcS(i)));
                    grp[col >> 4] = fmaxf(grp[col >> 4], tTMEM_LOADrS(i));
                }
                float row_max = old_row_max;
                CUTLASS_PRAGMA_UNROLL
                for (int g = 0; g < kNSF; ++g) row_max = fmaxf(row_max, grp[g]);
                float row_max_safe = (row_max == -INFINITY) ? 0.f : row_max;

                // (2) O-rescale factor for the previous accumulator
                float scores_scale = is_first_tile ? 1.f
                    : flash::ptx_exp2((old_row_max - row_max_safe) * scale_log2);
                softmax_fused.scores_scale(0) = scores_scale;

                // (3) exp2(s*scale - max_scaled) → rS, accumulate row_sum
                const float max_scaled =
                    row_max_safe * scale_log2 + softmax_fused.fp8_scalexfp4_scale_log2;
                float row_sum = (is_first_tile ? 0.f : softmax_fused.row_sum(0)) * scores_scale;
                CUTLASS_PRAGMA_UNROLL
                for (int i = 0; i < nS; ++i) {
                    float e = flash::ptx_exp2(tTMEM_LOADrS(i) * scale_log2 - max_scaled);
                    tTMEM_LOADrS(i) = e;
                    row_sum += e;
                }
                softmax_fused.row_max(0) = row_max;
                softmax_fused.row_sum(0) = row_sum;

                // (4) per-group SF (exp domain) = exp2(gmax*scale - max_scaled + fp4_scale_log2)
                CUTLASS_PRAGMA_UNROLL
                for (int g = 0; g < kNSF; ++g)
                    grp[g] = flash::ptx_exp2(grp[g] * scale_log2 - max_scaled
                                             + softmax_fused.fp4_scale_log2);

                // (5) P_fp4 = rS / groupSF  (lands in [0, 6] = e2m1 max)
                CUTLASS_PRAGMA_UNROLL
                for (int i = 0; i < nS; ++i) {
                    int col = int(get<1>(tTMEM_LOADcS(i)));
                    tTMEM_LOADrS(i) /= grp[col >> 4];
                }

                // (6) write P (e2m1) and SF (ue4m3) to SMEM.
                //
                // SMEM stores FP4 UNPACKED — one 4-bit e2m1 value per byte
                // (kernel_traits SmemAllocType == uint8; the MXF4 UMMA reads
                // it as float_e2m1_unpacksmem_t). So we store the 4-bit e2m1
                // code into the low nibble of each byte.
                //
                //   * P: build a plain 2D (kBlockM, kBlockN) uint8 view of the
                //     P SMEM via tile_to_shape(SmemLayoutAtomP, ...). This has
                //     the SAME swizzle (Sw<3,4,3>) and the SAME logical (m,k)→
                //     byte mapping as SmemLayoutP (which make_fragment_A(sP)
                //     consumes), so writing sP2d(row,col) lands where the MMA
                //     reads logical element (m=row, k=col). Thread `t` owns the
                //     full row t, so it writes sP2d(t, 0..kBlockN-1).
                //   * SF: 128×NumSFPV ue4m3 values. The Sm1xxBlockScaledConfig
                //     SFA smem layout (SmemLayoutSFP) interleaves SF bytes in an
                //     atom-specific order; here we use a plain row-major (M,g)
                //     view as a first cut.
                // TODO(sm100-hw): validate the SFP byte interleaving against the
                //   UTCCP read (SmemLayoutSFP) on B200, and switch P/SF to
                //   vectorized packed_float_to_e2m1 / packed_float_to_ue4m3
                //   uint32 stores for throughput.
                int row = int(get<0>(tTMEM_LOADcS(0)));
                auto pLayout2D = tile_to_shape(
                    SmemLayoutAtomP{},
                    make_shape(Int<kBlockM>{}, Int<kBlockN>{}), Step<_1, _2>{});
                Tensor sP2d = make_tensor(
                    make_smem_ptr(shared_storage.smem_p.begin()), pLayout2D);
                CUTLASS_PRAGMA_UNROLL
                for (int i = 0; i < nS; ++i) {
                    int col = int(get<1>(tTMEM_LOADcS(i)));
                    sP2d(row, col) = cutlass::float_e2m1_t(tTMEM_LOADrS(i));
                }
                auto tCsSFP_flat = make_tensor(
                    make_smem_ptr(shared_storage.smem_SFP.begin()),
                    flatten(filter_zeros(SmemLayoutSFP{})));
                // DUCC-FIX: The filter_zeros(SmemLayoutSFP{}) layout enumerates
                // scale factors in g-major order: idx = g*kBlockM + row.  The
                // previous row-major indexing (row*kNSF + g) landed every SF in
                // the wrong SMEM byte, so the PV MMA applied mis-scaled P codes.
                CUTLASS_PRAGMA_UNROLL
                for (int g = 0; g < kNSF; ++g) {
                    tCsSFP_flat(g * kBlockM + row) = cutlass::float_ue4m3_t(grp[g]);
                }
                cutlass::arch::fence_view_async_shared();
            }

            // Release pipeline_s: S has been read, TMEM S region can be
            // overwritten by the next QK UMMA. consumer_release goes through
            // PipelineAsync::consumer_release (plain mbarrier arrive), so ALL
            // 128 consumer threads arrive → matches consumer_arv_count = 128.
            pipeline_s.consumer_release(pipe_s_consumer_state);
            ++pipe_s_consumer_state;
            tcd_all(7);  // Step7 softmax+P-quant done, S released

            // WG-wide barrier: all 4 warps have written P + SFP to SMEM
            // (step 7). The MMA warp must see those writes before it UTCCP's
            // SFP and issues the PV UMMA that reads P. __syncthreads() can't be
            // used (producer WG is absent from this path), so a 128-thread
            // NamedBarrier syncs just the consumer WG.
            cutlass::arch::NamedBarrier::sync(
                cutlass::NumThreadsPerWarpGroup,
                static_cast<uint32_t>(FP4NamedBarriers::WarpSpecializedConsumer));

            // ----------------------------------------------------------
            // Step 8: UTCCP SFP (P's SF) SMEM → TMEM. MMA warp only.
            // Borrowed from: blockscaled GEMM mma() UTCCP SFA pattern.
            // ----------------------------------------------------------
            if (is_mma_warp) {
                if (cute::elect_one_sync()) {
                    cute::copy(tiled_copy_s2t_SFP, thr_tCsSFP_s2t, thr_tCtSFP_s2t);
                }
                cutlass::arch::fence_view_async_tmem_store();
                tcd_mma(8);  // Step8 SFP UTCCP done
            }

            // ----------------------------------------------------------
            // Step 9: O rescale (if not first tile).
            // Borrowed from: example 77 correction_rescale() lines 880-963
            //   (via CorrectionRescaleSm100 in tmem_utils_sm100.h).
            //
            // Before rescaling O we must wait for the previous PV UMMA to
            // have completed writing O to TMEM (pipeline_o). This runs on all
            // 4 consumer warps (the TMEM correction copy is a 128-thread tiled
            // copy); consumer_wait/consumer_release are plain-arrive ops so all
            // 128 threads participate (consumer_arv_count = 128).
            // ----------------------------------------------------------
            if (!is_first_tile) {
                pipeline_o.consumer_wait(pipe_o_consumer_state);
                float scores_scale = softmax_fused.scores_scale(0);
                bool do_correction = __any_sync(0xFFFFFFFFu, scores_scale != 1.0f);
                if (do_correction) {
                    CorrectionRescaleSm100<TiledMmaPV, decltype(select<0,2>(TileShape_MNK{})), ElementAccum>::
                        apply(scores_scale, tOtO.data().get());
                }
                pipeline_o.consumer_release(pipe_o_consumer_state);
                ++pipe_o_consumer_state;
            }

            // ----------------------------------------------------------
            // Step 10: Wait for V + SFV, UTCCP SFV → TMEM (MMA warp).
            // ----------------------------------------------------------
            // DUCC-FIX: consumer_wait(pipeline_v) restored. The V-wait was a
            // red herring (V_full[0] == K_full[0] == satisfied, data delivered).
            // The real deadlock was the UMMA gemm being inside elect_one — see
            // Step 3 / Step 11 fixes.
            consumer_wait(pipeline_v, smem_pipe_read_v);
            tcd_all(10);  // reached Step10 V-wait
            int read_stage_v = smem_pipe_read_v.index();
            // DUCC-FIX(PV-SFV-fence): mirror Step8 SFP pattern — force the SFV
            // SMEM→TMEM UTCCP store to COMPLETE before Step11 PV UMMA reads V's
            // scale-factor columns. Was absent ⇒ PV accumulate could race past
            // incompletely-landed ue4m3 codes, mis-scaling every K-block iter.
            if (is_mma_warp) {
                if (cute::elect_one_sync()) {
                    cute::copy(tiled_copy_s2t_SFV,
                         thr_tCsSFV_s2t(_,_,_,_,read_stage_v),
                         thr_tCtSFV_s2t);
                }
                cutlass::arch::fence_view_async_tmem_store();
            }

            // WG-wide barrier: the O correction (step 9, all warps) must be
            // visible in TMEM before the MMA warp issues the accumulate=One PV
            // UMMA (step 11) that reads/accumulates O.
            cutlass::arch::NamedBarrier::sync(
                cutlass::NumThreadsPerWarpGroup,
                static_cast<uint32_t>(FP4NamedBarriers::WarpSpecializedConsumer));

            // ----------------------------------------------------------
            // Step 11: UMMA PV gemm — P * V → O in TMEM. MMA warp only.
            // Borrowed from: blockscaled GEMM mma() gemm() pattern.
            //
            // MXF4_SS: A=P (SMEM sP), B=V (SMEM sVt), C=O (TMEM).
            // accumulate=Zero first tile, One subsequently (after rescale).
            // ----------------------------------------------------------
            if (is_mma_warp) {
                pipeline_o.producer_acquire(pipe_o_producer_state);
                UMMA::ScaleOut acc_mode = is_first_tile ? UMMA::ScaleOut::Zero : UMMA::ScaleOut::One;
                tiled_mma_pv.accumulate_ = acc_mode;
                // DUCC-FIX: PV UMMA gemm runs on all 32 lanes of the MMA warp
                // (NOT inside elect_one) — same within-warp-collective reason as
                // the QK gemm in Step 3. See Step 3 DUCC-FIX comment.
                // Unroll the K mode manually — K=64 per atom, kBlockN/64
                // K-iterations per PV tile.
                CUTLASS_PRAGMA_UNROLL
                for (int k_block = 0; k_block < size<2>(tCrP); ++k_block) {
                    cute::gemm(tiled_mma_pv.with(tiled_mma_pv.accumulate_,
                                                  tCtSFA_PV(_,_,k_block),
                                                  tCtSFB_PV(_,_,k_block)),
                               tCrP(_,_,k_block,0),
                               tCrV(_,_,k_block,read_stage_v),
                               tOtO);
                    tiled_mma_pv.accumulate_ = UMMA::ScaleOut::One;
                }
                pipeline_o.producer_commit(pipe_o_producer_state);
                ++pipe_o_producer_state;

                // Release V SMEM buffer (umma_arrive — MMA warp only).
                pipeline_v.consumer_release(smem_pipe_read_v);
                tcd_mma(11);  // Step11 PV UMMA committed + V released
            }
            ++smem_pipe_read_v;

            is_first_tile = false;
        }

        // --------------------------------------------------------------
        // Step 12: Wait for the last PV UMMA, signal O ready for epilogue.
        // The epilogue (epilogue_sm100.h) reads O from TMEM, divides by
        // row_sum, converts to bf16, stores to SMEM, TMA-stores to GMEM.
        // --------------------------------------------------------------
        pipeline_o.consumer_wait(pipe_o_consumer_state);
        // O is now settled in TMEM; epilogue takes over. We do NOT release
        // pipeline_o here — the epilogue will, after it has copied O out.
        //
        // row_sum wiring: the Step 7 softmax block writes each thread's row
        // sum into softmax_fused.row_sum(0) (thread t owns row t, same layout
        // as the epilogue's SM100_TMEM_LOAD_32dp32b32x O load). kernel_sm100.h
        // passes a `[&softmax_fused](int){ return softmax_fused.row_sum(0); }`
        // lambda into CollectiveEpilogue::mma_store, which divides O by row_sum
        // in-register before the bf16 SMEM store. No cross-warpgroup transfer
        // is needed because the consumer WG performs both softmax and mma_store.
    }
};

} // namespace flash
