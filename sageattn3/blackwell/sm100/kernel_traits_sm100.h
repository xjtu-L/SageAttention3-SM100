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

// =====================================================================
// SM100 (B200, sm_100) NVFP4 attention — kernel traits.
//
// Mirrors blackwell/kernel_traits.h (the SM120 version) but swaps the
// synchronous SM120 register MMA for the asynchronous SM100 UMMA atom
// (SM100_MMA_MXF4_SS), whose A/B operands live in SMEM via descriptors
// (SS mode) and whose accumulator + scale factors live in TMEM.
//
// SCOPE: type machinery + SMEM/TMEM layout selection only. The actual
// mainloop / kernel / epilogue logic lives in the sibling Phase 3-5
// headers and is intentionally not implemented in this phase.
//
// All non-obvious choices are tagged with // REVIEW(sm100): so they can
// be revisited when the mainloop is wired up.
// =====================================================================

#pragma once

#include "cute/algorithm/copy.hpp"
#include "cute/atom/mma_atom.hpp"
#include "cute/atom/mma_traits_sm100.hpp"     // SM100_MMA_MXF4_SS
#include "cute/arch/tmem_allocator_sm100.hpp" // TMEM::Allocator1Sm
#include "cutlass/cutlass.h"
#include "cutlass/layout/layout.h"
#include "cutlass/numeric_types.h"
#include "cutlass/pipeline/pipeline.hpp"
#include "cutlass/pipeline/sm100_pipeline.hpp" // PipelineTmaUmmaAsync
#include "cutlass/gemm/collective/builders/sm100_common.inl" // sm100_smem_selector
#include "cutlass/detail/sm100_blockscaled_layout.hpp" // Sm1xxBlockScaledConfig

#include "../named_barrier.h"

using namespace cute;

// ----------------------------------------------------------------------------
// Shared memory layout. Identical in spirit to the SM120 SharedStorageQKVOwithSF
// (see blackwell/kernel_traits.h): one Q tile, multi-stage K/V tiles, scale
// factors for Q/K/V, delta_s, output tile, plus pipeline barriers.
//
// Differences from SM120:
//   * kNWarps = 8  (1 producer WG + 1 consumer WG). SM120 used 12 (1 + 2).
//   * Pipeline type is PipelineTmaUmmaAsync (UMMA-aware) rather than the
//     plain TMA-only PipelineTmaAsync, so the consumer can wait on UMMA
//     completion through the same barrier machinery.
// ----------------------------------------------------------------------------
template <
    int kStages,
    int EpiStages,
    typename Element,
    typename ElementSF,
    typename OutputType,
    typename SmemLayoutQ,
    typename SmemLayoutK,
    typename SmemLayoutV,
    typename SmemLayoutDS,
    typename SmemLayoutO,
    typename SmemLayoutP,         // P (softmax output quantized to e2m1) for PV MMA's A operand
    typename SmemLayoutSFQ,
    typename SmemLayoutSFK,
    typename SmemLayoutSFV,
    typename SmemLayoutSFP,        // P's scale factors (ue4m3) for UTCCP to TMEM
    int kMaxNTilesPV = 0,          // d=512 single-softmax P-buffer tile capacity (0 for d<=256)
    int kBlockN_ = 128             // needed to size the optional topk mask buffer
>
struct SharedStorageQKVOwithSF_sm100 : cute::aligned_struct<128, _0> {
    // Native-NVFP4 packed route (builder MXF4_NVF4 branch): allocate SMEM at
    // half-byte granularity (float_e2m1_t), carrying operands PACKED
    // two-nibbles-per-byte end-to-end. The uint8/unpacksmem expansion belongs
    // only to mixed-format MXF4F6F8 branch and corrupts tcgen05.mma SS dot-product
    // cancellation toward near-all-positive accumulators under native NVFP4 inputs.
    using SmemAllocType = cutlass::float_e2m1_t;
    alignas(1024) cute::ArrayEngine<SmemAllocType, cute::cosize_v<SmemLayoutQ>> smem_q;
    alignas(1024) cute::ArrayEngine<SmemAllocType, cute::cosize_v<SmemLayoutK>> smem_k;
    cute::ArrayEngine<ElementSF, cute::cosize_v<SmemLayoutSFQ>> smem_SFQ;
    cute::ArrayEngine<ElementSF, cute::cosize_v<SmemLayoutSFK>> smem_SFK;
    cute::ArrayEngine<ElementSF, cute::cosize_v<SmemLayoutSFV>> smem_SFV;
    alignas(1024) cute::ArrayEngine<float, cute::cosize_v<SmemLayoutDS>> smem_ds;
    alignas(1024) cute::ArrayEngine<SmemAllocType, cute::cosize_v<SmemLayoutV>> smem_v;
    // P: softmax output quantized to e2m1, written by consumer warps and read by
    // PV UMMA as its A operand (SMEM, SS mode). Same layout as Q.
    alignas(1024) cute::ArrayEngine<SmemAllocType, cute::cosize_v<SmemLayoutP>> smem_p;
    // SFP: P's scale factors. Written by consumer warps to SMEM, then UTCCP'd
    // to TMEM before PV UMMA. Same layout as SFQ.
    cute::ArrayEngine<ElementSF, cute::cosize_v<SmemLayoutSFP>> smem_SFP;
    alignas(1024) cute::ArrayEngine<OutputType, cute::cosize_v<SmemLayoutO>> smem_o;

    // P-buffer + SFP-buffer for d=512 single-softmax Phase A/B decoupling
    // (kMaxNTilesPV > 0, i.e. kHeadDim==512). Phase A writes P (e2m1) and P's
    // SF (ue4m3) for EVERY N-tile into these buffers; Phase B replays PV per
    // head_dim-chunk reading them back, avoiding a 4× QK+softmax recompute.
    // Packed cost: 8KB(P)+1KB(SFP) = 9KB per tile; kMaxNTilesPV=5 → 45KB.
    // For d<=256 (kMaxNTilesPV==0) these are 1-element placeholders, never
    // accessed — the d=128 SMEM footprint is unchanged.
    static constexpr int kPBufElems  = (kMaxNTilesPV > 0)
        ? kMaxNTilesPV * cute::cosize_v<SmemLayoutP> : 1;
    static constexpr int kSFPBufElems = (kMaxNTilesPV > 0)
        ? kMaxNTilesPV * cute::cosize_v<SmemLayoutSFP> : 1;
    // alignas only when the buffer is real (d=512); d<=256 gets alignas(1) so
    // the 1-element placeholder adds no padding and the d=128 footprint is
    // byte-identical to the pre-d512 state.
    alignas(kMaxNTilesPV > 0 ? 1024 : 1) cute::ArrayEngine<SmemAllocType, kPBufElems> smem_pbuf;
    alignas(kMaxNTilesPV > 0 ? 1024 : 1) cute::ArrayEngine<ElementSF, kSFPBufElems> smem_sfpbuf;

    // Optional per-query sparse gather mask: int8 bool [kMaxNTilesPV * kBlockN_]
    // (1 = valid, 0 = ignore). Only allocated for d=512; d<=256 gets a 1-byte
    // placeholder so the SMEM footprint stays byte-identical.
    static constexpr int kTopkMaskElems = (kMaxNTilesPV > 0) ? (kMaxNTilesPV * kBlockN_) : 1;
    alignas(kMaxNTilesPV > 0 ? 128 : 1) cute::ArrayEngine<uint8_t, kTopkMaskElems> smem_topk_mask;

    struct {
        alignas(16) typename cutlass::PipelineTmaUmmaAsync<1, Shape<_1,_1,_1>>::SharedStorage pipeline_q;
        alignas(16) typename cutlass::PipelineTmaUmmaAsync<kStages, Shape<_1,_1,_1>>::SharedStorage pipeline_k;
        alignas(16) typename cutlass::PipelineTmaUmmaAsync<kStages, Shape<_1,_1,_1>>::SharedStorage pipeline_v;
        // pipeline_s: UMMA-producer → softmax-consumer sync. The consumer WG
        // issues a QK UMMA, then producer_commit (umma_arrive) on this barrier,
        // then consumer_wait before loading S from TMEM. In the single-WG
        // design the same warp does both (1-arrive-1-wait self-sync).
        // Borrowed from: example 77 PipelineS = PipelineUmmaAsync<1>.
        alignas(16) typename cutlass::PipelineUmmaAsync<1>::SharedStorage pipeline_s;
        // pipeline_o: PV UMMA-producer → O-rescale/epilogue consumer. The PV
        // UMMA writes O to TMEM; before the next tile's O rescale (or the
        // final epilogue) reads O, we must wait for the PV UMMA to complete.
        // Borrowed from: example 77 PipelineO = PipelineUmmaAsync<2> (we use
        // 1 stage since we have no ping-pong).
        alignas(16) typename cutlass::PipelineUmmaAsync<1>::SharedStorage pipeline_o;
        alignas(16) typename flash::OrderedSequenceBarrierVarGroupSize<EpiStages, 2>::SharedStorage barrier_o;
        // TMEM base pointer returned by tcgen05.alloc. Written by the
        // consumer leader warp after allocation; read by all consumer warps.
        // Borrowed from: example 77 / blockscaled GEMM shared tmem_base_ptr.
        uint32_t tmem_base_ptr;
        int tile_count_semaphore;
    };
};

template <
    int kHeadDim_,
    int kBlockM_,
    int kBlockN_,
    int kStages_,
    int kClusterM_,
    bool BlockMean_,
    typename ElementPairType_ = cutlass::nv_float4_t<cutlass::float_e2m1_t>,
    typename ElementOut_ = cutlass::bfloat16_t
>
struct Flash_fwd_kernel_traits_sm100 {
    // ------------------------------------------------------------------
    // Basic tile / type constants. Mirrors the SM120 traits so that
    // params.h / tile_scheduler.h / softmax_fused.h can be reused as-is.
    // ------------------------------------------------------------------
    static constexpr int kBlockM = kBlockM_;
    static constexpr int kBlockN = kBlockN_;
    static constexpr int kHeadDim = kHeadDim_;
    static constexpr bool BlockMean = BlockMean_;
    static constexpr bool SmoothQ = true;
    static_assert(kHeadDim % 32 == 0);
    // kPVChunkN: per-atom N of the PV MMA = the head_dim chunk size the PV/O
    // accumulator covers in one pass. Two independent walls force PV to chunk
    // when kHeadDim=512: (1) the SM100_MMA_MXF4_SS atom caps N at 256
    // (mma_sm100_umma.hpp:1625 static_assert); (2) the TMEM O accumulator
    // (kSizeO cols) must coexist with S+SF in the 512-col TMEM budget. Both
    // resolve to the same fix: PV does kHeadDim/kPVChunkN chunked passes.
    // For kHeadDim<=256 (incl. the d=128 path) kPVChunkN == kHeadDim, so every
    // PV-related definition below is byte-identical to the pre-d512 state —
    // the d=128 regression baseline is preserved exactly.
    static constexpr int kPVChunkN = (kHeadDim == 512) ? 128 : kHeadDim;
    static constexpr int kNumPVChunks = kHeadDim / kPVChunkN;  // 1 for d<=256, 4 for d=512
    // kMaxNTiles: P-buffer capacity (max N-tiles buffered for Phase B PV
    // replay). Only used when kNumPVChunks>1 (d=512). Sized for Phase 0 dense
    // (seqlen_k<=640 -> ceil(640/128)=5 tiles) + Phase 1 gather (topk=512 ->
    // 4 tiles). Kernel must guard n_block_count <= kMaxNTiles (runtime assert
    // + compute-sanitizer) else P-buffer OOB. d<=256 passes 0 (no buffer).
    static constexpr int kMaxNTiles = (kHeadDim == 512) ? 5 : 0;
    // REVIEW(sm100): the SM100 MXF4 atom fixes M=128 per instruction, so
    // kBlockM must be 128 (the SM120 path also happened to use 128).
    static_assert(kBlockM == 128, "SM100 NVFP4 atom requires kBlockM == 128");
    static_assert(kBlockN == 64 || kBlockN == 128 || kBlockN == 192 || kBlockN == 256,
                  "SM100 MXF4 atom supports N in {64,128,192,256}");

    // REVIEW(sm100): 1 producer WG (TMA load + epilogue store) + 1 consumer
    // WG (UMMA compute). This is the simplest SM100 wiring: no ping-pong,
    // no second consumer WG. Matches the user decision in the plan.
    static constexpr int kNWarps = 8;
    static constexpr int kNThreads = kNWarps * cutlass::NumThreadsPerWarp;
    static constexpr int kClusterM = kClusterM_;
    static constexpr int kStages = kStages_;
    static constexpr int EpiStages = 1;
    static constexpr int NumSFQK = kHeadDim / 16;
    static constexpr int NumSFPV = kBlockN / 16;

    using ElementSF = cutlass::float_ue4m3_t;       // NVFP4 scale type.
    using Element = cutlass::float_e2m1_t;          // 4-bit FP (e2m1) data.
    using ElementAccum = float;
    using ElementOut = ElementOut_;
    using index_t = int64_t;
    static constexpr auto SFVectorSize = 16;        // NVFP4: 16 elements per scale.

    using TileShape_MNK = Shape<Int<kBlockM>, Int<kBlockN>, Int<kHeadDim>>;
    using ClusterShape_MNK = Shape<_1, _1, _1>;
    // AtomThrShape_MNK for PipelineTmaUmmaAsync: <1,1,1> since we use a
    // single-CTA cluster and a 1SM UMMA atom.
    using AtomThrShape_MNK = Shape<_1, _1, _1>;

    // Native-NVFP4 route (builder MXF4_NVF4 branch, sm1xx_common.inl:779-803):
    // pure e2m1×e2m1 + ue4m3 + VS16 ⇒ UseMxf8f6f4=false ⇒ mapping fn returns
    // BARE float_e2m1_t unchanged, carried PACKED two-nibbles-per-byte end-to-end.
    // The earlier single-arg derivation fell into float_e2m1_unpacksmem_t (only
    // valid under mixed-format MXF4F6F8 route) which corrupts tcgen05.mma SS
    // dot-product cancellation toward near-all-positive accumulators.
    // See plan lexical-hatching-liskov; to_CUtensorMapDataType accepts bare
    // float_e2m1_t → CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B (native packed).
    using ElementQMma = cutlass::float_e2m1_t;
    using ElementKMma = cutlass::float_e2m1_t;

    // ------------------------------------------------------------------
    // TiledMma for QK = Q * K^T and PV = P * V.
    //
    // SM100_MMA_MXF4_SS template params:
    //   <a_type, b_type, c_type, sf_type, M, N, VS,
    //    a_major, b_major, a_neg=One, b_neg=One>
    //
    //   * M=128 fixed by the atom (verified: sm100_common.inl asserts M==128
    //     for the 1SM blockscaled builder).
    //   * K=64 is fixed internally by the atom (mma_traits_sm100.hpp:4182).
    //   * N is the per-instruction N; we use kBlockN for QK and kHeadDim for PV.
    //   * VS=16 (NVFP4) places no constraint on sf_type, so float_ue4m3_t is
    //     accepted directly (static_assert at mma_traits_sm100.hpp:4191-4195).
    //   * Both operands K-major (TN layout in attention).
    //
    // The canonical SM100 NVFP4 GEMM builder constructs TiledMma via
    //     make_tiled_mma(SM100_MMA_MXF4_SS<...>{})
    // with no explicit AtomLayout / Tile (AtomLayout defaults to <1,1,1>,
    // matching ClusterShape_MNK). We mirror that here.
    // ------------------------------------------------------------------
    using MmaAtomQK = SM100_MMA_MXF4_SS<
        ElementQMma, ElementKMma, ElementAccum, ElementSF,
        kBlockM, kBlockN, SFVectorSize,
        cute::UMMA::Major::K, cute::UMMA::Major::K>;
    using MmaAtomPV = SM100_MMA_MXF4_SS<
        ElementQMma, ElementKMma, ElementAccum, ElementSF,
        kBlockM, kPVChunkN, SFVectorSize,
        cute::UMMA::Major::K, cute::UMMA::Major::K>;

    using TiledMmaQK = decltype(cute::make_tiled_mma(cute::MMA_Atom<MmaAtomQK>{}));
    using TiledMmaPV = decltype(cute::make_tiled_mma(cute::MMA_Atom<MmaAtomPV>{}));

    // TiledMMA_SF: the SF-specific TiledMMA for SFB TMA construction.
    // Borrowed from: sm100_blockscaled_mma_warpspecialized.hpp:116-118.
    //   using TiledMMA_SF = TiledMMA<MMA_Atom<typename TiledMma::MMA_ScaleFactor>, ...>;
    // MMA_ScaleFactor rounds N up to 128 (mma_traits_sm100.hpp:3333-3335).
    // This is REQUIRED for make_tma_atom_B_sm100 to pass the
    // "TMA requires CTA_Tile and SLayout top-level size equivalence" assertion.
    using TiledMMA_SF_QK = decltype(cute::make_tiled_mma(cute::MMA_Atom<typename TiledMmaQK::MMA_ScaleFactor>{}));
    using TiledMMA_SF_PV = decltype(cute::make_tiled_mma(cute::MMA_Atom<typename TiledMmaPV::MMA_ScaleFactor>{}));

    // TileShape_SF: the SF-adjusted tile shape for SFB TMA construction.
    // Borrowed from: sm100_blockscaled_mma_warpspecialized.hpp:137-142.
    //   CTA_N_SF = ceil_div(N, Blk_MN) * Blk_MN;  // round N up to 128
    //   TileShape_SF = (M, CTA_N_SF * size<2>(ThrLayoutVMNK), K);
    // For 1-CTA cluster, size<2>(ThrLayoutVMNK) = 1.
    static constexpr int CTA_N_SF_QK = cutlass::ceil_div(kBlockN, 128) * 128;
    static constexpr int CTA_N_SF_PV = cutlass::ceil_div(kPVChunkN, 128) * 128;
    using TileShape_SF_QK = Shape<Int<kBlockM>, Int<CTA_N_SF_QK>, Int<kHeadDim>>;
    using TileShape_SF_PV = Shape<Int<kBlockM>, Int<CTA_N_SF_PV>, Int<kBlockN>>;

    static constexpr int MMA_NSF = size<2>(typename TiledMmaQK::AtomShape_MNK{}) / SFVectorSize;

    // ------------------------------------------------------------------
    // GMEM copy: TMA (same SM90_TMA_LOAD atoms as SM120; TMA is
    // architecturally identical on SM100 for the load path).
    // ------------------------------------------------------------------
    using GmemTiledCopy = SM90_TMA_LOAD;
    using GmemTiledCopySF = SM90_TMA_LOAD;

    // ------------------------------------------------------------------
    // SMEM layouts for Q / K / V data tiles.
    //
    // sm100_smem_selector<major, Element, BLK_MN, BLK_K>() returns the
    // largest UMMA-compatible SMEM layout atom that fits the tile.
    //   * Q: (BLK_MN=kBlockM, BLK_K=kHeadDim)            -> (M, K) tile
    //   * K: (BLK_MN=kBlockN, BLK_K=kHeadDim)            -> (N, K) tile, staged
    //   * V: (BLK_MN=kHeadDim, BLK_K=kBlockN)            -> V is stored transposed
    //
    // SMEM layout atoms use SmemAllocType (uint8_t), NOT Element (float_e2m1_t)
    // or ElementQMma (float_e2m1_unpacksmem_t). The 8-bit allocation type gives
    // the correct cosize for unpacked SMEM storage (one 4-bit FP4 value per
    // byte). The TMA hardware unpacks 4-bit gmem data to 8-bit SMEM via the
    // ElementQMma TMA internal type. Borrowed from:
    //   sm100_blockscaled_umma_builder.inl:176,206-207.
    //
    // SMEM layouts use UMMA::tile_to_mma_shape (NOT plain tile_to_shape)
    // because the SM100 MXF4 UMMA atom's make_fragment_A/B requires the
    // SMEM tensor to be in MMA-partitioned form: ((MMA_TILE_M, MMA_TILE_K),
    // MMA_M, MMA_K, PIPE) — rank 4. Borrowed from:
    //   sm100_blockscaled_mma_warpspecialized.hpp:220-228.
    // ------------------------------------------------------------------
    using SmemAllocType = cutlass::float_e2m1_t;  // native-NVFP4 packed (builder MXF4_NVF4)

    // ------------------------------------------------------------------
    // NVFP4 SMEM swizzle atom selection (K-major).
    //
    // Use the canonical CUTLASS selector, exactly as the blockscaled GEMM
    // builder does (sm100_blockscaled_umma_builder.inl:206-223): the atom is
    // parameterised by the 8-bit SmemAllocType (uint8_t) because MXF4 SMEM
    // operands are stored 4->8-bit *unpacked*. The selector returns the largest
    // K-major swizzle whose K-extent divides BLK_K.
    //
    // This is REQUIRED for the format-14 (16U4_ALIGN16B) TMA descriptor to be
    // valid. The CUDA driver imposes THREE unconditional constraints on that
    // format (cuda.h:24104,24123,24171):
    //   * globalDim[0] (innermost = K/head_dim) must be a multiple of 128
    //   * boxDim[0] must be EXACTLY 128 (in U4 element count)
    //   * swizzle must be one of {NONE, 128B, 128B_ATOM_32B}; 32B/64B rejected
    // For BLK_K == 128 the selector picks Layout_K_SW128_Atom<uint8_t>, whose
    // K-extent is 128 uint8 elements -> box[0] = 128 U4 (= 64 B inner, <= the
    // 128 B SW128 span, which cuda.h:24146 allows). That satisfies all three.
    //
    // NOTE: for BLK_K == 64 (head_dim=64) the selector would pick SW64 with
    // box[0]=64, which violates boxDim[0]==128 AND globalDim[0]%128==0. NVFP4
    // TMA (ALIGN16B) is therefore only usable when the innermost K tile is a
    // multiple of 128 — head_dim=64 requires padding K to 128 (handled by the
    // dispatch / a padded gmem view), not a swizzle tweak.
    // ------------------------------------------------------------------
    // Q: A-operand of QK MMA. K-major, innermost K = kHeadDim.
    using SmemLayoutAtomQ = decltype(cutlass::gemm::collective::detail::sm100_smem_selector<
        cute::UMMA::Major::K, SmemAllocType, Int<kBlockM>, Int<kHeadDim>>());
    // K: B-operand of QK MMA. K-major, innermost K = kHeadDim.
    using SmemLayoutAtomK = decltype(cutlass::gemm::collective::detail::sm100_smem_selector<
        cute::UMMA::Major::K, SmemAllocType, Int<kBlockN>, Int<kHeadDim>>());
    // V is stored transposed ((N=kPVChunkN, K=kBlockN)); innermost K = kBlockN.
    // N=kPVChunkN (==kHeadDim for d<=256): the PV B-operand tile width matches
    // the chunked PV accumulator (kSizeO=kPVChunkN). For d=512 this loads V in
    // 128-wide head_dim slices, one per PV chunk.
    using SmemLayoutAtomV = decltype(cutlass::gemm::collective::detail::sm100_smem_selector<
        cute::UMMA::Major::K, SmemAllocType, Int<kPVChunkN>, Int<kBlockN>>());

    // partition_shape_A/B → ((MMA_TILE_M, MMA_TILE_K), MMA_M, MMA_K).
    // Borrowed from: sm100_blockscaled_mma_warpspecialized.hpp:129-133.
    // K-major → Step<_1,_2,_3> (matching blockscaled GEMM for K-major).
    using MmaShapeA_MK_QK = decltype(cute::partition_shape_A(TiledMmaQK{},
        make_shape(Int<kBlockM>{}, Int<kHeadDim>{})));
    using MmaShapeB_NK_QK = decltype(cute::partition_shape_B(TiledMmaQK{},
        make_shape(Int<kBlockN>{}, Int<kHeadDim>{})));
    using MmaShapeA_MK_PV = decltype(cute::partition_shape_A(TiledMmaPV{},
        make_shape(Int<kBlockM>{}, Int<kBlockN>{})));
    using MmaShapeB_NK_PV = decltype(cute::partition_shape_B(TiledMmaPV{},
        make_shape(Int<kPVChunkN>{}, Int<kBlockN>{})));

    // Q: A-operand of QK MMA, loaded once per m_block (no PIPE staging).
    // Borrowed from: sm100_blockscaled_mma_warpspecialized.hpp:220-223.
    using SmemLayoutQ = decltype(cute::UMMA::tile_to_mma_shape(
        SmemLayoutAtomQ{},
        append(MmaShapeA_MK_QK{}, Int<1>{}),
        Step<_1,_2,_3>{}));
    // K: B-operand of QK MMA, staged with kStages.
    using SmemLayoutK = decltype(cute::UMMA::tile_to_mma_shape(
        SmemLayoutAtomK{},
        append(MmaShapeB_NK_QK{}, Int<kStages>{}),
        Step<_1,_2,_3>{}));
    // V: B-operand of PV MMA, stored transposed ((N=kHeadDim, K=kBlockN)).
    // SmemLayoutV == SmemLayoutVt on SM100 (UMMA reads via descriptor).
    using SmemLayoutV = decltype(cute::UMMA::tile_to_mma_shape(
        SmemLayoutAtomV{},
        append(MmaShapeB_NK_PV{}, Int<kStages>{}),
        Step<_1,_2,_3>{}));
    using SmemLayoutVt = SmemLayoutV;

    // delta_s layout: (kBlockM, kBlockN, kStages) — same as SM120.
    using SmemLayoutAtomDS = Layout<Shape<Int<kBlockM>, Int<kBlockN>>, Stride<_0, _1>>;
    using SmemLayoutDS =
        decltype(tile_to_shape(SmemLayoutAtomDS{},
            make_shape(shape<0>(TileShape_MNK{}), shape<1>(TileShape_MNK{}), Int<kStages>{})));

    // ------------------------------------------------------------------
    // SMEM copy atoms.
    //
    // REVIEW(sm100): For SM100 UMMA in SS mode, A/B are addressed via SMEM
    // descriptors built from the smem base pointer — there is no per-thread
    // LDSM copy into registers. The SmemCopyAtomQ/KV atoms below are kept
    // only for potential auxiliary uses (e.g. quantization of P to e2m1
    // before the PV MMA, which still needs to write P to SMEM). The actual
    // UMMA operand copies are descriptor-based and use no Copy_Atom.
    // ------------------------------------------------------------------
    using SmemCopyAtomQ = Copy_Atom<SM75_U32x4_LDSM_N, Element>;
    using SmemCopyAtomKV = Copy_Atom<SM75_U32x4_LDSM_N, Element>;
    using SmemCopyAtomSF = Copy_Atom<UniversalCopy<ElementSF>, ElementSF>;
    using SmemCopyAtomDS = Copy_Atom<UniversalCopy<float>, float>;

    // ------------------------------------------------------------------
    // Scale-factor SMEM layouts.
    //
    // SM100 UMMA MXF4 atom requires SF with Blk_MN=128 (matching M=128),
    // which is provided by cutlass::detail::Sm1xxBlockScaledConfig<16>.
    // The SM120 flash::BlockScaledConfig (Blk_MN=64) is INCOMPATIBLE with
    // the SM100 UMMA atom — it fails the "Expected an MMA-SF partitioned
    // tensor" static_assert in mma_traits_sm100_frag.hpp.
    //
    // NOTE(sm100): The gmem SF layout produced by the quantization kernel
    // (fp4_quantization_4d.cu::scaled_fp4_quant*) is the SM120
    // flash::BlockScaledConfig arrangement (Blk_MN=64, 4D). The SM100 UMMA
    // atom + TMA load here expect the Sm1xxBlockScaledConfig arrangement
    // (Blk_MN=128, 3D). The mismatch is reconciled at runtime by
    // repack_sf_alloc() in fp4_quantization_4d.cu (exposed as repack_sf via
    // api.py), which repacks the SM120 Blk_MN=64 SF tensor into the SM100
    // Blk_MN=128 3D layout before the kernel launch. Compilation succeeds
    // because Sm1xxBlockScaledConfig is self-consistent.
    //
    // SFQ: SFA for QK MMA (Q's SF, A operand). TileShape = (M,N,K) = (kBlockM, kBlockN, kHeadDim).
    // SFK: SFB for QK MMA (K's SF, B operand).
    // SFP: SFA for PV MMA (P's SF, A operand). PV TileShape = (kBlockM, kHeadDim, kBlockN).
    // SFV: SFB for PV MMA (V's SF, B operand).
    // ------------------------------------------------------------------
    using Sm1xxBlkScaledConfig = cutlass::detail::Sm1xxBlockScaledConfig<SFVectorSize>;
    using BlkScaledConfig = Sm1xxBlkScaledConfig;  // alias for SM120-borrowed code
    using SfAtom = typename Sm1xxBlkScaledConfig::SfAtom;

    // 3D gmem SF layout (M, K, L) using the Sm1xx SfAtom (Blk_MN=128).
    // Borrowed from: sm100_blockscaled_mma_warpspecialized.hpp LayoutSFA/SFB,
    //   which use Sm1xxBlockScaledConfig::tile_atom_to_shape_SFA/SFB to produce
    //   a 3D (M, K, L) layout. The 4D (Seqlen, Dim, Head, Batch) layout from
    //   SM120 is INCOMPATIBLE with make_tma_atom_A/B_sm100 — it triggers
    //   "TMA requires CTA_Tile and SLayout top-level size equivalence" and
    //   "Could not find a common tile-gmem vectorization" assertions.
    //   Head and Batch are linearized into L = Head * Batch.
    //
    // NOTE(sm100): The gmem SF layout from the quantization kernel
    // (fp4_quantization_4d.cu) currently uses flash::BlockScaledConfig
    // (Blk_MN=64, 4D). This is a KNOWN RUNTIME incompatibility — the
    // quantization kernel must be updated to produce the Blk_MN=128 3D
    // gmem layout for functional correctness.
    using LayoutSF = decltype(tile_to_shape(SfAtom{},
        make_shape(int32_t(0), int32_t(0), int32_t(0)), Step<_2,_1,_3>{}));

    // QK MMA tile shape: (M=kBlockM, N=kBlockN, K=kHeadDim)
    using SmemLayoutAtomSFQ = decltype(Sm1xxBlkScaledConfig::deduce_smem_layoutSFA(TiledMmaQK{}, TileShape_MNK{}));
    using SmemLayoutAtomSFK = decltype(Sm1xxBlkScaledConfig::deduce_smem_layoutSFB(TiledMmaQK{}, TileShape_MNK{}));

    // PV MMA tile shape: (M=kBlockM, N=kPVChunkN, K=kBlockN)
    // P is the A operand: (M, K) = (kBlockM, kBlockN)
    // V is the B operand: (N, K) = (kPVChunkN, kBlockN)
    using TileShape_MNK_PV = Shape<Int<kBlockM>, Int<kPVChunkN>, Int<kBlockN>>;
    using SmemLayoutAtomSFP = decltype(Sm1xxBlkScaledConfig::deduce_smem_layoutSFA(TiledMmaPV{}, TileShape_MNK_PV{}));
    using SmemLayoutAtomSFV = decltype(Sm1xxBlkScaledConfig::deduce_smem_layoutSFB(TiledMmaPV{}, TileShape_MNK_PV{}));
    // SFVt: same as SFV but with stages dimension appended (for TMA load staging).
    using SmemLayoutAtomSFVt = SmemLayoutAtomSFV;

    // P (softmax output) layouts: P is (kBlockM, kBlockN) quantized to e2m1,
    // used as the A operand of PV UMMA (SS mode). Same layout type as Q but
    // with (M, K) = (kBlockM, kBlockN) instead of (kBlockM, kHeadDim).
    // Uses UMMA::tile_to_mma_shape for rank-4 MMA-partitioned form.
    using SmemLayoutAtomP = decltype(cutlass::gemm::collective::detail::sm100_smem_selector<
        cute::UMMA::Major::K, SmemAllocType, Int<kBlockM>, Int<kBlockN>>());
    using SmemLayoutP = decltype(cute::UMMA::tile_to_mma_shape(
        SmemLayoutAtomP{},
        append(MmaShapeA_MK_PV{}, Int<1>{}),
        Step<_1,_2,_3>{}));

    using SmemLayoutSFQ = decltype(make_layout(shape(SmemLayoutAtomSFQ{}), stride(SmemLayoutAtomSFQ{})));
    using SmemLayoutSFK = decltype(make_layout(
        append(shape(SmemLayoutAtomSFK{}), Int<kStages>{}),
        append(stride(SmemLayoutAtomSFK{}), size(filter_zeros(SmemLayoutAtomSFK{})))
    ));
    using SmemLayoutSFV = decltype(make_layout(
        append(shape(SmemLayoutAtomSFV{}), Int<kStages>{}),
        append(stride(SmemLayoutAtomSFV{}), size(filter_zeros(SmemLayoutAtomSFV{})))
    ));
    using SmemLayoutSFVt = SmemLayoutSFV;
    using SmemLayoutSFP = decltype(make_layout(shape(SmemLayoutAtomSFP{}), stride(SmemLayoutAtomSFP{})));

    // ------------------------------------------------------------------
    // Output SMEM layout: O is (kBlockM, kPVChunkN) of ElementOut, then
    // TMA-stored to gmem. For d=512 the epilogue stores one kPVChunkN-wide
    // chunk at a time (kNumPVChunks passes); O SMEM holds a single chunk.
    // For d<=256 kPVChunkN==kHeadDim so this is the original (kBlockM,kHeadDim).
    // Reuse the SM90 ss_smem_selector.
    // ------------------------------------------------------------------
    using SmemLayoutAtomO = decltype(cutlass::gemm::collective::detail::ss_smem_selector<
        GMMA::Major::K, ElementOut,
        Int<kBlockM>, Int<kPVChunkN>>());
    using SmemLayoutO = decltype(tile_to_shape(SmemLayoutAtomO{},
        make_shape(Int<kBlockM>{}, Int<kPVChunkN>{}), Step<_1, _2>{}));

    // ------------------------------------------------------------------
    // P SMEM layout: P is the softmax output quantized to e2m1 (FP4),
    // shape (kBlockM, kBlockN), used as the A operand of PV UMMA (SS mode).
    // Defined above via SmemLayoutAtomP / SmemLayoutP.
    //
    // SFP SMEM layout: P's scale factors. Same as SmemLayoutSFP defined above
    // (derived from Sm1xxBlockScaledConfig::deduce_smem_layoutSFA for PV MMA).
    // ------------------------------------------------------------------

    using SharedStorage = SharedStorageQKVOwithSF_sm100<kStages, EpiStages, Element, ElementSF, ElementOut,
        SmemLayoutQ, SmemLayoutK, SmemLayoutV, SmemLayoutDS,
        SmemLayoutO, SmemLayoutP, SmemLayoutSFQ, SmemLayoutSFK, SmemLayoutSFVt, SmemLayoutSFP,
        kMaxNTiles, kBlockN>;

    // ------------------------------------------------------------------
    // Pipelines. PipelineTmaUmmaAsync exposes the same SharedStorage /
    // PipelineState interface as PipelineTmaAsync but is the correct type
    // for UMMA consumer waits on SM100.
    // ------------------------------------------------------------------
    using MainloopPipeline = cutlass::PipelineTmaUmmaAsync<kStages, AtomThrShape_MNK>;
    using PipelineState = typename MainloopPipeline::PipelineState;
    using MainloopPipelineQ = cutlass::PipelineTmaUmmaAsync<1, AtomThrShape_MNK>;
    using PipelineParamsQ = typename MainloopPipelineQ::Params;
    using PipelineStateQ = typename MainloopPipelineQ::PipelineState;
    // pipeline_s: UMMA→softmax sync (see SharedStorage comment). Borrowed
    // from example 77's PipelineS = PipelineUmmaAsync<1>.
    using MainloopPipelineS = cutlass::PipelineUmmaAsync<1>;
    using PipelineStateS = typename MainloopPipelineS::PipelineState;
    // pipeline_o: PV UMMA → O-rescale/epilogue sync. Borrowed from example
    // 77's PipelineO (we use 1 stage, no ping-pong).
    using MainloopPipelineO = cutlass::PipelineUmmaAsync<1>;
    using PipelineStateO = typename MainloopPipelineO::PipelineState;
    using EpilogueBarrier = typename flash::OrderedSequenceBarrierVarGroupSize<EpiStages, 2>;

    // ------------------------------------------------------------------
    // TMEM allocator. Single-SM (1SM) atom, since ClusterShape=<1,1,1> and
    // we use the 1SM MMA atom. The actual allocation happens in
    // kernel_sm100.h (Phase 4); the type is exposed here so the kernel can
    // pick it up through Ktraits.
    //
    // TMEM column budget (512 columns total on SM100):
    //   Layout pattern borrowed from: example 77's TmemAllocation enum
    //   (sm100_fmha_fwd_mainloop_tma_warpspecialized.hpp)
    //
    //   * S (QK acc)     : [0,             kBlockN)              ~128 cols (scratch, per N-tile)
    //   * O (PV acc)     : [kBlockN,       kBlockN + kHeadDim)   ~64-128 cols (persistent)
    //   * SF_QK_A (Q's SF): after O, ~kBlockM/16 cols
    //   * SF_QK_B (K's SF): after SF_QK_A, ~kBlockN/16 cols
    //   * SF_PV_A (P's SF): after SF_QK_B, ~kBlockM/16 cols
    //   * SF_PV_B (V's SF): after SF_PV_A, ~kHeadDim/16 cols
    // Total well under 512. Exact offsets computed at runtime via
    // find_tmem_tensor_col_offset (borrowed from blockscaled GEMM pattern).
    //
    // Note: SF TMEM addresses are special — the top 2 bits encode the SF ID
    // which is baked into the instruction descriptor. The allocation must
    // ensure SF addresses don't collide in those bits.
    // ------------------------------------------------------------------
    using TmemAllocator = cute::TMEM::Allocator1Sm;

    // TMEM allocation offsets. These are column indices within the 512-col TMEM.
    // Borrowed from: example 77 TmemAllocation enum pattern.
    //
    // Layout (single consumer WG, no ping-pong):
    //   S  (QK acc, float 128×kBlockN)       : [0,            kBlockN)
    //   O  (PV acc, float 128×kPVChunkN)     : [kBlockN,      kBlockN + kPVChunkN)
    //   SF region (for UTCCP destinations): after O, offsets computed at
    //   runtime via find_tmem_tensor_col_offset (borrowed from blockscaled
    //   GEMM set_tmem_offsets). SF offsets are NOT static because they depend
    //   on the TMEM SF fragment layout (FrgTypeSFA/SFB).
    // For d=512: O is a single 128-col chunk (kPVChunkN=128); the kNumPVChunks
    // PV passes reuse the same O TMEM region (chunk store + re-zero per chunk).
    // TMEM budget (Phase -1 probe, tmem_probe.cu): S(128)+O(128)+SF(80)=336/512.
    enum TmemAlloc : uint32_t {
        kSizeS = kBlockN,        // S accumulator: (128, kBlockN) float
        kSizeO = kPVChunkN,      // O accumulator: (128, kPVChunkN) float (chunk for d=512)
        S_BASE = 0,              // S starts at column 0
        O_BASE = kSizeS,         // O starts right after S
        // SF_BASE: SFA_QK / SFB_QK / SFA_PV / SFB_PV are laid out
        // sequentially starting here, with each one's size determined at
        // runtime by find_tmem_tensor_col_offset of the previous tensor.
        // Borrowed from: blockscaled GEMM set_tmem_offsets() chain in
        // sm100_blockscaled_mma_warpspecialized.hpp:674-681.
        SF_BASE = O_BASE + kSizeO,
    };
};
