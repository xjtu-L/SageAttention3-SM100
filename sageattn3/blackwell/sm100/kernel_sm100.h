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
// SM100 (B200, sm_100) NVFP4 attention — entry kernel.
//
// Warp specialization (8 warps = 2 warp groups):
//   * WG0 (warps 0-3) = Producer: TMA load Q/K/V + epilogue TMA store
//   * WG1 (warps 4-7) = Consumer: UMMA + softmax + O rescale + epilogue
//                         mma_store (TMEM O → SMEM)
//
// Borrowed from:
//   * Overall warp-role / reg-alloc / scheduler loop structure:
//       SM120 kernel_ws.h (compute_attn_ws)
//   * TMEM allocation sequence (tcgen05.alloc + dealloc):
//       blockscaled GEMM sm100_gemm_tma_warpspecialized.hpp:725-803
//   * Pipeline construction (pipeline_q/k/v + pipeline_s + pipeline_o):
//       SM120 kernel_ws.h:101-134 + example 77 PipelineS/PipelineO usage
//
// Key SM100 differences from SM120:
//   * TMEM is allocated at kernel entry (tcgen05.alloc, 512 cols) and freed
//     at exit (tcgen05.dealloc). The base pointer is shared via SMEM.
//   * Two extra pipelines (pipeline_s, pipeline_o) sync UMMA completion
//     to the softmax / O-rescale / epilogue stages. See mainloop_sm100.h.
//   * Consumer passes tmem_base_ptr into mma(); O is NOT a register tensor.
// ======================================================================

#pragma once

#include "cute/tensor.hpp"

#include <cutlass/cutlass.h>
#include <cutlass/arch/reg_reconfig.h>
#include <cutlass/array.h>
#include <cutlass/numeric_types.h>
#include "cutlass/pipeline/pipeline.hpp"
#include "cute/arch/tmem_allocator_sm100.hpp"

#include "../params.h"
#include "../utils.h"
#include "../tile_scheduler.h"
#include "../named_barrier.h"
#include "../softmax_fused.h"
#include "kernel_traits_sm100.h"
#include "mainloop_sm100.h"
#include "epilogue_sm100.h"

namespace flash {

using namespace cute;

template <typename Ktraits, bool Is_causal, typename TileScheduler>
__global__ void __launch_bounds__(Ktraits::kNWarps * cutlass::NumThreadsPerWarp, 1)
    compute_attn_sm100(CUTE_GRID_CONSTANT Flash_fwd_params const params,
                        CUTE_GRID_CONSTANT typename CollectiveMainloopFwdSm100<Ktraits, Is_causal>::Params const mainloop_params,
                        CUTE_GRID_CONSTANT typename CollectiveEpilogueFwdSm100<Ktraits>::Params const epilogue_params,
                        CUTE_GRID_CONSTANT typename TileScheduler::Params const scheduler_params
                        ) {

    using Element = typename Ktraits::Element;
    using ElementAccum = typename Ktraits::ElementAccum;
    using TileShape_MNK = typename Ktraits::TileShape_MNK;
    using ClusterShape = typename Ktraits::ClusterShape_MNK;
    using TiledMmaPV = typename Ktraits::TiledMmaPV;

    static constexpr int NumMmaThreads = cutlass::NumThreadsPerWarpGroup;  // 128 (consumer WG)
    static constexpr int NumCopyThreads = cutlass::NumThreadsPerWarpGroup; // 128 (producer WG)
    static constexpr int kBlockM = Ktraits::kBlockM;

    using CollectiveMainloop = CollectiveMainloopFwdSm100<Ktraits, Is_causal>;
    using CollectiveEpilogue = CollectiveEpilogueFwdSm100<Ktraits>;

    using MainloopPipeline = typename Ktraits::MainloopPipeline;
    using PipelineParams   = typename MainloopPipeline::Params;
    using PipelineState    = typename MainloopPipeline::PipelineState;
    using MainloopPipelineQ = typename Ktraits::MainloopPipelineQ;
    using PipelineParamsQ  = typename Ktraits::PipelineParamsQ;
    using PipelineStateQ   = typename Ktraits::PipelineStateQ;
    using MainloopPipelineS = typename Ktraits::MainloopPipelineS;
    using PipelineStateS   = typename Ktraits::PipelineStateS;
    using MainloopPipelineO = typename Ktraits::MainloopPipelineO;
    using PipelineStateO   = typename Ktraits::PipelineStateO;
    using EpilogueBarrier  = typename Ktraits::EpilogueBarrier;
    using TmemAllocator    = typename Ktraits::TmemAllocator;

    // ------------------------------------------------------------------
    // Warp roles — borrowed from SM120 kernel_ws.h:70-80.
    // 2 WGs: WG0 = Producer, WG1 = Consumer.
    // ------------------------------------------------------------------
    enum class WarpGroupRole {
        Producer = 0,
        Consumer = 1
    };
    enum class ProducerWarpRole {
        Mainloop = 0,
        Epilogue = 1,
        Warp2 = 2,
        Warp3 = 3
    };

    extern __shared__ char shared_memory[];
    auto &shared_storage = *reinterpret_cast<typename Ktraits::SharedStorage*>(shared_memory);

    int const lane_predicate = cute::elect_one_sync();
    int const warp_idx = cutlass::canonical_warp_idx_sync();
    int warp_group_idx = cutlass::canonical_warp_group_idx();
    int const warp_group_thread_idx = threadIdx.x % cutlass::NumThreadsPerWarpGroup;
    int warp_idx_in_warp_group = warp_idx % cutlass::NumWarpsPerWarpGroup;
    auto warp_group_role = WarpGroupRole(warp_group_idx);
    auto producer_warp_role = ProducerWarpRole(warp_idx_in_warp_group);

    // Issue TMA descriptor prefetch from a single thread.
    // Borrowed from: SM120 kernel_ws.h:94-97.
    if (warp_idx == 0 && lane_predicate) {
        CollectiveMainloop::prefetch_tma_descriptors(mainloop_params);
        CollectiveEpilogue::prefetch_tma_descriptors(epilogue_params);
    }

    // ------------------------------------------------------------------
    // Pipeline construction — borrowed from SM120 kernel_ws.h:101-134,
    // plus pipeline_s / pipeline_o (SM100-only, see mainloop_sm100.h).
    // ------------------------------------------------------------------
    PipelineParams pipeline_params_v;
    pipeline_params_v.transaction_bytes = CollectiveMainloop::TmaTransactionBytesV;
    pipeline_params_v.role = warp_group_role == WarpGroupRole::Producer
        ? MainloopPipeline::ThreadCategory::Producer
        : MainloopPipeline::ThreadCategory::Consumer;
    pipeline_params_v.is_leader = warp_group_thread_idx == 0;
    pipeline_params_v.num_consumers = NumMmaThreads;

    PipelineParams pipeline_params_k;
    pipeline_params_k.transaction_bytes = CollectiveMainloop::TmaTransactionBytesK;
    pipeline_params_k.role = warp_group_role == WarpGroupRole::Producer
        ? MainloopPipeline::ThreadCategory::Producer
        : MainloopPipeline::ThreadCategory::Consumer;
    pipeline_params_k.is_leader = warp_group_thread_idx == 0;
    pipeline_params_k.num_consumers = NumMmaThreads;

    PipelineParamsQ pipeline_params_q;
    pipeline_params_q.transaction_bytes = CollectiveMainloop::TmaTransactionBytesQ;
    pipeline_params_q.role = warp_group_role == WarpGroupRole::Producer
        ? MainloopPipelineQ::ThreadCategory::Producer
        : MainloopPipelineQ::ThreadCategory::Consumer;
    pipeline_params_q.is_leader = warp_group_thread_idx == 0;
    pipeline_params_q.num_consumers = NumMmaThreads;

    // pipeline_k construction calls fence_barrier_init() (borrowed from
    // SM120 kernel_ws.h:125-128 comment — relying on pipeline_k for the
    // init fence).
    MainloopPipelineQ pipeline_q(shared_storage.pipeline_q, pipeline_params_q, ClusterShape{});
    MainloopPipeline  pipeline_k(shared_storage.pipeline_k, pipeline_params_k, ClusterShape{});
    MainloopPipeline  pipeline_v(shared_storage.pipeline_v, pipeline_params_v, ClusterShape{});

    // pipeline_s / pipeline_o: UMMA→consumer sync (SM100-only).
    // Borrowed from: example 77 PipelineS/PipelineO construction. Both are
    // PipelineUmmaAsync<1> (impl = PipelineAsync<1>).
    //
    // Barrier arrival counts (CRITICAL — mismatched counts deadlock):
    //   * full_barrier  (producer side): arrived by producer_commit →
    //     umma_arrive (tcgen05.commit), a SINGLE arrival. So
    //     producer_arv_count = 1 (the default).
    //   * empty_barrier (consumer side): arrived by consumer_release, which
    //     ALL NumMmaThreads (128) consumer-WG threads call. So
    //     consumer_arv_count MUST be NumMmaThreads — else the empty barrier's
    //     phase flips 128× per tile instead of once and producer_acquire
    //     desyncs → hang. Example 77 uses the same pattern
    //     (consumer_arv_count = NumWarps*32; producer_arv_count default for
    //     the umma-driven full barrier).
    // The single consumer WG both issues (producer_commit) and waits
    // (consumer_wait); role = Producer only affects the 2SM tmem mask path
    // (unused here, 1SM) and the NDEBUG-gated role assert.
    typename MainloopPipelineS::Params pipeline_params_s;
    pipeline_params_s.role = MainloopPipelineS::ThreadCategory::Producer;
    pipeline_params_s.consumer_arv_count = NumMmaThreads;
    MainloopPipelineS pipeline_s(shared_storage.pipeline_s, pipeline_params_s, ClusterShape{});

    typename MainloopPipelineO::Params pipeline_params_o;
    pipeline_params_o.role = MainloopPipelineO::ThreadCategory::Producer;
    pipeline_params_o.consumer_arv_count = NumMmaThreads;
    MainloopPipelineO pipeline_o(shared_storage.pipeline_o, pipeline_params_o, ClusterShape{});

    // Epilogue barrier (consumer mma_store ↔ producer tma_store).
    // Borrowed from: SM120 kernel_ws.h:130-134.
    uint32_t epilogue_barrier_group_size_list[2] = {cutlass::NumThreadsPerWarp, NumMmaThreads};
    typename EpilogueBarrier::Params params_epilogue_barrier;
    params_epilogue_barrier.group_id = (warp_group_role == WarpGroupRole::Producer);
    params_epilogue_barrier.group_size_list = epilogue_barrier_group_size_list;
    EpilogueBarrier barrier_o(shared_storage.barrier_o, params_epilogue_barrier);

    CollectiveMainloop collective_mainloop;
    CollectiveEpilogue collective_epilogue;
    __syncthreads();

    // ==================================================================
    // PRODUCER WG (warps 0-3)
    // Borrowed from: SM120 kernel_ws.h:140-167.
    // ==================================================================
    if (warp_group_role == WarpGroupRole::Producer) {
        cutlass::arch::warpgroup_reg_dealloc<24>();
        TileScheduler scheduler;

        if (producer_warp_role == ProducerWarpRole::Mainloop) {  // Load Q, K, V
            PipelineStateQ smem_pipe_write_q = cutlass::make_producer_start_state<MainloopPipelineQ>();
            PipelineState  smem_pipe_write_k = cutlass::make_producer_start_state<MainloopPipeline>();
            PipelineState  smem_pipe_write_v = cutlass::make_producer_start_state<MainloopPipeline>();

            int work_idx = 0;
            for (auto work_tile_info = scheduler.get_initial_work();
                 work_tile_info.is_valid(scheduler_params);
                 work_tile_info = scheduler.get_next_work(scheduler_params, work_tile_info)) {
                int tile_count_semaphore = 0;
                collective_mainloop.load(mainloop_params, scheduler_params,
                                         pipeline_q, pipeline_k, pipeline_v,
                                         smem_pipe_write_q, smem_pipe_write_k, smem_pipe_write_v,
                                         shared_storage, work_tile_info, work_idx, tile_count_semaphore);
            }
            collective_mainloop.load_tail(pipeline_q, pipeline_k, pipeline_v,
                                          smem_pipe_write_q, smem_pipe_write_k, smem_pipe_write_v);
        } else if (producer_warp_role == ProducerWarpRole::Epilogue) {
            for (auto work_tile_info = scheduler.get_initial_work();
                 work_tile_info.is_valid(scheduler_params);
                 work_tile_info = scheduler.get_next_work(scheduler_params, work_tile_info)) {
                // d=512: one TMA store per head_dim chunk (kNumPVChunks=4),
                // handshake with the consumer's per-chunk mma_store inside
                // mma() Phase B. d<=256: single store (kNumPVChunks==1).
                if constexpr (Ktraits::kHeadDim == 512) {
                    #pragma unroll 1
                    for (int d_chunk = 0; d_chunk < Ktraits::kNumPVChunks; ++d_chunk) {
                        barrier_o.wait();
                        collective_epilogue.tma_store(shared_storage, epilogue_params,
                                                      work_tile_info, scheduler_params,
                                                      threadIdx.x, d_chunk);
                        collective_epilogue.store_tail();
                        barrier_o.arrive();
                    }
                } else {
                    barrier_o.wait();
                    collective_epilogue.tma_store(shared_storage, epilogue_params, work_tile_info, scheduler_params, threadIdx.x);
                    collective_epilogue.store_tail();
                    barrier_o.arrive();
                }
            }
        }
    }
    // ==================================================================
    // CONSUMER WG (warps 4-7)
    // ==================================================================
    else if (warp_group_role == WarpGroupRole::Consumer) {
        cutlass::arch::warpgroup_reg_alloc<232>();

        // --------------------------------------------------------------
        // TMEM allocation.
        // Borrowed from: blockscaled GEMM
        //   sm100_gemm_tma_warpspecialized.hpp:725-731.
        // Only the leader warp of the consumer WG issues tcgen05.alloc;
        // the result (a column base pointer) is written to SMEM and read
        // by all consumer warps after __syncwarp + a barrier.
        // --------------------------------------------------------------
        TmemAllocator tmem_allocator;
        // tcgen05.alloc is `.sync.aligned` — it is a WARP-WIDE collective and
        // MUST be issued by all 32 lanes of the leader warp. Gating it with
        // lane_predicate (elect_one_sync → single lane) leaves the other 31
        // lanes to branch around, so the `.sync.aligned` WARPSYNC never
        // converges → the MMA warp deadlocks inside allocate() (observed: warp
        // 4 stuck at WARPSYNC.ALL, active-lane mask 0x1, in tmem_allocator:82).
        // Borrowed from: blockscaled GEMM sm100_gemm_tma_warpspecialized.hpp:727
        //   — allocate() is called by the whole MMA warp (is_participant.mma,
        //   no lane gate), followed by __syncwarp().
        if (warp_idx_in_warp_group == 0) {
            tmem_allocator.allocate(TmemAllocator::Sm100TmemCapacityColumns,
                                    &shared_storage.tmem_base_ptr);
            __syncwarp();
        }
        // CONSUMER-WG-ONLY barrier. The leader warp wrote tmem_base_ptr to
        // SMEM; the other 3 consumer warps must see it before reading. A full
        // __syncthreads() here would DEADLOCK: it is a 256-thread block barrier
        // but the 4 producer warps are in the sibling `if (Producer)` branch and
        // never reach it, so the consumer WG (and then the producers, stalled on
        // the pipeline empty-barriers) hang forever. Use a 128-thread NamedBarrier
        // scoped to the consumer WG instead.
        // Borrowed from: example 77 uses __syncwarp() after allocate (single MMA
        // warp there); here tmem_base_ptr is read by all 4 consumer warps, so we
        // need a WG-wide (128-thread) barrier.
        cutlass::arch::NamedBarrier::sync(
            cutlass::NumThreadsPerWarpGroup,
            static_cast<uint32_t>(FP4NamedBarriers::WarpSpecializedConsumer));
        uint32_t tmem_base_ptr = shared_storage.tmem_base_ptr;

        TileScheduler scheduler{};
        TiledMmaPV tiled_mma_pv;
        PipelineState  smem_pipe_read_k, smem_pipe_read_v;
        PipelineStateQ smem_pipe_read_q;
        // pipeline_s / pipeline_o are single-stage UMMA→consumer pipelines
        // driven by ONE warpgroup that both produces (UMMA commit) and
        // consumes (TMEM read). Producer and consumer must track SEPARATE
        // phases: producer_acquire waits on the EMPTY barrier and must start
        // at phase 1 (buffer initially empty → first acquire passes), while
        // consumer_wait waits on the FULL barrier and starts at phase 0
        // (first wait blocks until the UMMA commit). Sharing one state made
        // tile-0's producer_acquire wait on an empty-barrier flip that only a
        // later consumer_release in the same warp could produce → deadlock.
        // Borrowed from: example 77 which keeps *_producer_state /
        // *_consumer_state separate for PipelineS/PipelineO.
        PipelineStateS pipe_s_consumer_state;
        PipelineStateS pipe_s_producer_state = cutlass::make_producer_start_state<MainloopPipelineS>();
        PipelineStateO pipe_o_consumer_state;
        PipelineStateO pipe_o_producer_state = cutlass::make_producer_start_state<MainloopPipelineO>();

        int work_idx = 0;

        CUTLASS_PRAGMA_NO_UNROLL
        for (auto work_tile_info = scheduler.get_initial_work();
             work_tile_info.is_valid(scheduler_params);
             work_tile_info = scheduler.get_next_work(scheduler_params, work_tile_info)) {
            // SoftmaxFused: Rows=1 for the TMEM-load layout (each thread
            // owns a single M row). See mainloop_sm100.h Step 7 TODO.
            // Borrowed from: SM120 kernel_ws.h:182 (SoftmaxFused<Rows>).
            flash::SoftmaxFused<1> softmax_fused;
            auto block_coord = work_tile_info.get_block_coord(scheduler_params);
            auto [m_block, bidh, bidb] = block_coord;

            int n_block_max = collective_mainloop.get_n_block_max(mainloop_params, m_block);
            if (Is_causal && n_block_max <= 0) {
                // Early exit: write 0 to gO, +inf to gLSE.
                // Borrowed from: SM120 kernel_ws.h:187-190.
                collective_epilogue.store_zero(epilogue_params, threadIdx.x, block_coord);
                continue;
            }

            collective_mainloop.mma(mainloop_params,
                                    pipeline_q, pipeline_k, pipeline_v,
                                    pipeline_s, pipeline_o,
                                    smem_pipe_read_q, smem_pipe_read_k, smem_pipe_read_v,
                                    pipe_s_consumer_state, pipe_s_producer_state,
                                    pipe_o_consumer_state, pipe_o_producer_state,
                                    tmem_base_ptr,
                                    softmax_fused,
                                    n_block_max, threadIdx.x, work_idx, m_block,
                                    bidh, bidb, barrier_o,
                                    shared_storage);

            // Epilogue: load O from TMEM → finalize → SMEM.
            // Borrowed from: SM120 kernel_ws.h:194-196 (barrier_o handshake).
            //
            // d=512: the epilogue runs INSIDE mma()'s Phase B d_chunk loop
            // (one mma_store per chunk, interleaved with PV via barrier_o), so
            // it is NOT redone here. d<=256 runs the single epilogue here.
            if constexpr (Ktraits::kHeadDim != 512) {
                barrier_o.wait();
                // Attention sink: fold a virtual sink key (score=attn_sink[bidh],
                // V=0) into the softmax DENOMINATOR only. Each consumer thread
                // owns exactly one M row (SM100 TMEM-load layout, see mainloop
                // Step 7), and softmax_fused.row_sum(0)/row_max(0) are already the
                // fully-reduced per-thread values — so adding the sink term once
                // per thread here yields the same corrected denominator on every
                // thread that shares the row, and the divide in the epilogue
                // (mma_store) cancels the fp8_scalexfp4_scale factor uniformly.
                //
                // Domain: attn_sink is in scaled-score (natural-e) units, matching
                // DeepSeek's sparse_attn. row_sum lives in exp2 units where each
                // term = exp2(score*scale_log2 - max_scaled) and
                // max_scaled = row_max*scale_log2 + fp8_scalexfp4_scale_log2, so a
                // virtual key contributes exp2(attn_sink*log2(e) - max_scaled) —
                // identical to a real key with raw score = attn_sink/scale, and the
                // fp8_scalexfp4_scale factor cancels against O in the divide.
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
                collective_epilogue.mma_store(shared_storage, tiled_mma_pv,
                                              tmem_base_ptr + uint32_t(Ktraits::O_BASE),
                                              row_sum_src, threadIdx.x);
                barrier_o.arrive();
            }
            ++work_idx;
        }

        // --------------------------------------------------------------
        // TMEM deallocation.
        // Borrowed from: blockscaled GEMM
        //   sm100_gemm_tma_warpspecialized.hpp:798-803.
        // tcgen05.dealloc is `.sync.aligned` (warp-collective), like alloc —
        // issue it from the whole leader warp, NOT a single elected lane.
        // --------------------------------------------------------------
        if (warp_idx_in_warp_group == 0) {
            tmem_allocator.free(tmem_base_ptr, TmemAllocator::Sm100TmemCapacityColumns);
        }
    }
}

} // namespace flash
