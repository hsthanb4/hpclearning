/**
 * Pure, dependency-free ESM AI Infrastructure calculation engine.
 * Shared deterministic engine for interactive web tools and Wave 2 MCP server.
 *
 * Conventions:
 * - Bytes are exact IEEE-754 integers/floats; *_gb uses decimal SI GB (bytes / 1e9) so that
 *   70B * 2 bytes = 140 GB and bandwidth divisions (bytes / (GB/s * 1e9)) are unit-consistent.
 * - *_gib (bytes / 1024^3) is also reported where binary GiB is commonly referenced (e.g. KV cache).
 */

import { GPU_SPECS, getGpuSpec, getPeakTflops } from './gpu-specs.mjs';

const GB = 1e9;
const GIB = 1024 ** 3;

export const MODEL_PRESETS = Object.freeze({
  'llama3-8b': Object.freeze({
    id: 'llama3-8b',
    name: 'Llama-3-8B',
    num_layers: 32,
    hidden_size: 4096,
    ffn_size: 14336,
    num_heads: 32,
    num_kv_heads: 8,
    head_dim: 128,
    vocab_size: 128256,
    tie_embeddings: false,
    swiglu: true,
    num_experts: 1,
    active_experts: 1,
    moe_ffn_size: 0,
    dense_layers: 32,
    num_shared_experts: 0,
    mla_latent_dim: 0,
    mla_rope_dim: 0,
    mla_q_latent_dim: 0,
    max_seq_len: 8192,
  }),

  'llama3-70b': Object.freeze({
    id: 'llama3-70b',
    name: 'Llama-3-70B',
    num_layers: 80,
    hidden_size: 8192,
    ffn_size: 28672,
    num_heads: 64,
    num_kv_heads: 8,
    head_dim: 128,
    vocab_size: 128256,
    tie_embeddings: false,
    swiglu: true,
    num_experts: 1,
    active_experts: 1,
    moe_ffn_size: 0,
    dense_layers: 80,
    num_shared_experts: 0,
    mla_latent_dim: 0,
    mla_rope_dim: 0,
    mla_q_latent_dim: 0,
    max_seq_len: 8192,
  }),

  'llama3-405b': Object.freeze({
    id: 'llama3-405b',
    name: 'Llama-3-405B',
    num_layers: 126,
    hidden_size: 16384,
    ffn_size: 53248,
    num_heads: 128,
    num_kv_heads: 8,
    head_dim: 128,
    vocab_size: 128256,
    tie_embeddings: false,
    swiglu: true,
    num_experts: 1,
    active_experts: 1,
    moe_ffn_size: 0,
    dense_layers: 126,
    num_shared_experts: 0,
    mla_latent_dim: 0,
    mla_rope_dim: 0,
    mla_q_latent_dim: 0,
    max_seq_len: 131072,
  }),

  'deepseek-v3-671b': Object.freeze({
    id: 'deepseek-v3-671b',
    name: 'DeepSeek-V3-671B-MoE',
    num_layers: 61,
    hidden_size: 7168,
    ffn_size: 18432,
    num_heads: 128,
    num_kv_heads: 128,
    head_dim: 128,
    vocab_size: 129280,
    tie_embeddings: false,
    swiglu: true,
    num_experts: 256,
    active_experts: 8,
    moe_ffn_size: 2048,
    dense_layers: 3,
    num_shared_experts: 1,
    mla_latent_dim: 512,
    mla_rope_dim: 64,
    mla_q_latent_dim: 1536,
    max_seq_len: 131072,
  }),

  'qwen3-32b': Object.freeze({
    id: 'qwen3-32b',
    name: 'Qwen3-32B',
    num_layers: 64,
    hidden_size: 5120,
    ffn_size: 25600,
    num_heads: 64,
    num_kv_heads: 8,
    head_dim: 128,
    vocab_size: 151936,
    tie_embeddings: false,
    swiglu: true,
    num_experts: 1,
    active_experts: 1,
    moe_ffn_size: 0,
    dense_layers: 64,
    num_shared_experts: 0,
    mla_latent_dim: 0,
    mla_rope_dim: 0,
    mla_q_latent_dim: 0,
    max_seq_len: 32768,
  }),

  'qwen3-235b-a22b': Object.freeze({
    id: 'qwen3-235b-a22b',
    name: 'Qwen3-235B-A22B-MoE',
    num_layers: 94,
    hidden_size: 4096,
    ffn_size: 12288,
    num_heads: 64,
    num_kv_heads: 4,
    head_dim: 128,
    vocab_size: 151936,
    tie_embeddings: false,
    swiglu: true,
    num_experts: 128,
    active_experts: 8,
    moe_ffn_size: 1536,
    dense_layers: 0,
    num_shared_experts: 0,
    mla_latent_dim: 0,
    mla_rope_dim: 0,
    mla_q_latent_dim: 0,
    max_seq_len: 32768,
  }),
});

export const MODEL_PRESET_IDS = Object.freeze(Object.keys(MODEL_PRESETS));

const PRESET_ALIASES = Object.freeze({
  'llama-3-8b': 'llama3-8b',
  'llama-3-70b': 'llama3-70b',
  'llama-3-405b': 'llama3-405b',
  'deepseek-v3': 'deepseek-v3-671b',
  'deepseek-v3-671b-moe': 'deepseek-v3-671b',
  'qwen3-235b': 'qwen3-235b-a22b',
  'qwen3-235b-a22b-moe': 'qwen3-235b-a22b',
});

/**
 * Normalize a preset key or custom architecture object into a complete model specification.
 */
export function resolveModelSpec(model) {
  if (typeof model === 'string') {
    const key = model.toLowerCase();
    const resolvedKey = MODEL_PRESETS[key] ? key : PRESET_ALIASES[key];
    if (!resolvedKey) {
      throw new Error(`Unknown model preset "${model}". Valid presets: ${MODEL_PRESET_IDS.join(', ')}`);
    }
    return MODEL_PRESETS[resolvedKey];
  }
  if (!model || typeof model !== 'object') {
    throw new Error('Model must be a preset ID string or custom architecture object');
  }

  const numLayers = positiveInt(model.num_layers ?? model.layers, 'num_layers');
  const hiddenSize = positiveInt(model.hidden_size, 'hidden_size');
  const numHeads = positiveInt(model.num_heads, 'num_heads');
  const numKvHeads = positiveInt(model.num_kv_heads ?? numHeads, 'num_kv_heads');
  const headDim = positiveInt(model.head_dim ?? Math.floor(hiddenSize / numHeads), 'head_dim');
  const ffnSize = positiveInt(model.ffn_size ?? hiddenSize * 4, 'ffn_size');
  const vocabSize = positiveInt(model.vocab_size ?? 128256, 'vocab_size');
  const numExperts = positiveInt(model.num_experts ?? 1, 'num_experts');
  const activeExperts = Math.min(numExperts, positiveInt(model.active_experts ?? 1, 'active_experts'));
  const isMoE = numExperts > 1;
  const denseLayers = isMoE ? clampInt(model.dense_layers ?? 0, 0, numLayers) : numLayers;
  const moeFfnSize = isMoE ? positiveInt(model.moe_ffn_size ?? ffnSize, 'moe_ffn_size') : 0;
  const mlaLatentDim = Math.max(0, Number(model.mla_latent_dim ?? 0));
  const mlaRopeDim = mlaLatentDim > 0 ? Math.max(0, Number(model.mla_rope_dim ?? 64)) : 0;
  const mlaQLatentDim = mlaLatentDim > 0 ? Math.max(0, Number(model.mla_q_latent_dim ?? 1536)) : 0;

  return {
    id: model.id || 'custom',
    name: model.name || 'Custom Transformer',
    num_layers: numLayers,
    hidden_size: hiddenSize,
    ffn_size: ffnSize,
    num_heads: numHeads,
    num_kv_heads: numKvHeads,
    head_dim: headDim,
    vocab_size: vocabSize,
    tie_embeddings: Boolean(model.tie_embeddings ?? false),
    swiglu: model.swiglu !== false,
    num_experts: numExperts,
    active_experts: activeExperts,
    moe_ffn_size: moeFfnSize,
    dense_layers: denseLayers,
    num_shared_experts: isMoE ? Math.max(0, Number(model.num_shared_experts ?? 0)) : 0,
    mla_latent_dim: mlaLatentDim,
    mla_rope_dim: mlaRopeDim,
    mla_q_latent_dim: mlaQLatentDim,
    max_seq_len: positiveInt(model.max_seq_len ?? 8192, 'max_seq_len'),
  };
}

function positiveInt(val, label) {
  const n = Math.floor(Number(val));
  if (!Number.isFinite(n) || n < 1) {
    throw new Error(`${label} must be a positive integer, got ${val}`);
  }
  return n;
}

function clampInt(val, min, max) {
  const n = Math.floor(Number(val));
  if (!Number.isFinite(n)) return min;
  return Math.max(min, Math.min(max, n));
}

/**
 * Exact parameter breakdown (total, dense/non-routed, routed MoE, active per token).
 */
export function estimateModelParams(modelInput) {
  const m = resolveModelSpec(modelInput);
  const h = m.hidden_size;
  const qDim = m.num_heads * m.head_dim;
  const kvDim = m.num_kv_heads * m.head_dim;
  const ffnMult = m.swiglu ? 3 : 2;
  const isMoE = m.num_experts > 1;
  const moeLayers = isMoE ? Math.max(0, m.num_layers - m.dense_layers) : 0;
  const denseLayers = m.num_layers - moeLayers;

  const embeddingParams = (m.tie_embeddings ? 1 : 2) * m.vocab_size * h;

  let attnPerLayer;
  if (m.mla_latent_dim > 0) {
    // DeepSeek MLA projections: Q down/up, KV down/up, O projection
    const qLatent = m.mla_q_latent_dim || Math.min(h, 1536);
    const qDown = h * qLatent;
    const qUp = qLatent * m.num_heads * (m.head_dim + m.mla_rope_dim);
    const kvDown = h * (m.mla_latent_dim + m.mla_rope_dim);
    const kvUp = m.mla_latent_dim * m.num_heads * (m.head_dim + m.head_dim);
    const oProj = qDim * h;
    attnPerLayer = qDown + qUp + kvDown + kvUp + oProj;
  } else {
    attnPerLayer = h * qDim + 2 * h * kvDim + qDim * h;
  }

  const normsTotal = (2 * m.num_layers + 1) * h;
  const attnTotal = m.num_layers * attnPerLayer;
  const denseFfnTotal = denseLayers * ffnMult * h * m.ffn_size;
  const sharedExpertTotal = moeLayers * m.num_shared_experts * ffnMult * h * m.moe_ffn_size;
  const routerTotal = moeLayers * h * m.num_experts;

  const singleRoutedExpertPerLayer = ffnMult * h * m.moe_ffn_size;
  const routedExpertTotal = moeLayers * m.num_experts * singleRoutedExpertPerLayer;
  const activeRoutedExpertTotal = moeLayers * m.active_experts * singleRoutedExpertPerLayer;

  const denseParams = embeddingParams + attnTotal + normsTotal + denseFfnTotal + sharedExpertTotal + routerTotal;
  const totalParams = denseParams + routedExpertTotal;
  const activeParams = denseParams + activeRoutedExpertTotal;

  return {
    total_params: totalParams,
    total_params_b: totalParams / 1e9,
    dense_params: denseParams,
    routed_expert_params: routedExpertTotal,
    active_params: activeParams,
    active_params_b: activeParams / 1e9,
    is_moe: isMoE,
    moe_layers: moeLayers,
    dense_layers: denseLayers,
  };
}

const TRAINING_WEIGHT_BYTES = Object.freeze({
  fp32: 4,
  bf16: 2,
  fp16: 2,
  fp8: 1,
  fp4: 0.5, // NVFP4 / Blackwell FP4 mixed-precision training weights (0.5 B/param + BF16 grads/acts + FP32 master weights)
});

function getTrainingByteFactors(precision, optimizer, masterWeightsFp32) {
  const prec = String(precision || 'bf16').toLowerCase();
  const opt = String(optimizer || 'adamw').toLowerCase();

  const weightBytes = TRAINING_WEIGHT_BYTES[prec];
  if (weightBytes == null) {
    throw new Error(`Unsupported training precision "${precision}". Expected: fp32, bf16, fp16, fp8, fp4`);
  }
  const gradBytes = prec === 'fp32' ? 4 : 2;
  const actElemBytes = prec === 'fp32' ? 4 : 2;
  const useMaster = prec === 'fp32' ? false : masterWeightsFp32 !== false;

  let optStateBytes;
  if (opt === 'adamw') {
    optStateBytes = 8 + (useMaster ? 4 : 0); // m(FP32) + v(FP32) + optional master(FP32)
  } else if (opt === 'adamw_bf16') {
    optStateBytes = 4; // m(BF16) + v(BF16)
  } else if (opt === 'muon') {
    optStateBytes = 4 + (useMaster ? 4 : 0); // momentum(FP32) + optional master(FP32)
  } else if (opt === 'sgd') {
    optStateBytes = 4 + (useMaster ? 4 : 0); // momentum(FP32) + optional master(FP32)
  } else {
    throw new Error(`Unsupported optimizer "${optimizer}". Expected: adamw, adamw_bf16, muon, sgd`);
  }

  return { weightBytes, gradBytes, optStateBytes, actElemBytes, useMaster, prec, opt };
}

function resolveShardingStrategy(config, gpu) {
  const dp = positiveInt(config.dp ?? 1, 'dp');
  const tp = positiveInt(config.tp ?? 1, 'tp');
  const pp = positiveInt(config.pp ?? 1, 'pp');
  const cp = positiveInt(config.cp ?? 1, 'cp');
  const ep = positiveInt(config.ep ?? 1, 'ep');

  let strategy = config.strategy ? String(config.strategy).toLowerCase() : null;
  const zeroStage = config.zero_stage != null ? Number(config.zero_stage) : null;

  if (!strategy) {
    if (zeroStage === 1) strategy = 'zero1';
    else if (zeroStage === 2) strategy = 'zero2';
    else if (zeroStage === 3) strategy = 'zero3';
    else strategy = 'ddp';
  }

  const validStrategies = ['ddp', 'zero0', 'zero1', 'zero2', 'zero3', 'fsdp2', 'hsdp'];
  if (!validStrategies.includes(strategy)) {
    throw new Error(`Unsupported sharding strategy "${strategy}". Valid: ${validStrategies.join(', ')}`);
  }
  if (strategy === 'zero0') strategy = 'ddp';

  let shardSize = 1;
  let replicateSize = dp;
  let wDiv = 1;
  let gDiv = 1;
  let oDiv = 1;

  if (strategy === 'zero1') {
    oDiv = dp;
  } else if (strategy === 'zero2') {
    gDiv = dp;
    oDiv = dp;
  } else if (strategy === 'zero3' || strategy === 'fsdp2') {
    shardSize = dp;
    replicateSize = 1;
    wDiv = dp;
    gDiv = dp;
    oDiv = dp;
  } else if (strategy === 'hsdp') {
    const defaultDomain = Math.max(1, Math.floor((gpu.nvlink_or_intra_bw_gb_s.domain_gpus || 8) / tp));
    shardSize = config.shard_size != null
      ? positiveInt(config.shard_size, 'shard_size')
      : Math.min(dp, defaultDomain);
    if (config.replicate_size != null) {
      replicateSize = positiveInt(config.replicate_size, 'replicate_size');
    } else {
      replicateSize = Math.max(1, Math.floor(dp / shardSize));
    }
    wDiv = shardSize;
    gDiv = shardSize;
    oDiv = shardSize;
  }

  const effectiveDp = strategy === 'hsdp' ? shardSize * replicateSize : dp;

  return {
    strategy,
    dp: effectiveDp,
    shard_size: shardSize,
    replicate_size: replicateSize,
    tp,
    pp,
    cp,
    ep,
    wDiv,
    gDiv,
    oDiv,
  };
}

/**
 * Exact per-GPU training memory accounting (static states + activations + OOM & auto-fix suggestion).
 */
export function calcTrainingMemory(config, { includeSuggestion = true } = {}) {
  const model = resolveModelSpec(config.model ?? 'llama3-70b');
  const gpu = getGpuSpec(config.gpu ?? 'H100_SXM5_80GB');
  const params = estimateModelParams(model);
  const shard = resolveShardingStrategy(config, gpu);
  const bytes = getTrainingByteFactors(config.precision, config.optimizer, config.master_weights_fp32);

  const microBatch = positiveInt(config.micro_batch_size ?? 1, 'micro_batch_size');
  const seqLen = positiveInt(config.seq_len ?? 4096, 'seq_len');
  const numMicrobatches = positiveInt(config.num_microbatches ?? (shard.pp > 1 ? shard.pp : 1), 'num_microbatches');
  const checkpointing = String(config.activation_checkpointing ?? 'selective').toLowerCase();
  if (!['none', 'selective', 'full'].includes(checkpointing)) {
    throw new Error(`activation_checkpointing must be none, selective, or full; got "${checkpointing}"`);
  }
  const sequenceParallel = config.sequence_parallel !== undefined ? Boolean(config.sequence_parallel) : shard.tp > 1;

  const effEp = params.is_moe ? Math.min(shard.ep, model.num_experts) : 1;
  // When DP is a multiple of EP, EP shares GPUs with DP (Megatron-Core / DeepSeek convention).
  const epFoldsIntoDp = effEp > 1 && shard.dp >= effEp && shard.dp % effEp === 0;
  const totalGpus = (epFoldsIntoDp ? shard.dp : shard.dp * effEp) * shard.tp * shard.pp * shard.cp;
  const expertDp = epFoldsIntoDp ? shard.dp / effEp : shard.dp;

  // Model-parallel sharded parameters per GPU before ZeRO/FSDP sharding
  const denseParamsPerMpRank = params.dense_params / (shard.tp * shard.pp);
  const expertParamsPerMpRank = params.routed_expert_params / (shard.tp * shard.pp * effEp);

  // ZeRO/FSDP sharding factors for expert params (capped by expert DP group)
  const expertShardFactor = (div) => Math.min(div, Math.max(1, expertDp));

  const weightsBytes =
    (denseParamsPerMpRank * bytes.weightBytes) / shard.wDiv +
    (expertParamsPerMpRank * bytes.weightBytes) / expertShardFactor(shard.wDiv);

  const gradsBytes =
    (denseParamsPerMpRank * bytes.gradBytes) / shard.gDiv +
    (expertParamsPerMpRank * bytes.gradBytes) / expertShardFactor(shard.gDiv);

  const optimizerBytes =
    (denseParamsPerMpRank * bytes.optStateBytes) / shard.oDiv +
    (expertParamsPerMpRank * bytes.optStateBytes) / expertShardFactor(shard.oDiv);

  const staticBytes = weightsBytes + gradsBytes + optimizerBytes;

  // Activation memory (Korthikanti et al. Megatron-LM with FlashAttention)
  const sLocal = seqLen / shard.cp;
  const layersPerRank = model.num_layers / shard.pp;
  const inFlightMicrobatches = shard.pp > 1 ? Math.min(shard.pp, numMicrobatches) : 1;
  const spDiv = sequenceParallel ? shard.tp : 1;
  const moeActMult = params.is_moe
    ? 1 + (params.moe_layers / model.num_layers) * Math.max(0, (model.active_experts * model.moe_ffn_size) / Math.max(1, model.ffn_size) - 1) * 0.5
    : 1;

  // Base per-layer activation elements (with FlashAttention removing O(s^2) score matrices)
  const fullLayerBytes =
    sLocal * microBatch * model.hidden_size * (sequenceParallel ? 34 / shard.tp : 10 + 24 / shard.tp) * (bytes.actElemBytes / 2) * moeActMult;

  let activationsBytes;
  if (checkpointing === 'none') {
    activationsBytes = layersPerRank * inFlightMicrobatches * fullLayerBytes;
  } else if (checkpointing === 'selective') {
    const selectiveLayerBytes =
      sLocal * microBatch * model.hidden_size * (sequenceParallel ? 11 / shard.tp : 4 + 7 / shard.tp) * (bytes.actElemBytes / 2) * moeActMult;
    activationsBytes = layersPerRank * inFlightMicrobatches * selectiveLayerBytes;
  } else {
    // Full checkpointing: store only input hidden state per layer + 1 active layer's working memory
    const checkpointBoundaryBytes = layersPerRank * inFlightMicrobatches * ((sLocal * microBatch * model.hidden_size * bytes.actElemBytes) / spDiv);
    activationsBytes = checkpointBoundaryBytes + fullLayerBytes;
  }

  // Output logits buffer on final pipeline stage (or single stage)
  const logitsBytes = (sLocal * microBatch * model.vocab_size * bytes.actElemBytes) / shard.tp;
  activationsBytes += logitsBytes;

  const totalBytes = staticBytes + activationsBytes;
  const totalGb = totalBytes / GB;
  const hbmGb = gpu.hbm_gb;
  const headroomGb = hbmGb - totalGb;
  const oom = totalGb > hbmGb;

  const result = {
    model_id: model.id,
    model_name: model.name,
    gpu_id: gpu.id,
    gpu_name: gpu.name,
    gpu_hbm_gb: hbmGb,
    total_params: params.total_params,
    total_params_b: params.total_params_b,
    active_params_b: params.active_params_b,
    parallelism: {
      strategy: shard.strategy,
      dp: shard.dp,
      shard_size: shard.shard_size,
      replicate_size: shard.replicate_size,
      tp: shard.tp,
      pp: shard.pp,
      cp: shard.cp,
      ep: effEp,
      sequence_parallel: sequenceParallel,
      activation_checkpointing: checkpointing,
      total_gpus: totalGpus,
    },
    bytes: {
      weights: weightsBytes,
      grads: gradsBytes,
      optimizer: optimizerBytes,
      static_total: staticBytes,
      activations: activationsBytes,
      total: totalBytes,
    },
    gb: {
      weights: weightsBytes / GB,
      grads: gradsBytes / GB,
      optimizer: optimizerBytes / GB,
      static_total: staticBytes / GB,
      activations: activationsBytes / GB,
      total: totalGb,
      headroom: headroomGb,
    },
    utilization_pct: (totalGb / hbmGb) * 100,
    oom,
    estimated_cluster_usd_hr: totalGpus * gpu.estimated_cloud_usd_hr,
    suggested_plan: null,
  };

  if (oom && includeSuggestion) {
    result.suggested_plan = suggestParallelismPlan(config);
  }

  return result;
}

/**
 * Search for the lowest-cost parallelism configuration that fits within 88% of target GPU HBM.
 */
export function suggestParallelismPlan(config) {
  const model = resolveModelSpec(config.model ?? 'llama3-70b');
  const gpu = getGpuSpec(config.gpu ?? 'H100_SXM5_80GB');
  const params = estimateModelParams(model);
  const maxIntraTp = Math.max(1, Math.min(8, gpu.nvlink_or_intra_bw_gb_s.domain_gpus || 1));

  const tpCandidates = [1, 2, 4, 8].filter((v) => v <= maxIntraTp);
  const ppCandidates = [1, 2, 4, 8, 16].filter((v) => v <= model.num_layers);
  const dpCandidates = [1, 2, 4, 8, 16, 32, 64];
  const epCandidates = params.is_moe ? [1, 4, 8, 16, 32].filter((v) => v <= model.num_experts) : [1];
  const ckptCandidates = ['selective', 'full'];
  const strategyCandidates = ['zero3', 'hsdp', 'zero2', 'zero1'];

  let best = null;

  for (const ckpt of ckptCandidates) {
    for (const tp of tpCandidates) {
      for (const pp of ppCandidates) {
        for (const ep of epCandidates) {
          for (const dp of dpCandidates) {
            for (const strategy of strategyCandidates) {
              if (strategy === 'hsdp' && dp <= maxIntraTp) continue;
              const candidateCfg = {
                ...config,
                strategy,
                zero_stage: undefined,
                shard_size: strategy === 'hsdp' ? Math.max(1, Math.floor(maxIntraTp / tp)) : undefined,
                replicate_size: undefined,
                dp,
                tp,
                pp,
                ep,
                cp: config.cp ?? 1,
                sequence_parallel: tp > 1,
                activation_checkpointing: ckpt,
              };
              const mem = calcTrainingMemory(candidateCfg, { includeSuggestion: false });
              if (mem.oom || mem.utilization_pct > 88) continue;

              // Prefer fewer GPUs first, then selective checkpointing over full, then lower PP (less bubble)
              const score =
                mem.parallelism.total_gpus * 1000 +
                (ckpt === 'full' ? 200 : 0) +
                pp * 20 +
                (strategy === 'zero3' ? 5 : 0);

              if (!best || score < best.score) {
                best = {
                  score,
                  config: {
                    strategy: mem.parallelism.strategy,
                    dp: mem.parallelism.dp,
                    shard_size: mem.parallelism.shard_size,
                    replicate_size: mem.parallelism.replicate_size,
                    tp: mem.parallelism.tp,
                    pp: mem.parallelism.pp,
                    cp: mem.parallelism.cp,
                    ep: mem.parallelism.ep,
                    sequence_parallel: mem.parallelism.sequence_parallel,
                    activation_checkpointing: mem.parallelism.activation_checkpointing,
                  },
                  total_gpus: mem.parallelism.total_gpus,
                  per_gpu_gb: mem.gb.total,
                  utilization_pct: mem.utilization_pct,
                  estimated_cluster_usd_hr: mem.estimated_cluster_usd_hr,
                };
              }
            }
          }
        }
      }
    }
    if (best) break;
  }

  return best ? { ...best, score: undefined } : null;
}

/**
 * Exact per-step per-GPU communication volumes (bytes) and estimated transport time (ms)
 * across DP/ZeRO/FSDP2/HSDP, TP/SP, Ulysses CP, PP, and MoE EP.
 */
export function calcCommunicationVolumes(config) {
  const model = resolveModelSpec(config.model ?? 'llama3-70b');
  const gpu = getGpuSpec(config.gpu ?? 'H100_SXM5_80GB');
  const params = estimateModelParams(model);
  const shard = resolveShardingStrategy(config, gpu);
  const bytes = getTrainingByteFactors(config.precision, config.optimizer, config.master_weights_fp32);

  const microBatch = positiveInt(config.micro_batch_size ?? 1, 'micro_batch_size');
  const seqLen = positiveInt(config.seq_len ?? 4096, 'seq_len');
  const numMicrobatches = positiveInt(config.num_microbatches ?? (shard.pp > 1 ? shard.pp : 1), 'num_microbatches');
  const checkpointing = String(config.activation_checkpointing ?? 'selective').toLowerCase();
  const sequenceParallel = config.sequence_parallel !== undefined ? Boolean(config.sequence_parallel) : shard.tp > 1;

  const intraBwGbS = gpu.nvlink_or_intra_bw_gb_s.unidirectional;
  const interBwGbS = gpu.inter_node_bw_gb_s.unidirectional;
  const domainGpus = gpu.nvlink_or_intra_bw_gb_s.domain_gpus || 1;

  const effEp = params.is_moe ? Math.min(shard.ep, model.num_experts) : 1;
  const paramsPerMpRank = params.dense_params / (shard.tp * shard.pp) + params.routed_expert_params / (shard.tp * shard.pp * effEp);
  const weightBytesMp = paramsPerMpRank * bytes.weightBytes;
  const gradBytesMp = paramsPerMpRank * bytes.gradBytes;

  // 1. DP / ZeRO / FSDP2 / HSDP
  let dpIntraBytes = 0;
  let dpInterBytes = 0;
  let hsdpVsFsdpInterRatio = null;

  if (shard.dp > 1) {
    const dpFitsIntraNode = shard.dp * shard.tp <= domainGpus;

    if (shard.strategy === 'ddp' || shard.strategy === 'zero1' || shard.strategy === 'zero2') {
      const vol = 2 * ((shard.dp - 1) / shard.dp) * gradBytesMp;
      if (dpFitsIntraNode) dpIntraBytes = vol;
      else dpInterBytes = vol;
    } else if (shard.strategy === 'zero3' || shard.strategy === 'fsdp2') {
      // Forward AG + Backward AG + Backward RS
      const vol = ((shard.dp - 1) / shard.dp) * (2 * weightBytesMp + gradBytesMp);
      if (dpFitsIntraNode) dpIntraBytes = vol;
      else dpInterBytes = vol;
    } else if (shard.strategy === 'hsdp') {
      const S = shard.shard_size;
      const R = shard.replicate_size;
      // Shard group (intra-node NVLink): fwd AG + bwd AG + bwd RS
      dpIntraBytes = S > 1 ? ((S - 1) / S) * (2 * weightBytesMp + gradBytesMp) : 0;
      // Replicate group (inter-node): AllReduce on already-sharded gradients (gradBytesMp / S)
      dpInterBytes = R > 1 ? 2 * ((R - 1) / R) * (gradBytesMp / S) : 0;

      const fullFsdpVol = ((shard.dp - 1) / shard.dp) * (2 * weightBytesMp + gradBytesMp);
      hsdpVsFsdpInterRatio = fullFsdpVol > 0 ? dpInterBytes / fullFsdpVol : 0;
    }
  }

  // 2. Tensor Parallelism (AllReduce or ReduceScatter + AllGather)
  const sLocal = seqLen / shard.cp;
  const layersPerRank = model.num_layers / shard.pp;
  const tpCollectivesPerLayer = checkpointing === 'full' ? 6 : 4;
  const tpBytes =
    shard.tp > 1
      ? numMicrobatches * layersPerRank * tpCollectivesPerLayer * 2 * ((shard.tp - 1) / shard.tp) * (sLocal * microBatch * model.hidden_size * bytes.actElemBytes)
      : 0;
  const tpIsIntra = shard.tp <= domainGpus;

  // 3. Ulysses Sequence Parallelism (CP > 1): two All-to-Alls per layer in fwd + mirror in bwd
  const hQ = model.num_heads * model.head_dim;
  const hKv = model.num_kv_heads * model.head_dim;
  const ulyssesMult = checkpointing === 'full' ? 3 : 2; // fwd + bwd (+ recompute)
  const ulyssesFwdLayerElements =
    shard.cp > 1 ? ((2 * hQ + 2 * hKv) * seqLen * microBatch * (shard.cp - 1)) / (shard.cp * shard.cp * shard.tp) : 0;
  const cpUlyssesBytes =
    shard.cp > 1 ? numMicrobatches * layersPerRank * ulyssesMult * ulyssesFwdLayerElements * bytes.actElemBytes : 0;
  const cpIsIntra = shard.cp * shard.tp <= domainGpus;

  // 4. Pipeline Parallelism P2P (activation fwd + grad bwd across stage boundaries)
  const ppBytes =
    shard.pp > 1
      ? 2 * numMicrobatches * ((sLocal * microBatch * model.hidden_size * bytes.actElemBytes) / (sequenceParallel ? shard.tp : 1))
      : 0;
  // 1F1B bubble fraction of total step time: (p - 1) / (m + p - 1)
  // (Note: Megatron-LM also expresses bubble overhead relative to ideal compute time as (p - 1) / m.)
  const ppBubbleFraction = shard.pp > 1 ? (shard.pp - 1) / (numMicrobatches + shard.pp - 1) : 0;

  // 5. MoE Expert Parallelism All-to-All (Dispatch + Combine in fwd & bwd)
  const moeLayersPerRank = params.moe_layers / shard.pp;
  const epMult = checkpointing === 'full' ? 6 : 4;
  const epBytes =
    params.is_moe && effEp > 1
      ? numMicrobatches * moeLayersPerRank * epMult * (sLocal * microBatch * model.hidden_size * model.active_experts * ((effEp - 1) / effEp) * bytes.actElemBytes)
      : 0;
  const epIsIntra = effEp * shard.tp <= domainGpus;

  const intraNodeBytes =
    dpIntraBytes +
    (tpIsIntra ? tpBytes : 0) +
    (cpIsIntra ? cpUlyssesBytes : 0) +
    (epIsIntra ? epBytes : 0);

  const interNodeBytes =
    dpInterBytes +
    (tpIsIntra ? 0 : tpBytes) +
    (cpIsIntra ? 0 : cpUlyssesBytes) +
    ppBytes +
    (epIsIntra ? 0 : epBytes);

  const totalBytes = intraNodeBytes + interNodeBytes;
  const intraTimeMs = (intraNodeBytes / (intraBwGbS * GB)) * 1000;
  const interTimeMs = (interNodeBytes / (interBwGbS * GB)) * 1000;

  const warnings = [];
  if (shard.tp > domainGpus) {
    warnings.push(`TP=${shard.tp} exceeds intra-node domain (${domainGpus} GPUs); TP AllReduce spills over inter-node network.`);
  }
  if (shard.cp > 1 && model.num_kv_heads % shard.cp !== 0) {
    warnings.push(`Ulysses CP=${shard.cp} does not evenly divide num_kv_heads=${model.num_kv_heads}; requires KV head replication.`);
  }

  return {
    model_id: model.id,
    gpu_id: gpu.id,
    strategy: shard.strategy,
    bandwidth_gb_s: {
      intra_unidirectional: intraBwGbS,
      inter_unidirectional: interBwGbS,
      domain_gpus: domainGpus,
    },
    breakdown_bytes: {
      dp_intra: dpIntraBytes,
      dp_inter: dpInterBytes,
      dp_total: dpIntraBytes + dpInterBytes,
      tp: tpBytes,
      cp_ulysses: cpUlyssesBytes,
      pp: ppBytes,
      ep: epBytes,
    },
    breakdown_gb: {
      dp_intra: dpIntraBytes / GB,
      dp_inter: dpInterBytes / GB,
      dp_total: (dpIntraBytes + dpInterBytes) / GB,
      tp: tpBytes / GB,
      cp_ulysses: cpUlyssesBytes / GB,
      pp: ppBytes / GB,
      ep: epBytes / GB,
    },
    intra_node_bytes: intraNodeBytes,
    inter_node_bytes: interNodeBytes,
    total_bytes: totalBytes,
    intra_node_gb: intraNodeBytes / GB,
    inter_node_gb: interNodeBytes / GB,
    total_gb: totalBytes / GB,
    estimated_time_ms: {
      intra: intraTimeMs,
      inter: interTimeMs,
      total: intraTimeMs + interTimeMs,
    },
    pp_bubble_fraction: ppBubbleFraction,
    hsdp_vs_fsdp_inter_ratio: hsdpVsFsdpInterRatio,
    warnings,
  };
}

/**
 * Exact inference KV cache, weight footprint, max concurrent batch size,
 * and Roofline theoretical TTFT (prefill) / TPOT (decode) / throughput.
 */
export function calcInferenceMetrics(config) {
  const model = resolveModelSpec(config.model ?? 'llama3-70b');
  const gpu = getGpuSpec(config.gpu ?? 'H100_SXM5_80GB');
  const params = estimateModelParams(model);

  const numGpus = positiveInt(config.num_gpus ?? config.tp ?? 1, 'num_gpus');
  const promptLen = positiveInt(config.prompt_len ?? 2048, 'prompt_len');
  const outputLen = positiveInt(config.output_len ?? 512, 'output_len');
  const batchSize = positiveInt(config.batch_size ?? 1, 'batch_size');

  const weightPrec = String(config.weight_precision ?? config.precision ?? 'bf16').toLowerCase();
  const kvPrec = String(config.kv_precision ?? 'fp16').toLowerCase();

  const weightBytesMap = { fp32: 4, bf16: 2, fp16: 2, fp8: 1, fp4: 0.5, int4: 0.5 };
  const kvBytesMap = { fp32: 4, fp16: 2, bf16: 2, fp8: 1, int4: 0.5 };

  const weightBytesPerParam = weightBytesMap[weightPrec];
  if (!weightBytesPerParam) {
    throw new Error(`Unsupported weight_precision "${weightPrec}". Expected: fp32, bf16, fp16, fp8, fp4`);
  }
  const kvBytesPerElem = kvBytesMap[kvPrec];
  if (!kvBytesPerElem) {
    throw new Error(`Unsupported kv_precision "${kvPrec}". Expected: fp16, bf16, fp8, int4`);
  }

  // Weight footprint
  const totalWeightBytes = params.total_params * weightBytesPerParam;
  const weightBytesPerGpu = totalWeightBytes / numGpus;

  // KV Cache (MHA / GQA / DeepSeek MLA)
  const isMla = model.mla_latent_dim > 0;
  const attentionType = isMla ? 'MLA' : model.num_kv_heads === model.num_heads ? 'MHA' : 'GQA';
  const kvElementsPerTokenPerLayer = isMla
    ? model.mla_latent_dim + model.mla_rope_dim
    : 2 * model.num_kv_heads * model.head_dim;

  const mhaElementsPerTokenPerLayer = 2 * model.num_heads * model.head_dim;
  const gqa8ElementsPerTokenPerLayer = 2 * Math.min(8, model.num_heads) * model.head_dim;

  const kvBytesPerToken = model.num_layers * kvElementsPerTokenPerLayer * kvBytesPerElem;
  const seqTotal = promptLen + outputLen;
  const kvBytesPerRequest = kvBytesPerToken * seqTotal;
  const kvBytesTotalBatch = kvBytesPerRequest * batchSize;

  // Under TP, MHA/GQA shards KV heads across up to num_kv_heads ranks; MLA latent vector is replicated per TP rank
  const kvShardFactor = isMla ? 1 : Math.min(numGpus, model.num_kv_heads);
  const kvBytesPerRequestPerGpu = kvBytesPerRequest / kvShardFactor;
  const kvBytesPerGpu = kvBytesPerRequestPerGpu * batchSize;

  // Runtime workspace reserve (CUDA graphs + prefill activation scratchpad)
  const workspaceBytesPerGpu = Math.min(2 * GB, gpu.hbm_gb * GB * 0.05);
  const totalBytesPerGpu = weightBytesPerGpu + kvBytesPerGpu + workspaceBytesPerGpu;
  const hbmBytes = gpu.hbm_gb * GB;
  const oom = totalBytesPerGpu > hbmBytes;

  const availableKvBytesPerGpu = Math.max(0, hbmBytes - weightBytesPerGpu - workspaceBytesPerGpu);
  const maxBatchSize = kvBytesPerRequestPerGpu > 0 ? Math.floor(availableKvBytesPerGpu / kvBytesPerRequestPerGpu) : 0;

  // Compute precision for Roofline (weight-only INT4/FP4 on Hopper falls back to BF16 Tensor Cores)
  const computePrec = weightPrec === 'int4' ? 'fp4' : weightPrec;
  const peakInfo = getPeakTflops(gpu.id, computePrec, { fallbackToBf16: true });
  const clusterPeakFlopsS = numGpus * peakInfo.tflops * 1e12;
  const clusterBwBytesS = numGpus * gpu.hbm_bw_tb_s * 1e12;
  // When KV is replicated across TP ranks (MLA kvShardFactor=1, or GQA with num_kv_heads < numGpus),
  // each GPU must read/write its full local KV copy, multiplying aggregate cluster KV traffic by numGpus / kvShardFactor.
  const kvReplicationFactor = numGpus / kvShardFactor;

  // Prefill (TTFT): compute-bound at moderate/long prompts
  const prefillLinearFlops = 2 * params.active_params * batchSize * promptLen;
  const prefillAttnFlops = 2 * model.num_layers * model.num_heads * model.head_dim * batchSize * promptLen * promptLen;
  const prefillFlops = prefillLinearFlops + prefillAttnFlops;
  const activeWeightBytes = params.active_params * weightBytesPerParam;
  const prefillBytes =
    Math.min(totalWeightBytes, activeWeightBytes * Math.min(model.num_experts, batchSize * promptLen)) +
    kvBytesPerToken * promptLen * batchSize * kvReplicationFactor;
  const prefillComputeS = prefillFlops / clusterPeakFlopsS;
  const prefillMemS = prefillBytes / clusterBwBytesS;
  const ttftMs = Math.max(prefillComputeS, prefillMemS) * 1000;
  const prefillBound = prefillComputeS >= prefillMemS ? 'compute-bound' : 'memory-bound';

  // Decode (TPOT): memory-bandwidth-bound at typical batch sizes
  // QK^T (2*L*H*d*S*B) + PV (2*L*H*d*S*B) = 4*L*H*d*S*B (no causal halving in decode)
  const avgDecodeContext = promptLen + outputLen / 2;
  const decodeLinearFlops = 2 * params.active_params * batchSize;
  const decodeAttnFlops = 4 * model.num_layers * model.num_heads * model.head_dim * avgDecodeContext * batchSize;
  const decodeFlops = decodeLinearFlops + decodeAttnFlops;

  // Expected distinct routed experts touched across batchSize tokens: E * (1 - (1 - k/E)^B)
  let decodeWeightReadBytes = totalWeightBytes;
  if (params.is_moe) {
    const pNotSelected = 1 - model.active_experts / model.num_experts;
    const expectedExpertFraction = 1 - Math.pow(pNotSelected, batchSize);
    decodeWeightReadBytes = (params.dense_params + params.routed_expert_params * expectedExpertFraction) * weightBytesPerParam;
  }

  const decodeKvReadBytes = kvBytesPerToken * avgDecodeContext * batchSize * kvReplicationFactor;
  const decodeBytes = decodeWeightReadBytes + decodeKvReadBytes;
  const decodeComputeS = decodeFlops / clusterPeakFlopsS;
  const decodeMemS = decodeBytes / clusterBwBytesS;
  const tpotMs = Math.max(decodeComputeS, decodeMemS) * 1000;
  const decodeBound = decodeMemS >= decodeComputeS ? 'memory-bound' : 'compute-bound';
  const tokensPerSecPerUser = tpotMs > 0 ? 1000 / tpotMs : 0;
  const totalThroughputTokS = tokensPerSecPerUser * batchSize;

  return {
    model_id: model.id,
    model_name: model.name,
    attention_type: attentionType,
    gpu_id: gpu.id,
    gpu_name: gpu.name,
    num_gpus: numGpus,
    gpu_hbm_gb: gpu.hbm_gb,
    weight_precision: weightPrec,
    kv_precision: kvPrec,
    effective_compute_precision: peakInfo.effective_precision,
    native_compute_precision: peakInfo.native,
    kv_cache: {
      elements_per_token_per_layer: kvElementsPerTokenPerLayer,
      bytes_per_token: kvBytesPerToken,
      bytes_per_request: kvBytesPerRequest,
      gb_per_request: kvBytesPerRequest / GB,
      gib_per_request: kvBytesPerRequest / GIB,
      bytes_total_batch: kvBytesTotalBatch,
      gb_total_batch: kvBytesTotalBatch / GB,
      gib_total_batch: kvBytesTotalBatch / GIB,
      compression_vs_mha: mhaElementsPerTokenPerLayer / kvElementsPerTokenPerLayer,
      compression_vs_gqa8: gqa8ElementsPerTokenPerLayer / kvElementsPerTokenPerLayer,
    },
    memory_per_gpu_gb: {
      weights: weightBytesPerGpu / GB,
      kv_cache: kvBytesPerGpu / GB,
      workspace: workspaceBytesPerGpu / GB,
      total: totalBytesPerGpu / GB,
      headroom: gpu.hbm_gb - totalBytesPerGpu / GB,
    },
    utilization_pct: (totalBytesPerGpu / hbmBytes) * 100,
    oom,
    max_batch_size: maxBatchSize,
    roofline: {
      prefill_ai: prefillBytes > 0 ? prefillFlops / prefillBytes : 0,
      prefill_bound: prefillBound,
      ttft_ms: ttftMs,
      decode_ai: decodeBytes > 0 ? decodeFlops / decodeBytes : 0,
      decode_bound: decodeBound,
      tpot_ms: tpotMs,
      tokens_per_sec_per_user: tokensPerSecPerUser,
      total_throughput_tok_s: totalThroughputTokS,
    },
    estimated_cluster_usd_hr: numGpus * gpu.estimated_cloud_usd_hr,
  };
}

export { GPU_SPECS };
