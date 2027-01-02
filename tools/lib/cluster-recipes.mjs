/**
 * Deterministic AI Infra Launch Recipe Generator & Multi-GPU Cluster Economics Engine.
 * Imports directly from ./gpu-specs.mjs and ./infra-math.mjs (zero duplicated formulas).
 * Shared by tools/workbench.html and services/mcp-server/.
 */

import {
  GPU_SPECS,
  GPU_IDS,
  getGpuSpec,
  getPeakTflops,
} from './gpu-specs.mjs';
import {
  MODEL_PRESETS,
  MODEL_PRESET_IDS,
  resolveModelSpec,
  estimateModelParams,
  calcTrainingMemory,
  suggestParallelismPlan,
  calcCommunicationVolumes,
  calcInferenceMetrics,
} from './infra-math.mjs';

export const FRAMEWORK_IDS = Object.freeze([
  'megatron',
  'torchtitan',
  'deepspeed',
  'vllm',
  'sglang',
]);

export const TRAINING_FRAMEWORK_IDS = Object.freeze(['megatron', 'torchtitan', 'deepspeed']);
export const INFERENCE_FRAMEWORK_IDS = Object.freeze(['vllm', 'sglang']);

export const DEFAULT_ECONOMICS_GPU_IDS = Object.freeze([
  'H100_SXM5_80GB',
  'H200_SXM_141GB',
  'B200_SXM_192GB',
  'GB200_NVL72_PER_GPU',
  'MI300X_192GB',
]);

const HF_REPO_BY_PRESET = Object.freeze({
  'llama3-8b': 'meta-llama/Meta-Llama-3-8B-Instruct',
  'llama3-70b': 'meta-llama/Llama-3.3-70B-Instruct',
  'llama3-405b': 'meta-llama/Meta-Llama-3.1-405B-Instruct',
  'deepseek-v3-671b': 'deepseek-ai/DeepSeek-V3',
  'qwen3-32b': 'Qwen/Qwen3-32B',
  'qwen3-235b-a22b': 'Qwen/Qwen3-235B-A22B',
});

const TORCHTITAN_MODEL_BY_PRESET = Object.freeze({
  'llama3-8b': { name: 'llama3', flavor: '8B' },
  'llama3-70b': { name: 'llama3', flavor: '70B' },
  'llama3-405b': { name: 'llama3', flavor: '405B' },
  'deepseek-v3-671b': { name: 'deepseek_v3', flavor: '671B' },
  'qwen3-32b': { name: 'qwen3', flavor: '32B' },
  'qwen3-235b-a22b': { name: 'qwen3_moe', flavor: '235B-A22B' },
});

function positiveInt(val, label) {
  const n = Math.floor(Number(val));
  if (!Number.isFinite(n) || n < 1) {
    throw new Error(`${label} must be a positive integer, got ${val}`);
  }
  return n;
}

function positiveNum(val, label) {
  const n = Number(val);
  if (!Number.isFinite(n) || n <= 0) {
    throw new Error(`${label} must be a positive finite number, got ${val}`);
  }
  return n;
}

function round(val, digits = 3) {
  if (typeof val !== 'number' || !Number.isFinite(val)) return val;
  const f = 10 ** digits;
  return Math.round(val * f) / f;
}

function resolveWorkloadAndFrameworks(config) {
  const fw = config.framework ? String(config.framework).toLowerCase() : 'all';
  if (fw !== 'all' && !FRAMEWORK_IDS.includes(fw)) {
    throw new Error(`Unsupported framework "${config.framework}". Expected: all, ${FRAMEWORK_IDS.join(', ')}`);
  }

  let workload = config.workload ? String(config.workload).toLowerCase() : null;
  if (!workload) {
    workload = INFERENCE_FRAMEWORK_IDS.includes(fw) ? 'inference' : 'training';
  }
  if (!['training', 'inference'].includes(workload)) {
    throw new Error(`Unsupported workload "${config.workload}". Expected: training, inference`);
  }

  const targetFrameworks =
    fw === 'all'
      ? (workload === 'training' ? [...TRAINING_FRAMEWORK_IDS] : [...INFERENCE_FRAMEWORK_IDS])
      : [fw];

  return { workload, framework: fw, targetFrameworks };
}

function buildMegatronRecipe(ctx) {
  const { model, params, gpu, topo, train } = ctx;
  const gpusPerNode = Math.min(8, topo.total_gpus);
  const nnodes = Math.max(1, Math.ceil(topo.total_gpus / gpusPerNode));
  const useDistOpt = topo.strategy !== 'ddp';
  const gbs = train.global_batch_size;

  const lines = [
    `#!/usr/bin/env bash`,
    `# Megatron-Core Launch Script — ${model.name} on ${topo.total_gpus}x ${gpu.name}`,
    `set -euo pipefail`,
    `GPUS_PER_NODE=${gpusPerNode}`,
    `NNODES=${nnodes}`,
    `NODE_RANK=\${NODE_RANK:-0}`,
    `MASTER_ADDR=\${MASTER_ADDR:-127.0.0.1}`,
    `MASTER_PORT=\${MASTER_PORT:-29500}`,
    ``,
    `torchrun \\`,
    `  --nproc_per_node=\${GPUS_PER_NODE} \\`,
    `  --nnodes=\${NNODES} \\`,
    `  --node_rank=\${NODE_RANK} \\`,
    `  --master_addr=\${MASTER_ADDR} \\`,
    `  --master_port=\${MASTER_PORT} \\`,
    `  pretrain_gpt.py \\`,
    `  --num-layers ${model.num_layers} \\`,
    `  --hidden-size ${model.hidden_size} \\`,
    `  --ffn-hidden-size ${model.ffn_size} \\`,
    `  --num-attention-heads ${model.num_heads} \\`,
  ];

  if (model.mla_latent_dim > 0) {
    lines.push(`  --multi-latent-attention \\`);
    if (model.mla_q_latent_dim > 0) {
      lines.push(`  --q-lora-rank ${model.mla_q_latent_dim} \\`);
    }
    lines.push(`  --kv-lora-rank ${model.mla_latent_dim} \\`);
    lines.push(`  --qk-head-dim ${model.head_dim} \\`);
    lines.push(`  --qk-pos-emb-head-dim ${model.mla_rope_dim} \\`);
    lines.push(`  --v-head-dim ${model.head_dim} \\`);
  } else if (model.num_kv_heads < model.num_heads) {
    lines.push(`  --group-query-attention \\`);
    lines.push(`  --num-query-groups ${model.num_kv_heads} \\`);
  }
  if (model.swiglu) {
    lines.push(`  --swiglu \\`);
  }

  lines.push(
    `  --seq-length ${train.seq_len} \\`,
    `  --max-position-embeddings ${Math.max(train.seq_len, model.max_seq_len)} \\`,
    `  --tensor-model-parallel-size ${topo.tp} \\`,
    `  --pipeline-model-parallel-size ${topo.pp} \\`,
    `  --context-parallel-size ${topo.cp} \\`,
  );

  if (params.is_moe || topo.ep > 1) {
    lines.push(`  --expert-model-parallel-size ${topo.ep} \\`);
    if (params.is_moe) {
      lines.push(`  --num-experts ${model.num_experts} \\`);
      lines.push(`  --moe-router-topk ${model.active_experts} \\`);
      if (model.moe_ffn_size > 0) {
        lines.push(`  --moe-ffn-hidden-size ${model.moe_ffn_size} \\`);
      }
      if (model.num_shared_experts > 0 && model.moe_ffn_size > 0) {
        lines.push(`  --moe-shared-expert-intermediate-size ${model.num_shared_experts * model.moe_ffn_size} \\`);
      }
      if (model.dense_layers > 0 && params.moe_layers > 0) {
        lines.push(`  --moe-layer-freq "[0]*${model.dense_layers}+[1]*${params.moe_layers}" \\`);
      }
      lines.push(`  --moe-token-dispatcher-type alltoall \\`);
    }
  }
  if (topo.sequence_parallel) {
    lines.push(`  --sequence-parallel \\`);
  }
  if (useDistOpt) {
    lines.push(`  --use-distributed-optimizer \\`);
    lines.push(`  --overlap-grad-reduce \\`);
    lines.push(`  --overlap-param-gather \\`);
  }

  if (train.precision === 'fp8') {
    lines.push(`  --bf16 \\`);
    lines.push(`  --fp8-format hybrid \\`);
    lines.push(`  --fp8-amax-history-len 1024 \\`);
    lines.push(`  --fp8-amax-compute-algo max \\`);
  } else if (train.precision === 'fp4') {
    lines.push(`  --bf16 \\`);
    lines.push(`  --fp4-format e2m1 \\`);
  } else if (train.precision === 'bf16') {
    lines.push(`  --bf16 \\`);
  } else if (train.precision === 'fp16') {
    lines.push(`  --fp16 \\`);
  }

  if (train.activation_checkpointing === 'selective') {
    lines.push(`  --recompute-granularity selective \\`);
  } else if (train.activation_checkpointing === 'full') {
    lines.push(`  --recompute-granularity full \\`);
    lines.push(`  --recompute-method uniform \\`);
    lines.push(`  --recompute-num-layers 1 \\`);
  }

  lines.push(
    `  --micro-batch-size ${train.micro_batch_size} \\`,
    `  --global-batch-size ${gbs} \\`,
    `  --attention-backend flash \\`,
    `  --use-mcore-models`,
  );

  return {
    id: 'megatron',
    name: 'Megatron-Core',
    workload: 'training',
    language: 'bash',
    filename: 'launch_megatron.sh',
    content: lines.join('\n'),
  };
}

function buildTorchTitanRecipe(ctx) {
  const { model, params, gpu, topo, train } = ctx;
  const meta = TORCHTITAN_MODEL_BY_PRESET[model.id] || { name: 'llama3', flavor: 'custom' };
  const hfRepo = HF_REPO_BY_PRESET[model.id] || 'org/custom-model';
  const isHsdp = topo.strategy === 'hsdp';
  const dpShard = isHsdp ? topo.shard_size : (topo.strategy === 'ddp' ? 1 : topo.dp);
  const dpReplicate = isHsdp ? topo.replicate_size : (topo.strategy === 'ddp' ? topo.dp : 1);
  const mpParam = train.precision === 'fp32' ? 'float32' : 'bfloat16';
  const acMode = train.activation_checkpointing;

  const sections = [
    `# TorchTitan Config — ${model.name} on ${topo.total_gpus}x ${gpu.name}`,
    `# Launch: NGPU=${topo.total_gpus} ./run_train.sh --job.config_file ./torchtitan.toml`,
    ``,
    `[job]`,
    `dump_folder = "./outputs"`,
    `description = "${model.name} ${topo.strategy.toUpperCase()} (${topo.total_gpus}x ${gpu.id})"`,
    ``,
    `[model]`,
    `name = "${meta.name}"`,
    `flavor = "${meta.flavor}"`,
    `tokenizer_path = "${hfRepo}"`,
    ``,
    `[training]`,
    `batch_size = ${train.micro_batch_size}`,
    `seq_len = ${train.seq_len}`,
    `compile = true`,
    `mixed_precision_param = "${mpParam}"`,
    `mixed_precision_reduce = "float32"`,
    ``,
    `[parallelism]`,
    `data_parallel_replicate_degree = ${dpReplicate}`,
    `data_parallel_shard_degree = ${dpShard}`,
    `tensor_parallel_degree = ${topo.tp}`,
    `pipeline_parallel_degree = ${topo.pp}`,
    `context_parallel_degree = ${topo.cp}`,
    ...(params.is_moe || topo.ep > 1 ? [`expert_parallel_degree = ${topo.ep}`] : []),
    `enable_async_tensor_parallel = ${topo.tp > 1}`,
    ``,
    `[activation_checkpoint]`,
    `mode = "${acMode}"`,
    ...(acMode === 'selective' ? [`selective_ac_option = "op"`] : []),
  ];

  if (train.precision === 'fp8') {
    sections.push(
      ``,
      `[float8]`,
      `enable_fsdp_float8_all_gather = true`,
      `precompute_float8_dynamic_scale_for_fsdp = true`,
      `recipe_name = "tensorwise"`,
    );
  } else if (train.precision === 'fp4') {
    sections.push(
      ``,
      `# NOTE: NVFP4 mixed-precision training requires Blackwell + TorchAO/TransformerEngine FP4 plugin`,
    );
  }

  sections.push(``);
  if (train.optimizer === 'muon') {
    sections.push(
      `# WARNING: TorchTitan built-in [optimizer] does not natively support Muon; AdamW is emitted as a placeholder.`,
      `# Wire a custom Muon optimizer hook in TorchTitan for 2D matrix weights and AdamW for embeddings/norms.`,
    );
  }
  sections.push(
    `[optimizer]`,
    `name = "${train.optimizer === 'sgd' ? 'SGD' : 'AdamW'}"`,
    `lr = 3e-4`,
  );

  return {
    id: 'torchtitan',
    name: 'TorchTitan',
    workload: 'training',
    language: 'toml',
    filename: 'torchtitan.toml',
    content: sections.join('\n'),
  };
}

function buildDeepSpeedRecipe(ctx) {
  const { model, params, topo, train } = ctx;
  const stageMap = { ddp: 0, zero1: 1, zero2: 2, zero3: 3, fsdp2: 3, hsdp: 3 };
  const stage = stageMap[topo.strategy] ?? 3;
  const bucketSize = Math.min(5e8, Math.max(5e7, model.hidden_size * model.hidden_size));

  const zeroOpt = {
    stage,
    overlap_comm: true,
    contiguous_gradients: true,
    reduce_bucket_size: bucketSize,
  };

  if (stage === 2 || stage === 3) {
    zeroOpt.allgather_partitions = true;
    zeroOpt.allgather_bucket_size = bucketSize;
    zeroOpt.reduce_scatter = true;
  }
  if (stage === 3) {
    zeroOpt.stage3_prefetch_bucket_size = Math.round(bucketSize * 0.5);
    zeroOpt.stage3_param_persistence_threshold = Math.min(1e6, 10 * model.hidden_size);
    zeroOpt.stage3_max_live_parameters = 1e9;
    zeroOpt.stage3_max_reuse_distance = 1e9;
    zeroOpt.stage3_gather_16bit_weights_on_model_save = true;
    if (topo.strategy === 'hsdp' && topo.shard_size > 1) {
      zeroOpt.zero_hpz_partition_size = topo.shard_size;
    }
  }

  const dsConfig = {
    train_micro_batch_size_per_gpu: train.micro_batch_size,
    gradient_accumulation_steps: train.num_microbatches,
    train_batch_size: train.global_batch_size,
    gradient_clipping: 1.0,
    bf16: { enabled: train.precision === 'bf16' || train.precision === 'fp8' || train.precision === 'fp4' },
    fp16: { enabled: train.precision === 'fp16' },
    zero_optimization: zeroOpt,
    optimizer: {
      type: train.optimizer === 'sgd' ? 'SGD' : 'AdamW',
      params: { lr: 3e-4, betas: [0.9, 0.95], eps: 1e-8, weight_decay: 0.1 },
    },
  };

  if (train.optimizer === 'muon') {
    dsConfig._optimizer_note =
      'DeepSpeed JSON has no built-in Muon optimizer; AdamW is a placeholder. Remove optimizer block and pass a custom PyTorch Muon optimizer to deepspeed.initialize().';
  }

  if (params.is_moe && topo.ep > 1) {
    dsConfig.moe = {
      enabled: true,
      ep_size: topo.ep,
      num_experts: model.num_experts,
      top_k: model.active_experts,
    };
  }

  if (train.activation_checkpointing !== 'none') {
    dsConfig.activation_checkpointing = {
      partition_activations: true,
      cpu_checkpointing: false,
      contiguous_memory_optimization: true,
      synchronize_checkpoint_boundary: false,
    };
  }

  return {
    id: 'deepspeed',
    name: 'DeepSpeed',
    workload: 'training',
    language: 'json',
    filename: 'ds_config.json',
    launch_hint: `deepspeed --num_gpus=${Math.min(8, topo.total_gpus)} --num_nodes=${Math.max(1, Math.ceil(topo.total_gpus / 8))} train.py --deepspeed --deepspeed_config ds_config.json`,
    content: JSON.stringify(dsConfig, null, 2),
  };
}

function buildVllmRecipe(ctx) {
  const { model, params, gpu, inf } = ctx;
  const repo = HF_REPO_BY_PRESET[model.id] || 'org/custom-model';
  const maxModelLen = Math.min(model.max_seq_len, Math.max(inf.prompt_len + inf.output_len, 4096));
  const batchedTokens = Math.min(32768, Math.max(8192, inf.prompt_len * 2));
  const maxSeqs = Math.max(inf.batch_size, Math.min(512, inf.metrics.max_batch_size || inf.batch_size));
  const kvFlag = inf.kv_precision === 'fp8' ? 'fp8' : 'auto';
  const gpuUtil = inf.metrics.utilization_pct > 85 ? '0.93' : '0.90';

  const lines = [
    `# vLLM V1 Serving Launch — ${model.name} on ${inf.total_gpus}x ${gpu.name} (TP=${inf.tp}, PP=${inf.pp}, DP=${inf.dp})`,
    `VLLM_USE_V1=1 vllm serve ${repo} \\`,
    `  --tensor-parallel-size ${inf.tp} \\`,
    `  --pipeline-parallel-size ${inf.pp} \\`,
  ];

  if (inf.dp > 1) {
    lines.push(`  --data-parallel-size ${inf.dp} \\`);
  }
  if (params.is_moe && inf.tp * inf.dp > 1) {
    lines.push(`  --enable-expert-parallel \\`);
  }
  if (inf.weight_precision === 'fp8') {
    lines.push(`  --quantization fp8 \\`);
  } else if (inf.weight_precision === 'fp4') {
    lines.push(`  --quantization modelopt_fp4 \\`);
  } else if (inf.weight_precision === 'int4') {
    lines.push(`  --quantization awq \\`);
  }

  lines.push(
    `  --dtype bfloat16 \\`,
    `  --kv-cache-dtype ${kvFlag} \\`,
    `  --enable-prefix-caching \\`,
    `  --enable-chunked-prefill \\`,
    `  --gpu-memory-utilization ${gpuUtil} \\`,
    `  --max-model-len ${maxModelLen} \\`,
    `  --max-num-batched-tokens ${batchedTokens} \\`,
    `  --max-num-seqs ${maxSeqs} \\`,
    `  --port 8000`,
  );

  return {
    id: 'vllm',
    name: 'vLLM V1',
    workload: 'inference',
    language: 'bash',
    filename: 'launch_vllm.sh',
    content: lines.join('\n'),
  };
}

function buildSglangRecipe(ctx) {
  const { model, params, gpu, inf } = ctx;
  const repo = HF_REPO_BY_PRESET[model.id] || 'org/custom-model';
  const maxModelLen = Math.min(model.max_seq_len, Math.max(inf.prompt_len + inf.output_len, 4096));
  const chunkSize = Math.min(16384, Math.max(4096, inf.prompt_len));
  const maxRunning = Math.max(inf.batch_size, Math.min(512, inf.metrics.max_batch_size || inf.batch_size));
  const kvFlag = inf.kv_precision === 'fp8' ? 'fp8_e4m3' : 'auto';
  const memFrac = inf.metrics.utilization_pct > 85 ? '0.90' : '0.88';

  const lines = [
    `# SGLang RadixAttention Server — ${model.name} on ${inf.total_gpus}x ${gpu.name} (TP=${inf.tp}, DP=${inf.dp})`,
    `python3 -m sglang.launch_server \\`,
    `  --model-path ${repo} \\`,
    `  --tp-size ${inf.tp} \\`,
    `  --dp-size ${inf.dp} \\`,
  ];

  if (inf.pp > 1) {
    lines.push(`  --pp-size ${inf.pp} \\`);
  }
  if (inf.dp > 1 && model.mla_latent_dim > 0) {
    lines.push(`  --enable-dp-attention \\`);
  }
  if (params.is_moe && inf.tp * inf.dp > 1) {
    lines.push(`  --ep-size ${Math.min(model.num_experts, inf.tp * inf.dp)} \\`);
  }
  if (inf.weight_precision === 'fp8') {
    lines.push(`  --quantization fp8 \\`);
  } else if (inf.weight_precision === 'fp4') {
    lines.push(`  --quantization modelopt_fp4 \\`);
  } else if (inf.weight_precision === 'int4') {
    lines.push(`  --quantization awq \\`);
  }

  lines.push(
    `  --dtype bfloat16 \\`,
    `  --kv-cache-dtype ${kvFlag} \\`,
    `  --chunked-prefill-size ${chunkSize} \\`,
    `  --mem-fraction-static ${memFrac} \\`,
    `  --context-length ${maxModelLen} \\`,
    `  --max-running-requests ${maxRunning} \\`,
    `  --schedule-policy lpm \\`,
    `  --host 0.0.0.0 --port 30000`,
  );

  return {
    id: 'sglang',
    name: 'SGLang',
    workload: 'inference',
    language: 'bash',
    filename: 'launch_sglang.sh',
    content: lines.join('\n'),
  };
}

function collectCommonWarnings({ model, params, gpu, tp, pp, cp, ep, dp, precision }) {
  const warnings = [];
  const domain = gpu.nvlink_or_intra_bw_gb_s.domain_gpus || 1;

  if (tp > domain) {
    warnings.push({
      code: 'TP_EXCEEDS_NVLINK_DOMAIN',
      severity: 'warning',
      message: `TP=${tp} exceeds ${gpu.name} intra-node interconnect domain (${domain} GPUs, ${gpu.nvlink_or_intra_bw_gb_s.protocol}). Tensor-parallel AllReduce will spill across inter-node links (${gpu.inter_node_bw_gb_s.protocol}).`,
    });
  }
  if (model.num_layers % pp !== 0) {
    warnings.push({
      code: 'UNEVEN_PP_LAYERS',
      severity: 'warning',
      message: `num_layers (${model.num_layers}) is not evenly divisible by PP=${pp}; pipeline stages will be unbalanced.`,
    });
  }
  if (model.num_heads % tp !== 0) {
    warnings.push({
      code: 'HEADS_NOT_DIVISIBLE_BY_TP',
      severity: 'warning',
      message: `num_heads (${model.num_heads}) is not evenly divisible by TP=${tp}.`,
    });
  }
  if (tp > 1 && model.mla_latent_dim === 0 && model.num_kv_heads % tp !== 0 && tp > model.num_kv_heads) {
    warnings.push({
      code: 'KV_HEAD_REPLICATION',
      severity: 'info',
      message: `TP=${tp} > num_kv_heads (${model.num_kv_heads}); KV heads will be replicated across TP ranks.`,
    });
  }
  if (cp > 1 && model.num_kv_heads % cp !== 0 && model.mla_latent_dim === 0) {
    warnings.push({
      code: 'CP_KV_HEAD_MISMATCH',
      severity: 'warning',
      message: `CP=${cp} does not evenly divide num_kv_heads (${model.num_kv_heads}).`,
    });
  }
  if (params.is_moe && ep > 1) {
    if (model.num_experts % ep !== 0) {
      warnings.push({
        code: 'EXPERTS_NOT_DIVISIBLE_BY_EP',
        severity: 'warning',
        message: `num_experts (${model.num_experts}) is not evenly divisible by EP=${ep}.`,
      });
    }
    if (dp % ep !== 0) {
      warnings.push({
        code: 'EP_NOT_DIVIDING_DP',
        severity: 'warning',
        message: `EP=${ep} does not divide DP=${dp}; Megatron-Core folds EP cleanly into DP when DP % EP == 0.`,
      });
    }
  }
  if (precision === 'fp8' && gpu.fp8_tflops == null) {
    warnings.push({
      code: 'FP8_UNSUPPORTED_NATIVE',
      severity: 'warning',
      message: `${gpu.name} lacks native FP8 Tensor Cores; execution will emulate or fall back to BF16.`,
    });
  }
  if ((precision === 'fp4' || precision === 'int4') && gpu.fp4_tflops == null) {
    warnings.push({
      code: 'FP4_UNSUPPORTED_NATIVE',
      severity: 'info',
      message: `${gpu.name} lacks native FP4 Tensor Cores; weight-only 4-bit dequantizes to BF16 compute.`,
    });
  }
  return warnings;
}

/**
 * Generate validated, copy-pasteable launch recipes for Megatron-Core, TorchTitan,
 * DeepSpeed, vLLM V1, and SGLang with OOM & NVLink domain safety checks.
 */
export function generateLaunchRecipe(config = {}) {
  const { workload, framework, targetFrameworks } = resolveWorkloadAndFrameworks(config);
  const model = resolveModelSpec(config.model ?? 'llama3-70b');
  const gpu = getGpuSpec(config.gpu ?? 'H100_SXM5_80GB');
  const params = estimateModelParams(model);

  const tp = positiveInt(config.tp ?? (workload === 'inference' ? 4 : 8), 'tp');
  const pp = positiveInt(config.pp ?? 1, 'pp');
  const cp = workload === 'training' ? positiveInt(config.cp ?? 1, 'cp') : 1;
  const ep = params.is_moe ? positiveInt(config.ep ?? 1, 'ep') : 1;

  let dp;
  const mpProduct = tp * pp * cp;
  if (config.num_gpus != null) {
    const numGpus = positiveInt(config.num_gpus, 'num_gpus');
    if (numGpus % mpProduct !== 0) {
      throw new Error(
        `Invalid parallelism: num_gpus (${numGpus}) must be divisible by tp*pp*cp (${tp}*${pp}*${cp} = ${mpProduct})`,
      );
    }
    const derivedDp = numGpus / mpProduct;
    if (config.dp != null && positiveInt(config.dp, 'dp') !== derivedDp) {
      throw new Error(
        `Parallelism mismatch: num_gpus (${numGpus}) != dp*tp*pp*cp (${config.dp}*${tp}*${pp}*${cp} = ${Number(config.dp) * mpProduct})`,
      );
    }
    dp = derivedDp;
  } else {
    dp = positiveInt(config.dp ?? (workload === 'inference' ? 1 : 8), 'dp');
  }

  const totalGpus = dp * mpProduct;

  if (workload === 'training') {
    if (config.num_gpus != null && params.is_moe && ep > 1 && (dp < ep || dp % ep !== 0)) {
      throw new Error(
        `Invalid MoE parallelism: num_gpus (${config.num_gpus}) yields DP=${dp}, which must be a multiple of EP=${ep} (DP % EP == 0) so expert parallelism folds cleanly into DP.`,
      );
    }

    const precision = String(config.precision ?? 'bf16').toLowerCase();
    const optimizer = String(config.optimizer ?? 'adamw').toLowerCase();
    const strategy = String(config.strategy ?? 'zero1').toLowerCase();
    const microBatch = positiveInt(config.micro_batch_size ?? 1, 'micro_batch_size');
    const seqLen = positiveInt(config.seq_len ?? 4096, 'seq_len');
    const numMicrobatches = positiveInt(config.num_microbatches ?? Math.max(4, pp * 2), 'num_microbatches');
    const globalBatch = config.global_batch_size != null
      ? positiveInt(config.global_batch_size, 'global_batch_size')
      : microBatch * dp * numMicrobatches;
    const activationCheckpointing = String(config.activation_checkpointing ?? 'selective').toLowerCase();
    const sequenceParallel = config.sequence_parallel !== undefined ? Boolean(config.sequence_parallel) : tp > 1;

    const trainInput = {
      model,
      gpu: gpu.id,
      precision,
      optimizer,
      strategy,
      dp,
      tp,
      pp,
      cp,
      ep,
      shard_size: config.shard_size,
      replicate_size: config.replicate_size,
      micro_batch_size: microBatch,
      seq_len: seqLen,
      num_microbatches: numMicrobatches,
      activation_checkpointing: activationCheckpointing,
      sequence_parallel: sequenceParallel,
    };

    const memory = calcTrainingMemory(trainInput);
    const comm = calcCommunicationVolumes(trainInput);
    const warnings = collectCommonWarnings({ model, params, gpu, tp, pp, cp, ep, dp, precision });

    if (optimizer === 'muon' && targetFrameworks.includes('torchtitan')) {
      warnings.push({
        code: 'TORCHTITAN_OPTIMIZER_SUBSTITUTION',
        severity: 'warning',
        message: 'TorchTitan TOML has no built-in Muon optimizer; emitted AdamW placeholder with instructions to wire a custom Muon hook.',
      });
    }
    if (optimizer === 'muon' && targetFrameworks.includes('deepspeed')) {
      warnings.push({
        code: 'DEEPSPEED_OPTIMIZER_SUBSTITUTION',
        severity: 'warning',
        message: 'DeepSpeed JSON has no built-in Muon optimizer; emitted AdamW placeholder. Pass a custom PyTorch Muon optimizer to deepspeed.initialize().',
      });
    }
    if (params.is_moe && ep > 1 && targetFrameworks.includes('deepspeed')) {
      warnings.push({
        code: 'DEEPSPEED_MOE_EP_NOTE',
        severity: 'info',
        message: `DeepSpeed EP=${ep} requires wrapping expert layers with deepspeed.moe.layer.MoE in model code alongside the generated moe config.`,
      });
    }

    if (memory.oom) {
      warnings.unshift({
        code: 'HBM_OOM',
        severity: 'error',
        message: `Estimated per-GPU memory (${memory.gb.total.toFixed(1)} GB) exceeds ${gpu.name} HBM (${gpu.hbm_gb} GB) by ${Math.abs(memory.gb.headroom).toFixed(1)} GB.`,
      });
    } else if (memory.utilization_pct > 90) {
      warnings.push({
        code: 'LOW_HBM_HEADROOM',
        severity: 'warning',
        message: `Tight HBM headroom (${memory.gb.headroom.toFixed(1)} GB free, ${memory.utilization_pct.toFixed(1)}% used); consider enabling full checkpointing or higher sharding.`,
      });
    }

    // Keep total_gpus strictly aligned with calcTrainingMemory (handles both DP%EP==0 folding and unfolded EP)
    const effectiveTotalGpus = memory.parallelism.total_gpus;

    const ctx = {
      model,
      params,
      gpu,
      topo: {
        ...memory.parallelism,
        total_gpus: effectiveTotalGpus,
      },
      train: {
        precision,
        optimizer,
        micro_batch_size: microBatch,
        seq_len: seqLen,
        num_microbatches: numMicrobatches,
        global_batch_size: globalBatch,
        activation_checkpointing: activationCheckpointing,
      },
    };

    const generators = {
      megatron: buildMegatronRecipe,
      torchtitan: buildTorchTitanRecipe,
      deepspeed: buildDeepSpeedRecipe,
    };

    const recipes = {};
    for (const fwId of targetFrameworks) {
      if (!generators[fwId]) {
        throw new Error(`Framework "${fwId}" is for inference, not training. Set workload="inference".`);
      }
      recipes[fwId] = generators[fwId](ctx);
    }

    return {
      workload: 'training',
      framework,
      model_id: model.id,
      model_name: model.name,
      gpu_id: gpu.id,
      gpu_name: gpu.name,
      parallelism: ctx.topo,
      memory_check: {
        oom: memory.oom,
        per_gpu_used_gb: round(memory.gb.total, 2),
        gpu_hbm_gb: gpu.hbm_gb,
        headroom_gb: round(memory.gb.headroom, 2),
        utilization_pct: round(memory.utilization_pct, 1),
        breakdown_gb: {
          weights: round(memory.gb.weights, 2),
          grads: round(memory.gb.grads, 2),
          optimizer: round(memory.gb.optimizer, 2),
          activations: round(memory.gb.activations, 2),
        },
        suggested_plan: memory.suggested_plan,
      },
      comm_summary: {
        intra_node_gb: round(comm.intra_node_gb, 3),
        inter_node_gb: round(comm.inter_node_gb, 3),
        est_comm_time_ms: round(comm.estimated_time_ms.total, 2),
        pp_bubble_pct: round(comm.pp_bubble_fraction * 100, 1),
      },
      estimated_cluster_usd_hr: round(effectiveTotalGpus * gpu.estimated_cloud_usd_hr, 2),
      warnings,
      primary_recipe: recipes[targetFrameworks[0]],
      recipes,
    };
  }

  // Inference workload
  const weightPrecision = String(config.weight_precision ?? config.precision ?? 'fp8').toLowerCase();
  const kvPrecision = String(config.kv_precision ?? (weightPrecision === 'fp8' ? 'fp8' : 'fp16')).toLowerCase();
  const promptLen = positiveInt(config.prompt_len ?? 2048, 'prompt_len');
  const outputLen = positiveInt(config.output_len ?? 512, 'output_len');
  const batchSize = positiveInt(config.batch_size ?? 16, 'batch_size');
  const replicaGpus = tp * pp;

  const infMetrics = calcInferenceMetrics({
    model,
    gpu: gpu.id,
    num_gpus: replicaGpus,
    prompt_len: promptLen,
    output_len: outputLen,
    batch_size: batchSize,
    weight_precision: weightPrecision,
    kv_precision: kvPrecision,
  });

  const warnings = collectCommonWarnings({
    model,
    params,
    gpu,
    tp,
    pp,
    cp: 1,
    ep: 1,
    dp,
    precision: weightPrecision,
  });

  if (infMetrics.oom) {
    warnings.unshift({
      code: 'HBM_OOM',
      severity: 'error',
      message: `Per-GPU inference footprint (${infMetrics.memory_per_gpu_gb.total.toFixed(1)} GB) exceeds ${gpu.name} HBM (${gpu.hbm_gb} GB). Increase TP or quantize weights/KV cache.`,
    });
  } else if (infMetrics.utilization_pct > 92) {
    warnings.push({
      code: 'LOW_HBM_HEADROOM',
      severity: 'warning',
      message: `Tight KV cache headroom (${infMetrics.memory_per_gpu_gb.headroom.toFixed(1)} GB free, max_batch=${infMetrics.max_batch_size}).`,
    });
  }

  const ctx = {
    model,
    params,
    gpu,
    inf: {
      tp,
      pp,
      dp,
      replica_gpus: replicaGpus,
      total_gpus: totalGpus,
      weight_precision: weightPrecision,
      kv_precision: kvPrecision,
      prompt_len: promptLen,
      output_len: outputLen,
      batch_size: batchSize,
      metrics: infMetrics,
    },
  };

  const generators = {
    vllm: buildVllmRecipe,
    sglang: buildSglangRecipe,
  };

  const recipes = {};
  for (const fwId of targetFrameworks) {
    if (!generators[fwId]) {
      throw new Error(`Framework "${fwId}" is for training, not inference. Set workload="training".`);
    }
    recipes[fwId] = generators[fwId](ctx);
  }

  return {
    workload: 'inference',
    framework,
    model_id: model.id,
    model_name: model.name,
    gpu_id: gpu.id,
    gpu_name: gpu.name,
    parallelism: { tp, pp, dp, replica_gpus: replicaGpus, total_gpus: totalGpus },
    memory_check: {
      oom: infMetrics.oom,
      per_gpu_used_gb: round(infMetrics.memory_per_gpu_gb.total, 2),
      gpu_hbm_gb: gpu.hbm_gb,
      headroom_gb: round(infMetrics.memory_per_gpu_gb.headroom, 2),
      utilization_pct: round(infMetrics.utilization_pct, 1),
      max_batch_size: infMetrics.max_batch_size,
      breakdown_gb: {
        weights: round(infMetrics.memory_per_gpu_gb.weights, 2),
        kv_cache: round(infMetrics.memory_per_gpu_gb.kv_cache, 2),
        workspace: round(infMetrics.memory_per_gpu_gb.workspace, 2),
      },
    },
    roofline_summary: {
      ttft_ms: round(infMetrics.roofline.ttft_ms, 2),
      tpot_ms: round(infMetrics.roofline.tpot_ms, 2),
      tokens_per_sec_per_user: round(infMetrics.roofline.tokens_per_sec_per_user, 1),
      total_throughput_tok_s: round(infMetrics.roofline.total_throughput_tok_s * dp, 1),
      decode_bound: infMetrics.roofline.decode_bound,
    },
    estimated_cluster_usd_hr: round(totalGpus * gpu.estimated_cloud_usd_hr, 2),
    warnings,
    primary_recipe: recipes[targetFrameworks[0]],
    recipes,
  };
}

// ---------------------------------------------------------------------------
// Cluster Economics & Multi-GPU Pareto Comparator
// ---------------------------------------------------------------------------

function estimateTrainingMfu(gpu, precision, isMoE, override) {
  if (override != null) {
    const val = Number(override);
    if (!Number.isFinite(val) || val <= 0 || val > 1) {
      throw new Error(`target_mfu_override must be in (0, 1], got ${override}`);
    }
    return val;
  }

  const domain = gpu.nvlink_or_intra_bw_gb_s.domain_gpus || 1;
  let base;
  if (gpu.arch === 'Blackwell' && domain >= 72) base = 0.48;
  else if (gpu.arch === 'Blackwell') base = 0.45;
  else if (gpu.arch === 'Hopper' && domain >= 8) base = 0.42;
  else if (gpu.arch === 'Ampere' && domain >= 8) base = 0.40;
  else if (gpu.arch === 'CDNA 3' && domain >= 8) base = 0.36;
  else if (gpu.arch === 'Da Vinci' && domain >= 8) base = 0.34;
  else base = 0.26;

  if (precision === 'fp8') base *= 0.90;
  if (isMoE) base *= domain >= 72 ? 0.93 : 0.85;
  return Math.max(0.15, Math.min(0.70, base));
}

function chooseTrainingTopology({ model, params, gpu, numGpus, precision, optimizer, seqLen }) {
  const maxIntraTp = Math.max(1, Math.min(8, gpu.nvlink_or_intra_bw_gb_s.domain_gpus || 1));
  const tpCands = [1, 2, 4, 8].filter((v) => v <= maxIntraTp && numGpus % v === 0);
  const ppCands = [1, 2, 4, 8, 16].filter((v) => v <= model.num_layers && numGpus % v === 0);
  const epCands = params.is_moe
    ? [1, 4, 8, 16, 32].filter((v) => v <= model.num_experts)
    : [1];

  const strategies = ['zero1', 'zero2', 'hsdp', 'zero3'];
  const ckpts = ['selective', 'full'];

  for (const ckpt of ckpts) {
    let best = null;
    for (const tp of tpCands) {
      for (const pp of ppCands) {
        if (numGpus % (tp * pp) !== 0) continue;
        const dp = numGpus / (tp * pp);
        for (const ep of epCands) {
          if (ep > 1 && dp % ep !== 0) continue;
          for (const strategy of strategies) {
            if (strategy === 'hsdp' && dp <= maxIntraTp) continue;
            const shardSize = strategy === 'hsdp' ? Math.max(1, Math.min(dp, Math.floor(maxIntraTp / tp) || 1)) : undefined;
            if (strategy === 'hsdp' && dp % shardSize !== 0) continue;

            const mem = calcTrainingMemory(
              {
                model,
                gpu: gpu.id,
                precision,
                optimizer,
                strategy,
                dp,
                tp,
                pp,
                cp: 1,
                ep,
                shard_size: shardSize,
                micro_batch_size: 1,
                seq_len: seqLen,
                num_microbatches: Math.max(4, pp * 2),
                activation_checkpointing: ckpt,
                sequence_parallel: tp > 1,
              },
              { includeSuggestion: false },
            );
            if (mem.oom || mem.utilization_pct > 90) continue;

            // Prefer low PP (less bubble), moderate TP within NVLink, ZeRO-1/HSDP over ZeRO-3 for lower comm
            const stratPenalty = { zero1: 0, zero2: 10, hsdp: 15, zero3: 25 }[strategy] ?? 20;
            const epBonus = params.is_moe && ep > 1 ? -15 : 0;
            const score = pp * 40 + tp * 3 + stratPenalty + epBonus;
            if (!best || score < best.score) {
              best = { score, mem };
            }
          }
        }
      }
    }
    if (best) {
      return {
        ...best.mem.parallelism,
        per_gpu_hbm_gb: round(best.mem.gb.total, 2),
        hbm_utilization_pct: round(best.mem.utilization_pct, 1),
      };
    }
  }
  return null;
}

function markParetoFrontier(rows, costKey, sizeKey) {
  const eligible = rows.filter((r) => r.feasible);
  for (const row of rows) {
    row.pareto_optimal = false;
  }
  for (const a of eligible) {
    const dominated = eligible.some(
      (b) =>
        b !== a &&
        b[costKey] <= a[costKey] + 1e-12 &&
        b[sizeKey] <= a[sizeKey] &&
        (b[costKey] < a[costKey] - 1e-12 || b[sizeKey] < a[sizeKey]),
    );
    a.pareto_optimal = !dominated;
  }
}

function compareTrainingEconomics(config) {
  const model = resolveModelSpec(config.model ?? 'llama3-70b');
  const params = estimateModelParams(model);
  const totalTokensT = positiveNum(config.total_tokens_trillion ?? 15, 'total_tokens_trillion');
  const deadlineDays = positiveNum(config.deadline_days ?? 30, 'deadline_days');
  const precision = String(config.precision ?? 'bf16').toLowerCase();
  const optimizer = String(config.optimizer ?? 'adamw').toLowerCase();
  const seqLen = positiveInt(config.seq_len ?? 4096, 'seq_len');
  const gpuIds =
    Array.isArray(config.gpu_ids) && config.gpu_ids.length > 0
      ? config.gpu_ids
      : [...DEFAULT_ECONOMICS_GPU_IDS];

  const totalTokens = totalTokensT * 1e12;
  const totalFlops = 6 * params.active_params * totalTokens;
  const deadlineSec = deadlineDays * 86400;

  const results = gpuIds.map((gpuId) => {
    const gpu = getGpuSpec(gpuId);
    const peak = getPeakTflops(gpuId, precision, { fallbackToBf16: false });
    const nodeUnit = gpu.nvlink_or_intra_bw_gb_s.domain_gpus === 72 ? 72 : 8;

    if (!peak.native || peak.tflops == null) {
      return {
        gpu_id: gpu.id,
        gpu_name: gpu.name,
        vendor: gpu.vendor,
        arch: gpu.arch,
        feasible: false,
        reason: `${gpu.name} does not natively support ${precision.toUpperCase()} training.`,
        pareto_optimal: false,
      };
    }

    const mfu = estimateTrainingMfu(gpu, precision, params.is_moe, config.target_mfu_override);
    const effFlopsPerGpuS = peak.tflops * 1e12 * mfu;

    // 1. Deadline compute bound
    const computeGpus = Math.ceil(totalFlops / (effFlopsPerGpuS * deadlineSec));
    // 2. Minimum HBM-fitting GPU count from shared infra-math planner
    const minPlan = suggestParallelismPlan({
      model,
      gpu: gpu.id,
      precision,
      optimizer,
      seq_len: seqLen,
    });
    const memMinGpus = minPlan ? minPlan.total_gpus : nodeUnit;

    let numGpus = Math.max(nodeUnit, Math.ceil(Math.max(computeGpus, memMinGpus) / nodeUnit) * nodeUnit);
    let topology = chooseTrainingTopology({ model, params, gpu, numGpus, precision, optimizer, seqLen });

    // If rounded cluster couldn't find clean HBM-fitting factorisation, bump by nodeUnit up to 4x
    for (let bumps = 0; !topology && bumps < 4; bumps++) {
      numGpus += nodeUnit;
      topology = chooseTrainingTopology({ model, params, gpu, numGpus, precision, optimizer, seqLen });
    }

    if (!topology) {
      return {
        gpu_id: gpu.id,
        gpu_name: gpu.name,
        vendor: gpu.vendor,
        arch: gpu.arch,
        feasible: false,
        reason: `Could not fit ${model.name} within ${gpu.hbm_gb} GB HBM cleanly.`,
        pareto_optimal: false,
      };
    }

    const wallClockSec = totalFlops / (numGpus * effFlopsPerGpuS);
    const wallClockDays = wallClockSec / 86400;
    const wallClockHours = wallClockSec / 3600;
    const gpuHours = numGpus * wallClockHours;
    const totalCostUsd = gpuHours * gpu.estimated_cloud_usd_hr;
    const usdPer1mTokens = totalCostUsd / (totalTokens / 1e6);

    return {
      gpu_id: gpu.id,
      gpu_name: gpu.name,
      vendor: gpu.vendor,
      arch: gpu.arch,
      feasible: true,
      hbm_gb: gpu.hbm_gb,
      peak_tflops: peak.tflops,
      estimated_mfu: round(mfu, 3),
      effective_tflops_per_gpu: round(peak.tflops * mfu, 1),
      node_granularity: nodeUnit,
      num_gpus: numGpus,
      num_nodes_or_racks: numGpus / nodeUnit,
      recommended_parallelism: {
        strategy: topology.strategy,
        dp: topology.dp,
        tp: topology.tp,
        pp: topology.pp,
        cp: topology.cp,
        ep: topology.ep,
        activation_checkpointing: topology.activation_checkpointing,
        per_gpu_hbm_gb: topology.per_gpu_hbm_gb,
        hbm_utilization_pct: topology.hbm_utilization_pct,
      },
      wall_clock_days: round(wallClockDays, 2),
      deadline_met: wallClockDays <= deadlineDays + 1e-6,
      cluster_tokens_per_sec: Math.round(totalTokens / wallClockSec),
      hourly_cluster_usd: round(numGpus * gpu.estimated_cloud_usd_hr, 2),
      total_cloud_usd: Math.round(totalCostUsd),
      usd_per_1m_tokens: round(usdPer1mTokens, 4),
      cluster_power_kw: round((numGpus * gpu.tdp_w) / 1000, 1),
      gpu_usd_hr: gpu.estimated_cloud_usd_hr,
      pareto_optimal: false,
    };
  });

  markParetoFrontier(results, 'usd_per_1m_tokens', 'num_gpus');

  const feasible = results.filter((r) => r.feasible);
  const cheapest = [...feasible].sort((a, b) => a.usd_per_1m_tokens - b.usd_per_1m_tokens || a.num_gpus - b.num_gpus)[0] || null;
  const fastest = [...feasible].sort((a, b) => a.wall_clock_days - b.wall_clock_days || a.usd_per_1m_tokens - b.usd_per_1m_tokens)[0] || null;
  const smallestFootprint = [...feasible].sort((a, b) => a.num_gpus - b.num_gpus || a.usd_per_1m_tokens - b.usd_per_1m_tokens)[0] || null;

  return {
    mode: 'training',
    model_id: model.id,
    model_name: model.name,
    total_params_b: round(params.total_params_b, 2),
    active_params_b: round(params.active_params_b, 2),
    total_tokens_trillion: totalTokensT,
    total_flops: totalFlops,
    total_zflops: round(totalFlops / 1e21, 3),
    deadline_days: deadlineDays,
    precision,
    pareto_summary: {
      cheapest_gpu_id: cheapest?.gpu_id ?? null,
      cheapest_usd_per_1m_tokens: cheapest?.usd_per_1m_tokens ?? null,
      fastest_gpu_id: fastest?.gpu_id ?? null,
      fastest_wall_clock_days: fastest?.wall_clock_days ?? null,
      smallest_footprint_gpu_id: smallestFootprint?.gpu_id ?? null,
      smallest_footprint_gpus: smallestFootprint?.num_gpus ?? null,
      pareto_gpu_ids: feasible.filter((r) => r.pareto_optimal).map((r) => r.gpu_id),
    },
    comparisons: results,
  };
}

function compareInferenceEconomics(config) {
  const model = resolveModelSpec(config.model ?? 'llama3-70b');
  const params = estimateModelParams(model);
  const targetRpm = positiveNum(config.target_rpm ?? 600, 'target_rpm');
  const avgInput = positiveInt(config.avg_input_tokens ?? 2048, 'avg_input_tokens');
  const avgOutput = positiveInt(config.avg_output_tokens ?? 512, 'avg_output_tokens');
  const ttftSloMs = positiveNum(config.ttft_slo_ms ?? 1500, 'ttft_slo_ms');
  const tpotSloMs = positiveNum(config.tpot_slo_ms ?? 50, 'tpot_slo_ms');
  const weightPrec = String(config.precision ?? config.weight_precision ?? 'fp8').toLowerCase();
  const kvPrec = String(config.kv_precision ?? (weightPrec === 'fp8' ? 'fp8' : 'fp16')).toLowerCase();
  const gpuIds =
    Array.isArray(config.gpu_ids) && config.gpu_ids.length > 0
      ? config.gpu_ids
      : [...DEFAULT_ECONOMICS_GPU_IDS];

  const targetRps = targetRpm / 60;
  const targetOutputTokPerHr = targetRps * avgOutput * 3600;
  // Realistic serving engine utilization vs theoretical Roofline peak (vLLM/SGLang scheduling + TP AllReduce overhead)
  const SERVING_EFF = 0.65;

  const evalReplica = (gpuId, tp, batch) => {
    const inf = calcInferenceMetrics({
      model,
      gpu: gpuId,
      num_gpus: tp,
      prompt_len: avgInput,
      output_len: avgOutput,
      batch_size: batch,
      weight_precision: weightPrec,
      kv_precision: kvPrec,
    });
    const gpuSpec = getGpuSpec(gpuId);
    const intra = gpuSpec.nvlink_or_intra_bw_gb_s;
    const isPcieOrCrossDomain = /pcie/i.test(intra.protocol) || tp > (intra.domain_gpus || 1);
    let tpPenalty = 1;
    if (tp > 1) {
      if (!isPcieOrCrossDomain) {
        // High-speed intra-domain fabric (NVLink / Infinity Fabric / HCCS)
        tpPenalty = 1 + 0.04 * Math.log2(tp);
      } else {
        // PCIe / cross-domain TP AllReduce penalty scales inversely with link bandwidth:
        // PCIe Gen5 (64 GB/s uni): ~1.25x at TP=2, 1.50x at TP=4, 1.75x at TP=8
        // PCIe Gen4 (32 GB/s uni): ~1.50x at TP=2, 2.00x at TP=4, 2.50x at TP=8
        const linkBw = tp > 8 ? gpuSpec.inter_node_bw_gb_s.unidirectional : intra.unidirectional;
        const bwFactor = Math.min(0.55, Math.max(0.25, 16 / Math.max(1, linkBw)));
        tpPenalty = 1 + bwFactor * Math.log2(tp);
      }
    }
    const estTpotMs = (inf.roofline.tpot_ms / SERVING_EFF) * tpPenalty;
    // Single-request prefill time with chunked-prefill queueing factor at concurrency B
    const infSingle = batch === 1
      ? inf
      : calcInferenceMetrics({
          model,
          gpu: gpuId,
          num_gpus: tp,
          prompt_len: avgInput,
          output_len: avgOutput,
          batch_size: 1,
          weight_precision: weightPrec,
          kv_precision: kvPrec,
        });
    const queueMult = 1 + 0.12 * Math.log2(Math.max(1, batch));
    const estTtftMs = (infSingle.roofline.ttft_ms / SERVING_EFF) * tpPenalty * queueMult;
    return { inf, estTtftMs, estTpotMs };
  };

  const evaluateTpOption = (gpu, tp) => {
    const base1 = evalReplica(gpu.id, tp, 1);
    if (base1.inf.oom || base1.inf.max_batch_size < 1) return null;

    const sloMet = base1.estTtftMs <= ttftSloMs && base1.estTpotMs <= tpotSloMs;
    const maxHbmBatch = Math.max(1, Math.min(2048, base1.inf.max_batch_size));

    let maxBatch = 1;
    if (sloMet) {
      let lo = 1;
      let hi = maxHbmBatch;
      while (lo <= hi) {
        const mid = Math.floor((lo + hi) / 2);
        const ev = evalReplica(gpu.id, tp, mid);
        if (!ev.inf.oom && ev.estTtftMs <= ttftSloMs && ev.estTpotMs <= tpotSloMs) {
          maxBatch = mid;
          lo = mid + 1;
        } else {
          hi = mid - 1;
        }
      }
    }

    const atOp = evalReplica(gpu.id, tp, maxBatch);
    const serviceSec = atOp.estTtftMs / 1000 + (avgOutput * atOp.estTpotMs) / 1000;
    const replicaRps = maxBatch / serviceSec;
    const replicaOutputTokS = replicaRps * avgOutput;
    const requiredReplicas = Math.max(1, Math.ceil(targetRps / replicaRps));
    const totalGpus = requiredReplicas * tp;
    const hourlyFleetCostUsd = totalGpus * gpu.estimated_cloud_usd_hr;
    const usdPer1mOutputTokens = hourlyFleetCostUsd / (targetOutputTokPerHr / 1e6);
    const peakOutputTokPerHr = requiredReplicas * replicaOutputTokS * 3600;
    const usdPer1mOutputTokensAtPeak = hourlyFleetCostUsd / (peakOutputTokPerHr / 1e6);
    const fleetUtilPct = Math.min(100, (targetRps / (requiredReplicas * replicaRps)) * 100);

    return {
      gpu_id: gpu.id,
      gpu_name: gpu.name,
      vendor: gpu.vendor,
      arch: gpu.arch,
      feasible: true,
      slo_met: sloMet,
      hbm_gb: gpu.hbm_gb,
      tp_per_replica: tp,
      max_compliant_concurrency: maxBatch,
      max_hbm_concurrency: maxHbmBatch,
      est_ttft_ms: round(atOp.estTtftMs, 1),
      est_tpot_ms: round(atOp.estTpotMs, 2),
      tokens_per_sec_per_user: round(1000 / atOp.estTpotMs, 1),
      replica_rps: round(replicaRps, 2),
      replica_output_tok_s: round(replicaOutputTokS, 1),
      required_replicas: requiredReplicas,
      num_gpus: totalGpus,
      fleet_utilization_pct: round(fleetUtilPct, 1),
      hourly_fleet_usd: round(hourlyFleetCostUsd, 2),
      usd_per_1m_output_tokens: round(usdPer1mOutputTokens, 4),
      usd_per_1m_output_tokens_at_peak: round(usdPer1mOutputTokensAtPeak, 4),
      cluster_power_kw: round((totalGpus * gpu.tdp_w) / 1000, 1),
      gpu_usd_hr: gpu.estimated_cloud_usd_hr,
      recommended_parallelism: { tp, pp: 1, dp: requiredReplicas },
      pareto_optimal: false,
    };
  };

  const results = gpuIds.map((gpuId) => {
    const gpu = getGpuSpec(gpuId);
    const domain = gpu.nvlink_or_intra_bw_gb_s.domain_gpus || 1;
    const tpCandidates = [1, 2, 4, 8, 16].filter((v) => v <= Math.max(8, domain));

    const options = tpCandidates.map((tp) => evaluateTpOption(gpu, tp)).filter(Boolean);
    if (options.length === 0) {
      return {
        gpu_id: gpu.id,
        gpu_name: gpu.name,
        vendor: gpu.vendor,
        arch: gpu.arch,
        feasible: false,
        slo_met: false,
        reason: `${model.name} (${weightPrec.toUpperCase()}) does not fit in up to ${tpCandidates[tpCandidates.length - 1]}x ${gpu.name}.`,
        pareto_optimal: false,
      };
    }

    const compliant = options.filter((o) => o.slo_met);
    const pool = compliant.length > 0 ? compliant : options;
    pool.sort((a, b) => a.num_gpus - b.num_gpus || a.tp_per_replica - b.tp_per_replica || a.est_tpot_ms - b.est_tpot_ms);
    return pool[0];
  });

  // Pareto frontier prefers SLO-compliant GPUs when any meet SLO
  const sloCompliant = results.filter((r) => r.feasible && r.slo_met);
  const paretoPool = sloCompliant.length > 0 ? sloCompliant : results.filter((r) => r.feasible);
  markParetoFrontier(paretoPool, 'usd_per_1m_output_tokens', 'num_gpus');

  const cheapest = [...paretoPool].sort((a, b) => a.usd_per_1m_output_tokens - b.usd_per_1m_output_tokens || a.num_gpus - b.num_gpus)[0] || null;
  const fastest = [...paretoPool].sort((a, b) => a.est_tpot_ms - b.est_tpot_ms || a.usd_per_1m_output_tokens - b.usd_per_1m_output_tokens)[0] || null;
  const smallestFootprint = [...paretoPool].sort((a, b) => a.num_gpus - b.num_gpus || a.usd_per_1m_output_tokens - b.usd_per_1m_output_tokens)[0] || null;

  return {
    mode: 'inference',
    model_id: model.id,
    model_name: model.name,
    total_params_b: round(params.total_params_b, 2),
    active_params_b: round(params.active_params_b, 2),
    target_rpm: targetRpm,
    avg_input_tokens: avgInput,
    avg_output_tokens: avgOutput,
    ttft_slo_ms: ttftSloMs,
    tpot_slo_ms: tpotSloMs,
    precision: weightPrec,
    kv_precision: kvPrec,
    pareto_summary: {
      cheapest_gpu_id: cheapest?.gpu_id ?? null,
      cheapest_usd_per_1m_output_tokens: cheapest?.usd_per_1m_output_tokens ?? null,
      fastest_gpu_id: fastest?.gpu_id ?? null,
      fastest_tpot_ms: fastest?.est_tpot_ms ?? null,
      smallest_footprint_gpu_id: smallestFootprint?.gpu_id ?? null,
      smallest_footprint_gpus: smallestFootprint?.num_gpus ?? null,
      pareto_gpu_ids: paretoPool.filter((r) => r.pareto_optimal).map((r) => r.gpu_id),
    },
    comparisons: results,
  };
}

/**
 * Multi-GPU Cluster Economics & $/1M-Token Pareto Comparator for Training and Inference.
 */
export function compareClusterEconomics(config = {}) {
  const mode = String(config.mode ?? 'training').toLowerCase();
  if (mode === 'training') return compareTrainingEconomics(config);
  if (mode === 'inference') return compareInferenceEconomics(config);
  throw new Error(`Unsupported economics mode "${config.mode}". Expected: training, inference`);
}

export { GPU_SPECS, GPU_IDS, MODEL_PRESETS, MODEL_PRESET_IDS };
