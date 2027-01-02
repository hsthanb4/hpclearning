/**
 * Verified physical hardware specifications for global AI accelerators and interconnects.
 * Shared deterministic source of truth for web tools and Wave 2 MCP server.
 *
 * Units:
 * - hbm_gb: Memory capacity in GB (marketing / GiB nominal capacity per datasheet)
 * - hbm_bw_tb_s: Peak memory bandwidth in TB/s (1e12 bytes/s)
 * - *_tflops: Dense (non-sparse) Tensor Core / Matrix Engine peak TFLOPS (1e12 FLOP/s); null if unsupported natively
 * - nvlink_or_intra_bw_gb_s: { bidirectional, unidirectional, protocol, domain_gpus } in GB/s (1e9 bytes/s)
 * - inter_node_bw_gb_s: { bidirectional, unidirectional, protocol } per GPU in GB/s (1e9 bytes/s)
 * - tdp_w: Thermal Design Power in Watts
 * - estimated_cloud_usd_hr: Typical on-demand cloud rental price in USD/GPU-hour
 */

export const GPU_SPECS = Object.freeze({
  H100_SXM5_80GB: Object.freeze({
    id: 'H100_SXM5_80GB',
    name: 'NVIDIA H100 SXM5 80GB',
    vendor: 'NVIDIA',
    arch: 'Hopper',
    hbm_gb: 80,
    hbm_bw_tb_s: 3.35,
    fp32_tflops: 67,
    bf16_tflops: 989,
    fp8_tflops: 1978,
    fp4_tflops: null,
    nvlink_or_intra_bw_gb_s: Object.freeze({
      bidirectional: 900,
      unidirectional: 450,
      protocol: 'NVLink 4 (NVSwitch)',
      domain_gpus: 8,
    }),
    inter_node_bw_gb_s: Object.freeze({
      bidirectional: 100,
      unidirectional: 50,
      protocol: '400Gb/s NDR IB (per GPU)',
    }),
    tdp_w: 700,
    estimated_cloud_usd_hr: 2.8,
  }),

  H100_PCIe_80GB: Object.freeze({
    id: 'H100_PCIe_80GB',
    name: 'NVIDIA H100 PCIe 80GB',
    vendor: 'NVIDIA',
    arch: 'Hopper',
    hbm_gb: 80,
    hbm_bw_tb_s: 2.0,
    fp32_tflops: 51,
    bf16_tflops: 756,
    fp8_tflops: 1513,
    fp4_tflops: null,
    nvlink_or_intra_bw_gb_s: Object.freeze({
      bidirectional: 128,
      unidirectional: 64,
      protocol: 'PCIe Gen5 x16',
      domain_gpus: 2,
    }),
    inter_node_bw_gb_s: Object.freeze({
      bidirectional: 50,
      unidirectional: 25,
      protocol: '200Gb/s IB / RoCEv2 (per GPU)',
    }),
    tdp_w: 350,
    estimated_cloud_usd_hr: 2.2,
  }),

  H200_SXM_141GB: Object.freeze({
    id: 'H200_SXM_141GB',
    name: 'NVIDIA H200 SXM 141GB',
    vendor: 'NVIDIA',
    arch: 'Hopper',
    hbm_gb: 141,
    hbm_bw_tb_s: 4.8,
    fp32_tflops: 67,
    bf16_tflops: 989,
    fp8_tflops: 1978,
    fp4_tflops: null,
    nvlink_or_intra_bw_gb_s: Object.freeze({
      bidirectional: 900,
      unidirectional: 450,
      protocol: 'NVLink 4 (NVSwitch)',
      domain_gpus: 8,
    }),
    inter_node_bw_gb_s: Object.freeze({
      bidirectional: 100,
      unidirectional: 50,
      protocol: '400Gb/s NDR IB (per GPU)',
    }),
    tdp_w: 700,
    estimated_cloud_usd_hr: 3.5,
  }),

  B200_SXM_192GB: Object.freeze({
    id: 'B200_SXM_192GB',
    name: 'NVIDIA B200 SXM 180GB',
    vendor: 'NVIDIA',
    arch: 'Blackwell',
    hbm_gb: 180, // Shipped HGX B200 SXM has 180 GB HBM3e (GB200 NVL72 ships 186-192 GB/GPU)
    hbm_bw_tb_s: 8.0,
    fp32_tflops: 80,
    bf16_tflops: 2250,
    fp8_tflops: 4500,
    fp4_tflops: 9000,
    nvlink_or_intra_bw_gb_s: Object.freeze({
      bidirectional: 1800,
      unidirectional: 900,
      protocol: 'NVLink 5 (NVSwitch)',
      domain_gpus: 8,
    }),
    inter_node_bw_gb_s: Object.freeze({
      bidirectional: 200,
      unidirectional: 100,
      protocol: '800Gb/s ConnectX-8 IB (per GPU)',
    }),
    tdp_w: 1000,
    estimated_cloud_usd_hr: 5.5,
  }),

  GB200_NVL72_PER_GPU: Object.freeze({
    id: 'GB200_NVL72_PER_GPU',
    name: 'NVIDIA GB200 NVL72 (per GPU)',
    vendor: 'NVIDIA',
    arch: 'Blackwell',
    hbm_gb: 192,
    hbm_bw_tb_s: 8.0,
    fp32_tflops: 90,
    bf16_tflops: 2500,
    fp8_tflops: 5000,
    fp4_tflops: 10000,
    nvlink_or_intra_bw_gb_s: Object.freeze({
      bidirectional: 1800,
      unidirectional: 900,
      protocol: 'NVLink 5 (72-GPU Domain)',
      domain_gpus: 72,
    }),
    inter_node_bw_gb_s: Object.freeze({
      bidirectional: 200,
      unidirectional: 100,
      protocol: '800Gb/s Quantum-X800 IB (per GPU)',
    }),
    tdp_w: 1200,
    estimated_cloud_usd_hr: 6.5,
  }),

  A100_SXM4_80GB: Object.freeze({
    id: 'A100_SXM4_80GB',
    name: 'NVIDIA A100 SXM4 80GB',
    vendor: 'NVIDIA',
    arch: 'Ampere',
    hbm_gb: 80,
    hbm_bw_tb_s: 2.039,
    fp32_tflops: 19.5,
    bf16_tflops: 312,
    fp8_tflops: null,
    fp4_tflops: null,
    nvlink_or_intra_bw_gb_s: Object.freeze({
      bidirectional: 600,
      unidirectional: 300,
      protocol: 'NVLink 3 (NVSwitch)',
      domain_gpus: 8,
    }),
    inter_node_bw_gb_s: Object.freeze({
      bidirectional: 50,
      unidirectional: 25,
      protocol: '200Gb/s HDR IB (per GPU)',
    }),
    tdp_w: 400,
    estimated_cloud_usd_hr: 1.6,
  }),

  L40S_48GB: Object.freeze({
    id: 'L40S_48GB',
    name: 'NVIDIA L40S 48GB',
    vendor: 'NVIDIA',
    arch: 'Ada Lovelace',
    hbm_gb: 48,
    hbm_bw_tb_s: 0.864,
    fp32_tflops: 91.6,
    // FP32-accumulate dense Tensor Core standard (FP16-accumulate is 2x: 362 / 733 TFLOPS)
    bf16_tflops: 181,
    fp8_tflops: 366.5,
    fp4_tflops: null,
    nvlink_or_intra_bw_gb_s: Object.freeze({
      bidirectional: 64,
      unidirectional: 32,
      protocol: 'PCIe Gen4 x16',
      domain_gpus: 1,
    }),
    inter_node_bw_gb_s: Object.freeze({
      bidirectional: 25,
      unidirectional: 12.5,
      protocol: '100GbE RoCEv2 (per GPU)',
    }),
    tdp_w: 350,
    estimated_cloud_usd_hr: 1.15,
  }),

  RTX_4090_24GB: Object.freeze({
    id: 'RTX_4090_24GB',
    name: 'NVIDIA RTX 4090 24GB',
    vendor: 'NVIDIA',
    arch: 'Ada Lovelace',
    hbm_gb: 24,
    hbm_bw_tb_s: 1.008,
    fp32_tflops: 82.6,
    // FP32-accumulate dense Tensor Core standard (FP16-accumulate is 2x: 330.3 / 660.6 TFLOPS)
    bf16_tflops: 165.2,
    fp8_tflops: 330.3,
    fp4_tflops: null,
    nvlink_or_intra_bw_gb_s: Object.freeze({
      bidirectional: 64,
      unidirectional: 32,
      protocol: 'PCIe Gen4 x16',
      domain_gpus: 1,
    }),
    inter_node_bw_gb_s: Object.freeze({
      bidirectional: 12.5,
      unidirectional: 6.25,
      protocol: '50GbE / Consumer NIC',
    }),
    tdp_w: 450,
    estimated_cloud_usd_hr: 0.45,
  }),

  MI300X_192GB: Object.freeze({
    id: 'MI300X_192GB',
    name: 'AMD Instinct MI300X 192GB',
    vendor: 'AMD',
    arch: 'CDNA 3',
    hbm_gb: 192,
    hbm_bw_tb_s: 5.3,
    fp32_tflops: 163.4,
    bf16_tflops: 1307,
    fp8_tflops: 2615,
    fp4_tflops: null,
    nvlink_or_intra_bw_gb_s: Object.freeze({
      bidirectional: 896,
      unidirectional: 448,
      protocol: 'Infinity Fabric (7x 128 GB/s)',
      domain_gpus: 8,
    }),
    inter_node_bw_gb_s: Object.freeze({
      bidirectional: 100,
      unidirectional: 50,
      protocol: '400GbE RoCEv2 (per GPU)',
    }),
    tdp_w: 750,
    estimated_cloud_usd_hr: 2.6,
  }),

  MI325X_256GB: Object.freeze({
    id: 'MI325X_256GB',
    name: 'AMD Instinct MI325X 256GB',
    vendor: 'AMD',
    arch: 'CDNA 3',
    hbm_gb: 256,
    hbm_bw_tb_s: 6.0,
    fp32_tflops: 163.4,
    bf16_tflops: 1307,
    fp8_tflops: 2615,
    fp4_tflops: null,
    nvlink_or_intra_bw_gb_s: Object.freeze({
      bidirectional: 896,
      unidirectional: 448,
      protocol: 'Infinity Fabric (7x 128 GB/s)',
      domain_gpus: 8,
    }),
    inter_node_bw_gb_s: Object.freeze({
      bidirectional: 100,
      unidirectional: 50,
      protocol: '400GbE RoCEv2 (per GPU)',
    }),
    tdp_w: 1000,
    estimated_cloud_usd_hr: 3.2,
  }),

  Ascend_910B_64GB: Object.freeze({
    id: 'Ascend_910B_64GB',
    name: 'Huawei Ascend 910B 64GB',
    vendor: 'Huawei',
    arch: 'Da Vinci',
    hbm_gb: 64,
    hbm_bw_tb_s: 1.2,
    fp32_tflops: 80,
    bf16_tflops: 320,
    fp8_tflops: null,
    fp4_tflops: null,
    nvlink_or_intra_bw_gb_s: Object.freeze({
      bidirectional: 392,
      unidirectional: 196,
      protocol: 'HCCS (7x 56 GB/s)',
      domain_gpus: 8,
    }),
    inter_node_bw_gb_s: Object.freeze({
      bidirectional: 50,
      unidirectional: 25,
      protocol: '200Gb/s RoCEv2 (per NPU)',
    }),
    tdp_w: 400,
    estimated_cloud_usd_hr: 1.5,
  }),
});

export const GPU_IDS = Object.freeze(Object.keys(GPU_SPECS));

const PRECISION_FIELD_MAP = Object.freeze({
  fp32: 'fp32_tflops',
  bf16: 'bf16_tflops',
  fp16: 'bf16_tflops',
  fp8: 'fp8_tflops',
  fp4: 'fp4_tflops',
});

const GPU_ID_ALIASES = Object.freeze({
  B200_SXM_180GB: 'B200_SXM_192GB',
});

/**
 * Resolve a GPU specification by ID. Throws on unknown ID (fail-fast boundary).
 */
export function getGpuSpec(gpuId) {
  const spec = GPU_SPECS[gpuId] || GPU_SPECS[GPU_ID_ALIASES[gpuId]];
  if (!spec) {
    throw new Error(`Unknown GPU ID "${gpuId}". Valid IDs: ${GPU_IDS.join(', ')}`);
  }
  return spec;
}

/**
 * Resolve peak dense TFLOPS for a given precision, optionally falling back to BF16
 * when running weight-only quantized workloads on hardware without native FP8/FP4 Tensor Cores.
 */
export function getPeakTflops(gpuId, precision = 'bf16', { fallbackToBf16 = false } = {}) {
  const gpu = getGpuSpec(gpuId);
  const key = String(precision).toLowerCase();
  const field = PRECISION_FIELD_MAP[key];
  if (!field) {
    throw new Error(`Unsupported precision "${precision}". Expected one of: fp32, bf16, fp16, fp8, fp4`);
  }
  const value = gpu[field];
  if (value != null) {
    return { tflops: value, native: true, effective_precision: key === 'fp16' ? 'bf16' : key };
  }
  if (fallbackToBf16) {
    return { tflops: gpu.bf16_tflops, native: false, effective_precision: 'bf16' };
  }
  return { tflops: null, native: false, effective_precision: null };
}

/**
 * Compute Roofline metrics for a target GPU, precision, and workload arithmetic intensity (FLOPs/byte).
 *
 * Ridge point: I* = Peak_TFLOPS / Peak_HBM_BW_TB_s  (FLOPs/byte)
 * Attainable TFLOPS: min(Peak_TFLOPS, I * Peak_HBM_BW_TB_s)
 */
export function computeRoofline(gpuId, precision = 'bf16', arithmeticIntensity = 128) {
  const gpu = getGpuSpec(gpuId);
  const ai = Number(arithmeticIntensity);
  if (!Number.isFinite(ai) || ai < 0) {
    throw new Error(`arithmeticIntensity must be a finite non-negative number, got ${arithmeticIntensity}`);
  }

  const peakInfo = getPeakTflops(gpuId, precision, { fallbackToBf16: false });
  if (peakInfo.tflops === null) {
    return {
      gpu_id: gpu.id,
      gpu_name: gpu.name,
      precision: String(precision).toLowerCase(),
      supported: false,
      hbm_bw_tb_s: gpu.hbm_bw_tb_s,
      peak_tflops: 0,
      ridge_point: 0,
      arithmetic_intensity: ai,
      attainable_tflops: 0,
      bound_status: 'unsupported',
      compute_utilization_pct: 0,
      bandwidth_utilization_pct: 0,
      efficiency_headroom_pct: 0,
      usd_per_peak_tflop_hr: null,
      usd_per_effective_tflop_hr: null,
    };
  }

  const peakTflops = peakInfo.tflops;
  const ridgePoint = peakTflops / gpu.hbm_bw_tb_s;
  const memoryCeilingTflops = ai * gpu.hbm_bw_tb_s;
  const attainableTflops = Math.min(peakTflops, memoryCeilingTflops);
  const boundStatus = ai < ridgePoint ? 'memory-bound' : 'compute-bound';
  const computeUtilizationPct = (attainableTflops / peakTflops) * 100;
  const bandwidthUtilizationPct = ai === 0 ? 0 : Math.min(100, (attainableTflops / memoryCeilingTflops) * 100);
  const efficiencyHeadroomPct = Math.max(0, 100 - computeUtilizationPct);

  return {
    gpu_id: gpu.id,
    gpu_name: gpu.name,
    precision: peakInfo.effective_precision,
    supported: true,
    hbm_bw_tb_s: gpu.hbm_bw_tb_s,
    peak_tflops: peakTflops,
    ridge_point: ridgePoint,
    arithmetic_intensity: ai,
    attainable_tflops: attainableTflops,
    bound_status: boundStatus,
    compute_utilization_pct: computeUtilizationPct,
    bandwidth_utilization_pct: bandwidthUtilizationPct,
    efficiency_headroom_pct: efficiencyHeadroomPct,
    usd_per_peak_tflop_hr: gpu.estimated_cloud_usd_hr / peakTflops,
    usd_per_effective_tflop_hr: attainableTflops > 0 ? gpu.estimated_cloud_usd_hr / attainableTflops : null,
  };
}
