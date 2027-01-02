import { GPU_SPECS, GPU_IDS } from './gpu-specs.mjs';
import { downloadShareCardPng } from './share-card.mjs';
import {
  MODEL_PRESETS,
  MODEL_PRESET_IDS,
  estimateModelParams,
  calcTrainingMemory,
  calcCommunicationVolumes,
  calcInferenceMetrics,
} from './infra-math.mjs';
import {
  initTheme,
  getInitialLang,
  setSavedLang,
  copyText,
  showToast,
  bindNewsletterForm,
} from './ui-shell.mjs';

const I18N = {
  en: {
    nav_hub: 'Tools Hub', nav_mem: 'Memory & Comm', nav_gpu: 'GPU & Roofline', nav_drill: 'Interview Drill', nav_course: 'English',
    page_title: 'LLM Memory & 5D Parallelism Calculator',
    page_sub: 'Exact per-GPU static states, activation checkpoints, HSDP/Ulysses communication volumes, and Roofline inference metrics.',
    mode_train: 'Training', mode_inf: 'Inference',
    btn_png: 'Export PNG', btn_share: 'Copy Share URL', btn_md: 'Copy Markdown', btn_json: 'Copy JSON', btn_autofix: 'Auto-Fix Parallelism',
    sec_model: 'Model & Hardware', lbl_model: 'Model Architecture', lbl_gpu: 'Target GPU',
    sec_train_recipe: 'Training Recipe', lbl_prec: 'Precision', lbl_opt: 'Optimizer', lbl_shard: 'Sharding Strategy',
    lbl_ckpt: 'Checkpointing', lbl_mbs: 'Micro-Batch', lbl_seq: 'Seq Len', lbl_mb: 'Microbatches',
    sec_parallel: '5D Parallelism Topology', lbl_master: 'FP32 Master Weights', lbl_sp: 'Sequence Parallel (SP)',
    sec_inf_recipe: 'Inference Serving Config', lbl_wprec: 'Weight Precision', lbl_kvprec: 'KV Cache Precision',
    lbl_prompt: 'Prompt Len', lbl_output: 'Output Len', lbl_batch: 'Batch Size',
    sec_mem_bar: 'Per-GPU HBM Breakdown', sec_comm: 'Communication Volume / Step',
    sec_topology: 'Step Latency & Topology Telemetry', sec_kv: 'KV Cache Telemetry', sec_roof: 'Roofline Prefill & Decode',
    nl_title: 'AI Infra Engineering Notes', nl_desc: 'First-principles derivations on 5D parallelism, FlashAttention, and inference systems. Zero fluff.',
    nl_btn: 'Subscribe', course_title: 'HPC & AI Infra Pro Course',
    course_desc: 'Master the derivations behind every formula here: 108 hands-on lessons and 197 interview solutions.',
    course_btn: 'Explore Pro Edition →', mcp_card_title: 'Formula Cheatsheet & ZeRO / FSDP2 Guide',
    mcp_card_desc: 'Review the first-principles byte accounting proofs behind 5D parallelism, HSDP, Ulysses CP, and MLA KV cache.', copy_mcp: 'Open Cheatsheet →',
    weights: 'Weights', grads: 'Gradients', optimizer: 'Optimizer States', activations: 'Activations',
    kv_cache: 'KV Cache', workspace: 'Workspace', free: 'Free Headroom',
    kpi_hbm: 'Per-GPU Memory', kpi_gpus: 'Total GPUs', kpi_cost: 'Est. Cluster Cost', kpi_comm: 'Est. Comm Time / Step',
    kpi_max_batch: 'Max Concurrent Batch', kpi_tps: 'Total Decode Throughput', kpi_ttft: 'Roofline TTFT',
    oom_title: 'Out of Memory (OOM)', fits: 'Fits in HBM', oom_badge: 'OOM',
    copied_url: 'Shareable URL copied', copied_md: 'Markdown report copied', copied_json: 'JSON report copied', copied_mcp: 'MCP config copied',
    autofix_applied: 'Applied minimum-cost parallelism plan',
  },
  zh: {
    nav_hub: '工具总览', nav_mem: '显存与通信精算', nav_gpu: 'GPU 对比与 Roofline', nav_drill: '面试刷题 (SM-2)', nav_course: '系统课程',
    page_title: '大模型显存与 5D 并行精算器',
    page_sub: '精确量化单卡静态显存、激活重计算、HSDP/Ulysses 通信量与推理 Roofline 吞吐。',
    mode_train: '分布式训练', mode_inf: '推理部署',
    btn_png: '导出 PNG', btn_share: '复制分享链接', btn_md: '复制 Markdown', btn_json: '复制 JSON', btn_autofix: '一键自动修复并行',
    sec_model: '模型与加速卡', lbl_model: '模型架构', lbl_gpu: '目标加速卡',
    sec_train_recipe: '训练配方', lbl_prec: '计算精度', lbl_opt: '优化器', lbl_shard: '分片策略',
    lbl_ckpt: '激活重计算', lbl_mbs: 'Micro-Batch', lbl_seq: '序列长度', lbl_mb: '微批次数',
    sec_parallel: '5D 并行拓扑', lbl_master: 'FP32 主权重', lbl_sp: '序列并行 (SP)',
    sec_inf_recipe: '推理服务配置', lbl_wprec: '权重精度', lbl_kvprec: 'KV Cache 精度',
    lbl_prompt: '输入 Prompt 长度', lbl_output: '输出长度', lbl_batch: '并发 Batch',
    sec_mem_bar: '单卡 HBM 显存构成', sec_comm: '单步单卡通信量拆分',
    sec_topology: '通信耗时与拓扑指标', sec_kv: 'KV Cache 压缩与占用', sec_roof: 'Roofline 理论首字与解码时延',
    nl_title: 'AI Infra 工程深度笔记', nl_desc: '5D 并行、FlashAttention 与推理引擎第一性原理推导，无营销噪音。',
    nl_btn: '订阅更新', course_title: 'HPC & AI Infra 系统课程',
    course_desc: '吃透每个公式背后的源码与白板推导：108 节实战课 + 197 道大厂真题全解。',
    course_btn: '查看 Pro 课程 →', mcp_card_title: '核心公式速查与 ZeRO / FSDP2 推导',
    mcp_card_desc: '查阅 5D 并行、HSDP 通信、Ulysses 序列并行与 MLA KV Cache 背后的第一性原理推导。', copy_mcp: '打开公式速查 →',
    weights: '模型权重', grads: '梯度', optimizer: '优化器状态', activations: '激活值',
    kv_cache: 'KV Cache', workspace: '运行时缓存', free: '剩余空间',
    kpi_hbm: '单卡显存占用', kpi_gpus: '集群总卡数', kpi_cost: '估算集群费用', kpi_comm: '单步通信耗时',
    kpi_max_batch: '最大并发 Batch', kpi_tps: '总解码吞吐', kpi_ttft: '理论首字时延 TTFT',
    oom_title: '显存溢出 (OOM)', fits: '显存充足', oom_badge: '显存溢出',
    copied_url: '已复制带参数分享链接', copied_md: '已复制 Markdown 报告', copied_json: '已复制 JSON 报告', copied_mcp: '已复制 MCP 配置',
    autofix_applied: '已应用最小成本并行修复方案',
  },
};

const $ = (id) => document.getElementById(id);
const pow2 = (exp) => 2 ** Number(exp);
const log2Clamped = (val, maxExp) => Math.max(0, Math.min(maxExp, Math.round(Math.log2(Math.max(1, Number(val))))));

let lang = getInitialLang();
let mode = 'train';
let lastSnapshot = null;

function populateSelectors() {
  const modelSel = $('modelSelect');
  MODEL_PRESET_IDS.forEach((id) => {
    const p = estimateModelParams(id);
    const opt = document.createElement('option');
    opt.value = id;
    opt.textContent = `${MODEL_PRESETS[id].name} (${p.total_params_b.toFixed(1)}B${p.is_moe ? `, ${p.active_params_b.toFixed(1)}B active` : ''})`;
    modelSel.appendChild(opt);
  });
  const customOpt = document.createElement('option');
  customOpt.value = 'custom';
  customOpt.textContent = 'Custom Architecture...';
  modelSel.appendChild(customOpt);
  modelSel.value = 'llama3-70b';

  const gpuSel = $('gpuSelect');
  GPU_IDS.forEach((id) => {
    const g = GPU_SPECS[id];
    const opt = document.createElement('option');
    opt.value = id;
    opt.textContent = `${g.name} (${g.hbm_gb} GB · ${g.hbm_bw_tb_s} TB/s)`;
    gpuSel.appendChild(opt);
  });
  gpuSel.value = 'H100_SXM5_80GB';
}

function hydrateFromUrl() {
  const q = new URLSearchParams(window.location.search);
  if (q.get('mode') === 'inf') mode = 'inf';
  if (q.get('model') && (MODEL_PRESETS[q.get('model')] || q.get('model') === 'custom')) $('modelSelect').value = q.get('model');
  if (q.get('gpu') && GPU_SPECS[q.get('gpu')]) $('gpuSelect').value = q.get('gpu');
  if (q.get('prec')) $('trainPrecision').value = q.get('prec');
  if (q.get('opt')) $('optimizerSelect').value = q.get('opt');
  if (q.get('strategy')) $('strategySelect').value = q.get('strategy');
  if (q.get('ckpt')) $('ckptSelect').value = q.get('ckpt');
  if (q.get('dp')) $('dpSlider').value = log2Clamped(q.get('dp'), 8);
  if (q.get('tp')) $('tpSlider').value = log2Clamped(q.get('tp'), 4);
  if (q.get('pp')) $('ppSlider').value = log2Clamped(q.get('pp'), 4);
  if (q.get('cp')) $('cpSlider').value = log2Clamped(q.get('cp'), 4);
  if (q.get('ep')) $('epSlider').value = log2Clamped(q.get('ep'), 5);
  if (q.get('seq')) $('seqLenInput').value = q.get('seq');
  if (q.get('mbs')) $('mbsInput').value = q.get('mbs');
  if (q.get('mb')) $('numMbInput').value = q.get('mb');
  if (q.get('sp') !== null) $('spCheck').checked = q.get('sp') !== '0' && q.get('sp') !== 'false';
  if (q.get('master') !== null) $('masterFp32Check').checked = q.get('master') !== '0' && q.get('master') !== 'false';
  if (q.get('s')) $('shardSizeInput').value = q.get('s');
  if (q.get('r')) $('repSizeInput').value = q.get('r');
  if (q.get('layers')) $('cLayers').value = q.get('layers');
  if (q.get('hidden')) $('cHidden').value = q.get('hidden');
  if (q.get('ffn')) $('cFfn').value = q.get('ffn');
  if (q.get('heads')) $('cHeads').value = q.get('heads');
  if (q.get('kvHeads')) $('cKvHeads').value = q.get('kvHeads');
  if (q.get('vocab')) $('cVocab').value = q.get('vocab');
  if (q.get('experts')) $('cExperts').value = q.get('experts');
  if (q.get('active')) $('cActive').value = q.get('active');
  if (q.get('mla') !== null) $('cMla').value = q.get('mla');
  if (q.get('wprec')) $('infWeightPrec').value = q.get('wprec');
  if (q.get('kvprec')) $('infKvPrec').value = q.get('kvprec');
  if (q.get('itp')) $('infTpSlider').value = log2Clamped(q.get('itp'), 4);
  if (q.get('prompt')) $('promptLenInput').value = q.get('prompt');
  if (q.get('out')) $('outputLenInput').value = q.get('out');
  if (q.get('batch')) $('infBatchInput').value = q.get('batch');
}

function getModelInput() {
  const val = $('modelSelect').value;
  if (val !== 'custom') return val;
  const numExperts = Math.max(1, Number($('cExperts').value) || 1);
  return {
    id: 'custom',
    name: 'Custom Transformer',
    num_layers: Math.max(1, Number($('cLayers').value) || 32),
    hidden_size: Math.max(256, Number($('cHidden').value) || 4096),
    ffn_size: Math.max(512, Number($('cFfn').value) || 14336),
    num_heads: Math.max(1, Number($('cHeads').value) || 32),
    num_kv_heads: Math.max(1, Number($('cKvHeads').value) || 8),
    vocab_size: Math.max(1000, Number($('cVocab').value) || 128256),
    num_experts: numExperts,
    active_experts: Math.min(numExperts, Math.max(1, Number($('cActive').value) || 1)),
    mla_latent_dim: Math.max(0, Number($('cMla').value) || 0),
  };
}

function syncUrl() {
  const q = new URLSearchParams();
  q.set('lang', lang);
  q.set('mode', mode);
  q.set('model', $('modelSelect').value);
  q.set('gpu', $('gpuSelect').value);
  if ($('modelSelect').value === 'custom') {
    q.set('layers', $('cLayers').value);
    q.set('hidden', $('cHidden').value);
    q.set('ffn', $('cFfn').value);
    q.set('heads', $('cHeads').value);
    q.set('kvHeads', $('cKvHeads').value);
    q.set('vocab', $('cVocab').value);
    q.set('experts', $('cExperts').value);
    q.set('active', $('cActive').value);
    q.set('mla', $('cMla').value);
  }
  if (mode === 'train') {
    q.set('prec', $('trainPrecision').value);
    q.set('opt', $('optimizerSelect').value);
    q.set('strategy', $('strategySelect').value);
    q.set('ckpt', $('ckptSelect').value);
    q.set('dp', pow2($('dpSlider').value));
    q.set('tp', pow2($('tpSlider').value));
    q.set('pp', pow2($('ppSlider').value));
    q.set('cp', pow2($('cpSlider').value));
    q.set('ep', pow2($('epSlider').value));
    q.set('seq', $('seqLenInput').value);
    q.set('mbs', $('mbsInput').value);
    q.set('mb', $('numMbInput').value);
    q.set('sp', $('spCheck').checked ? '1' : '0');
    q.set('master', $('masterFp32Check').checked ? '1' : '0');
    if ($('strategySelect').value === 'hsdp') {
      q.set('s', $('shardSizeInput').value);
      q.set('r', $('repSizeInput').value);
    }
  } else {
    q.set('wprec', $('infWeightPrec').value);
    q.set('kvprec', $('infKvPrec').value);
    q.set('itp', pow2($('infTpSlider').value));
    q.set('prompt', $('promptLenInput').value);
    q.set('out', $('outputLenInput').value);
    q.set('batch', $('infBatchInput').value);
  }
  history.replaceState(null, '', `${window.location.pathname}?${q.toString()}`);
}

function fmtGb(v) {
  return `${v.toFixed(v >= 100 ? 1 : 2)} GB`;
}

function renderStackedBar(segments, capacityGb, totalGb) {
  const scaleMax = Math.max(capacityGb, totalGb);
  const track = $('memBarTrack');
  track.innerHTML = '';

  segments.forEach((seg) => {
    if (seg.gb <= 0) return;
    const el = document.createElement('div');
    el.className = 'mem-seg';
    el.style.width = `${(seg.gb / scaleMax) * 100}%`;
    el.style.background = seg.color;
    el.title = `${seg.label}: ${fmtGb(seg.gb)}`;
    track.appendChild(el);
  });

  if (totalGb > capacityGb) {
    const capLine = document.createElement('div');
    capLine.className = 'mem-cap-line';
    capLine.style.left = `${(capacityGb / scaleMax) * 100}%`;
    capLine.title = `HBM Limit: ${capacityGb} GB`;
    track.appendChild(capLine);
  }

  const legend = $('memLegend');
  legend.innerHTML = segments
    .map(
      (seg) => `<div class="legend-item">
        <span class="legend-left"><span class="swatch" style="background:${seg.color}"></span>${seg.label}</span>
        <span class="num">${fmtGb(seg.gb)}</span>
      </div>`
    )
    .join('');
}

function renderKpis(cards) {
  $('kpiGrid').innerHTML = cards
    .map(
      (c) => `<div class="kpi-card">
        <div class="kpi-label">${c.label}</div>
        <div class="kpi-value" style="${c.color ? `color:${c.color}` : ''}">${c.value}</div>
        <div class="kpi-sub">${c.sub}</div>
      </div>`
    )
    .join('');
}

function renderMetricList(containerId, rows) {
  $(containerId).innerHTML = rows
    .map(([k, v]) => `<div class="metric-row"><span>${k}</span><span class="num">${v}</span></div>`)
    .join('');
}

function update() {
  const t = I18N[lang];
  const modelInput = getModelInput();
  const gpuId = $('gpuSelect').value;
  const params = estimateModelParams(modelInput);

  $('customModelBox').classList.toggle('hidden', $('modelSelect').value !== 'custom');
  $('modelParamBadge').textContent = params.is_moe
    ? `${params.total_params_b.toFixed(1)}B (${params.active_params_b.toFixed(1)}B act)`
    : `${params.total_params_b.toFixed(1)}B`;

  $('trainControls').classList.toggle('hidden', mode !== 'train');
  $('infControls').classList.toggle('hidden', mode !== 'inf');
  $('trainResultsSection').classList.toggle('hidden', mode !== 'train');
  $('infResultsSection').classList.toggle('hidden', mode !== 'inf');
  $('modeTrainBtn').classList.toggle('active', mode === 'train');
  $('modeInfBtn').classList.toggle('active', mode === 'inf');

  $('dpVal').textContent = pow2($('dpSlider').value);
  $('tpVal').textContent = pow2($('tpSlider').value);
  $('ppVal').textContent = pow2($('ppSlider').value);
  $('cpVal').textContent = pow2($('cpSlider').value);
  $('epVal').textContent = pow2($('epSlider').value);
  $('infTpVal').textContent = pow2($('infTpSlider').value);

  const strategy = $('strategySelect').value;
  $('hsdpRow').classList.toggle('hidden', strategy !== 'hsdp');

  if (mode === 'train') {
    const cfg = {
      model: modelInput,
      gpu: gpuId,
      precision: $('trainPrecision').value,
      optimizer: $('optimizerSelect').value,
      master_weights_fp32: $('masterFp32Check').checked,
      strategy,
      dp: pow2($('dpSlider').value),
      shard_size: strategy === 'hsdp' ? Math.max(1, Number($('shardSizeInput').value) || 8) : undefined,
      replicate_size: strategy === 'hsdp' ? Math.max(1, Number($('repSizeInput').value) || 2) : undefined,
      tp: pow2($('tpSlider').value),
      pp: pow2($('ppSlider').value),
      cp: pow2($('cpSlider').value),
      ep: pow2($('epSlider').value),
      sequence_parallel: $('spCheck').checked,
      activation_checkpointing: $('ckptSelect').value,
      micro_batch_size: Math.max(1, Number($('mbsInput').value) || 1),
      seq_len: Math.max(128, Number($('seqLenInput').value) || 4096),
      num_microbatches: Math.max(1, Number($('numMbInput').value) || 4),
    };

    const mem = calcTrainingMemory(cfg);
    const comm = calcCommunicationVolumes(cfg);
    lastSnapshot = { mode: 'train', config: cfg, memory: mem, communication: comm };

    // OOM banner
    $('oomAlert').classList.toggle('hidden', !mem.oom);
    if (mem.oom) {
      $('oomTitle').textContent = `${t.oom_title}: ${fmtGb(mem.gb.total)} / ${mem.gpu_hbm_gb} GB`;
      const sp = mem.suggested_plan;
      $('oomDetail').textContent = sp
        ? `Suggested fit: ${sp.config.strategy.toUpperCase()} · DP=${sp.config.dp} TP=${sp.config.tp} PP=${sp.config.pp} EP=${sp.config.ep} (${sp.config.activation_checkpointing}) → ${sp.per_gpu_gb.toFixed(1)} GB/GPU on ${sp.total_gpus} GPUs ($${sp.estimated_cluster_usd_hr.toFixed(0)}/hr).`
        : 'Exceeds HBM capacity even across search bounds; increase GPU count or switch to higher-HBM GPU.';
      $('autoFixBtn').disabled = !sp;
    }

    $('warnBox').classList.toggle('hidden', comm.warnings.length === 0);
    $('warnText').textContent = comm.warnings.join(' ');

    renderKpis([
      {
        label: t.kpi_hbm,
        value: `${mem.gb.total.toFixed(1)} GB`,
        sub: `${mem.utilization_pct.toFixed(1)}% of ${mem.gpu_hbm_gb} GB HBM`,
        color: mem.oom ? 'var(--danger)' : mem.utilization_pct > 85 ? 'var(--warn)' : 'var(--ok)',
      },
      {
        label: t.kpi_gpus,
        value: `${mem.parallelism.total_gpus}`,
        sub: `DP=${mem.parallelism.dp} · TP=${mem.parallelism.tp} · PP=${mem.parallelism.pp} · CP=${mem.parallelism.cp}${mem.parallelism.ep > 1 ? ` · EP=${mem.parallelism.ep}` : ''}`,
      },
      {
        label: t.kpi_cost,
        value: `$${mem.estimated_cluster_usd_hr.toFixed(0)}/hr`,
        sub: `$${GPU_SPECS[gpuId].estimated_cloud_usd_hr.toFixed(2)} / GPU-hr`,
      },
      {
        label: t.kpi_comm,
        value: `${comm.estimated_time_ms.total.toFixed(1)} ms`,
        sub: `Intra ${comm.estimated_time_ms.intra.toFixed(1)} ms · Inter ${comm.estimated_time_ms.inter.toFixed(1)} ms`,
      },
    ]);

    $('memStatusBadge').className = `badge ${mem.oom ? 'badge-danger' : 'badge-ok'}`;
    $('memStatusBadge').textContent = mem.oom ? `${t.oom_badge} (+${Math.abs(mem.gb.headroom).toFixed(1)} GB)` : `${t.fits} (${mem.gb.headroom.toFixed(1)} GB free)`;

    renderStackedBar(
      [
        { label: t.weights, gb: mem.gb.weights, color: 'var(--seg-weights)' },
        { label: t.grads, gb: mem.gb.grads, color: 'var(--seg-grads)' },
        { label: t.optimizer, gb: mem.gb.optimizer, color: 'var(--seg-opt)' },
        { label: t.activations, gb: mem.gb.activations, color: 'var(--seg-act)' },
        { label: t.free, gb: Math.max(0, mem.gb.headroom), color: 'var(--seg-free)' },
      ],
      mem.gpu_hbm_gb,
      mem.gb.total
    );

    $('commTotalBadge').textContent = `${comm.total_gb.toFixed(2)} GB/step`;
    renderMetricList('commBreakdownList', [
      ['DP / ZeRO / FSDP Intra-Node', fmtGb(comm.breakdown_gb.dp_intra)],
      ['DP / ZeRO / FSDP Inter-Node', fmtGb(comm.breakdown_gb.dp_inter)],
      ['TP AllReduce / RS+AG', fmtGb(comm.breakdown_gb.tp)],
      ['Ulysses CP All-to-All', fmtGb(comm.breakdown_gb.cp_ulysses)],
      ['PP P2P Activation/Grad', fmtGb(comm.breakdown_gb.pp)],
      ['MoE EP All-to-All', fmtGb(comm.breakdown_gb.ep)],
    ]);

    const hsdpBadge = $('hsdpBadge');
    if (comm.hsdp_vs_fsdp_inter_ratio !== null) {
      hsdpBadge.style.display = 'inline-flex';
      hsdpBadge.textContent = `HSDP Inter: ${(comm.hsdp_vs_fsdp_inter_ratio * 100).toFixed(1)}% of FSDP`;
    } else {
      hsdpBadge.style.display = 'none';
    }

    renderMetricList('topoList', [
      ['Intra-Node Traffic (Uni BW)', `${fmtGb(comm.intra_node_gb)} @ ${comm.bandwidth_gb_s.intra_unidirectional} GB/s`],
      ['Inter-Node Traffic (Uni BW)', `${fmtGb(comm.inter_node_gb)} @ ${comm.bandwidth_gb_s.inter_unidirectional} GB/s`],
      ['Intra-Node Comm Time', `${comm.estimated_time_ms.intra.toFixed(2)} ms`],
      ['Inter-Node Comm Time', `${comm.estimated_time_ms.inter.toFixed(2)} ms`],
      ['1F1B Pipeline Bubble', `${(comm.pp_bubble_fraction * 100).toFixed(1)}%`],
      ['Static Memory Formula', `${fmtGb(mem.gb.static_total)} (${((mem.bytes.static_total / Math.max(1, mem.total_params)) * mem.parallelism.tp * mem.parallelism.pp).toFixed(1)} B/param eff.)`],
    ]);
  } else {
    const cfg = {
      model: modelInput,
      gpu: gpuId,
      num_gpus: pow2($('infTpSlider').value),
      weight_precision: $('infWeightPrec').value,
      kv_precision: $('infKvPrec').value,
      prompt_len: Math.max(64, Number($('promptLenInput').value) || 4096),
      output_len: Math.max(16, Number($('outputLenInput').value) || 1024),
      batch_size: Math.max(1, Number($('infBatchInput').value) || 16),
    };

    const inf = calcInferenceMetrics(cfg);
    lastSnapshot = { mode: 'inference', config: cfg, inference: inf };

    $('oomAlert').classList.toggle('hidden', !inf.oom);
    if (inf.oom) {
      $('oomTitle').textContent = `${t.oom_title}: ${fmtGb(inf.memory_per_gpu_gb.total)} / ${inf.gpu_hbm_gb} GB`;
      $('oomDetail').textContent = `Max safe batch on ${cfg.num_gpus}× ${inf.gpu_name} is ${inf.max_batch_size}. Click Auto-Fix to scale TP or clamp batch.`;
      $('autoFixBtn').disabled = false;
    }
    $('warnBox').classList.toggle('hidden', inf.native_compute_precision);
    $('warnText').textContent = `Hardware lacks native ${cfg.weight_precision.toUpperCase()} Tensor Cores; compute executes in ${inf.effective_compute_precision.toUpperCase()} (weight-only dequantization).`;

    renderKpis([
      {
        label: t.kpi_hbm,
        value: `${inf.memory_per_gpu_gb.total.toFixed(1)} GB`,
        sub: `${inf.utilization_pct.toFixed(1)}% of ${inf.gpu_hbm_gb} GB HBM`,
        color: inf.oom ? 'var(--danger)' : 'var(--ok)',
      },
      {
        label: t.kpi_max_batch,
        value: `${inf.max_batch_size}`,
        sub: `Current batch: ${cfg.batch_size} · ${cfg.num_gpus} GPUs`,
      },
      {
        label: t.kpi_ttft,
        value: `${inf.roofline.ttft_ms.toFixed(1)} ms`,
        sub: `${inf.roofline.prefill_bound} · AI ${inf.roofline.prefill_ai.toFixed(0)}`,
      },
      {
        label: t.kpi_tps,
        value: `${inf.roofline.total_throughput_tok_s.toFixed(0)} tok/s`,
        sub: `${inf.roofline.tokens_per_sec_per_user.toFixed(1)} tok/s/req · TPOT ${inf.roofline.tpot_ms.toFixed(2)} ms`,
      },
    ]);

    $('memStatusBadge').className = `badge ${inf.oom ? 'badge-danger' : 'badge-ok'}`;
    $('memStatusBadge').textContent = inf.oom ? t.oom_badge : `${t.fits} (${inf.memory_per_gpu_gb.headroom.toFixed(1)} GB free)`;

    renderStackedBar(
      [
        { label: t.weights, gb: inf.memory_per_gpu_gb.weights, color: 'var(--seg-weights)' },
        { label: t.kv_cache, gb: inf.memory_per_gpu_gb.kv_cache, color: 'var(--seg-kv)' },
        { label: t.workspace, gb: inf.memory_per_gpu_gb.workspace, color: 'var(--seg-act)' },
        { label: t.free, gb: Math.max(0, inf.memory_per_gpu_gb.headroom), color: 'var(--seg-free)' },
      ],
      inf.gpu_hbm_gb,
      inf.memory_per_gpu_gb.total
    );

    $('attnTypeBadge').textContent = inf.attention_type;
    renderMetricList('kvList', [
      ['KV Cache / Request', `${inf.kv_cache.gib_per_request.toFixed(3)} GiB (${inf.kv_cache.gb_per_request.toFixed(3)} GB)`],
      ['KV Cache Total Batch', `${inf.kv_cache.gib_total_batch.toFixed(2)} GiB (${inf.kv_cache.gb_total_batch.toFixed(2)} GB)`],
      ['KV Bytes / Token (all layers)', `${(inf.kv_cache.bytes_per_token / 1024).toFixed(1)} KiB`],
      ['Compression vs MHA', `${inf.kv_cache.compression_vs_mha.toFixed(1)}×`],
      ['Compression vs GQA-8', `${inf.kv_cache.compression_vs_gqa8.toFixed(2)}×`],
      ['Est. Cluster Cost', `$${inf.estimated_cluster_usd_hr.toFixed(2)}/hr`],
    ]);

    $('decodeBoundBadge').textContent = inf.roofline.decode_bound;
    $('decodeBoundBadge').className = `badge ${inf.roofline.decode_bound === 'memory-bound' ? 'badge-warn' : 'badge-ok'}`;
    renderMetricList('roofList', [
      ['Prefill TTFT (Theoretical)', `${inf.roofline.ttft_ms.toFixed(2)} ms (${inf.roofline.prefill_bound})`],
      ['Prefill Arithmetic Intensity', `${inf.roofline.prefill_ai.toFixed(1)} FLOPs/byte`],
      ['Decode TPOT (Theoretical)', `${inf.roofline.tpot_ms.toFixed(2)} ms/tok (${inf.roofline.decode_bound})`],
      ['Decode Arithmetic Intensity', `${inf.roofline.decode_ai.toFixed(1)} FLOPs/byte`],
      ['Per-User Decode Speed', `${inf.roofline.tokens_per_sec_per_user.toFixed(1)} tok/s`],
      ['Aggregate Throughput', `${inf.roofline.total_throughput_tok_s.toFixed(0)} tok/s`],
    ]);
  }

  syncUrl();
}

function applyAutoFix() {
  if (!lastSnapshot) return;
  if (lastSnapshot.mode === 'train') {
    const sp = lastSnapshot.memory.suggested_plan;
    if (!sp) return;
    $('strategySelect').value = sp.config.strategy;
    $('dpSlider').value = log2Clamped(sp.config.dp, 8);
    $('tpSlider').value = log2Clamped(sp.config.tp, 4);
    $('ppSlider').value = log2Clamped(sp.config.pp, 4);
    $('cpSlider').value = log2Clamped(sp.config.cp, 4);
    $('epSlider').value = log2Clamped(sp.config.ep, 5);
    $('ckptSelect').value = sp.config.activation_checkpointing;
    $('spCheck').checked = sp.config.sequence_parallel;
    if (sp.config.strategy === 'hsdp') {
      $('shardSizeInput').value = sp.config.shard_size;
      $('repSizeInput').value = sp.config.replicate_size;
    }
  } else {
    const inf = lastSnapshot.inference;
    if (inf.max_batch_size >= 1) {
      $('infBatchInput').value = inf.max_batch_size;
    } else {
      const nextExp = Math.min(4, Number($('infTpSlider').value) + 1);
      $('infTpSlider').value = nextExp;
    }
  }
  update();
  showToast(I18N[lang].autofix_applied);
}

function buildMarkdownReport() {
  if (!lastSnapshot) return '';
  if (lastSnapshot.mode === 'train') {
    const { memory: m, communication: c } = lastSnapshot;
    return [
      `## LLM Training Memory & Comm Report — ${m.model_name} on ${m.gpu_name}`,
      `- **Parallelism**: ${m.parallelism.strategy.toUpperCase()} | DP=${m.parallelism.dp}, TP=${m.parallelism.tp}, PP=${m.parallelism.pp}, CP=${m.parallelism.cp}, EP=${m.parallelism.ep} (**${m.parallelism.total_gpus} GPUs**, ~$${m.estimated_cluster_usd_hr.toFixed(0)}/hr)`,
      `- **Per-GPU HBM**: **${m.gb.total.toFixed(2)} GB** / ${m.gpu_hbm_gb} GB (${m.utilization_pct.toFixed(1)}%) — ${m.oom ? 'OOM' : 'OK'}`,
      ``,
      `| Component | Per-GPU (GB) |`,
      `|---|---:|`,
      `| Weights | ${m.gb.weights.toFixed(2)} |`,
      `| Gradients | ${m.gb.grads.toFixed(2)} |`,
      `| Optimizer States | ${m.gb.optimizer.toFixed(2)} |`,
      `| Activations | ${m.gb.activations.toFixed(2)} |`,
      `| **Total** | **${m.gb.total.toFixed(2)}** |`,
      ``,
      `- **Comm / Step**: ${c.total_gb.toFixed(2)} GB (Intra ${c.intra_node_gb.toFixed(2)} GB, Inter ${c.inter_node_gb.toFixed(2)} GB) → **${c.estimated_time_ms.total.toFixed(1)} ms**`,
    ].join('\n');
  }
  const { inference: inf } = lastSnapshot;
  return [
    `## LLM Inference Report — ${inf.model_name} on ${inf.num_gpus}× ${inf.gpu_name}`,
    `- **Precision**: Weights ${inf.weight_precision.toUpperCase()}, KV ${inf.kv_precision.toUpperCase()} (${inf.attention_type})`,
    `- **Per-GPU HBM**: **${inf.memory_per_gpu_gb.total.toFixed(2)} GB** / ${inf.gpu_hbm_gb} GB (Max Batch: **${inf.max_batch_size}**)`,
    `- **KV Cache**: ${inf.kv_cache.gib_per_request.toFixed(3)} GiB/req (${inf.kv_cache.compression_vs_mha.toFixed(1)}× vs MHA)`,
    `- **Roofline**: TTFT **${inf.roofline.ttft_ms.toFixed(1)} ms** (${inf.roofline.prefill_bound}), TPOT **${inf.roofline.tpot_ms.toFixed(2)} ms** (${inf.roofline.total_throughput_tok_s.toFixed(0)} tok/s total)`,
  ].join('\n');
}

function applyLang() {
  setSavedLang(lang);
  const dict = I18N[lang];
  document.querySelectorAll('[data-i18n]').forEach((el) => {
    const k = el.getAttribute('data-i18n');
    if (dict[k]) el.textContent = dict[k];
  });
  $('langToggle').textContent = lang === 'en' ? '中文' : 'EN';
  update();
}

// Bootstrap
initTheme($('themeToggle'));
populateSelectors();
hydrateFromUrl();

document.querySelectorAll('input, select').forEach((el) => {
  if (el.closest('#newsletterForm')) return;
  el.addEventListener('input', update);
  el.addEventListener('change', () => {
    update();
    window.HpcTelemetry?.track('calculator_run', { tool: 'memory_calculator', mode, model: $('modelSelect').value });
  });
});

$('modeTrainBtn').addEventListener('click', () => {
  mode = 'train';
  update();
  window.HpcTelemetry?.track('calculator_run', { tool: 'memory_calculator', mode });
});
$('modeInfBtn').addEventListener('click', () => {
  mode = 'inf';
  update();
  window.HpcTelemetry?.track('calculator_run', { tool: 'memory_calculator', mode });
});
$('autoFixBtn').addEventListener('click', applyAutoFix);
$('langToggle').addEventListener('click', () => { lang = lang === 'en' ? 'zh' : 'en'; applyLang(); });
$('exportPngBtn')?.addEventListener('click', () => {
  const kpiCards = Array.from(document.querySelectorAll('#kpiGrid .kpi-card')).slice(0, 4);
  const metrics = kpiCards.map((c) => ({
    label: (c.querySelector('.kpi-label')?.textContent || '').trim(),
    value: (c.querySelector('.kpi-value')?.textContent || '').trim(),
  }));
  const modelText = $('modelSelect')?.selectedOptions?.[0]?.textContent || 'LLM';
  const gpuText = $('gpuSelect')?.selectedOptions?.[0]?.textContent || 'GPU';
  downloadShareCardPng(
    {
      kicker: mode === 'train' ? '5D PARALLELISM MEMORY LEDGER' : 'INFERENCE KV CACHE & ROOFLINE',
      title: `${modelText} · ${mode === 'train' ? 'Training' : 'Inference'}`,
      subtitle: gpuText,
      badge: mode === 'train' ? 'ZERO / FSDP2 / 5D' : 'KV / ROOFLINE',
      metrics,
      footerUrl: 'https://learn.payai.win/tools/memory-calculator.html',
      lang,
    },
    `hpc-memory-${mode}.png`,
  );
  showToast(lang === 'zh' ? '已下载 1200×630 显存账本卡片 PNG' : 'Downloaded 1200×630 Memory Ledger Card PNG');
});
$('copyUrlBtn').addEventListener('click', () => {
  copyText(window.location.href, I18N[lang].copied_url);
  window.HpcTelemetry?.track('report_copied', { tool: 'memory_calculator', format: 'url' });
});
$('copyMdBtn').addEventListener('click', () => {
  copyText(buildMarkdownReport(), I18N[lang].copied_md);
  window.HpcTelemetry?.track('report_copied', { tool: 'memory_calculator', format: 'markdown' });
});
$('copyJsonBtn').addEventListener('click', () => {
  copyText(JSON.stringify(lastSnapshot, null, 2), I18N[lang].copied_json);
  window.HpcTelemetry?.track('report_copied', { tool: 'memory_calculator', format: 'json' });
});

bindNewsletterForm($('newsletterForm'), $('newsletterStatus'), () => lang);
applyLang();
