import { GPU_SPECS, GPU_IDS } from './gpu-specs.mjs';
import { MODEL_PRESETS, MODEL_PRESET_IDS, estimateModelParams } from './infra-math.mjs';
import {
  DEFAULT_ECONOMICS_GPU_IDS,
  TRAINING_FRAMEWORK_IDS,
  INFERENCE_FRAMEWORK_IDS,
  generateLaunchRecipe,
  compareClusterEconomics,
} from './cluster-recipes.mjs';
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
    nav_hub: 'Tools Hub', nav_mem: 'Memory & Comm', nav_gpu: 'GPU & Roofline', nav_wb: 'Cluster Workbench',
    nav_drill: 'Interview Drill', nav_course: 'English',
    page_title: 'Cluster Architect Production Workbench',
    page_sub: 'Generate OOM-checked launch recipes for Megatron-Core, TorchTitan, DeepSpeed, vLLM V1, and SGLang, or benchmark multi-GPU $/1M-token Pareto economics.',
    mode_recipe: 'Launch Recipes', mode_econ: 'Pareto Economics',
    btn_share: 'Copy Share URL', btn_md: 'Copy Markdown Report', btn_autofix: 'Auto-Fix Parallelism',
    btn_copy_code: 'Copy Recipe', btn_jump_winner: 'Generate Launch Recipe for Winner',
    sec_target: 'Target Cluster & Model', lbl_workload: 'Workload', wl_train: 'Training', wl_inf: 'Inference',
    lbl_model: 'Model Preset', lbl_gpu: 'Target GPU', sec_train_cfg: 'Training Parameters',
    lbl_prec: 'Precision', lbl_opt: 'Optimizer', lbl_shard: 'Sharding', lbl_ckpt: 'Recompute',
    lbl_mbs: 'Micro-Batch', lbl_seq: 'Seq Len', lbl_mb: 'Microbatches', sec_parallel: '5D Parallelism',
    lbl_sp: 'Enable Sequence Parallel (SP)', sec_inf_cfg: 'Serving Parameters',
    lbl_wprec: 'Weight Precision', lbl_kvprec: 'KV Cache Dtype', lbl_prompt: 'Prompt Len',
    lbl_output: 'Output Len', lbl_batch: 'Batch Size',
    econ_pick_hint: 'Select candidate GPUs to evaluate on the $/1M-token Pareto frontier:',
    sec_econ_cfg: 'Economics Scenario', lbl_econ_mode: 'Comparison Mode',
    econ_train: 'Training Run', econ_inf: 'Inference Fleet',
    lbl_tokens: 'Total Training Tokens (T)', lbl_deadline: 'Deadline (Days)',
    lbl_mfu_override: 'MFU Override (optional, 0.1-0.7)',
    lbl_rpm: 'Target Throughput (RPM)', lbl_avg_in: 'Avg Input Tokens', lbl_avg_out: 'Avg Output Tokens',
    lbl_ttft_slo: 'TTFT SLO (ms)', lbl_tpot_slo: 'TPOT SLO (ms)',
    sec_pareto_chart: 'Cost vs. Cluster Footprint Pareto Frontier',
    sec_econ_table: 'Cluster Economics Comparison (Click headers to sort)',
    nl_title: 'AI Infra Engineering Notes',
    nl_desc: 'First-principles derivations on 5D parallelism, Megatron-Core/TorchTitan recipes, and cluster TCO.',
    nl_btn: 'Subscribe', course_title: 'HPC & AI Infra Pro Course',
    course_desc: 'Master cluster architecture, distributed training, and inference serving across 108 hands-on lessons.',
    course_btn: 'Explore Early Access →', mcp_card_title: 'Interactive GPU Micro-Labs & Memory Ledger',
    mcp_card_desc: 'Inspect 5D memory breakdowns, 1F1B/ZeroBubble Gantt charts, and Roofline curves alongside launch recipes.',
    copy_mcp: 'Launch Micro-Labs →',
    copied_url: 'Shareable URL copied', copied_md: 'Markdown report copied',
    copied_code: 'Launch recipe copied', copied_mcp: 'MCP config copied',
    autofix_applied: 'Applied minimum-cost HBM-safe parallelism',
    min_gpu_warn: 'Keep at least 2 candidate GPUs selected',
    guard_ok: 'HBM & NVLink Domain Check Passed',
    jumped_recipe: 'Loaded topology into Launch Recipe Generator',
  },
  zh: {
    nav_hub: '工具总览', nav_mem: '显存与通信精算', nav_gpu: 'GPU 对比与 Roofline', nav_wb: '集群架构工作台',
    nav_drill: '面试刷题 (SM-2)', nav_course: '系统课程',
    page_title: 'AI Infra 集群架构生产工作台',
    page_sub: '一键生成经过 OOM 与 NVLink 域校验的 Megatron-Core / TorchTitan / DeepSpeed / vLLM V1 / SGLang 启动配方，或对比多卡 $/1M Token 帕累托经济性。',
    mode_recipe: '生产启动配方', mode_econ: '帕累托经济性对比',
    btn_share: '复制分享链接', btn_md: '复制 Markdown 报告', btn_autofix: '一键修复并行配置',
    btn_copy_code: '复制配方', btn_jump_winner: '为最优方案生成启动配方',
    sec_target: '目标集群与模型', lbl_workload: '负载类型', wl_train: '分布式训练', wl_inf: '在线推理',
    lbl_model: '模型预设', lbl_gpu: '目标加速卡', sec_train_cfg: '训练参数',
    lbl_prec: '计算精度', lbl_opt: '优化器', lbl_shard: '分片策略', lbl_ckpt: '激活重计算',
    lbl_mbs: 'Micro-Batch', lbl_seq: '序列长度', lbl_mb: '微批次数', sec_parallel: '5D 并行拓扑',
    lbl_sp: '启用序列并行 (SP)', sec_inf_cfg: '推理服务参数',
    lbl_wprec: '权重精度', lbl_kvprec: 'KV Cache 精度', lbl_prompt: '输入 Prompt 长度',
    lbl_output: '输出长度', lbl_batch: '并发 Batch',
    econ_pick_hint: '选择参与 $/1M Token 帕累托前沿对比的候选加速卡：',
    sec_econ_cfg: '集群经济性场景', lbl_econ_mode: '对比模式',
    econ_train: '大模型训练', econ_inf: '在线推理集群',
    lbl_tokens: '总训练 Token 数 (万亿 T)', lbl_deadline: '交付周期 (天)',
    lbl_mfu_override: '自定义 MFU (留空按架构自动估算)',
    lbl_rpm: '目标吞吐 (RPM)', lbl_avg_in: '平均输入 Token', lbl_avg_out: '平均输出 Token',
    lbl_ttft_slo: '首字时延 SLO (ms)', lbl_tpot_slo: '解码时延 SLO (ms)',
    sec_pareto_chart: '单价成本 vs 集群规模帕累托前沿图',
    sec_econ_table: '多卡集群经济性明细表（点击表头排序）',
    nl_title: 'AI Infra 工程深度笔记',
    nl_desc: '5D 并行、Megatron-Core/TorchTitan 实战配方与集群 TCO 第一性原理推导。',
    nl_btn: '订阅更新', course_title: 'HPC & AI Infra 系统课程',
    course_desc: '掌握集群架构、分布式训练与高性能推理引擎（108 节实战课）。',
    course_btn: '查看进阶课程 →', mcp_card_title: '交互式 GPU 微实验室与显存账本',
    mcp_card_desc: '结合 32-Bank 冲突、1F1B/ZeroBubble 甘特图与 Roofline 曲线同步验证集群启动配置。',
    copy_mcp: '打开交互微实验室 →',
    copied_url: '已复制带参数分享链接', copied_md: '已复制 Markdown 报告',
    copied_code: '已复制启动配方', copied_mcp: '已复制 MCP 配置',
    autofix_applied: '已应用最小成本显存安全并行方案',
    min_gpu_warn: '请至少保留 2 款候选加速卡',
    guard_ok: 'HBM 显存与 NVLink 拓扑校验通过',
    jumped_recipe: '已将推荐拓扑载入启动配方生成器',
  },
};

const $ = (id) => document.getElementById(id);
const pow2 = (exp) => 2 ** Number(exp);
const log2Clamped = (val, maxExp) => Math.max(0, Math.min(maxExp, Math.round(Math.log2(Math.max(1, Number(val))))));

let lang = getInitialLang();
let activeMode = 'recipe'; // 'recipe' | 'economics'
let recWorkload = 'training'; // 'training' | 'inference'
let activeFw = 'megatron';
let econMode = 'training'; // 'training' | 'inference'
let selectedEconGpus = [...DEFAULT_ECONOMICS_GPU_IDS];
let econSortKey = 'usd_per_1m';
let econSortDir = 1;
let lastRecipeResult = null;
let lastEconResult = null;
let telemetryTimer = null;

function trackSafe(eventName, props) {
  try {
    window.HpcTelemetry?.track?.(eventName, props);
  } catch {
    // Telemetry is strictly best-effort
  }
}

function scheduleRunTelemetry() {
  clearTimeout(telemetryTimer);
  telemetryTimer = setTimeout(() => {
    trackSafe('calculator_run', {
      tool: 'cluster_workbench',
      mode: activeMode,
      workload: activeMode === 'recipe' ? recWorkload : econMode,
    });
  }, 600);
}

function shortGpuName(id) {
  return GPU_SPECS[id].name.replace(/^NVIDIA |^AMD Instinct |^Huawei /, '');
}

function populateSelectors() {
  const fillModels = (sel) => {
    MODEL_PRESET_IDS.forEach((id) => {
      const p = estimateModelParams(id);
      const opt = document.createElement('option');
      opt.value = id;
      opt.textContent = `${MODEL_PRESETS[id].name} (${p.total_params_b.toFixed(1)}B${p.is_moe ? `, ${p.active_params_b.toFixed(1)}B active` : ''})`;
      sel.appendChild(opt);
    });
    sel.value = 'llama3-70b';
  };
  fillModels($('recModelSelect'));
  fillModels($('econModelSelect'));

  const gpuSel = $('recGpuSelect');
  GPU_IDS.forEach((id) => {
    const g = GPU_SPECS[id];
    const opt = document.createElement('option');
    opt.value = id;
    opt.textContent = `${g.name} (${g.hbm_gb} GB · $${g.estimated_cloud_usd_hr}/hr)`;
    gpuSel.appendChild(opt);
  });
  gpuSel.value = 'H100_SXM5_80GB';
}

function hydrateFromUrl() {
  const q = new URLSearchParams(window.location.search);
  if (q.get('mode') === 'economics') activeMode = 'economics';
  if (q.get('wl') === 'inference') recWorkload = 'inference';
  const fw = q.get('fw');
  if (fw && [...TRAINING_FRAMEWORK_IDS, ...INFERENCE_FRAMEWORK_IDS].includes(fw)) {
    activeFw = fw;
    recWorkload = INFERENCE_FRAMEWORK_IDS.includes(fw) ? 'inference' : 'training';
  }
  if (q.get('model') && MODEL_PRESETS[q.get('model')]) {
    $('recModelSelect').value = q.get('model');
    $('econModelSelect').value = q.get('model');
  }
  if (q.get('gpu') && GPU_SPECS[q.get('gpu')]) $('recGpuSelect').value = q.get('gpu');
  if (q.get('prec')) $('recTrainPrec').value = q.get('prec');
  if (q.get('strat')) $('recStrategy').value = q.get('strat');
  if (q.get('ckpt')) $('recCkpt').value = q.get('ckpt');
  if (q.get('dp')) $('recDp').value = log2Clamped(q.get('dp'), 8);
  if (q.get('tp')) $('recTp').value = log2Clamped(q.get('tp'), 4);
  if (q.get('pp')) $('recPp').value = log2Clamped(q.get('pp'), 4);
  if (q.get('cp')) $('recCp').value = log2Clamped(q.get('cp'), 4);
  if (q.get('ep')) $('recEp').value = log2Clamped(q.get('ep'), 5);
  if (q.get('s')) $('recShardSize').value = q.get('s');
  if (q.get('r')) $('recRepSize').value = q.get('r');
  if (q.get('itp')) $('recInfTp').value = log2Clamped(q.get('itp'), 4);
  if (q.get('ipp')) $('recInfPp').value = log2Clamped(q.get('ipp'), 3);
  if (q.get('idp')) $('recInfDp').value = log2Clamped(q.get('idp'), 5);
  if (q.get('wprec')) $('recInfPrec').value = q.get('wprec');
  if (q.get('kvprec')) $('recInfKv').value = q.get('kvprec');

  if (q.get('econ') === 'inference') econMode = 'inference';
  if (q.get('tokens')) $('econTokens').value = q.get('tokens');
  if (q.get('days')) $('econDeadline').value = q.get('days');
  if (q.get('eprec')) $('econTrainPrec').value = q.get('eprec');
  if (q.get('rpm')) $('econRpm').value = q.get('rpm');
  if (q.get('gpus')) {
    const valid = q.get('gpus').split(',').filter((id) => GPU_SPECS[id]);
    if (valid.length >= 2) selectedEconGpus = valid;
  }
}

function syncUrl() {
  const q = new URLSearchParams();
  q.set('lang', lang);
  q.set('mode', activeMode);
  if (activeMode === 'recipe') {
    q.set('wl', recWorkload);
    q.set('fw', activeFw);
    q.set('model', $('recModelSelect').value);
    q.set('gpu', $('recGpuSelect').value);
    if (recWorkload === 'training') {
      q.set('prec', $('recTrainPrec').value);
      q.set('strat', $('recStrategy').value);
      q.set('ckpt', $('recCkpt').value);
      q.set('dp', String(pow2($('recDp').value)));
      q.set('tp', String(pow2($('recTp').value)));
      q.set('pp', String(pow2($('recPp').value)));
      q.set('cp', String(pow2($('recCp').value)));
      q.set('ep', String(pow2($('recEp').value)));
      if ($('recStrategy').value === 'hsdp') {
        q.set('s', $('recShardSize').value);
        q.set('r', $('recRepSize').value);
      }
    } else {
      q.set('wprec', $('recInfPrec').value);
      q.set('kvprec', $('recInfKv').value);
      q.set('itp', String(pow2($('recInfTp').value)));
      q.set('ipp', String(pow2($('recInfPp').value)));
      q.set('idp', String(pow2($('recInfDp').value)));
    }
  } else {
    q.set('econ', econMode);
    q.set('model', $('econModelSelect').value);
    q.set('gpus', selectedEconGpus.join(','));
    if (econMode === 'training') {
      q.set('tokens', $('econTokens').value);
      q.set('days', $('econDeadline').value);
      q.set('eprec', $('econTrainPrec').value);
    } else {
      q.set('rpm', $('econRpm').value);
    }
  }
  history.replaceState(null, '', `${window.location.pathname}?${q.toString()}`);
}

function applyI18n() {
  const dict = I18N[lang];
  document.querySelectorAll('[data-i18n]').forEach((el) => {
    const k = el.getAttribute('data-i18n');
    if (dict[k]) el.textContent = dict[k];
  });
  $('langToggle').textContent = lang === 'en' ? '中文' : 'EN';
  setSavedLang(lang);
}

// ---------------------------------------------------------------------------
// Mode A: Production Launch Recipe Generator
// ---------------------------------------------------------------------------

function buildRecipeConfig() {
  const model = $('recModelSelect').value;
  const gpu = $('recGpuSelect').value;
  if (recWorkload === 'training') {
    const strategy = $('recStrategy').value;
    const shardSize = Math.max(1, Number($('recShardSize').value) || 4);
    const repSize = Math.max(1, Number($('recRepSize').value) || 4);
    const dp = strategy === 'hsdp' ? shardSize * repSize : pow2($('recDp').value);
    return {
      workload: 'training',
      framework: 'all',
      model,
      gpu,
      precision: $('recTrainPrec').value,
      optimizer: $('recOpt').value,
      strategy,
      dp,
      shard_size: strategy === 'hsdp' ? shardSize : undefined,
      replicate_size: strategy === 'hsdp' ? repSize : undefined,
      tp: pow2($('recTp').value),
      pp: pow2($('recPp').value),
      cp: pow2($('recCp').value),
      ep: pow2($('recEp').value),
      micro_batch_size: Math.max(1, Number($('recMbs').value) || 1),
      seq_len: Math.max(256, Number($('recSeqLen').value) || 4096),
      num_microbatches: Math.max(1, Number($('recNumMb').value) || 8),
      activation_checkpointing: $('recCkpt').value,
      sequence_parallel: $('recSpCheck').checked,
    };
  }
  return {
    workload: 'inference',
    framework: 'all',
    model,
    gpu,
    weight_precision: $('recInfPrec').value,
    kv_precision: $('recInfKv').value,
    tp: pow2($('recInfTp').value),
    pp: pow2($('recInfPp').value),
    dp: pow2($('recInfDp').value),
    prompt_len: Math.max(128, Number($('recPrompt').value) || 2048),
    output_len: Math.max(32, Number($('recOutput').value) || 512),
    batch_size: Math.max(1, Number($('recBatch').value) || 32),
  };
}

function updateRecipeView() {
  const strategy = $('recStrategy').value;
  $('recHsdpRow').classList.toggle('hidden', strategy !== 'hsdp');
  $('recTrainControls').classList.toggle('hidden', recWorkload !== 'training');
  $('recInfControls').classList.toggle('hidden', recWorkload !== 'inference');
  $('recTrainBtn').classList.toggle('active', recWorkload === 'training');
  $('recInfBtn').classList.toggle('active', recWorkload === 'inference');

  const dpDisplay = strategy === 'hsdp'
    ? (Math.max(1, Number($('recShardSize').value) || 4) * Math.max(1, Number($('recRepSize').value) || 4))
    : pow2($('recDp').value);
  $('recDpVal').textContent = String(dpDisplay);
  $('recTpVal').textContent = String(pow2($('recTp').value));
  $('recPpVal').textContent = String(pow2($('recPp').value));
  $('recCpVal').textContent = String(pow2($('recCp').value));
  $('recEpVal').textContent = String(pow2($('recEp').value));
  $('recInfTpVal').textContent = String(pow2($('recInfTp').value));
  $('recInfPpVal').textContent = String(pow2($('recInfPp').value));
  $('recInfDpVal').textContent = String(pow2($('recInfDp').value));

  const params = estimateModelParams($('recModelSelect').value);
  $('recipeParamBadge').textContent = params.is_moe
    ? `${params.total_params_b.toFixed(0)}B / ${params.active_params_b.toFixed(0)}B`
    : `${params.total_params_b.toFixed(1)}B`;

  // Ensure activeFw aligns with workload
  if (recWorkload === 'training' && !TRAINING_FRAMEWORK_IDS.includes(activeFw)) activeFw = 'megatron';
  if (recWorkload === 'inference' && !INFERENCE_FRAMEWORK_IDS.includes(activeFw)) activeFw = 'vllm';

  const cfg = buildRecipeConfig();
  const res = generateLaunchRecipe(cfg);
  lastRecipeResult = res;

  // Guard banner
  const banner = $('guardBanner');
  const guardContent = $('guardContent');
  const autoFixBtn = $('autoFixRecipeBtn');
  const hasError = res.memory_check.oom || res.warnings.some((w) => w.severity === 'error');
  const hasWarn = res.warnings.some((w) => w.severity === 'warning');

  banner.className = `alert ${hasError ? 'alert-danger' : hasWarn ? 'alert-warn' : 'alert-ok'}`;
  autoFixBtn.classList.toggle('hidden', !(res.workload === 'training' && res.memory_check.oom && res.memory_check.suggested_plan));

  if (res.warnings.length === 0) {
    guardContent.innerHTML = `<div class="guard-item"><strong>${I18N[lang].guard_ok}</strong> — ${res.memory_check.per_gpu_used_gb.toFixed(1)} / ${res.memory_check.gpu_hbm_gb} GB HBM (${res.memory_check.headroom_gb.toFixed(1)} GB headroom).</div>`;
  } else {
    guardContent.innerHTML = res.warnings
      .map((w) => `<div class="guard-item"><span class="badge ${w.severity === 'error' ? 'badge-danger' : 'badge-warn'}">${w.code}</span> ${w.message}</div>`)
      .join('');
  }

  // KPI strip
  const mc = res.memory_check;
  const kpis = res.workload === 'training'
    ? [
        {
          label: lang === 'zh' ? '单卡 HBM 占用' : 'Per-GPU HBM',
          value: `${mc.per_gpu_used_gb.toFixed(1)} / ${mc.gpu_hbm_gb} GB`,
          sub: mc.oom ? `OOM (${mc.headroom_gb.toFixed(1)} GB)` : `${mc.headroom_gb.toFixed(1)} GB headroom (${mc.utilization_pct}%)`,
        },
        {
          label: lang === 'zh' ? '集群总卡数' : 'Cluster GPUs',
          value: `${res.parallelism.total_gpus}`,
          sub: `DP=${res.parallelism.dp} · TP=${res.parallelism.tp} · PP=${res.parallelism.pp}${res.parallelism.ep > 1 ? ` · EP=${res.parallelism.ep}` : ''}`,
        },
        {
          label: lang === 'zh' ? '估算集群费用' : 'Est. Cloud Cost',
          value: `$${res.estimated_cluster_usd_hr.toLocaleString()}/hr`,
          sub: `${shortGpuName(res.gpu_id)} ($${GPU_SPECS[res.gpu_id].estimated_cloud_usd_hr}/hr)`,
        },
        {
          label: lang === 'zh' ? '单步通信量 / 耗时' : 'Comm / Step',
          value: `${res.comm_summary.est_comm_time_ms.toFixed(1)} ms`,
          sub: `Intra ${res.comm_summary.intra_node_gb.toFixed(2)} GB · Inter ${res.comm_summary.inter_node_gb.toFixed(2)} GB`,
        },
      ]
    : [
        {
          label: lang === 'zh' ? '单卡 HBM 占用' : 'Per-GPU HBM',
          value: `${mc.per_gpu_used_gb.toFixed(1)} / ${mc.gpu_hbm_gb} GB`,
          sub: mc.oom ? `OOM (${mc.headroom_gb.toFixed(1)} GB)` : `Max Batch ${mc.max_batch_size} · ${mc.headroom_gb.toFixed(1)} GB free`,
        },
        {
          label: lang === 'zh' ? '服务总卡数' : 'Fleet GPUs',
          value: `${res.parallelism.total_gpus}`,
          sub: `TP=${res.parallelism.tp} · PP=${res.parallelism.pp} · DP=${res.parallelism.dp}`,
        },
        {
          label: lang === 'zh' ? '估算集群费用' : 'Est. Fleet Cost',
          value: `$${res.estimated_cluster_usd_hr.toLocaleString()}/hr`,
          sub: `${shortGpuName(res.gpu_id)} ($${GPU_SPECS[res.gpu_id].estimated_cloud_usd_hr}/hr)`,
        },
        {
          label: lang === 'zh' ? 'Roofline 时延与吞吐' : 'Roofline Latency',
          value: `${res.roofline_summary.tpot_ms.toFixed(1)} ms TPOT`,
          sub: `TTFT ${res.roofline_summary.ttft_ms.toFixed(0)} ms · ${res.roofline_summary.total_throughput_tok_s.toFixed(0)} tok/s`,
        },
      ];

  $('recipeKpiGrid').innerHTML = kpis
    .map((k) => `<div class="kpi-card"><div class="kpi-label">${k.label}</div><div class="kpi-value">${k.value}</div><div class="kpi-sub">${k.sub}</div></div>`)
    .join('');

  // Tabs & code output
  document.querySelectorAll('.fw-tab').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.fw === activeFw);
  });

  const rec = res.recipes[activeFw] || res.primary_recipe;
  $('codeFilename').textContent = rec.filename;
  $('codeSummary').textContent = res.workload === 'training'
    ? `${res.parallelism.total_gpus} GPUs · ${res.parallelism.strategy.toUpperCase()} · ${cfg.precision.toUpperCase()}`
    : `${res.parallelism.total_gpus} GPUs · TP=${res.parallelism.tp} · DP=${res.parallelism.dp} · ${cfg.weight_precision.toUpperCase()}`;
  $('recipeCodeOutput').textContent = rec.content;

  const hintEl = $('codeLaunchHint');
  if (rec.launch_hint) {
    hintEl.textContent = `Launch: ${rec.launch_hint}`;
    hintEl.classList.remove('hidden');
  } else {
    hintEl.classList.add('hidden');
  }

  syncUrl();
  scheduleRunTelemetry();
}

// ---------------------------------------------------------------------------
// Mode B: Multi-GPU Pareto & $/1M-Token Economics Comparator
// ---------------------------------------------------------------------------

function renderEconGpuPicker() {
  const wrap = $('econGpuPicker');
  wrap.innerHTML = '';
  GPU_IDS.forEach((id) => {
    const selected = selectedEconGpus.includes(id);
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = `gpu-chip ${selected ? 'selected' : ''}`;
    btn.innerHTML = `<span class="chip-dot"></span><span>${shortGpuName(id)}</span>`;
    btn.addEventListener('click', () => {
      if (selected) {
        if (selectedEconGpus.length <= 2) {
          showToast(I18N[lang].min_gpu_warn);
          return;
        }
        selectedEconGpus = selectedEconGpus.filter((g) => g !== id);
      } else {
        selectedEconGpus = [...selectedEconGpus, id];
      }
      updateEconomicsView();
    });
    wrap.appendChild(btn);
  });
}

function renderParetoSvg(res) {
  const costKey = res.mode === 'training' ? 'usd_per_1m_tokens' : 'usd_per_1m_output_tokens';
  const feasible = res.comparisons.filter((r) => r.feasible);
  if (feasible.length === 0) {
    $('paretoSvgWrap').innerHTML = `<div style="padding:24px;color:var(--ink-muted);text-align:center;">No feasible GPU configurations for this scenario.</div>`;
    return;
  }

  const W = 740;
  const H = 310;
  const pad = { top: 24, right: 32, bottom: 48, left: 68 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const xs = feasible.map((r) => r.num_gpus);
  const ys = feasible.map((r) => r[costKey]);
  const minX = Math.max(1, Math.min(...xs) * 0.78);
  const maxX = Math.max(minX * 1.4, Math.max(...xs) * 1.15);
  const minY = Math.max(0, Math.min(...ys) * 0.8);
  const maxY = Math.max(minY + 0.05, Math.max(...ys) * 1.16);

  const useLogX = maxX / minX > 8;
  const xScale = (v) =>
    useLogX
      ? pad.left + ((Math.log10(v) - Math.log10(minX)) / (Math.log10(maxX) - Math.log10(minX))) * plotW
      : pad.left + ((v - minX) / (maxX - minX)) * plotW;
  const yScale = (v) => pad.top + plotH - ((v - minY) / (maxY - minY)) * plotH;

  const tickCount = 4;
  const xTicks = Array.from({ length: tickCount + 1 }, (_, i) => {
    const t = i / tickCount;
    return useLogX ? Math.round(10 ** (Math.log10(minX) + t * (Math.log10(maxX) - Math.log10(minX)))) : Math.round(minX + t * (maxX - minX));
  });
  const yTicks = Array.from({ length: tickCount + 1 }, (_, i) => minY + (i / tickCount) * (maxY - minY));

  const grid = [
    ...xTicks.map((v) => {
      const x = xScale(v);
      return `<line x1="${x}" y1="${pad.top}" x2="${x}" y2="${pad.top + plotH}" stroke="var(--border)" stroke-dasharray="3 3" />
        <text x="${x}" y="${pad.top + plotH + 18}" text-anchor="middle" fill="var(--ink-muted)" font-size="11" font-family="var(--font-mono)">${v.toLocaleString()}</text>`;
    }),
    ...yTicks.map((v) => {
      const y = yScale(v);
      return `<line x1="${pad.left}" y1="${y}" x2="${pad.left + plotW}" y2="${y}" stroke="var(--border)" stroke-dasharray="3 3" />
        <text x="${pad.left - 8}" y="${y + 4}" text-anchor="end" fill="var(--ink-muted)" font-size="11" font-family="var(--font-mono)">$${v.toFixed(v < 1 ? 2 : 2)}</text>`;
    }),
  ].join('');

  const frontier = feasible.filter((r) => r.pareto_optimal).sort((a, b) => a.num_gpus - b.num_gpus);
  const frontierLine = frontier.length >= 2
    ? `<polyline points="${frontier.map((r) => `${xScale(r.num_gpus)},${yScale(r[costKey])}`).join(' ')}" fill="none" stroke="var(--accent)" stroke-width="2" stroke-dasharray="5 4" opacity="0.85" />`
    : '';

  const points = feasible
    .map((r, idx) => {
      const cx = xScale(r.num_gpus);
      const cy = yScale(r[costKey]);
      const isPareto = r.pareto_optimal;
      const isCheapest = r.gpu_id === res.pareto_summary.cheapest_gpu_id;
      const label = shortGpuName(r.gpu_id).replace(/ SXM\d? \d+GB| NVL72 \(per GPU\)| \d+GB/g, '');
      const anchor = cx > pad.left + plotW * 0.76 ? 'end' : 'start';
      const dx = anchor === 'end' ? -10 : 10;
      const dy = idx % 2 === 0 ? -9 : 14;
      const color = isCheapest ? 'var(--ok)' : isPareto ? 'var(--accent)' : 'var(--ink-muted)';
      return `
        ${isPareto ? `<circle cx="${cx}" cy="${cy}" r="10" fill="${color}" opacity="0.14" />` : ''}
        <circle cx="${cx}" cy="${cy}" r="${isPareto ? 5.5 : 4.2}" fill="${isPareto ? color : 'var(--surface)'}" stroke="${color}" stroke-width="2">
          <title>${r.gpu_name}: ${r.num_gpus} GPUs · $${r[costKey].toFixed(3)}/1M tokens</title>
        </circle>
        <text x="${cx + dx}" y="${Math.max(pad.top + 12, Math.min(pad.top + plotH - 6, cy + dy))}" text-anchor="${anchor}" fill="${isPareto ? 'var(--ink)' : 'var(--ink-muted)'}" font-size="11" font-weight="${isPareto ? '700' : '500'}" font-family="var(--font-mono)">${label} ($${r[costKey].toFixed(2)})</text>
      `;
    })
    .join('');

  const yTitle = res.mode === 'training' ? 'USD per 1M Training Tokens' : 'USD per 1M Output Tokens';
  const xTitle = res.mode === 'training'
    ? `Total Cluster GPUs (${useLogX ? 'log scale' : 'linear'})`
    : `Total Fleet GPUs (${useLogX ? 'log scale' : 'linear'})`;

  $('paretoSvgWrap').innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Multi-GPU Pareto Frontier Chart">
      ${grid}
      <line x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${pad.top + plotH}" stroke="var(--border-strong)" />
      <line x1="${pad.left}" y1="${pad.top + plotH}" x2="${pad.left + plotW}" y2="${pad.top + plotH}" stroke="var(--border-strong)" />
      ${frontierLine}
      ${points}
      <text x="${pad.left + plotW / 2}" y="${H - 8}" text-anchor="middle" fill="var(--ink-secondary)" font-size="12" font-weight="600">${xTitle}</text>
      <text x="16" y="${pad.top + plotH / 2}" text-anchor="middle" transform="rotate(-90 16 ${pad.top + plotH / 2})" fill="var(--ink-secondary)" font-size="12" font-weight="600">${yTitle}</text>
    </svg>
  `;
}

function jumpToRecipeForRow(row, res) {
  activeMode = 'recipe';
  recWorkload = res.mode;
  $('recModelSelect').value = res.model_id;
  $('recGpuSelect').value = row.gpu_id;

  if (res.mode === 'training') {
    activeFw = 'megatron';
    $('recTrainPrec').value = res.precision;
    const p = row.recommended_parallelism;
    $('recStrategy').value = p.strategy;
    $('recCkpt').value = p.activation_checkpointing || 'selective';
    $('recDp').value = log2Clamped(p.dp, 8);
    $('recTp').value = log2Clamped(p.tp, 4);
    $('recPp').value = log2Clamped(p.pp, 4);
    $('recCp').value = log2Clamped(p.cp || 1, 4);
    $('recEp').value = log2Clamped(p.ep || 1, 5);
    if (p.strategy === 'hsdp') {
      const domain = GPU_SPECS[row.gpu_id].nvlink_or_intra_bw_gb_s.domain_gpus || 8;
      const s = Math.max(1, Math.min(p.dp, Math.floor(domain / p.tp) || 1));
      $('recShardSize').value = String(s);
      $('recRepSize').value = String(Math.max(1, Math.round(p.dp / s)));
    }
  } else {
    activeFw = 'vllm';
    $('recInfPrec').value = res.precision;
    $('recInfKv').value = res.kv_precision;
    $('recInfTp').value = log2Clamped(row.tp_per_replica, 4);
    $('recInfPp').value = '0';
    $('recInfDp').value = log2Clamped(row.required_replicas, 5);
    $('recPrompt').value = String(res.avg_input_tokens);
    $('recOutput').value = String(res.avg_output_tokens);
    $('recBatch').value = String(row.max_compliant_concurrency);
  }

  switchTopMode('recipe');
  showToast(I18N[lang].jumped_recipe);
}

function renderEconTable(res) {
  const isTrain = res.mode === 'training';
  const costKey = isTrain ? 'usd_per_1m_tokens' : 'usd_per_1m_output_tokens';

  const cols = isTrain
    ? [
        { key: 'gpu_name', label: 'GPU', num: false },
        { key: 'num_gpus', label: 'GPUs', num: true },
        { key: 'estimated_mfu', label: 'MFU', num: true },
        { key: 'wall_clock_days', label: 'Days', num: true },
        { key: 'total_cloud_usd', label: 'Total USD', num: true },
        { key: 'usd_per_1m_tokens', label: '$/1M Tok', num: true },
        { key: 'topo', label: 'Recommended Parallelism', num: false, sortable: false },
        { key: 'action', label: 'Action', num: false, sortable: false },
      ]
    : [
        { key: 'gpu_name', label: 'GPU', num: false },
        { key: 'tp_per_replica', label: 'TP', num: true },
        { key: 'max_compliant_concurrency', label: 'Conc/Rep', num: true },
        { key: 'required_replicas', label: 'Replicas', num: true },
        { key: 'num_gpus', label: 'Total GPUs', num: true },
        { key: 'est_tpot_ms', label: 'TPOT (ms)', num: true },
        { key: 'hourly_fleet_usd', label: '$/hr', num: true },
        { key: 'usd_per_1m_output_tokens', label: '$/1M Out', num: true },
        { key: 'action', label: 'Action', num: false, sortable: false },
      ];

  $('econTableHead').innerHTML = `<tr>${cols
    .map((c) => {
      const sortable = c.sortable !== false;
      const cls = [sortable ? 'sortable' : '', c.num ? 'num' : ''].filter(Boolean).join(' ');
      const arrow = sortable && econSortKey === c.key ? (econSortDir > 0 ? ' ↑' : ' ↓') : '';
      return `<th class="${cls}" ${sortable ? `data-sort="${c.key}"` : ''}>${c.label}${arrow}</th>`;
    })
    .join('')}</tr>`;

  $('econTableHead').querySelectorAll('th.sortable').forEach((th) => {
    th.addEventListener('click', () => {
      const k = th.dataset.sort;
      if (econSortKey === k) econSortDir *= -1;
      else {
        econSortKey = k;
        econSortDir = 1;
      }
      renderEconTable(res);
    });
  });

  const sorted = [...res.comparisons].sort((a, b) => {
    if (a.feasible !== b.feasible) return a.feasible ? -1 : 1;
    const va = a[econSortKey] ?? a[costKey] ?? Infinity;
    const vb = b[econSortKey] ?? b[costKey] ?? Infinity;
    if (typeof va === 'string') return va.localeCompare(String(vb)) * econSortDir;
    return (Number(va) - Number(vb)) * econSortDir;
  });

  const tbody = $('econTableBody');
  tbody.innerHTML = '';

  sorted.forEach((r) => {
    const tr = document.createElement('tr');
    if (r.pareto_optimal) tr.className = 'pareto-row';
    const badges = [];
    if (r.gpu_id === res.pareto_summary.cheapest_gpu_id) badges.push(`<span class="badge badge-ok">Cheapest</span>`);
    if (r.gpu_id === res.pareto_summary.smallest_footprint_gpu_id) badges.push(`<span class="badge badge-accent">Smallest</span>`);
    if (r.pareto_optimal && badges.length === 0) badges.push(`<span class="badge badge-accent">Pareto</span>`);
    if (r.feasible && res.mode === 'inference' && !r.slo_met) badges.push(`<span class="badge badge-warn">SLO Miss</span>`);

    if (!r.feasible) {
      tr.innerHTML = `<td>${shortGpuName(r.gpu_id)}</td><td colspan="${cols.length - 1}" style="color:var(--ink-muted);">${r.reason}</td>`;
      tbody.appendChild(tr);
      return;
    }

    if (isTrain) {
      const p = r.recommended_parallelism;
      const topoStr = `${p.strategy.toUpperCase()} DP=${p.dp} TP=${p.tp} PP=${p.pp}${p.ep > 1 ? ` EP=${p.ep}` : ''}`;
      tr.innerHTML = `
        <td><div class="badge-row"><strong>${shortGpuName(r.gpu_id)}</strong> ${badges.join('')}</div></td>
        <td class="num">${r.num_gpus.toLocaleString()}</td>
        <td class="num">${(r.estimated_mfu * 100).toFixed(0)}%</td>
        <td class="num">${r.wall_clock_days.toFixed(2)}</td>
        <td class="num">$${r.total_cloud_usd.toLocaleString()}</td>
        <td class="num"><strong>$${r.usd_per_1m_tokens.toFixed(3)}</strong></td>
        <td class="mono" style="font-size:0.78rem;">${topoStr}</td>
        <td><button type="button" class="btn btn-sm jump-row-btn">Recipe</button></td>
      `;
    } else {
      tr.innerHTML = `
        <td><div class="badge-row"><strong>${shortGpuName(r.gpu_id)}</strong> ${badges.join('')}</div></td>
        <td class="num">${r.tp_per_replica}</td>
        <td class="num">${r.max_compliant_concurrency}</td>
        <td class="num">${r.required_replicas}</td>
        <td class="num">${r.num_gpus.toLocaleString()}</td>
        <td class="num">${r.est_tpot_ms.toFixed(1)}</td>
        <td class="num">$${r.hourly_fleet_usd.toLocaleString()}</td>
        <td class="num"><strong>$${r.usd_per_1m_output_tokens.toFixed(3)}</strong></td>
        <td><button type="button" class="btn btn-sm jump-row-btn">Recipe</button></td>
      `;
    }
    tr.querySelector('.jump-row-btn').addEventListener('click', () => jumpToRecipeForRow(r, res));
    tbody.appendChild(tr);
  });
}

function updateEconomicsView() {
  renderEconGpuPicker();
  $('econTrainControls').classList.toggle('hidden', econMode !== 'training');
  $('econInfControls').classList.toggle('hidden', econMode !== 'inference');
  $('econTrainBtn').classList.toggle('active', econMode === 'training');
  $('econInfBtn').classList.toggle('active', econMode === 'inference');

  const modelId = $('econModelSelect').value;
  const params = estimateModelParams(modelId);
  $('econParamBadge').textContent = params.is_moe
    ? `${params.total_params_b.toFixed(0)}B / ${params.active_params_b.toFixed(0)}B`
    : `${params.total_params_b.toFixed(1)}B`;

  const tokensT = Math.max(0.1, Number($('econTokens').value) || 15);
  $('econTokensVal').textContent = `${tokensT} T`;
  const rpm = Math.max(10, Number($('econRpm').value) || 600);
  $('econRpsVal').textContent = `${(rpm / 60).toFixed(1)} req/s`;

  const mfuRaw = $('econMfuOverride').value.trim();
  const mfuOverride = mfuRaw ? Math.min(0.9, Math.max(0.1, Number(mfuRaw))) : undefined;

  const cfg = econMode === 'training'
    ? {
        mode: 'training',
        model: modelId,
        total_tokens_trillion: tokensT,
        deadline_days: Math.max(1, Number($('econDeadline').value) || 30),
        precision: $('econTrainPrec').value,
        gpu_ids: selectedEconGpus,
        target_mfu_override: mfuOverride,
      }
    : {
        mode: 'inference',
        model: modelId,
        target_rpm: rpm,
        avg_input_tokens: Math.max(64, Number($('econInTok').value) || 2048),
        avg_output_tokens: Math.max(16, Number($('econOutTok').value) || 512),
        ttft_slo_ms: Math.max(50, Number($('econTtftSlo').value) || 1500),
        tpot_slo_ms: Math.max(5, Number($('econTpotSlo').value) || 50),
        precision: $('econInfPrec').value,
        kv_precision: $('econInfKv').value,
        gpu_ids: selectedEconGpus,
      };

  const res = compareClusterEconomics(cfg);
  lastEconResult = res;

  if (econMode === 'training' && econSortKey === 'usd_per_1m_output_tokens') econSortKey = 'usd_per_1m_tokens';
  if (econMode === 'inference' && econSortKey === 'usd_per_1m_tokens') econSortKey = 'usd_per_1m_output_tokens';
  if (econSortKey === 'usd_per_1m') {
    econSortKey = econMode === 'training' ? 'usd_per_1m_tokens' : 'usd_per_1m_output_tokens';
  }

  const ps = res.pareto_summary;
  const winner = res.comparisons.find((r) => r.gpu_id === ps.cheapest_gpu_id);

  if (winner) {
    $('winnerTitle').textContent = `${lang === 'zh' ? '最低 $/1M Token 帕累托最优' : 'Lowest $/1M-Token Winner'}: ${winner.gpu_name}`;
    $('winnerSub').textContent = econMode === 'training'
      ? `$${winner.usd_per_1m_tokens.toFixed(3)}/1M tokens · ${winner.num_gpus.toLocaleString()} GPUs · ${winner.wall_clock_days.toFixed(1)} days · $${winner.total_cloud_usd.toLocaleString()} total`
      : `$${winner.usd_per_1m_output_tokens.toFixed(3)}/1M output tokens · ${winner.num_gpus} GPUs (${winner.required_replicas}x TP=${winner.tp_per_replica}) · ${winner.est_tpot_ms.toFixed(1)} ms TPOT`;
    $('jumpWinnerBtn').disabled = false;
  } else {
    $('winnerTitle').textContent = 'No feasible GPU configuration';
    $('winnerSub').textContent = 'Relax deadline/SLO or add higher-HBM accelerators.';
    $('jumpWinnerBtn').disabled = true;
  }

  const kpis = econMode === 'training'
    ? [
        {
          label: lang === 'zh' ? '最低单价成本' : 'Lowest $/1M Tokens',
          value: ps.cheapest_usd_per_1m_tokens != null ? `$${ps.cheapest_usd_per_1m_tokens.toFixed(3)}` : 'N/A',
          sub: ps.cheapest_gpu_id ? shortGpuName(ps.cheapest_gpu_id) : '—',
        },
        {
          label: lang === 'zh' ? '最小集群规模' : 'Smallest Cluster',
          value: ps.smallest_footprint_gpus != null ? `${ps.smallest_footprint_gpus.toLocaleString()} GPUs` : 'N/A',
          sub: ps.smallest_footprint_gpu_id ? shortGpuName(ps.smallest_footprint_gpu_id) : '—',
        },
        {
          label: lang === 'zh' ? '最快完成周期' : 'Fastest Wall-Clock',
          value: ps.fastest_wall_clock_days != null ? `${ps.fastest_wall_clock_days.toFixed(2)} d` : 'N/A',
          sub: ps.fastest_gpu_id ? shortGpuName(ps.fastest_gpu_id) : '—',
        },
        {
          label: lang === 'zh' ? '总训练计算量' : 'Total Training Compute',
          value: `${res.total_zflops.toFixed(2)} ZFLOPs`,
          sub: `6 x ${res.active_params_b}B active x ${res.total_tokens_trillion}T`,
        },
      ]
    : [
        {
          label: lang === 'zh' ? '最低输出 COGS' : 'Lowest $/1M Out',
          value: ps.cheapest_usd_per_1m_output_tokens != null ? `$${ps.cheapest_usd_per_1m_output_tokens.toFixed(3)}` : 'N/A',
          sub: ps.cheapest_gpu_id ? shortGpuName(ps.cheapest_gpu_id) : '—',
        },
        {
          label: lang === 'zh' ? '最小推理集群' : 'Smallest Fleet',
          value: ps.smallest_footprint_gpus != null ? `${ps.smallest_footprint_gpus} GPUs` : 'N/A',
          sub: ps.smallest_footprint_gpu_id ? shortGpuName(ps.smallest_footprint_gpu_id) : '—',
        },
        {
          label: lang === 'zh' ? '最低解码时延' : 'Fastest TPOT',
          value: ps.fastest_tpot_ms != null ? `${ps.fastest_tpot_ms.toFixed(1)} ms` : 'N/A',
          sub: ps.fastest_gpu_id ? shortGpuName(ps.fastest_gpu_id) : '—',
        },
        {
          label: lang === 'zh' ? '目标输出吞吐' : 'Target Output Rate',
          value: `${Math.round((res.target_rpm / 60) * res.avg_output_tokens).toLocaleString()} tok/s`,
          sub: `${res.target_rpm} RPM · SLO ${res.ttft_slo_ms}/${res.tpot_slo_ms} ms`,
        },
      ];

  $('econKpiGrid').innerHTML = kpis
    .map((k) => `<div class="kpi-card"><div class="kpi-label">${k.label}</div><div class="kpi-value">${k.value}</div><div class="kpi-sub">${k.sub}</div></div>`)
    .join('');

  renderParetoSvg(res);
  renderEconTable(res);
  syncUrl();
  scheduleRunTelemetry();
}

function buildMarkdownReport() {
  if (activeMode === 'recipe' && lastRecipeResult) {
    const r = lastRecipeResult;
    const rec = r.recipes[activeFw] || r.primary_recipe;
    return [
      `## Cluster Launch Recipe — ${r.model_name} on ${r.parallelism.total_gpus}x ${r.gpu_name}`,
      `- **Workload**: ${r.workload} | **Framework**: ${rec.name}`,
      `- **Per-GPU HBM**: ${r.memory_check.per_gpu_used_gb} / ${r.memory_check.gpu_hbm_gb} GB (${r.memory_check.oom ? 'OOM' : `${r.memory_check.headroom_gb} GB headroom`})`,
      `- **Estimated Cloud Cost**: $${r.estimated_cluster_usd_hr}/hr`,
      '',
      `\`\`\`${rec.language}`,
      rec.content,
      '\`\`\`',
      '',
      `Generated with hpclearning Cluster Architect Workbench (${window.location.href})`,
    ].join('\n');
  }
  if (lastEconResult) {
    const r = lastEconResult;
    if (r.mode === 'training') {
      const rows = r.comparisons
        .filter((c) => c.feasible)
        .map((c) => `| ${c.gpu_name} | ${c.num_gpus} | ${(c.estimated_mfu * 100).toFixed(0)}% | ${c.wall_clock_days} d | $${c.total_cloud_usd.toLocaleString()} | $${c.usd_per_1m_tokens.toFixed(3)} | ${c.pareto_optimal ? 'Yes' : ''} |`);
      return [
        `## Multi-GPU Training Economics — ${r.model_name} (${r.total_tokens_trillion}T tokens, ${r.deadline_days}d deadline, ${r.precision.toUpperCase()})`,
        '| GPU | GPUs | MFU | Days | Total Cloud USD | $/1M Tokens | Pareto |',
        '|---|---:|---:|---:|---:|---:|---|',
        ...rows,
      ].join('\n');
    }
    const rows = r.comparisons
      .filter((c) => c.feasible)
      .map((c) => `| ${c.gpu_name} | ${c.tp_per_replica} | ${c.max_compliant_concurrency} | ${c.required_replicas} | ${c.num_gpus} | ${c.est_tpot_ms} ms | $${c.hourly_fleet_usd}/hr | $${c.usd_per_1m_output_tokens.toFixed(3)} | ${c.pareto_optimal ? 'Yes' : ''} |`);
    return [
      `## Multi-GPU Inference COGS — ${r.model_name} (${r.target_rpm} RPM, ${r.avg_input_tokens}/${r.avg_output_tokens} tok, SLO ${r.ttft_slo_ms}/${r.tpot_slo_ms}ms)`,
      '| GPU | TP | Conc/Rep | Replicas | Total GPUs | TPOT | $/hr | $/1M Output | Pareto |',
      '|---|---:|---:|---:|---:|---:|---:|---:|---|',
      ...rows,
    ].join('\n');
  }
  return '';
}

function switchTopMode(nextMode) {
  activeMode = nextMode;
  $('recipeSection').classList.toggle('hidden', activeMode !== 'recipe');
  $('econSection').classList.toggle('hidden', activeMode !== 'economics');
  $('modeRecipeBtn').classList.toggle('active', activeMode === 'recipe');
  $('modeRecipeBtn').setAttribute('aria-selected', String(activeMode === 'recipe'));
  $('modeEconBtn').classList.toggle('active', activeMode === 'economics');
  $('modeEconBtn').setAttribute('aria-selected', String(activeMode === 'economics'));
  if (activeMode === 'recipe') updateRecipeView();
  else updateEconomicsView();
}

function bindEvents() {
  $('modeRecipeBtn').addEventListener('click', () => switchTopMode('recipe'));
  $('modeEconBtn').addEventListener('click', () => switchTopMode('economics'));

  $('recTrainBtn').addEventListener('click', () => {
    recWorkload = 'training';
    if (!TRAINING_FRAMEWORK_IDS.includes(activeFw)) activeFw = 'megatron';
    updateRecipeView();
  });
  $('recInfBtn').addEventListener('click', () => {
    recWorkload = 'inference';
    if (!INFERENCE_FRAMEWORK_IDS.includes(activeFw)) activeFw = 'vllm';
    updateRecipeView();
  });

  document.querySelectorAll('.fw-tab').forEach((btn) => {
    btn.addEventListener('click', () => {
      activeFw = btn.dataset.fw;
      recWorkload = INFERENCE_FRAMEWORK_IDS.includes(activeFw) ? 'inference' : 'training';
      updateRecipeView();
    });
  });

  [
    'recModelSelect', 'recGpuSelect', 'recTrainPrec', 'recOpt', 'recStrategy', 'recCkpt',
    'recShardSize', 'recRepSize', 'recMbs', 'recSeqLen', 'recNumMb',
    'recDp', 'recTp', 'recPp', 'recCp', 'recEp', 'recSpCheck',
    'recInfPrec', 'recInfKv', 'recInfTp', 'recInfPp', 'recInfDp', 'recPrompt', 'recOutput', 'recBatch',
  ].forEach((id) => {
    $(id).addEventListener('input', updateRecipeView);
    $(id).addEventListener('change', updateRecipeView);
  });

  $('autoFixRecipeBtn').addEventListener('click', () => {
    const sp = lastRecipeResult?.memory_check?.suggested_plan?.config;
    if (!sp) return;
    $('recStrategy').value = sp.strategy;
    $('recCkpt').value = sp.activation_checkpointing;
    $('recDp').value = log2Clamped(sp.dp, 8);
    $('recTp').value = log2Clamped(sp.tp, 4);
    $('recPp').value = log2Clamped(sp.pp, 4);
    $('recCp').value = log2Clamped(sp.cp || 1, 4);
    $('recEp').value = log2Clamped(sp.ep || 1, 5);
    if (sp.strategy === 'hsdp') {
      $('recShardSize').value = String(sp.shard_size || 1);
      $('recRepSize').value = String(sp.replicate_size || 1);
    }
    updateRecipeView();
    showToast(I18N[lang].autofix_applied);
  });

  $('copyCodeBtn').addEventListener('click', () => {
    const code = $('recipeCodeOutput').textContent || '';
    copyText(code, I18N[lang].copied_code);
    trackSafe('report_copied', { tool: 'workbench_recipe', framework: activeFw });
  });

  $('econTrainBtn').addEventListener('click', () => {
    econMode = 'training';
    updateEconomicsView();
  });
  $('econInfBtn').addEventListener('click', () => {
    econMode = 'inference';
    updateEconomicsView();
  });

  [
    'econModelSelect', 'econTokens', 'econDeadline', 'econTrainPrec', 'econMfuOverride',
    'econRpm', 'econInTok', 'econOutTok', 'econTtftSlo', 'econTpotSlo', 'econInfPrec', 'econInfKv',
  ].forEach((id) => {
    $(id).addEventListener('input', updateEconomicsView);
    $(id).addEventListener('change', updateEconomicsView);
  });

  $('jumpWinnerBtn').addEventListener('click', () => {
    if (!lastEconResult) return;
    const winner = lastEconResult.comparisons.find((r) => r.gpu_id === lastEconResult.pareto_summary.cheapest_gpu_id);
    if (winner) jumpToRecipeForRow(winner, lastEconResult);
  });

  $('copyUrlBtn').addEventListener('click', () => {
    syncUrl();
    copyText(window.location.href, I18N[lang].copied_url);
    trackSafe('report_copied', { tool: 'workbench_url', mode: activeMode });
  });

  $('copyReportBtn').addEventListener('click', () => {
    copyText(buildMarkdownReport(), I18N[lang].copied_md);
    trackSafe('report_copied', { tool: 'workbench_markdown', mode: activeMode });
  });

  $('langToggle').addEventListener('click', () => {
    lang = lang === 'en' ? 'zh' : 'en';
    applyI18n();
    if (activeMode === 'recipe') updateRecipeView();
    else updateEconomicsView();
  });
}

// Bootstrap
initTheme($('themeToggle'));
populateSelectors();
hydrateFromUrl();
applyI18n();
bindNewsletterForm($('newsletterForm'), $('newsletterStatus'), () => lang);
bindEvents();
switchTopMode(activeMode);
