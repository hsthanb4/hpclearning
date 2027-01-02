/**
 * Interactive UI & SVG Visualizers for HPC / AI Infra Micro-Labs.
 * Imports pure simulation math from ./labs-sim.mjs and shell utilities from ./ui-shell.mjs.
 * Zero decorative emojis; bilingual EN/ZH; deep-link hash routing.
 */

import { initTheme, getInitialLang, setSavedLang, copyText, showToast } from './ui-shell.mjs';
import { buildLabShareCardSpec, downloadShareCardPng } from './share-card.mjs';
import {
  simulateBankConflicts,
  simulateWarpCoalescing,
  simulateFlashAttention,
  simulatePipelineSchedule,
  createPagedSimState,
  addPagedRequest,
  stepPagedDecode,
  completeOldestPagedRequest,
  getPagedMetrics,
} from './labs-sim.mjs';

const VALID_LABS = ['bank-conflict', 'flash-attention', 'pipeline-1f1b', 'paged-attention'];

const I18N = {
  en: {
    nav_hub: 'Tools Hub',
    nav_mem: 'Memory & Comm',
    nav_gpu: 'GPU & Roofline',
    nav_drill: 'Interview Drill',
    nav_labs: 'Visual Micro-Labs',
    nav_course: 'English',
    page_title: 'Interactive GPU & Distributed Systems Micro-Labs',
    page_sub:
      'Interactive client-side simulators to inspect hardware mechanics first-hand: shared-memory 32-bank conflicts & global warp coalescing (AoS vs SoA), FlashAttention online softmax, pipeline spacetime bubbles, and PagedAttention block tables.',
    btn_export_png: 'Share Card PNG',
    btn_copy_link: 'Copy Deep Link',
    btn_all_tools: 'All Tools',
    btn_copy_code: 'Copy CUDA',
    btn_play: 'Play',
    btn_pause: 'Pause',
    btn_step: 'Step Forward',
    btn_reset: 'Reset',
    tab1_title: '32-Bank & Warp Coalescing',
    tab1_sub: 'Bank conflicts, AoS/SoA sectors & XOR swizzle',
    tab2_title: 'FlashAttention Online Softmax',
    tab2_sub: 'SRAM tiling, (m, l) rescaling & HBM IO',
    tab3_title: 'Pipeline Spacetime Gantt',
    tab3_sub: 'GPipe, 1F1B, Interleaved & ZeroBubble-H1',
    tab4_title: 'PagedAttention & Radix KV',
    tab4_sub: 'Block tables, ref-counts & fragmentation',
    l1_ctrl_title: 'Warp Access Configuration',
    l1_stride: 'Access Stride (elements)',
    l1_p1: 'SoA · Stride 1',
    l1_p4: 'AoS (4×f32) · Stride 4',
    l1_p32: 'Stride 32 (Worst)',
    l1_elem: 'Element Size',
    l1_layout: '32x32 Tile Layout Strategy',
    l1_lay_naive: 'Naive',
    l1_lay_pad: '+1 Padding',
    l1_lay_xor: 'XOR Swizzle',
    l1_row: 'Tile Row',
    l1_col: 'Tile Col',
    l1_kpi_way: 'Conflict Degree',
    l1_kpi_tx: 'Replay Transactions',
    l1_kpi_bw: 'Effective SMEM BW',
    l1_kpi_bw_sub: 'Of peak 128 B/cycle',
    l1_kpi_banks: 'Active Banks',
    l1_heatmap_title: '32-Bank Conflict Heatmap (Banks B00-B31)',
    l1_click_hint: 'Click any bank to inspect warp lanes',
    l1_coal_title: 'Global Memory Warp Coalescing (32B L2 Sectors / 128B L1 Lines)',
    l1_cuda_title: 'Live CUDA Shared Memory Indexing',
    l2_ctrl_title: 'Attention & SRAM Tiling',
    l2_seqlen: 'Sequence Length (N)',
    l2_headdim: 'Head Dimension (d)',
    l2_causal: 'Causal Mask (skip upper-triangular K/V tiles)',
    l2_scrubber: 'Inner Loop Tile Step (j)',
    l2_note:
      'Q_i stays pinned in on-chip SRAM while K_j and V_j stream sequentially. Each tile updates running (m_i, l_i) so the N x N matrix is never materialized in HBM.',
    l2_diag_title: 'HBM ↔ On-Chip SRAM Tile Streaming Pipeline',
    l2_state_title: 'Live Online Softmax Running State',
    l2_io_title: 'HBM IO Comparison (Per Attention Head)',
    l3_ctrl_title: 'Pipeline Schedule Controls',
    l3_sched: 'Schedule Algorithm',
    l3_stages: 'Pipeline Stages (P)',
    l3_micro: 'Microbatches (M)',
    l3_chunks: 'Virtual Chunks (V - Interleaved)',
    l3_kpi_sim: 'Simulated Bubble',
    l3_kpi_sim_sub: 'Idle / total stage slots',
    l3_kpi_theo: 'Theoretical Formula',
    l3_kpi_mem: 'Peak Activations',
    l3_kpi_time: 'Total Step Time',
    l3_gantt_title: 'Spacetime Execution Gantt Chart (Stages 0..P-1)',
    l3_valid_badge: '0 Dependency Violations',
    l3_leg_f: 'Forward (F)',
    l3_leg_b: 'Backward-Input (B)',
    l3_leg_w: 'Backward-Weight (W)',
    l3_leg_idle: 'Idle Bubble',
    l4_btn_add: 'Add Request',
    l4_btn_prefix: 'Add Shared-Prefix Request (Radix Hit)',
    l4_btn_decode: 'Step +4 Decode Tokens',
    l4_btn_complete: 'Complete Oldest Request',
    l4_pool_lbl: 'Pool Size:',
    l4_kpi_batch: 'Active Batch (Paged vs Legacy)',
    l4_kpi_frag: 'Internal Waste (Paged vs Legacy)',
    l4_kpi_frag_sub: 'Wasted KV slots / reserved',
    l4_kpi_radix: 'Radix Prefix Blocks Saved',
    l4_kpi_gain: 'Est. Batch Capacity Gain',
    l4_kpi_gain_sub: 'PagedAttention vs static contiguous',
    l4_legacy_title: 'Legacy Contiguous Static Allocation',
    l4_legacy_desc:
      'Reserves full max_seq_len (128 tokens = 8 contiguous blocks) per request upfront. Hatched blocks represent trapped internal fragmentation.',
    l4_paged_title: 'PagedAttention Pool + Radix Page Table',
    l4_paged_desc:
      'Allocates 16-token physical blocks non-contiguously on demand. Shared system-prompt blocks carry ref-counts and free only when ref = 0.',
    dd1_title: 'Online Softmax & Associative State',
    dd2_title: 'Tiled GEMM, XOR Swizzle & FlashAttention v1-v4',
    dd3_title: 'vLLM V1, SGLang, PagedAttention & Radix KV',
    dd4_title: '108 Hands-On Lessons & 197 Staff Interview Derivations',
    dd_read: 'Read Lesson →',
    dd4_cta: 'Explore Pro Plans →',
    copied_link: 'Lab deep link copied to clipboard',
    copied_cuda: 'CUDA indexing snippet copied',
  },
  zh: {
    nav_hub: '工具总览',
    nav_mem: '显存与通信精算',
    nav_gpu: 'GPU 对比与 Roofline',
    nav_drill: '面试刷题 (SM-2)',
    nav_labs: '交互式微实验',
    nav_course: '英文专题',
    page_title: 'GPU 与分布式系统交互式微实验',
    page_sub:
      '纯客户端确定性硬件模拟器：亲手演练 Shared Memory 32-Bank 冲突与全局显存 Warp 合并访问（AoS vs SoA）、FlashAttention Online Softmax 重标定、流水线气泡甘特图与 PagedAttention 页表。',
    btn_export_png: '导出知识卡 PNG',
    btn_copy_link: '复制实验直达链接',
    btn_all_tools: '返回工具集',
    btn_copy_code: '复制 CUDA 代码',
    btn_play: '自动播放',
    btn_pause: '暂停',
    btn_step: '单步前进',
    btn_reset: '重置',
    tab1_title: '32-Bank 与合并访问',
    tab1_sub: 'Bank 冲突、AoS/SoA 扇区与 XOR 混淆',
    tab2_title: 'FlashAttention Online Softmax',
    tab2_sub: 'SRAM 分块流式加载、(m, l) 递推与 HBM IO',
    tab3_title: '流水线并行时空甘特图',
    tab3_sub: 'GPipe、1F1B、交错 1F1B 与 ZeroBubble-H1',
    tab4_title: 'PagedAttention 与 Radix 前缀共享',
    tab4_sub: '逻辑-物理页表、引用计数与显存碎片对比',
    l1_ctrl_title: 'Warp 访存参数配置',
    l1_stride: '访问步长 Stride (元素数)',
    l1_p1: 'SoA · 步长 1',
    l1_p4: 'AoS (4×f32) · 步长 4',
    l1_p32: '步长 32 (最差冲突)',
    l1_elem: '元素位宽',
    l1_layout: '32x32 分块布局策略',
    l1_lay_naive: '朴素布局',
    l1_lay_pad: '+1 列填充',
    l1_lay_xor: 'XOR 异或混淆',
    l1_row: '起始行 Tile Row',
    l1_col: '起始列 Tile Col',
    l1_kpi_way: '冲突路数',
    l1_kpi_tx: '串行重放事务数',
    l1_kpi_bw: '有效 SMEM 带宽',
    l1_kpi_bw_sub: '相对 128 B/cycle 峰值',
    l1_kpi_banks: '并发激活 Bank 数',
    l1_heatmap_title: '32-Bank 冲突热力图 (Bank B00-B31)',
    l1_click_hint: '点击任意 Bank 查看命中的 Warp 线程明细',
    l1_coal_title: '全局显存 Warp 合并访问（32B L2 扇区 / 128B L1 缓存行）',
    l1_cuda_title: '实时 CUDA Shared Memory 索引代码',
    l2_ctrl_title: 'Attention 与 SRAM 分块配置',
    l2_seqlen: '序列长度 (N)',
    l2_headdim: '单头维度 (d)',
    l2_causal: '因果掩码 Causal Mask (跳过上三角 K/V 块)',
    l2_scrubber: '内层循环分块步进 (j)',
    l2_note:
      'Q_i 常驻片上 SRAM，K_j 与 V_j 逐块流式载入。每一步通过在线重标定更新 (m_i, l_i)，全程无需向 HBM 写回 N x N 中间矩阵。',
    l2_diag_title: 'HBM ↔ 片上 SRAM 分块流式加载流水线',
    l2_state_title: 'Online Softmax 实时递推状态',
    l2_io_title: '单头 HBM 访存量对比',
    l3_ctrl_title: '流水线调度控制',
    l3_sched: '调度策略',
    l3_stages: '流水线阶段数 (P)',
    l3_micro: '微批次数 (M)',
    l3_chunks: '虚拟分块数 (V - 交错 1F1B)',
    l3_kpi_sim: '仿真气泡率',
    l3_kpi_sim_sub: '空闲时隙 / 总阶段时隙',
    l3_kpi_theo: '理论公式气泡率',
    l3_kpi_mem: '峰值在途激活数',
    l3_kpi_time: '单步总耗时',
    l3_gantt_title: '流水线时空执行甘特图 (Stage 0..P-1)',
    l3_valid_badge: '0 处依赖违例',
    l3_leg_f: '前向 (F)',
    l3_leg_b: '输入梯度反向 (B)',
    l3_leg_w: '权重梯度反向 (W)',
    l3_leg_idle: '空闲气泡',
    l4_btn_add: '新增普通请求',
    l4_btn_prefix: '新增共享前缀请求 (Radix 命中)',
    l4_btn_decode: '单步解码 +4 Tokens',
    l4_btn_complete: '完成最早请求',
    l4_pool_lbl: '物理块池:',
    l4_kpi_batch: '并发请求数 (分页 vs 连续)',
    l4_kpi_frag: '内部碎片率 (分页 vs 连续)',
    l4_kpi_frag_sub: '浪费 KV 槽位 / 已预留容量',
    l4_kpi_radix: 'Radix 前缀复用节省块数',
    l4_kpi_gain: '预估最大并发提升',
    l4_kpi_gain_sub: 'PagedAttention 相对静态连续分配',
    l4_legacy_title: '传统连续静态预分配 (Contiguous)',
    l4_legacy_desc:
      '每个请求入队即静态预留完整 max_seq_len (128 tokens = 8 个连续块)。斜线区域为被锁死的内部显存碎片。',
    l4_paged_title: 'PagedAttention 物理块池 + Radix 页表',
    l4_paged_desc:
      '按需非连续分配 16-token 物理块；系统提示词共享块通过引用计数复用，仅在 ref = 0 时释放回收。',
    dd1_title: 'CUDA Online Softmax 与结合律状态递推',
    dd2_title: 'Tiled GEMM、XOR 混淆与 FlashAttention v1-v4',
    dd3_title: 'vLLM V1、SGLang、PagedAttention 与 Radix KV',
    dd4_title: '108 节实战课程与 197 道大厂面试真题精解',
    dd_read: '阅读专题精讲 →',
    dd4_cta: '查看 Pro 进阶方案 →',
    copied_link: '已复制微实验直达链接',
    copied_cuda: '已复制 CUDA 索引代码',
  },
};

let lang = getInitialLang();
let activeLab = 'bank-conflict';
let telemetryTimer = null;

function trackLabRun(lab, detail = '') {
  clearTimeout(telemetryTimer);
  telemetryTimer = setTimeout(() => {
    window.HpcTelemetry?.track('calculator_run', { tool: 'labs', lab, detail });
  }, 450);
}

function escapeHtml(str) {
  return String(str).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

function fmtNum(val, digits = 3) {
  if (!Number.isFinite(val)) return val < 0 ? '-inf' : '+inf';
  if (Math.abs(val) > 0 && Math.abs(val) < 1e-4) return val.toExponential(2);
  return val.toFixed(digits);
}

// ============================================================================
// LAB 1 STATE & RENDERER: 32-Bank Conflict Heatmap
// ============================================================================

const lab1State = {
  stride: 2,
  elementBytes: 4,
  layout: 'naive',
  tileRow: 0,
  tileCol: 0,
  selectedBank: 0,
  lastSnippet: '',
};

function renderLab1() {
  const sim = simulateBankConflicts(lab1State);
  lab1State.lastSnippet = sim.cudaSnippet;

  document.getElementById('l1StrideVal').textContent = String(sim.params.stride);
  document.getElementById('l1RowVal').textContent = String(sim.params.tileRow);
  document.getElementById('l1ColVal').textContent = String(sim.params.tileCol);

  // KPI strip
  const wayEl = document.getElementById('l1KpiWay');
  const wayBadgeEl = document.getElementById('l1KpiWayBadge');
  wayEl.textContent = `${sim.maxConflictWay}-way`;
  const badgeClass =
    sim.maxConflictWay === 1 ? 'badge-ok' : sim.maxConflictWay <= 4 ? 'badge-warn' : 'badge-danger';
  const badgeText =
    sim.maxConflictWay === 1
      ? lang === 'zh'
        ? '无 Bank 冲突 (理想并发)'
        : 'Conflict-Free (Optimal)'
      : lang === 'zh'
        ? `${sim.maxConflictWay} 路串行冲突`
        : `${sim.maxConflictWay}-way bank conflict`;
  wayBadgeEl.innerHTML = `<span class="badge ${badgeClass}">${badgeText}</span>`;

  document.getElementById('l1KpiTx').textContent = `${sim.replayTransactions}x`;
  document.getElementById('l1KpiTxSub').textContent =
    lang === 'zh'
      ? `理想事务数: ${sim.idealTransactions} 次 / Warp`
      : `Ideal: ${sim.idealTransactions} tx / warp`;
  document.getElementById('l1KpiBw').textContent = `${sim.effectiveBandwidthPct.toFixed(1)}%`;
  document.getElementById('l1KpiBanks').textContent = `${sim.activeBanks} / 32`;
  document.getElementById('l1KpiBanksSub').textContent =
    sim.broadcastBanks > 0
      ? lang === 'zh'
        ? `${sim.broadcastBanks} 个 Bank 同字广播 (0 冲突)`
        : `${sim.broadcastBanks} broadcast banks (0 conflict)`
      : lang === 'zh'
        ? '32 个 Bank 并行利用率'
        : 'Parallel bank utilization';

  // Diagnosis copy
  const diagEl = document.getElementById('l1Diagnosis');
  if (sim.isConflictFree) {
    diagEl.textContent =
      lang === 'zh'
        ? `当前配置完全无冲突：每个 Bank 至多访问 1 个独立 32-bit 字，单次事务即可满带宽返回。`
        : `Zero bank conflicts: every bank serves at most 1 distinct 32-bit word per wavefront, achieving 100% shared-memory throughput.`;
  } else {
    diagEl.textContent =
      lang === 'zh'
        ? `检测到 ${sim.maxConflictWay} 路 Bank 冲突，硬件必须将单条访存指令拆分为 ${sim.replayTransactions} 次串行重放，有效带宽降至 ${sim.effectiveBandwidthPct.toFixed(1)}%。切换为 +1 Padding 或 XOR Swizzle 即可消除列访问冲突。`
        : `${sim.maxConflictWay}-way aliasing forces ${sim.replayTransactions} serialized replay transactions, cutting effective bandwidth to ${sim.effectiveBandwidthPct.toFixed(1)}%. Switch to +1 Padding or XOR Swizzle to eliminate column-stride conflicts.`;
  }

  // 32-Bank Heatmap Grid
  const gridEl = document.getElementById('l1BankGrid');
  gridEl.innerHTML = sim.banks
    .map((b) => {
      const heat =
        b.conflictWay === 0 ? 'heat-0' : b.conflictWay === 1 ? 'heat-1' : b.conflictWay <= 4 ? 'heat-low' : 'heat-high';
      const selected = b.bankId === lab1State.selectedBank ? 'selected' : '';
      const shown = b.threads.slice(0, 6);
      const extra = b.threads.length - shown.length;
      const pills = shown.map((t) => `<span class="tid-pill">T${t.tid}</span>`).join('');
      const morePill = extra > 0 ? `<span class="tid-pill">+${extra}</span>` : '';
      const wayLabel = b.conflictWay === 0 ? 'idle' : `${b.conflictWay}w`;

      return `<button type="button" class="bank-cell ${heat} ${selected}" data-bank="${b.bankId}" aria-label="Bank ${b.bankId}, ${b.conflictWay}-way">
        <div class="bank-head">
          <span class="bank-id">B${String(b.bankId).padStart(2, '0')}</span>
          <span class="bank-way">${wayLabel}</span>
        </div>
        <div class="tid-list">${pills}${morePill}</div>
      </button>`;
    })
    .join('');

  // Inspector strip for selected bank
  const selBank = sim.banks[lab1State.selectedBank] || sim.banks[0];
  const inspEl = document.getElementById('l1BankInspector');
  if (selBank.threads.length === 0) {
    inspEl.innerHTML = `<span class="mono"><strong>Bank B${String(selBank.bankId).padStart(2, '0')}</strong>: ${
      lang === 'zh' ? '当前 Warp 未命中该 Bank (空闲)' : 'No warp lanes map to this bank (idle)'
    }</span>`;
  } else {
    const laneList = selBank.threads.map((t) => `T${t.tid}(w${t.wordAddr})`).join(', ');
    inspEl.innerHTML = `<span class="mono"><strong>Bank B${String(selBank.bankId).padStart(2, '0')}</strong> — ${
      selBank.conflictWay
    }-way (${selBank.threads.length} ${lang === 'zh' ? '线程' : 'lanes'}): ${escapeHtml(laneList)}</span>`;
  }

  document.getElementById('l1CudaSnippet').textContent = sim.cudaSnippet;

  // Companion Global Memory Warp Coalescing telemetry for the exact same stride & element size
  const coal = simulateWarpCoalescing({
    stride: lab1State.stride,
    elementBytes: lab1State.elementBytes,
    offsetElements: lab1State.tileCol,
  });
  const coalBadge = document.getElementById('l1CoalBadge');
  const coalSummary = document.getElementById('l1CoalSummary');
  const coalSectors = document.getElementById('l1CoalSectors');
  if (coalBadge) {
    coalBadge.className = `badge ${coal.isCoalesced ? 'badge-ok' : coal.overfetchFactor <= 2 ? 'badge-warn' : 'badge-danger'}`;
    coalBadge.textContent =
      lang === 'zh'
        ? `${coal.sectorsTouched} 扇区 · ${coal.effectiveBusUtilizationPct}% 总线利用率`
        : `${coal.sectorsTouched} sectors · ${coal.effectiveBusUtilizationPct}% bus util`;
  }
  if (coalSummary) {
    coalSummary.textContent =
      lang === 'zh'
        ? `若同样以步长 ${coal.params.stride}（偏移 ${coal.params.offsetElements}）访问 HBM 全局显存：32 线程实际需要 ${coal.requestedBytes} B，硬件被迫拉取 ${coal.sectorsTouched} 个 32B 扇区（${coal.cacheLinesTouched} 条 128B 缓存行，共 ${coal.fetchedBytes} B），带宽放大系数 ${coal.overfetchFactor}×。`
        : `Applying stride ${coal.params.stride} (offset ${coal.params.offsetElements}) to global HBM: 32 lanes request ${coal.requestedBytes} B, but hardware fetches ${coal.sectorsTouched} × 32B sectors (${coal.cacheLinesTouched} × 128B cache lines = ${coal.fetchedBytes} B), a ${coal.overfetchFactor}× bandwidth over-fetch.`;
  }
  if (coalSectors) {
    const shownSectors = coal.sectors.slice(0, 16);
    const hiddenCount = coal.sectors.length - shownSectors.length;
    coalSectors.innerHTML =
      shownSectors
        .map(
          (sec) => `<span class="tid-pill" style="padding:3px 7px;font-size:0.71rem;border-color:${
            coal.isCoalesced ? 'color-mix(in srgb, var(--ok) 45%, transparent)' : 'color-mix(in srgb, var(--danger) 45%, transparent)'
          };">S${sec.sectorId} (${sec.lanes.length}T)</span>`,
        )
        .join('') +
      (hiddenCount > 0 ? `<span class="tid-pill" style="padding:3px 7px;font-size:0.71rem;">+${hiddenCount} sectors</span>` : '');
  }
}

// ============================================================================
// LAB 2 STATE & RENDERER: FlashAttention Online Softmax
// ============================================================================

const lab2State = {
  seqLen: 4096,
  headDim: 128,
  br: 64,
  bc: 64,
  causal: true,
  step: 0,
  playing: false,
  timer: null,
  simCache: null,
};

function recomputeLab2() {
  lab2State.simCache = simulateFlashAttention({
    seqLen: lab2State.seqLen,
    headDim: lab2State.headDim,
    br: lab2State.br,
    bc: lab2State.bc,
    causal: lab2State.causal,
  });
  const maxStep = Math.max(0, lab2State.simCache.online.steps.length - 1);
  if (lab2State.step > maxStep) lab2State.step = maxStep;
  const slider = document.getElementById('l2StepSlider');
  slider.max = String(maxStep);
  slider.value = String(lab2State.step);
}

function renderFlashPipelineSvg(sim, curStep) {
  const Tc = sim.Tc;
  const j = curStep.tileIndex;
  const isSkipped = Boolean(curStep.skipped);
  // Show a clean 8-tile sliding window of K/V tiles so SVG stays crisp even at N=32768
  const visCount = Math.min(8, Tc);
  const winStart = Math.max(0, Math.min(Tc - visCount, j - Math.floor(visCount / 2)));
  const isRescaling = !isSkipped && j > 0 && curStep.rescaleFactor < 0.9999;

  const kvTilesSvg = [];
  for (let i = 0; i < visCount; i++) {
    const tIdx = winStart + i;
    const x = 36 + i * 28;
    const tileSkipped = sim.params.causal && tIdx >= sim.activeTiles;
    const isActive = tIdx === j;
    const isDone = !tileSkipped && tIdx < j;
    const fillK = tileSkipped
      ? 'var(--bg-alt)'
      : isActive
        ? '#2563eb'
        : isDone
          ? 'var(--accent-soft)'
          : 'var(--surface)';
    const strokeK = tileSkipped ? 'var(--border)' : isActive ? '#1d4ed8' : 'var(--border-strong)';
    const textK = tileSkipped ? 'var(--ink-muted)' : isActive ? '#ffffff' : 'var(--ink-secondary)';
    const fillV = tileSkipped
      ? 'var(--bg-alt)'
      : isActive
        ? '#059669'
        : isDone
          ? 'var(--ok-soft)'
          : 'var(--surface)';
    const strokeV = tileSkipped ? 'var(--border)' : isActive ? '#059669' : 'var(--border-strong)';
    const textV = tileSkipped ? 'var(--ink-muted)' : isActive ? '#ffffff' : 'var(--ink-secondary)';
    const dashAttr = tileSkipped ? ' stroke-dasharray="3 2" opacity="0.55"' : '';
    const activeRing = tileSkipped && isActive ? ' stroke="var(--warn)" stroke-width="1.6"' : '';

    kvTilesSvg.push(
      `<rect x="${x}" y="86" width="24" height="24" rx="4" fill="${fillK}" stroke="${strokeK}" stroke-width="${isActive ? 1.6 : 1}"${dashAttr}${activeRing} />`,
      `<text x="${x + 12}" y="102" text-anchor="middle" font-family="var(--font-mono)" font-size="9" font-weight="700" fill="${textK}">${tileSkipped ? 'X' : `K${tIdx}`}</text>`,
      `<rect x="${x}" y="122" width="24" height="24" rx="4" fill="${fillV}" stroke="${strokeV}" stroke-width="${isActive ? 1.6 : 1}"${dashAttr}${activeRing} />`,
      `<text x="${x + 12}" y="138" text-anchor="middle" font-family="var(--font-mono)" font-size="9" font-weight="700" fill="${textV}">${tileSkipped ? 'X' : `V${tIdx}`}</text>`,
    );
  }

  const sramPct = Math.min(100, (sim.sramKB / sim.hopperSramLimitKB) * 100);
  const sramBarColor = sim.fitsHopperSram ? 'var(--accent)' : 'var(--danger)';
  const causalSummary = sim.params.causal
    ? `Causal Q_${sim.qBlockIdx}: ${sim.activeTiles}/${Tc} active, ${sim.skippedTiles} skipped`
    : `Full Attention: all ${Tc} KV tiles active`;

  return `<svg viewBox="0 0 760 210" role="img" aria-label="FlashAttention HBM to SRAM Tile Streaming Diagram">
    <defs>
      <marker id="faArrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--accent)" />
      </marker>
    </defs>

    <!-- Left: HBM Global Memory -->
    <rect x="14" y="14" width="268" height="182" rx="10" fill="var(--surface)" stroke="var(--border-strong)" />
    <text x="28" y="34" font-family="var(--font-mono)" font-size="11" font-weight="700" fill="var(--ink)">HBM GLOBAL MEMORY</text>
    <text x="268" y="34" text-anchor="end" font-family="var(--font-mono)" font-size="9.5" fill="var(--ink-muted)">N=${sim.params.seqLen}, d=${sim.params.headDim}</text>

    <!-- Q_i loaded once -->
    <rect x="36" y="46" width="224" height="24" rx="5" fill="var(--surface-alt)" stroke="var(--border)" />
    <rect x="36" y="46" width="46" height="24" rx="5" fill="var(--accent-soft)" stroke="var(--accent)" stroke-width="1.4" />
    <text x="59" y="62" text-anchor="middle" font-family="var(--font-mono)" font-size="10" font-weight="700" fill="var(--accent)">Q_${sim.qBlockIdx}</text>
    <text x="90" y="61" text-anchor="start" font-family="var(--font-mono)" font-size="9" fill="var(--ink-muted)">Loaded once (Br=${sim.params.br})</text>

    <!-- K_j & V_j tile stream -->
    ${kvTilesSvg.join('')}
    <text x="36" y="164" font-family="var(--font-mono)" font-size="9" fill="var(--ink-muted)">${causalSummary}</text>
    <text x="36" y="180" font-family="var(--font-mono)" font-size="9" fill="var(--ok)">Zero N x N matrix written to HBM</text>

    <!-- Center: HBM <-> SRAM Data Bus -->
    ${
      isSkipped
        ? `<line x1="286" y1="98" x2="364" y2="98" stroke="var(--warn)" stroke-width="1.8" stroke-dasharray="4 4" />
           <text x="325" y="90" text-anchor="middle" font-family="var(--font-mono)" font-size="9" font-weight="700" fill="var(--warn)">SKIP K_${j}</text>
           <line x1="286" y1="134" x2="364" y2="134" stroke="var(--warn)" stroke-width="1.8" stroke-dasharray="4 4" />
           <text x="325" y="126" text-anchor="middle" font-family="var(--font-mono)" font-size="9" font-weight="700" fill="var(--warn)">CAUSAL MASK</text>`
        : `<line x1="286" y1="98" x2="364" y2="98" stroke="var(--accent)" stroke-width="2" marker-end="url(#faArrow)" />
           <text x="325" y="90" text-anchor="middle" font-family="var(--font-mono)" font-size="9.5" font-weight="700" fill="var(--accent)">Stream K_${j}</text>
           <line x1="286" y1="134" x2="364" y2="134" stroke="#059669" stroke-width="2" marker-end="url(#faArrow)" />
           <text x="325" y="126" text-anchor="middle" font-family="var(--font-mono)" font-size="9.5" font-weight="700" fill="#059669">Stream V_${j}</text>`
    }

    <rect x="292" y="48" width="68" height="22" rx="11" fill="var(--accent-soft)" stroke="var(--accent)" />
    <text x="326" y="62" text-anchor="middle" font-family="var(--font-mono)" font-size="8.5" font-weight="700" fill="var(--accent)">Q_i PINNED</text>

    <!-- Right: On-Chip SRAM -->
    <rect x="372" y="14" width="374" height="182" rx="10" fill="var(--surface)" stroke="var(--accent)" stroke-width="1.3" />
    <text x="388" y="34" font-family="var(--font-mono)" font-size="11" font-weight="700" fill="var(--ink)">ON-CHIP SRAM (SMEM + REGISTERS)</text>
    <text x="732" y="34" text-anchor="end" font-family="var(--font-mono)" font-size="9.5" fill="${sim.fitsHopperSram ? 'var(--ok)' : 'var(--danger)'}">${sim.sramKB.toFixed(1)} / ${sim.hopperSramLimitKB} KB</text>

    <!-- Pinned Q_i box -->
    <rect x="388" y="48" width="94" height="44" rx="6" fill="var(--accent-soft)" stroke="var(--accent)" />
    <text x="435" y="67" text-anchor="middle" font-family="var(--font-mono)" font-size="10.5" font-weight="700" fill="var(--accent)">Q_${sim.qBlockIdx} [Br x d]</text>
    <text x="435" y="82" text-anchor="middle" font-family="var(--font-mono)" font-size="8.5" fill="var(--ink-muted)">Pinned in SRAM</text>

    <!-- Active K_j / V_j tile buffers -->
    <rect x="388" y="102" width="94" height="32" rx="6" fill="var(--surface-alt)" stroke="${isSkipped ? 'var(--warn)' : '#2563eb'}" ${isSkipped ? 'stroke-dasharray="4 3"' : ''} />
    <text x="435" y="122" text-anchor="middle" font-family="var(--font-mono)" font-size="10" font-weight="700" fill="${isSkipped ? 'var(--warn)' : 'var(--ink)'}">${isSkipped ? 'SKIPPED' : `K_${j} [Bc x d]`}</text>

    <rect x="388" y="140" width="94" height="32" rx="6" fill="var(--surface-alt)" stroke="${isSkipped ? 'var(--warn)' : '#059669'}" ${isSkipped ? 'stroke-dasharray="4 3"' : ''} />
    <text x="435" y="160" text-anchor="middle" font-family="var(--font-mono)" font-size="10" font-weight="700" fill="${isSkipped ? 'var(--warn)' : 'var(--ink)'}">${isSkipped ? 'NO HBM READ' : `V_${j} [Bc x d]`}</text>

    <!-- S_ij & Online Softmax Accumulator -->
    <rect x="498" y="48" width="112" height="58" rx="6" fill="var(--bg-alt)" stroke="var(--border-strong)" />
    <text x="554" y="66" text-anchor="middle" font-family="var(--font-mono)" font-size="10" font-weight="700" fill="var(--ink)">${isSkipped ? 'Upper-Tri Mask' : `S_ij = Q_i K_${j}^T`}</text>
    <text x="554" y="82" text-anchor="middle" font-family="var(--font-mono)" font-size="9" fill="var(--ink-muted)">${isSkipped ? 'Keys > Q_i end' : `Tile max: ${fmtNum(curStep.tileMax, 2)}`}</text>
    <text x="554" y="96" text-anchor="middle" font-family="var(--font-mono)" font-size="8.5" fill="${isSkipped || isRescaling ? 'var(--warn)' : 'var(--ok)'}">${isSkipped ? 'Block skipped' : isRescaling ? `Rescale a=${fmtNum(curStep.rescaleFactor, 3)}` : 'No peak jump (a=1)'}</text>

    <rect x="622" y="48" width="110" height="58" rx="6" fill="${isRescaling ? 'var(--warn-soft)' : 'var(--ok-soft)'}" stroke="${isRescaling ? 'var(--warn)' : 'var(--ok)'}" />
    <text x="677" y="66" text-anchor="middle" font-family="var(--font-mono)" font-size="10" font-weight="700" fill="var(--ink)">O_i, m_i, l_i</text>
    <text x="677" y="82" text-anchor="middle" font-family="var(--font-mono)" font-size="9" fill="var(--ink-secondary)">m=${fmtNum(curStep.mNew, 2)}</text>
    <text x="677" y="96" text-anchor="middle" font-family="var(--font-mono)" font-size="9" fill="var(--ink-secondary)">l=${fmtNum(curStep.lNew, 2)}</text>

    <!-- SRAM capacity bar -->
    <text x="498" y="132" font-family="var(--font-mono)" font-size="9" fill="var(--ink-muted)">Hopper SMEM Footprint (228 KB/SM limit)</text>
    <rect x="498" y="140" width="234" height="14" rx="4" fill="var(--surface-alt)" stroke="var(--border)" />
    <rect x="498" y="140" width="${(2.34 * sramPct).toFixed(1)}" height="14" rx="4" fill="${sramBarColor}" />
    <text x="498" y="170" font-family="var(--font-mono)" font-size="8.5" fill="var(--ink-muted)">Write O_i = O_acc / l_i to HBM once at j=${sim.activeTiles - 1}</text>
  </svg>`;
}

function renderLab2() {
  if (!lab2State.simCache) recomputeLab2();
  const sim = lab2State.simCache;
  const step = sim.online.steps[lab2State.step] || sim.online.steps[0];

  document.getElementById('l2SeqLenVal').textContent = sim.params.seqLen.toLocaleString();
  document.getElementById('l2StepVal').textContent = `j = ${step.tileIndex} / ${sim.online.numTiles - 1}${step.skipped ? ' (SKIPPED)' : ''}`;
  document.getElementById('l2KeyRange').textContent = step.skipped
    ? `Keys [${step.keyStart}..${step.keyEnd}] — Causal Masked (Skipped)`
    : `Keys [${step.keyStart}..${step.keyEnd}] (Active ${sim.activeTiles}/${sim.Tc})`;

  const sramBadge = document.getElementById('l2SramBadge');
  sramBadge.textContent = `SRAM: ${sim.sramKB.toFixed(0)} KB`;
  sramBadge.className = `badge ${sim.fitsHopperSram ? 'badge-accent' : 'badge-danger'}`;

  const errBadge = document.getElementById('l2ErrBadge');
  errBadge.textContent =
    lang === 'zh'
      ? `最终误差 vs 精确 Softmax: ${sim.online.maxAbsError.toExponential(2)}`
      : `Final Max Err vs Exact: ${sim.online.maxAbsError.toExponential(2)}`;

  document.getElementById('l2PipelineSvg').innerHTML = renderFlashPipelineSvg(sim, step);

  // Numeric running state box
  const isJump = !step.skipped && step.tileIndex > 0 && step.rescaleFactor < 0.9999;
  const oPreview = step.oNormalized.map((v) => v.toFixed(4)).join(', ');
  document.getElementById('l2MathBox').innerHTML = `
    <div class="math-row">
      <span class="math-eq">m_old / tile_max → m_new</span>
      <span class="math-val">${
        step.skipped
          ? `<span class="highlight">SKIPPED (upper-triangular causal mask; m=${fmtNum(step.mNew, 3)} held)</span>`
          : `${fmtNum(step.mOld, 3)} / ${fmtNum(step.tileMax, 3)} → <span class="accent">${fmtNum(step.mNew, 3)}</span>`
      }</span>
    </div>
    <div class="math-row">
      <span class="math-eq">alpha = exp(m_old - m_new)</span>
      <span class="math-val ${isJump ? 'highlight' : ''}">${step.skipped ? '1.00000 (no-op)' : fmtNum(step.rescaleFactor, 5)}</span>
    </div>
    <div class="math-row">
      <span class="math-eq">l_new = alpha · l_old + sum(P_ij)</span>
      <span class="math-val">${fmtNum(step.lOld, 2)} → <span class="accent">${fmtNum(step.lNew, 3)}</span> (${step.skipped ? '+0.00 skipped' : `+${fmtNum(step.tileSum, 2)}`})</span>
    </div>
    <div class="math-row">
      <span class="math-eq">O_i^(j)[0..3] (running norm)</span>
      <span class="math-val">[${oPreview}]</span>
    </div>
    <div class="math-row">
      <span class="math-eq">|O_i^(final) - O_exact|_inf</span>
      <span class="math-val ok">${sim.online.maxAbsError.toExponential(2)} (&lt; 1e-6)</span>
    </div>
  `;

  // HBM IO Comparison bars
  const stdMB = sim.standardIoMB;
  const flashMB = sim.flashIoMB;
  const flashPct = Math.max(2, Math.min(100, (flashMB / stdMB) * 100));

  document.getElementById('l2IoMultiple').textContent =
    lang === 'zh'
      ? `HBM 访存降低 ${sim.ioReductionMultiple.toFixed(1)}x`
      : `${sim.ioReductionMultiple.toFixed(1)}x less HBM IO`;

  document.getElementById('l2IoBars').innerHTML = `
    <div class="io-bar-row">
      <div class="io-bar-head">
        <span>${lang === 'zh' ? '标准 Attention (O(N^2) HBM 物化 S/P)' : 'Standard Attention (O(N^2) S & P in HBM)'}</span>
        <strong class="mono">${stdMB.toFixed(1)} MB</strong>
      </div>
      <div class="io-track"><div class="io-fill io-fill-std" style="width: 100%;"></div></div>
    </div>
    <div class="io-bar-row">
      <div class="io-bar-head">
        <span>${lang === 'zh' ? 'FlashAttention-2 (O(N^2 d / M) 片上融合)' : 'FlashAttention-2 (O(N^2 d / M) Fused SRAM)'}</span>
        <strong class="mono" style="color: var(--accent);">${flashMB.toFixed(1)} MB</strong>
      </div>
      <div class="io-track"><div class="io-fill io-fill-flash" style="width: ${flashPct.toFixed(1)}%;"></div></div>
    </div>
  `;

  document.getElementById('l2IoFoot').textContent =
    lang === 'zh'
      ? `外层循环 Tr=${sim.Tr} 块 (Br=${sim.params.br} 决定 K/V 从 HBM 重复读取的遍数)，内层循环 Tc=${sim.Tc} 块 (Bc=${sim.params.bc} 决定每次流式步进的 S_ij=Br×Bc 与 K_j/V_j 片上 SRAM 占用及重标定频次)${sim.params.causal ? `；开启因果掩码后 Q_${sim.qBlockIdx} 跳过上三角 ${sim.skippedTiles}/${sim.Tc} 块` : ''}。当前 SRAM 占用 ${sim.sramKB.toFixed(0)} KB / ${sim.hopperSramLimitKB} KB。`
      : `Outer Q-blocks Tr=${sim.Tr} (Br=${sim.params.br} controls how many times K/V are re-read from HBM); inner KV-blocks Tc=${sim.Tc} (Bc=${sim.params.bc} controls S_ij=Br×Bc & K_j/V_j SRAM footprint and online-softmax rescaling cadence)${sim.params.causal ? `; Causal Mask skips ${sim.skippedTiles}/${sim.Tc} upper-triangular blocks for Q_${sim.qBlockIdx}` : ''}. SRAM: ${sim.sramKB.toFixed(0)} / ${sim.hopperSramLimitKB} KB.`;
}

function stopLab2Playback() {
  lab2State.playing = false;
  clearInterval(lab2State.timer);
  lab2State.timer = null;
  const playBtn = document.getElementById('l2PlayBtn');
  if (playBtn) playBtn.textContent = I18N[lang].btn_play;
}

// ============================================================================
// LAB 3 STATE & RENDERER: Pipeline Parallelism Spacetime Gantt
// ============================================================================

const lab3State = {
  schedule: '1f1b',
  stages: 4,
  microbatches: 8,
  chunks: 2,
};

const SCHED_META = {
  gpipe: {
    label: 'GPipe',
    formula: '(P-1)/(M+P-1)',
    en: 'All M forwards run before any backward begins. Peak activation memory scales linearly as O(M).',
    zh: '所有 M 个微批次前向完成后才启动反向，激活显存随 M 线性增长 O(M)。',
  },
  '1f1b': {
    label: '1F1B',
    formula: '(P-1)/(M+P-1)',
    en: 'Steady-state 1-forward 1-backward frees activations early, capping peak memory at O(P) with the same bubble as GPipe.',
    zh: '稳态阶段交替执行 1F1B 提前释放激活，气泡率与 GPipe 相同，但峰值激活显存压降至 O(P)。',
  },
  interleaved_1f1b: {
    label: 'Interleaved 1F1B',
    formula: '(P-1)/(V*M+P-1)',
    en: 'Assigns V non-contiguous virtual chunks per stage, shrinking pipeline fill/drain bubbles by ~1/V at the cost of extra P2P hops.',
    zh: '每个阶段托管 V 个虚拟分块，将流水线起停气泡压缩约 1/V，代价是跨卡点对点通信次数增加。',
  },
  zerobubble_h1: {
    label: 'ZeroBubble-H1',
    formula: '(P-1)/(3M+P-1)',
    en: 'Splits backward into critical-path dX (B) and deferrable dW (W). W blocks fill pipeline bubbles while keeping memory <= P.',
    zh: '将反向拆分为依赖链上的输入梯度 B 与可延迟的权重梯度 W，用 W 填补气泡且单卡峰值显存维持 <= P。',
  },
};

function renderGanttSvg(sim) {
  const { stages: P, chunks: V } = sim.params;
  const totalT = sim.totalTime;
  const padL = 62;
  const padR = 18;
  const padT = 24;
  const padB = 42;
  const rowH = 38;
  const rowGap = 8;
  const plotW = 700;
  const svgW = padL + plotW + padR;
  const svgH = padT + P * (rowH + rowGap) + padB;
  const xScale = plotW / totalT;

  const phaseFill = { F: '#2563eb', B: '#059669', W: '#d97706' };

  // Grid ticks
  const tickStep = totalT <= 16 ? 2 : totalT <= 36 ? 4 : totalT <= 64 ? 8 : 10;
  const gridLines = [];
  for (let t = 0; t <= totalT + 1e-6; t += tickStep) {
    const x = padL + t * xScale;
    gridLines.push(
      `<line x1="${x.toFixed(1)}" y1="${padT - 4}" x2="${x.toFixed(1)}" y2="${svgH - padB + 4}" stroke="var(--border)" stroke-dasharray="3 3" />`,
      `<text x="${x.toFixed(1)}" y="${svgH - 20}" text-anchor="middle" font-family="var(--font-mono)" font-size="10" fill="var(--ink-muted)">${t}</text>`,
    );
  }

  // Stage tracks (idle bubble background)
  const tracks = [];
  for (let s = 0; s < P; s++) {
    const y = padT + s * (rowH + rowGap);
    tracks.push(
      `<text x="${padL - 10}" y="${y + rowH / 2 + 4}" text-anchor="end" font-family="var(--font-mono)" font-size="11" font-weight="700" fill="var(--ink-secondary)">Stage ${s}</text>`,
      `<rect x="${padL}" y="${y}" width="${plotW}" height="${rowH}" rx="6" fill="var(--seg-free)" stroke="var(--border)" />`,
    );
  }

  // Event rectangles
  const blocks = sim.events.map((ev, idx) => {
    const y = padT + ev.stage * (rowH + rowGap) + 3;
    const x = padL + ev.start * xScale + 0.8;
    const w = Math.max(2, (ev.end - ev.start) * xScale - 1.6);
    const h = rowH - 6;
    const fill = phaseFill[ev.phase] || '#2563eb';
    const showText = w >= 22;
    const label = V > 1 ? `${ev.phase}${ev.microbatch}.${ev.chunk}` : `${ev.phase}${ev.microbatch}`;
    const fontSize = w >= 32 ? 10 : 8.5;
    return `<g class="gantt-ev" data-idx="${idx}" style="cursor:pointer;">
      <rect x="${x.toFixed(1)}" y="${y}" width="${w.toFixed(1)}" height="${h}" rx="4" fill="${fill}" opacity="0.92" />
      ${
        showText
          ? `<text x="${(x + w / 2).toFixed(1)}" y="${y + h / 2 + 3.5}" text-anchor="middle" font-family="var(--font-mono)" font-size="${fontSize}" font-weight="700" fill="#ffffff" pointer-events="none">${label}</text>`
          : ''
      }
    </g>`;
  });

  return `<svg viewBox="0 0 ${svgW} ${svgH}" role="img" aria-label="Pipeline Parallelism Spacetime Gantt Chart">
    ${gridLines.join('')}
    ${tracks.join('')}
    ${blocks.join('')}
    <text x="${padL + plotW / 2}" y="${svgH - 4}" text-anchor="middle" font-family="var(--font-mono)" font-size="9.5" fill="var(--ink-muted)">Time Step (normalized units)</text>
  </svg>`;
}

function renderLab3() {
  const sim = simulatePipelineSchedule(lab3State);
  const meta = SCHED_META[lab3State.schedule];

  document.getElementById('l3SchedBadge').textContent = meta.label;
  document.getElementById('l3StagesVal').textContent = String(sim.params.stages);
  document.getElementById('l3MicroVal').textContent = String(sim.params.microbatches);
  document.getElementById('l3SchedNote').textContent = lang === 'zh' ? meta.zh : meta.en;

  const chunksField = document.getElementById('l3ChunksField');
  chunksField.style.opacity = lab3State.schedule === 'interleaved_1f1b' ? '1' : '0.45';
  chunksField.querySelectorAll('button').forEach((btn) => {
    btn.disabled = lab3State.schedule !== 'interleaved_1f1b';
  });

  document.getElementById('l3KpiSim').textContent = `${sim.simulatedBubblePct.toFixed(1)}%`;
  document.getElementById('l3KpiTheo').textContent = `${sim.theoreticalBubblePct.toFixed(1)}%`;
  document.getElementById('l3KpiFormula').textContent = meta.formula;
  document.getElementById('l3KpiMem').textContent = `${sim.peakActivations}`;
  document.getElementById('l3KpiMemSub').textContent =
    lang === 'zh'
      ? `${sim.memoryVsGPipe.toFixed(2)}x GPipe 激活显存`
      : `${sim.memoryVsGPipe.toFixed(2)}x GPipe memory`;
  document.getElementById('l3KpiTime').textContent = `${sim.totalTime.toFixed(1)} u`;
  document.getElementById('l3KpiTimeSub').textContent =
    lang === 'zh'
      ? `有效计算: ${sim.usefulTimePerStage.toFixed(1)} u/stage`
      : `Useful work: ${sim.usefulTimePerStage.toFixed(1)} u/stage`;

  const svgHost = document.getElementById('l3GanttSvg');
  svgHost.innerHTML = renderGanttSvg(sim);

  const tipEl = document.getElementById('l3Tooltip');
  const defaultTip =
    lang === 'zh'
      ? '将鼠标悬停在任意任务块上查看精确的 (Stage, Microbatch, Phase, Time Step) 坐标。'
      : 'Hover any scheduled block to inspect exact (stage, microbatch, phase, start → end step).';
  tipEl.textContent = defaultTip;

  svgHost.querySelectorAll('.gantt-ev').forEach((node) => {
    node.addEventListener('mouseenter', () => {
      const ev = sim.events[Number(node.dataset.idx)];
      const phaseName =
        ev.phase === 'F'
          ? 'Forward (F, 1u)'
          : ev.phase === 'B'
            ? (sim.params.schedule === 'zerobubble_h1' ? 'Backward-Input (B: dX, 1u)' : 'Backward (B: dX+dW, 2u)')
            : 'Backward-Weight (W: dW, 1u)';
      const chunkStr = sim.params.chunks > 1 ? ` | Chunk v=${ev.chunk}` : '';
      tipEl.textContent = `Stage ${ev.stage} | Microbatch m=${ev.microbatch}${chunkStr} | ${phaseName} | Step [${ev.start.toFixed(2)}, ${ev.end.toFixed(2)})`;
    });
  });
}

// ============================================================================
// LAB 4 STATE & RENDERER: PagedAttention & Radix Prefix Sharing
// ============================================================================

let lab4State = null;
let lab4HoverReqId = null;

function buildInitialPagedState(totalBlocks = 32) {
  let s = createPagedSimState({ totalBlocks, blockSize: 16, maxSeqLen: 128, sharedPrefixTokens: 32 });
  // Seed a realistic initial scenario demonstrating Radix ref=3 + Legacy early OOM
  s = addPagedRequest(s, { sharedPrefix: true, promptTokens: 42 });
  s = addPagedRequest(s, { sharedPrefix: true, promptTokens: 44 });
  s = addPagedRequest(s, { sharedPrefix: true, promptTokens: 40 });
  s = addPagedRequest(s, { sharedPrefix: false, promptTokens: 28 });
  s = addPagedRequest(s, { sharedPrefix: false, promptTokens: 30 });
  return s;
}

function renderLab4() {
  if (!lab4State) lab4State = buildInitialPagedState(32);
  const m = getPagedMetrics(lab4State);
  const { blockSize } = lab4State.config;

  // Event log strip
  const latest = lab4State.eventLog[0];
  const eventEl = document.getElementById('l4EventStrip');
  if (!latest) {
    eventEl.textContent =
      lang === 'zh' ? '就绪：点击上方按钮添加请求、步进解码或释放最早请求。' : 'Ready: use action controls above to add requests, step decode, or complete requests.';
  } else if (latest.type === 'add') {
    const pfx = latest.sharedPrefix ? (latest.prefixHit ? ' [Radix Prefix HIT]' : ' [Radix Prefix SEEDED]') : '';
    eventEl.textContent =
      lang === 'zh'
        ? `最新事件: 请求 #${latest.reqId}${pfx} → 传统连续分配: ${latest.legacyAdmitted ? '已接纳 (预留 8 块)' : 'OOM 拒绝'} | PagedAttention: ${latest.pagedAdmitted ? '已接纳 (按需分配)' : '显存池已满'}`
        : `Last event: Req #${latest.reqId}${pfx} → Legacy: ${latest.legacyAdmitted ? 'ADMITTED (8 blk static)' : 'OOM REJECTED'} | PagedAttention: ${latest.pagedAdmitted ? 'ADMITTED (on-demand)' : 'POOL FULL'}`;
  } else if (latest.type === 'decode') {
    eventEl.textContent =
      lang === 'zh'
        ? `最新事件: 全部活跃请求解码 +${latest.deltaTokens} tokens，PagedAttention 按需新分配 ${latest.newlyAllocated} 个物理块。`
        : `Last event: Stepped +${latest.deltaTokens} decode tokens across active batch; PagedAttention allocated ${latest.newlyAllocated} new physical block(s) on demand.`;
  } else if (latest.type === 'complete') {
    eventEl.textContent =
      lang === 'zh'
        ? `最新事件: 完成最早请求 (Paged #${latest.completedPagedId ?? '-'}, Legacy #${latest.completedLegacyId ?? '-'})；共享前缀块仅在 ref = 0 时释放。`
        : `Last event: Completed oldest request (Paged #${latest.completedPagedId ?? '-'}, Legacy #${latest.completedLegacyId ?? '-'}); shared prefix blocks free only when ref = 0.`;
  }

  // KPI strip
  document.getElementById('l4KpiBatch').textContent = `${m.paged.activeRequests} vs ${m.legacy.activeRequests}`;
  document.getElementById('l4KpiOom').textContent =
    lang === 'zh'
      ? `传统分配 OOM 拒绝: ${m.legacy.rejectedOom} 次`
      : `Legacy OOM Rejects: ${m.legacy.rejectedOom}`;
  document.getElementById('l4KpiFrag').textContent = `${m.paged.fragPct.toFixed(1)}% vs ${m.legacy.fragPct.toFixed(1)}%`;
  document.getElementById('l4KpiRadix').textContent = `${m.paged.prefixBlocksSaved} ${lang === 'zh' ? '块' : 'blks'}`;
  document.getElementById('l4KpiRadixSub').textContent =
    lang === 'zh'
      ? `节省 ${m.paged.prefixBlocksSaved * blockSize} tokens KV 显存`
      : `Saved ${m.paged.prefixBlocksSaved * blockSize} tokens of KV cache`;
  document.getElementById('l4KpiGain').textContent = `${m.paged.capacityGainRatio.toFixed(1)}x`;

  // Panel badges
  const legBadge = document.getElementById('l4LegacyBadge');
  legBadge.textContent = `OOM: ${m.legacy.rejectedOom} | Waste: ${m.legacy.fragPct.toFixed(0)}%`;
  legBadge.className = `badge ${m.legacy.rejectedOom > 0 ? 'badge-danger' : 'badge-warn'}`;

  const pagBadge = document.getElementById('l4PagedBadge');
  pagBadge.textContent =
    lang === 'zh'
      ? `空闲: ${m.paged.freeBlocks}/${lab4State.config.totalBlocks} 块`
      : `Free: ${m.paged.freeBlocks}/${lab4State.config.totalBlocks} blks`;

  // Left: Legacy Contiguous Grid
  const reqColorMap = new Map();
  for (const r of lab4State.legacyRequests) reqColorMap.set(r.id, r.color);
  for (const r of lab4State.pagedRequests) reqColorMap.set(r.id, r.color);

  document.getElementById('l4LegacyGrid').innerHTML = lab4State.legacySlots
    .map((slot) => {
      const color = slot.reqId ? reqColorMap.get(slot.reqId) : null;
      const cls = slot.state === 'wasted' ? 'legacy-wasted' : '';
      const borderStyle = slot.state === 'used' && color ? `border-color:${color};` : '';
      const fillPct = slot.state === 'used' ? 100 : 0;
      const meta = slot.state === 'free' ? 'free' : slot.state === 'wasted' ? `R${slot.reqId} waste` : `R${slot.reqId} used`;
      return `<div class="kv-block ${cls}" style="${borderStyle}">
        <div class="kv-block-top"><span>C${slot.id}</span><span>${slot.reqId ? `R${slot.reqId}` : '-'}</span></div>
        <div class="kv-block-fill"><span style="width:${fillPct}%;background:${color || 'transparent'};"></span></div>
        <div class="kv-block-meta">${meta}</div>
      </div>`;
    })
    .join('');

  document.getElementById('l4LegacyList').innerHTML =
    lab4State.legacyRequests.length === 0
      ? `<div class="muted-note">${lang === 'zh' ? '当前无活跃请求' : 'No active legacy requests.'}</div>`
      : lab4State.legacyRequests
          .map((r) => {
            const waste = r.reservedBlocks * blockSize - r.tokens;
            return `<div class="pt-row">
              <span class="pt-req-tag"><span class="pt-dot" style="background:${r.color};"></span>Req #${r.id}</span>
              <span class="mono" style="font-size:0.74rem;color:var(--ink-secondary);">${r.tokens}/${r.maxSeqLen} tok | C${r.startBlock}..C${r.startBlock + r.reservedBlocks - 1}</span>
              <span class="badge badge-warn">${waste} tok wasted</span>
            </div>`;
          })
          .join('');

  // Right: PagedAttention Physical Block Pool
  document.getElementById('l4PagedGrid').innerHTML = lab4State.physicalBlocks
    .map((blk) => {
      const isAllocated = blk.status === 'allocated';
      const isShared = blk.isPrefix && blk.refCount >= 1;
      const ownerColor = isAllocated && blk.ownerIds.length > 0 ? reqColorMap.get(blk.ownerIds[0]) : null;
      const fillPct = isAllocated ? Math.round((blk.tokensUsed / blockSize) * 100) : 0;
      const isHighlighted = lab4HoverReqId !== null && blk.ownerIds.includes(lab4HoverReqId);
      const isDimmed = lab4HoverReqId !== null && !blk.ownerIds.includes(lab4HoverReqId);

      const classes = [
        'kv-block',
        isShared ? 'prefix-shared' : '',
        isHighlighted ? 'highlighted' : '',
        isDimmed ? 'dimmed' : '',
      ]
        .filter(Boolean)
        .join(' ');
      const style = isAllocated && !isShared && ownerColor ? `border-color:${ownerColor};` : '';
      const barColor = isShared ? 'var(--ok)' : ownerColor || 'var(--accent)';
      const topRight = isShared ? `ref=${blk.refCount}` : isAllocated ? `R${blk.ownerIds[0]}` : '-';
      const bottomMeta = isShared
        ? `RDX ${blk.tokensUsed}/${blockSize}`
        : isAllocated
          ? `${blk.tokensUsed}/${blockSize} tok`
          : 'free';

      return `<div class="${classes}" style="${style}">
        <div class="kv-block-top"><span>P${blk.id}</span><span style="${isShared ? 'color:var(--ok);' : ''}">${topRight}</span></div>
        <div class="kv-block-fill"><span style="width:${fillPct}%;background:${barColor};"></span></div>
        <div class="kv-block-meta">${bottomMeta}</div>
      </div>`;
    })
    .join('');

  // Logical -> Physical Page Table
  const ptEl = document.getElementById('l4PagedTable');
  ptEl.innerHTML =
    lab4State.pagedRequests.length === 0
      ? `<div class="muted-note">${lang === 'zh' ? '当前无活跃请求' : 'No active PagedAttention requests.'}</div>`
      : lab4State.pagedRequests
          .map((r) => {
            const rem = r.tokens % blockSize;
            const waste = rem === 0 ? 0 : blockSize - rem;
            const chips = r.pageTable
              .map((bid) => {
                const blk = lab4State.physicalBlocks[bid];
                const isPfx = blk.isPrefix;
                return `<span class="pt-chip ${isPfx ? 'prefix' : ''}">P${bid}${isPfx ? `*` : ''}</span>`;
              })
              .join('');
            return `<div class="pt-row" data-req="${r.id}">
              <span class="pt-req-tag"><span class="pt-dot" style="background:${r.color};"></span>Req #${r.id}${r.sharedPrefix ? ' [Radix]' : ''}</span>
              <div class="pt-blocks">${chips}</div>
              <span class="mono" style="font-size:0.72rem;color:var(--ink-muted);">${r.tokens} tok (${waste}w)</span>
            </div>`;
          })
          .join('');

  ptEl.querySelectorAll('.pt-row[data-req]').forEach((row) => {
    row.addEventListener('mouseenter', () => {
      lab4HoverReqId = Number(row.dataset.req);
      renderLab4();
    });
    row.addEventListener('mouseleave', () => {
      lab4HoverReqId = null;
      renderLab4();
    });
  });
}

// ============================================================================
// SHELL: I18N, TAB HASH ROUTING & EVENT WIRING
// ============================================================================

function applyLang() {
  setSavedLang(lang);
  const dict = I18N[lang];
  document.querySelectorAll('[data-i18n]').forEach((el) => {
    const key = el.getAttribute('data-i18n');
    if (dict[key]) el.textContent = dict[key];
  });
  document.getElementById('langToggle').textContent = lang === 'en' ? '中文' : 'EN';
  const playBtn = document.getElementById('l2PlayBtn');
  if (playBtn) playBtn.textContent = lab2State.playing ? dict.btn_pause : dict.btn_play;

  renderLab1();
  renderLab2();
  renderLab3();
  renderLab4();
}

function setActiveLab(labId, updateHash = true) {
  const nextLab = VALID_LABS.includes(labId) ? labId : 'bank-conflict';
  if (nextLab !== 'flash-attention') stopLab2Playback();
  activeLab = nextLab;

  document.querySelectorAll('.lab-tab').forEach((btn) => {
    const on = btn.dataset.lab === activeLab;
    btn.classList.toggle('active', on);
    btn.setAttribute('aria-selected', on ? 'true' : 'false');
  });
  document.querySelectorAll('.lab-view').forEach((panel) => {
    panel.classList.toggle('active', panel.id === `view-${activeLab}`);
  });

  if (updateHash && window.location.hash !== `#${activeLab}`) {
    history.replaceState(null, '', `#${activeLab}`);
  }
  trackLabRun(activeLab, 'tab_open');
}

function bindEvents() {
  // Tab switcher + hashchange
  document.querySelectorAll('.lab-tab').forEach((btn) => {
    btn.addEventListener('click', () => setActiveLab(btn.dataset.lab, true));
  });
  window.addEventListener('hashchange', () => {
    const hashLab = window.location.hash.replace(/^#/, '');
    if (VALID_LABS.includes(hashLab)) setActiveLab(hashLab, false);
  });

  // Topbar & deep-link copy
  document.getElementById('langToggle').addEventListener('click', () => {
    lang = lang === 'en' ? 'zh' : 'en';
    applyLang();
  });
  document.getElementById('copyLabLinkBtn').addEventListener('click', () => {
    const url = `${window.location.origin}${window.location.pathname}#${activeLab}`;
    copyText(url, I18N[lang].copied_link);
  });

  // Lab 1 controls
  const strideInput = document.getElementById('l1Stride');
  const syncStridePresets = () => {
    document.querySelectorAll('#l1StridePresets .preset-chip').forEach((c) => {
      c.classList.toggle('active', Number(c.dataset.stride) === lab1State.stride);
    });
  };
  strideInput.value = String(lab1State.stride);
  syncStridePresets();
  strideInput.addEventListener('input', () => {
    lab1State.stride = Number(strideInput.value);
    syncStridePresets();
    renderLab1();
    trackLabRun('bank-conflict', `stride_${lab1State.stride}`);
  });
  document.querySelectorAll('#l1StridePresets .preset-chip').forEach((btn) => {
    btn.addEventListener('click', () => {
      lab1State.stride = Number(btn.dataset.stride);
      strideInput.value = String(lab1State.stride);
      syncStridePresets();
      renderLab1();
      trackLabRun('bank-conflict', `preset_${lab1State.stride}`);
    });
  });
  document.querySelectorAll('#l1ElemGroup button').forEach((btn) => {
    btn.addEventListener('click', () => {
      lab1State.elementBytes = Number(btn.dataset.elem);
      document.querySelectorAll('#l1ElemGroup button').forEach((b) => b.classList.toggle('active', b === btn));
      renderLab1();
    });
  });
  document.querySelectorAll('#l1LayoutGroup button').forEach((btn) => {
    btn.addEventListener('click', () => {
      lab1State.layout = btn.dataset.layout;
      document.querySelectorAll('#l1LayoutGroup button').forEach((b) => b.classList.toggle('active', b === btn));
      renderLab1();
      trackLabRun('bank-conflict', lab1State.layout);
    });
  });
  document.getElementById('l1Row').addEventListener('input', (e) => {
    lab1State.tileRow = Number(e.target.value);
    renderLab1();
  });
  document.getElementById('l1Col').addEventListener('input', (e) => {
    lab1State.tileCol = Number(e.target.value);
    renderLab1();
  });
  document.getElementById('l1BankGrid').addEventListener('click', (e) => {
    const cell = e.target.closest('.bank-cell');
    if (!cell) return;
    lab1State.selectedBank = Number(cell.dataset.bank);
    renderLab1();
  });
  document.getElementById('l1CopyCudaBtn').addEventListener('click', () => {
    copyText(lab1State.lastSnippet, I18N[lang].copied_cuda);
  });

  // Lab 2 controls
  const updateLab2AndRender = () => {
    stopLab2Playback();
    recomputeLab2();
    renderLab2();
    trackLabRun('flash-attention', `N${lab2State.seqLen}_Br${lab2State.br}`);
  };
  document.getElementById('l2SeqLen').addEventListener('change', (e) => {
    lab2State.seqLen = Number(e.target.value);
    lab2State.step = 0;
    updateLab2AndRender();
  });
  document.querySelectorAll('#l2HeadDimGroup button').forEach((btn) => {
    btn.addEventListener('click', () => {
      lab2State.headDim = Number(btn.dataset.d);
      document.querySelectorAll('#l2HeadDimGroup button').forEach((b) => b.classList.toggle('active', b === btn));
      updateLab2AndRender();
    });
  });
  document.querySelectorAll('#l2BrGroup button').forEach((btn) => {
    btn.addEventListener('click', () => {
      lab2State.br = Number(btn.dataset.br);
      document.querySelectorAll('#l2BrGroup button').forEach((b) => b.classList.toggle('active', b === btn));
      updateLab2AndRender();
    });
  });
  document.querySelectorAll('#l2BcGroup button').forEach((btn) => {
    btn.addEventListener('click', () => {
      lab2State.bc = Number(btn.dataset.bc);
      lab2State.step = 0;
      document.querySelectorAll('#l2BcGroup button').forEach((b) => b.classList.toggle('active', b === btn));
      updateLab2AndRender();
    });
  });
  document.getElementById('l2Causal').addEventListener('change', (e) => {
    lab2State.causal = e.target.checked;
    updateLab2AndRender();
  });
  document.getElementById('l2StepSlider').addEventListener('input', (e) => {
    stopLab2Playback();
    lab2State.step = Number(e.target.value);
    renderLab2();
  });
  document.getElementById('l2StepFwdBtn').addEventListener('click', () => {
    stopLab2Playback();
    const maxStep = lab2State.simCache.online.steps.length - 1;
    lab2State.step = lab2State.step >= maxStep ? 0 : lab2State.step + 1;
    document.getElementById('l2StepSlider').value = String(lab2State.step);
    renderLab2();
  });
  document.getElementById('l2ResetBtn').addEventListener('click', () => {
    stopLab2Playback();
    lab2State.step = 0;
    document.getElementById('l2StepSlider').value = '0';
    renderLab2();
  });
  document.getElementById('l2PlayBtn').addEventListener('click', () => {
    if (lab2State.playing) {
      stopLab2Playback();
      return;
    }
    lab2State.playing = true;
    document.getElementById('l2PlayBtn').textContent = I18N[lang].btn_pause;
    lab2State.timer = setInterval(() => {
      const maxStep = lab2State.simCache.online.steps.length - 1;
      if (lab2State.step >= maxStep) {
        stopLab2Playback();
        return;
      }
      lab2State.step++;
      document.getElementById('l2StepSlider').value = String(lab2State.step);
      renderLab2();
    }, 360);
  });

  // Lab 3 controls
  document.querySelectorAll('#l3SchedGroup button').forEach((btn) => {
    btn.addEventListener('click', () => {
      lab3State.schedule = btn.dataset.sched;
      document.querySelectorAll('#l3SchedGroup button').forEach((b) => b.classList.toggle('active', b === btn));
      renderLab3();
      trackLabRun('pipeline-1f1b', lab3State.schedule);
    });
  });
  document.getElementById('l3Stages').addEventListener('input', (e) => {
    lab3State.stages = Number(e.target.value);
    renderLab3();
  });
  document.getElementById('l3Microbatches').addEventListener('input', (e) => {
    lab3State.microbatches = Number(e.target.value);
    renderLab3();
  });
  document.querySelectorAll('#l3ChunksGroup button').forEach((btn) => {
    btn.addEventListener('click', () => {
      lab3State.chunks = Number(btn.dataset.v);
      document.querySelectorAll('#l3ChunksGroup button').forEach((b) => b.classList.toggle('active', b === btn));
      renderLab3();
    });
  });

  // Lab 4 controls
  document.getElementById('l4AddReqBtn').addEventListener('click', () => {
    lab4State = addPagedRequest(lab4State, { sharedPrefix: false });
    renderLab4();
    trackLabRun('paged-attention', 'add_req');
  });
  document.getElementById('l4AddPrefixBtn').addEventListener('click', () => {
    lab4State = addPagedRequest(lab4State, { sharedPrefix: true });
    renderLab4();
    trackLabRun('paged-attention', 'add_radix');
  });
  document.getElementById('l4DecodeBtn').addEventListener('click', () => {
    lab4State = stepPagedDecode(lab4State, 4);
    renderLab4();
    trackLabRun('paged-attention', 'decode_step');
  });
  document.getElementById('l4CompleteBtn').addEventListener('click', () => {
    lab4State = completeOldestPagedRequest(lab4State);
    renderLab4();
  });
  document.getElementById('l4ResetBtn').addEventListener('click', () => {
    const poolSize = Number(document.getElementById('l4PoolSize').value);
    lab4State = buildInitialPagedState(poolSize);
    renderLab4();
  });
  document.getElementById('exportLabPngBtn')?.addEventListener('click', () => {
    let spec;
    if (activeLab === 'flash-attention') {
      if (!lab2State.simCache) recomputeLab2();
      spec = buildLabShareCardSpec('flash-attention', {
        lang,
        lab2: {
          seqLen: lab2State.seqLen,
          headDim: lab2State.headDim,
          br: lab2State.br,
          bc: lab2State.bc,
          causal: lab2State.causal,
          sim: lab2State.simCache,
        },
      });
    } else if (activeLab === 'pipeline-1f1b') {
      spec = buildLabShareCardSpec('pipeline-1f1b', {
        lang,
        lab3: {
          schedule: lab3State.schedule,
          stages: lab3State.stages,
          microbatches: lab3State.microbatches,
          simBubble: document.getElementById('l3KpiSim')?.textContent || '—',
          peakAct: document.getElementById('l3KpiMem')?.textContent || '—',
        },
      });
    } else if (activeLab === 'paged-attention') {
      spec = buildLabShareCardSpec('paged-attention', {
        lang,
        lab4: {
          activeBatch: document.getElementById('l4KpiBatch')?.textContent || '—',
          wasteRatio: document.getElementById('l4KpiFrag')?.textContent || '—',
          radixSaved: document.getElementById('l4KpiRadix')?.textContent || '—',
          capacityGain: document.getElementById('l4KpiGain')?.textContent || '—',
        },
      });
    } else {
      const sim1 = simulateBankConflicts(lab1State);
      const coal1 = simulateWarpCoalescing({
        stride: lab1State.stride,
        elementBytes: lab1State.elementBytes,
        offsetElements: lab1State.tileCol,
      });
      spec = buildLabShareCardSpec('bank-conflict', {
        lang,
        lab1: {
          stride: lab1State.stride,
          elementBytes: lab1State.elementBytes,
          layout: lab1State.layout,
          sim: sim1,
          coal: coal1,
        },
      });
    }
    downloadShareCardPng(spec, `hpc-lab-${activeLab}.png`);
    showToast(lang === 'zh' ? '已下载 1200×630 实验知识卡 PNG' : 'Downloaded 1200×630 Lab Card PNG');
  });

  document.getElementById('l4PoolSize').addEventListener('change', (e) => {
    lab4State = buildInitialPagedState(Number(e.target.value));
    renderLab4();
  });
}

// ============================================================================
// BOOTSTRAP
// ============================================================================

initTheme(document.getElementById('themeToggle'));
recomputeLab2();
lab4State = buildInitialPagedState(32);
bindEvents();

const initialHash = window.location.hash.replace(/^#/, '');
setActiveLab(VALID_LABS.includes(initialHash) ? initialHash : 'bank-conflict', false);
applyLang();
