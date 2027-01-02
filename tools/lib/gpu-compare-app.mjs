import { GPU_SPECS, GPU_IDS, computeRoofline } from './gpu-specs.mjs';
import { downloadShareCardPng } from './share-card.mjs';
import {
  initTheme,
  getInitialLang,
  setSavedLang,
  copyText,
  showToast,
  bindNewsletterForm,
} from './ui-shell.mjs';

const CURVE_COLORS = ['#1d4ed8', '#059669', '#d97706', '#7c3aed'];

const I18N = {
  en: {
    nav_hub: 'Tools Hub', nav_mem: 'Memory & Comm', nav_gpu: 'GPU & Roofline', nav_drill: 'Interview Drill', nav_course: 'English',
    page_title: 'GPU Hardware Comparator & Roofline Explorer',
    page_sub: 'Compare 2–4 accelerators across HBM bandwidth, NVLink/IF/HCCS interconnects, log-log Roofline ridge points, and effective $/TFLOP.',
    btn_png: 'Export 1200×630 PNG', btn_share: 'Copy Share URL', btn_md: 'Copy Markdown Table',
    pick_hint: 'Select 2–4 GPUs to compare on the Roofline chart:',
    sec_workload: 'Roofline Workload', lbl_prec: 'Compute Precision', lbl_quick_presets: '1-Click Roofline Presets', lbl_ai_mode: 'Arithmetic Intensity Source',
    lbl_ai: 'Arithmetic Intensity (I)', lbl_dec_batch: 'Decode Batch Size (B)',
    roofline_note: 'Ridge Point I* = Peak TFLOPS / HBM BW (TB/s). Workloads left of I* are memory-bandwidth-bound; right of I* are compute-bound.',
    sec_chart: 'Interactive Log-Log Roofline Chart',
    sec_table: 'Full 11-GPU Hardware Specification Table (Click headers to sort)',
    nl_title: 'AI Infra Engineering Notes', nl_desc: 'Deep dives on Hopper/Blackwell microarchitecture, Roofline analysis, and Triton/CuTe kernels.',
    nl_btn: 'Subscribe', course_title: 'HPC & AI Infra Pro Course',
    course_desc: 'Go from hardware specs to writing saturating CUDA, Triton, and CUTLASS kernels across 108 lessons.',
    course_btn: 'Explore Pro Edition →', mcp_card_title: 'Verified Hardware Baseline & Cheatsheet',
    mcp_card_desc: 'Inspect full datasheet references, NVLink topologies, and whiteboard Roofline formulas across all 11 GPUs.', copy_mcp: 'Open Hardware Spec →',
    copied_url: 'Shareable URL copied', copied_md: 'Markdown table copied', copied_mcp: 'MCP config copied',
    max_gpus_warn: 'Compare up to 4 GPUs at once (deselect one first)', min_gpus_warn: 'Keep at least 2 GPUs selected',
  },
  zh: {
    nav_hub: '工具总览', nav_mem: '显存与通信精算', nav_gpu: 'GPU 对比与 Roofline', nav_drill: '面试刷题 (SM-2)', nav_course: '系统课程',
    page_title: 'GPU 硬件参数对比与交互式 Roofline',
    page_sub: '横向对比 2–4 款主流加速卡的 HBM 带宽、机内/跨机互联、对数坐标 Roofline 拐点与有效 $/TFLOP 成本效率。',
    btn_png: '导出 1200×630 PNG', btn_share: '复制分享链接', btn_md: '复制 Markdown 对比表',
    pick_hint: '选择 2–4 款加速卡进入 Roofline 曲线与横向对比：',
    sec_workload: 'Roofline 负载配置', lbl_prec: '计算精度', lbl_quick_presets: '一键 Roofline 场景预设', lbl_ai_mode: '算术强度来源',
    lbl_ai: '算术强度 (I)', lbl_dec_batch: '解码 Batch 大小 (B)',
    roofline_note: '拐点 I* = 峰值算力 (TFLOPS) / HBM 带宽 (TB/s)。I < I* 为访存受限，I ≥ I* 为算力受限。',
    sec_chart: '交互式对数坐标 Roofline 图',
    sec_table: '11 款加速卡全量物理规格表（点击表头排序）',
    nl_title: 'AI Infra 工程深度笔记', nl_desc: 'Hopper/Blackwell 微架构、Roofline 建模与 Triton/CuTe 算子实战解析。',
    nl_btn: '订阅更新', course_title: 'HPC & AI Infra 系统课程',
    course_desc: '从硬件物理规范到打满 Tensor Core 的 CUDA / Triton / CUTLASS 实战（108 课）。',
    course_btn: '查看 Pro 课程 →', mcp_card_title: '11 款 GPU 硬件基线与公式速查',
    mcp_card_desc: '查阅 H100 / H200 / B200 / GB200 / MI300X / 昇腾 910B 实测参数表与白板公式速查。', copy_mcp: '打开硬件规范表 →',
    copied_url: '已复制分享链接', copied_md: '已复制 Markdown 对比表', copied_mcp: '已复制 MCP 配置',
    max_gpus_warn: '最多同时对比 4 款加速卡，请先取消一款', min_gpus_warn: '请至少保留 2 款加速卡进行对比',
  },
};

const $ = (id) => document.getElementById(id);
let lang = getInitialLang();
let selectedGpus = ['H100_SXM5_80GB', 'H200_SXM_141GB', 'B200_SXM_192GB', 'MI300X_192GB'];
let precision = 'bf16';
let sortKey = 'bf16_tflops';
let sortDir = -1;

const PREC_BYTES = { fp32: 4, bf16: 2, fp8: 1, fp4: 0.5 };

function hydrateFromUrl() {
  const q = new URLSearchParams(window.location.search);
  const gParam = q.get('gpus');
  if (gParam) {
    const valid = gParam.split(',').filter((id) => GPU_SPECS[id]).slice(0, 4);
    if (valid.length >= 2) selectedGpus = valid;
  }
  const p = q.get('prec');
  if (p && ['fp32', 'bf16', 'fp8', 'fp4'].includes(p)) precision = p;
  const aiMode = q.get('aimode');
  if (aiMode && ['direct', 'gemm', 'decode'].includes(aiMode)) $('aiModeSelect').value = aiMode;
  const ai = Number(q.get('ai'));
  if (Number.isFinite(ai) && ai >= 1 && ai <= 4096) {
    $('aiSlider').value = Math.log2(ai).toFixed(2);
  }
}

function getArithmeticIntensity() {
  const mode = $('aiModeSelect').value;
  const elemBytes = PREC_BYTES[precision] || 2;
  if (mode === 'gemm') {
    const M = Math.max(1, Number($('gemmM').value) || 256);
    const N = Math.max(1, Number($('gemmN').value) || 8192);
    const K = Math.max(1, Number($('gemmK').value) || 8192);
    const flops = 2 * M * N * K;
    const bytes = elemBytes * (M * K + K * N + M * N);
    const ai = flops / bytes;
    $('gemmFormulaOut').textContent = `2MNK / (${elemBytes}B × (MK+KN+MN)) = ${ai.toFixed(1)} FLOP/B`;
    return ai;
  }
  if (mode === 'decode') {
    const B = Math.max(1, Number($('decodeBatch').value) || 32);
    const ai = (2 * B) / elemBytes;
    $('decodeAiReadout').textContent = `${ai.toFixed(1)} FLOP/B`;
    $('decodeFormulaOut').textContent = `Linear decode ≈ 2×B / ${elemBytes}B = ${ai.toFixed(1)} FLOP/B`;
    return ai;
  }
  const ai = 2 ** Number($('aiSlider').value);
  $('aiReadout').textContent = `${ai >= 100 ? ai.toFixed(0) : ai.toFixed(1)} FLOP/B`;
  return ai;
}

function syncUrl(ai) {
  const q = new URLSearchParams();
  q.set('lang', lang);
  q.set('gpus', selectedGpus.join(','));
  q.set('prec', precision);
  q.set('aimode', $('aiModeSelect').value);
  q.set('ai', ai.toFixed(1));
  history.replaceState(null, '', `${window.location.pathname}?${q.toString()}`);
}

function renderPicker() {
  const wrap = $('gpuPicker');
  wrap.innerHTML = '';
  GPU_IDS.forEach((id) => {
    const idx = selectedGpus.indexOf(id);
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = `gpu-chip ${idx >= 0 ? 'selected' : ''}`;
    const dotColor = idx >= 0 ? CURVE_COLORS[idx] : 'var(--border-strong)';
    btn.innerHTML = `<span class="chip-dot" style="background:${dotColor}"></span><span>${GPU_SPECS[id].name.replace(/^NVIDIA |^AMD Instinct |^Huawei /, '')}</span>`;
    btn.addEventListener('click', () => toggleGpu(id));
    wrap.appendChild(btn);
  });
}

function toggleGpu(id) {
  const idx = selectedGpus.indexOf(id);
  if (idx >= 0) {
    if (selectedGpus.length <= 2) {
      showToast(I18N[lang].min_gpus_warn);
      return;
    }
    selectedGpus = selectedGpus.filter((g) => g !== id);
  } else {
    if (selectedGpus.length >= 4) {
      showToast(I18N[lang].max_gpus_warn);
      return;
    }
    selectedGpus = [...selectedGpus, id];
  }
  update();
}

function renderRooflineSvg(results, ai) {
  const W = 760;
  const H = 370;
  const pad = { top: 24, right: 28, bottom: 48, left: 66 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const minX = 1;
  const maxX = 4096;
  const minY = 1;
  const maxPeak = Math.max(1000, ...results.map((r) => r.peak_tflops || 0));
  const maxY = 10 ** Math.ceil(Math.log10(maxPeak * 1.4));

  const xScale = (v) => pad.left + ((Math.log10(Math.max(minX, Math.min(maxX, v))) - Math.log10(minX)) / (Math.log10(maxX) - Math.log10(minX))) * plotW;
  const yScale = (v) => pad.top + plotH - ((Math.log10(Math.max(minY, Math.min(maxY, v))) - Math.log10(minY)) / (Math.log10(maxY) - Math.log10(minY))) * plotH;

  const xTicks = [1, 4, 16, 64, 256, 1024, 4096];
  const yTicks = [];
  for (let p = 0; 10 ** p <= maxY; p++) yTicks.push(10 ** p);

  const gridLines = [
    ...xTicks.map((t) => {
      const x = xScale(t);
      return `<line x1="${x}" y1="${pad.top}" x2="${x}" y2="${pad.top + plotH}" stroke="var(--border)" stroke-dasharray="3 3" />
        <text x="${x}" y="${pad.top + plotH + 18}" text-anchor="middle" fill="var(--ink-muted)" font-size="11" font-family="var(--font-mono)">${t}</text>`;
    }),
    ...yTicks.map((t) => {
      const y = yScale(t);
      return `<line x1="${pad.left}" y1="${y}" x2="${pad.left + plotW}" y2="${y}" stroke="var(--border)" stroke-dasharray="3 3" />
        <text x="${pad.left - 8}" y="${y + 4}" text-anchor="end" fill="var(--ink-muted)" font-size="11" font-family="var(--font-mono)">${t}</text>`;
    }),
  ].join('');

  const aiX = xScale(ai);

  // Pre-compute non-overlapping vertical positions for peak labels (e.g. H100 + H200 both 989 TF)
  const labelEntries = results
    .map((r, i) => (r.supported ? { i, ridgeY: yScale(r.peak_tflops), labelY: yScale(r.peak_tflops) - 6 } : null))
    .filter(Boolean)
    .sort((a, b) => a.labelY - b.labelY || a.i - b.i);
  const MIN_LABEL_GAP = 17;
  const minLabelY = pad.top + 12;
  const maxLabelY = pad.top + plotH - 6;
  for (let k = 0; k < labelEntries.length; k++) {
    if (k === 0) {
      labelEntries[k].labelY = Math.max(minLabelY, labelEntries[k].labelY);
    } else if (labelEntries[k].labelY < labelEntries[k - 1].labelY + MIN_LABEL_GAP) {
      labelEntries[k].labelY = labelEntries[k - 1].labelY + MIN_LABEL_GAP;
    }
  }
  for (let k = labelEntries.length - 1; k >= 0; k--) {
    if (k === labelEntries.length - 1) {
      labelEntries[k].labelY = Math.min(maxLabelY, labelEntries[k].labelY);
    } else if (labelEntries[k].labelY > labelEntries[k + 1].labelY - MIN_LABEL_GAP) {
      labelEntries[k].labelY = labelEntries[k + 1].labelY - MIN_LABEL_GAP;
    }
  }
  const labelYByIdx = new Map(labelEntries.map((e) => [e.i, e.labelY]));

  const curves = results
    .map((r, i) => {
      if (!r.supported) return '';
      const color = CURVE_COLORS[i];
      const yAtMinX = Math.min(r.peak_tflops, minX * r.hbm_bw_tb_s);
      const pts = [];
      if (yAtMinX < minY) {
        const xStart = minY / r.hbm_bw_tb_s;
        pts.push(`${xScale(xStart)},${yScale(minY)}`);
      } else {
        pts.push(`${xScale(minX)},${yScale(yAtMinX)}`);
      }
      pts.push(`${xScale(r.ridge_point)},${yScale(r.peak_tflops)}`);
      pts.push(`${xScale(maxX)},${yScale(r.peak_tflops)}`);

      const ridgeX = xScale(r.ridge_point);
      const ridgeY = yScale(r.peak_tflops);
      const opY = yScale(Math.max(minY, r.attainable_tflops));
      const labelY = labelYByIdx.get(i) ?? (ridgeY - 6);
      const shortName = r.gpu_name.replace(/^NVIDIA |^AMD Instinct |^Huawei /, '');

      return `
        <polyline points="${pts.join(' ')}" fill="none" stroke="${color}" stroke-width="2.5" stroke-linejoin="round" />
        <circle cx="${ridgeX}" cy="${ridgeY}" r="4" fill="var(--surface)" stroke="${color}" stroke-width="2">
          <title>${shortName} Ridge I* = ${r.ridge_point.toFixed(1)} FLOP/B (${r.peak_tflops} TFLOPS)</title>
        </circle>
        <circle cx="${aiX}" cy="${opY}" r="5.5" fill="${color}" stroke="var(--surface)" stroke-width="1.8">
          <title>${shortName}: ${r.attainable_tflops.toFixed(1)} TFLOPS (${r.bound_status})</title>
        </circle>
        <text x="${pad.left + plotW - 4}" y="${labelY.toFixed(1)}" text-anchor="end" fill="${color}" stroke="var(--surface)" stroke-width="4" paint-order="stroke" stroke-linejoin="round" font-size="11" font-weight="700" font-family="var(--font-mono)">${shortName} (${r.peak_tflops} TF)</text>
      `;
    })
    .join('');

  const svg = `
    <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="GPU Roofline Chart">
      ${gridLines}
      <line x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${pad.top + plotH}" stroke="var(--border-strong)" />
      <line x1="${pad.left}" y1="${pad.top + plotH}" x2="${pad.left + plotW}" y2="${pad.top + plotH}" stroke="var(--border-strong)" />
      <line x1="${aiX}" y1="${pad.top}" x2="${aiX}" y2="${pad.top + plotH}" stroke="var(--ink)" stroke-width="1.4" stroke-dasharray="5 4" opacity="0.65" />
      <text x="${Math.min(pad.left + plotW - 40, Math.max(pad.left + 40, aiX))}" y="${pad.top - 7}" text-anchor="middle" fill="var(--ink)" font-size="11" font-weight="700" font-family="var(--font-mono)">I = ${ai >= 100 ? ai.toFixed(0) : ai.toFixed(1)}</text>
      ${curves}
      <text x="${pad.left + plotW / 2}" y="${H - 8}" text-anchor="middle" fill="var(--ink-secondary)" font-size="12" font-weight="600">Arithmetic Intensity (FLOPs / Byte, log scale)</text>
      <text x="16" y="${pad.top + plotH / 2}" text-anchor="middle" transform="rotate(-90 16 ${pad.top + plotH / 2})" fill="var(--ink-secondary)" font-size="12" font-weight="600">Attainable TFLOPS (log scale)</text>
    </svg>
  `;
  $('rooflineSvgWrap').innerHTML = svg;
}

function renderCompareCards(results) {
  $('compareCards').innerHTML = results
    .map((r, i) => {
      const g = GPU_SPECS[r.gpu_id];
      const badgeClass = !r.supported ? 'badge-danger' : r.bound_status === 'compute-bound' ? 'badge-ok' : 'badge-warn';
      const effCost = r.usd_per_effective_tflop_hr ? `$${(r.usd_per_effective_tflop_hr * 1000).toFixed(2)}` : '—';
      return `
        <article class="gpu-card" style="border-top-color:${CURVE_COLORS[i]}">
          <div class="gpu-card-head">
            <div>
              <h3>${g.name}</h3>
              <div class="gpu-card-meta">${g.vendor} · ${g.arch} · ${g.tdp_w}W · ~$${g.estimated_cloud_usd_hr.toFixed(2)}/hr</div>
            </div>
            <span class="badge ${badgeClass}">${r.bound_status}</span>
          </div>
          <div class="metric-row"><span>HBM Capacity / BW</span><span class="num">${g.hbm_gb} GB · ${g.hbm_bw_tb_s} TB/s</span></div>
          <div class="metric-row"><span>Peak (${precision.toUpperCase()})</span><span class="num">${r.supported ? `${r.peak_tflops} TFLOPS` : 'N/A'}</span></div>
          <div class="metric-row"><span>Ridge Point I*</span><span class="num">${r.supported ? `${r.ridge_point.toFixed(1)} FLOP/B` : '—'}</span></div>
          <div class="metric-row"><span>Attainable @ I</span><span class="num" style="color:${CURVE_COLORS[i]};font-weight:700;">${r.supported ? `${r.attainable_tflops.toFixed(1)} TF (${r.compute_utilization_pct.toFixed(0)}%)` : '—'}</span></div>
          <div class="metric-row"><span>Effective $/1000-TF·hr</span><span class="num">${effCost}</span></div>
          <div class="metric-row"><span>Intra-Node (Bi / Uni)</span><span class="num">${g.nvlink_or_intra_bw_gb_s.bidirectional} / ${g.nvlink_or_intra_bw_gb_s.unidirectional} GB/s</span></div>
          <div class="metric-row"><span>Inter-Node (Bi / Uni)</span><span class="num">${g.inter_node_bw_gb_s.bidirectional} / ${g.inter_node_bw_gb_s.unidirectional} GB/s</span></div>
        </article>
      `;
    })
    .join('');
}

function renderFullTable() {
  const rows = GPU_IDS.map((id) => {
    const g = GPU_SPECS[id];
    const rf = computeRoofline(id, precision, 1);
    return {
      id,
      name: g.name,
      arch: g.arch,
      hbm_gb: g.hbm_gb,
      hbm_bw_tb_s: g.hbm_bw_tb_s,
      bf16_tflops: g.bf16_tflops ?? -1,
      fp8_tflops: g.fp8_tflops ?? -1,
      fp4_tflops: g.fp4_tflops ?? -1,
      ridge: rf.supported ? rf.ridge_point : -1,
      intra_bi: g.nvlink_or_intra_bw_gb_s.bidirectional,
      intra_uni: g.nvlink_or_intra_bw_gb_s.unidirectional,
      inter_bi: g.inter_node_bw_gb_s.bidirectional,
      inter_uni: g.inter_node_bw_gb_s.unidirectional,
      tdp_w: g.tdp_w,
      usd_hr: g.estimated_cloud_usd_hr,
    };
  });

  rows.sort((a, b) => {
    const av = a[sortKey];
    const bv = b[sortKey];
    if (typeof av === 'string') return av.localeCompare(bv) * sortDir;
    return (av - bv) * sortDir;
  });

  const tbody = $('gpuTableBody');
  tbody.innerHTML = rows
    .map((r) => {
      const selected = selectedGpus.includes(r.id);
      return `<tr style="${selected ? 'background:var(--accent-soft);' : ''}">
        <td><strong>${r.name}</strong></td>
        <td>${r.arch}</td>
        <td class="num">${r.hbm_gb}</td>
        <td class="num">${r.hbm_bw_tb_s.toFixed(2)}</td>
        <td class="num">${r.bf16_tflops > 0 ? r.bf16_tflops : '—'}</td>
        <td class="num">${r.fp8_tflops > 0 ? r.fp8_tflops : '—'}</td>
        <td class="num">${r.fp4_tflops > 0 ? r.fp4_tflops : '—'}</td>
        <td class="num">${r.ridge > 0 ? r.ridge.toFixed(1) : '—'}</td>
        <td class="num">${r.intra_bi} / ${r.intra_uni}</td>
        <td class="num">${r.inter_bi} / ${r.inter_uni}</td>
        <td class="num">${r.tdp_w}</td>
        <td class="num">$${r.usd_hr.toFixed(2)}</td>
      </tr>`;
    })
    .join('');
}

function buildMarkdownTable(ai) {
  const header = [
    `## GPU Comparison (${precision.toUpperCase()} @ AI = ${ai.toFixed(1)} FLOPs/byte)`,
    ``,
    `| GPU | HBM (GB) | HBM BW (TB/s) | Peak ${precision.toUpperCase()} (TF) | Ridge I* | Attainable (TF) | Bound | Intra Bi/Uni (GB/s) | Est. $/hr |`,
    `|---|---:|---:|---:|---:|---:|---|---:|---:|`,
  ];
  const lines = selectedGpus.map((id) => {
    const g = GPU_SPECS[id];
    const r = computeRoofline(id, precision, ai);
    return `| ${g.name} | ${g.hbm_gb} | ${g.hbm_bw_tb_s} | ${r.supported ? r.peak_tflops : 'N/A'} | ${r.supported ? r.ridge_point.toFixed(1) : '—'} | ${r.supported ? r.attainable_tflops.toFixed(1) : '—'} | ${r.bound_status} | ${g.nvlink_or_intra_bw_gb_s.bidirectional}/${g.nvlink_or_intra_bw_gb_s.unidirectional} | $${g.estimated_cloud_usd_hr.toFixed(2)} |`;
  });
  return [...header, ...lines].join('\n');
}

function update() {
  const aiMode = $('aiModeSelect').value;
  $('directAiBox').classList.toggle('hidden', aiMode !== 'direct');
  $('gemmAiBox').classList.toggle('hidden', aiMode !== 'gemm');
  $('decodeAiBox').classList.toggle('hidden', aiMode !== 'decode');

  document.querySelectorAll('.prec-btn').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.prec === precision);
  });

  const ai = getArithmeticIntensity();
  const results = selectedGpus.map((id) => computeRoofline(id, precision, ai));

  $('chartSummaryBadge').textContent = `${precision.toUpperCase()} · I = ${ai >= 100 ? ai.toFixed(0) : ai.toFixed(1)} FLOP/B`;
  renderPicker();
  renderRooflineSvg(results, ai);
  renderCompareCards(results);
  renderFullTable();
  syncUrl(ai);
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
hydrateFromUrl();

document.querySelectorAll('.prec-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    precision = btn.dataset.prec;
    update();
    window.HpcTelemetry?.track('calculator_run', { tool: 'gpu_compare', precision });
  });
});

['aiModeSelect', 'aiSlider', 'gemmM', 'gemmN', 'gemmK', 'decodeBatch'].forEach((id) => {
  $(id).addEventListener('input', update);
  $(id).addEventListener('change', update);
});

document.querySelectorAll('th.sortable').forEach((th) => {
  th.addEventListener('click', () => {
    const k = th.dataset.sort;
    if (sortKey === k) sortDir *= -1;
    else {
      sortKey = k;
      sortDir = k === 'name' || k === 'arch' ? 1 : -1;
    }
    renderFullTable();
  });
});

$('langToggle').addEventListener('click', () => {
  lang = lang === 'en' ? 'zh' : 'en';
  applyLang();
});
document.querySelectorAll('.roof-preset-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    const p = btn.dataset.preset;
    if (p === 'classic') {
      selectedGpus = ['H100_SXM5_80GB', 'B200_SXM_192GB', 'A100_SXM4_80GB', 'RTX_4090_24GB'];
      precision = 'bf16';
      $('aiModeSelect').value = 'direct';
      $('aiSlider').value = Math.log2(160).toFixed(2);
    } else if (p === 'decode') {
      $('aiModeSelect').value = 'direct';
      $('aiSlider').value = Math.log2(16).toFixed(2);
    } else if (p === 'ridge') {
      $('aiModeSelect').value = 'direct';
      $('aiSlider').value = Math.log2(295).toFixed(2);
    } else if (p === 'gemm') {
      $('aiModeSelect').value = 'direct';
      $('aiSlider').value = Math.log2(1024).toFixed(2);
    }
    update();
  });
});

$('exportPngBtn')?.addEventListener('click', () => {
  const ai = getArithmeticIntensity();
  const results = selectedGpus.map((id) => computeRoofline(id, precision, ai));
  downloadShareCardPng(
    {
      kicker: `GPU ROOFLINE COMPARISON · ${precision.toUpperCase()}`,
      title: lang === 'zh' ? `GPU Roofline 性能天际线 (I = ${ai.toFixed(0)} FLOP/B)` : `GPU Roofline Analysis (I = ${ai.toFixed(0)} FLOP/B)`,
      subtitle: results.map((r) => `${r.gpu.name.replace(/^NVIDIA\s+/, '')}: ${r.supported ? `${r.attainable_tflops.toFixed(0)} TF (${r.bound_status})` : 'N/A'}`).join(' · '),
      badge: `${precision.toUpperCase()} · I=${ai.toFixed(0)}`,
      metrics: results.slice(0, 4).map((r) => ({
        label: r.gpu.name.replace(/^NVIDIA\s+|^AMD\s+Instinct\s+/, '').slice(0, 18),
        value: r.supported ? `${r.attainable_tflops.toFixed(0)} TF` : 'N/A',
      })),
      footerUrl: 'https://learn.payai.win/tools/gpu-compare.html',
      lang,
    },
    `hpc-roofline-${precision}.png`,
  );
  showToast(lang === 'zh' ? '已下载 1200×630 Roofline 卡片 PNG' : 'Downloaded 1200×630 Roofline Card PNG');
});

$('copyUrlBtn').addEventListener('click', () => {
  copyText(window.location.href, I18N[lang].copied_url);
  window.HpcTelemetry?.track('report_copied', { tool: 'gpu_compare', format: 'url' });
});
$('copyMdBtn').addEventListener('click', () => {
  copyText(buildMarkdownTable(getArithmeticIntensity()), I18N[lang].copied_md);
  window.HpcTelemetry?.track('report_copied', { tool: 'gpu_compare', format: 'markdown' });
});

bindNewsletterForm($('newsletterForm'), $('newsletterStatus'), () => lang);
applyLang();
