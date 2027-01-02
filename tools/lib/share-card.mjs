/**
 * Zero-dependency 1200x630 High-DPI Knowledge Card PNG Generator.
 * Shared across standalone interactive tools and Quarto site pages.
 * Pure spec builder + HTML5 Canvas renderer (browser-only draw, Node-testable spec).
 */

export const CARD_WIDTH = 1200;
export const CARD_HEIGHT = 630;

export function buildShareCardSpec({
  kicker = 'HPC & AI INFRA ENGINEERING',
  title = 'First-Principles GPU Kernels & AI Infrastructure',
  subtitle = 'learn.payai.win',
  metrics = [],
  footerUrl = 'https://learn.payai.win/',
  badge = 'HOPPER / BLACKWELL',
  lang = 'en',
} = {}) {
  const safeMetrics = (Array.isArray(metrics) ? metrics : [])
    .slice(0, 4)
    .map((m) => ({
      label: String(m?.label ?? '').trim().slice(0, 32),
      value: String(m?.value ?? '').trim().slice(0, 28),
    }))
    .filter((m) => m.label || m.value);

  return {
    width: CARD_WIDTH,
    height: CARD_HEIGHT,
    kicker: String(kicker || '').trim().slice(0, 64),
    title: String(title || '').trim().slice(0, 96),
    subtitle: String(subtitle || '').trim().slice(0, 160),
    metrics: safeMetrics,
    footerUrl: String(footerUrl || 'https://learn.payai.win/').trim().slice(0, 96),
    badge: String(badge || 'LEARN.PAYAI.WIN').trim().slice(0, 36),
    lang: lang === 'zh' ? 'zh' : 'en',
  };
}

function wrapLines(ctx, text, maxWidth, maxLines) {
  const str = String(text || '').trim();
  if (!str) return [];
  const lines = [];
  let current = '';
  const hasSpaces = /\s/.test(str);
  const tokens = hasSpaces ? str.split(/(\s+)/) : Array.from(str);

  for (const tok of tokens) {
    const candidate = current + tok;
    if (ctx.measureText(candidate).width <= maxWidth) {
      current = candidate;
    } else {
      if (current.trim()) {
        lines.push(current.trim());
        current = tok.trimStart();
      } else {
        // Fallback character split for very long unbroken words
        let chunk = '';
        for (const ch of Array.from(tok)) {
          if (ctx.measureText(chunk + ch).width > maxWidth && chunk) {
            lines.push(chunk);
            chunk = ch;
            if (lines.length >= maxLines) break;
          } else {
            chunk += ch;
          }
        }
        current = chunk;
      }
      if (lines.length >= maxLines) break;
    }
  }
  if (current.trim() && lines.length < maxLines) {
    lines.push(current.trim());
  }
  if (lines.length === maxLines && tokens.join('').length > lines.join('').length + 4) {
    const last = lines[maxLines - 1];
    lines[maxLines - 1] = last.slice(0, Math.max(1, last.length - 1)) + '…';
  }
  return lines;
}

function roundRect(ctx, x, y, w, h, r) {
  const rad = Math.max(0, Math.min(r, w / 2, h / 2));
  ctx.beginPath();
  ctx.moveTo(x + rad, y);
  ctx.arcTo(x + w, y, x + w, y + h, rad);
  ctx.arcTo(x + w, y + h, x, y + h, rad);
  ctx.arcTo(x, y + h, x, y, rad);
  ctx.arcTo(x, y, x + w, y, rad);
  ctx.closePath();
}

export function renderShareCardCanvas(rawSpec, targetCanvas) {
  const spec = buildShareCardSpec(rawSpec);
  const canvas = targetCanvas || document.createElement('canvas');
  canvas.width = spec.width;
  canvas.height = spec.height;
  const ctx = canvas.getContext('2d');
  if (!ctx) return canvas;

  const W = spec.width;
  const H = spec.height;
  const sans = '"Inter", "Plus Jakarta Sans", -apple-system, "PingFang SC", "Microsoft YaHei", sans-serif';
  const mono = '"JetBrains Mono", "SF Mono", ui-monospace, monospace';

  // 1. Deep Zinc-950 Canvas + Subtle Blueprint Engineering Grid
  ctx.fillStyle = '#09090b';
  ctx.fillRect(0, 0, W, H);

  ctx.strokeStyle = 'rgba(255, 255, 255, 0.045)';
  ctx.lineWidth = 1;
  for (let x = 0; x <= W; x += 40) {
    ctx.beginPath();
    ctx.moveTo(x + 0.5, 0);
    ctx.lineTo(x + 0.5, H);
    ctx.stroke();
  }
  for (let y = 0; y <= H; y += 40) {
    ctx.beginPath();
    ctx.moveTo(0, y + 0.5);
    ctx.lineTo(W, y + 0.5);
    ctx.stroke();
  }

  // Subtle Cobalt radial wash top-right (restrained, silicon-editorial)
  const rad = ctx.createRadialGradient(W * 0.88, H * 0.14, 20, W * 0.88, H * 0.14, 480);
  rad.addColorStop(0, 'rgba(59, 130, 246, 0.22)');
  rad.addColorStop(1, 'rgba(59, 130, 246, 0)');
  ctx.fillStyle = rad;
  ctx.fillRect(0, 0, W, H);

  // Outer Precision Frame
  roundRect(ctx, 28, 28, W - 56, H - 56, 18);
  ctx.fillStyle = 'rgba(17, 18, 21, 0.88)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.11)';
  ctx.lineWidth = 1.5;
  ctx.stroke();

  // Top Cobalt Hairline Bar (clipped cleanly to the 18px outer rounded frame)
  ctx.save();
  roundRect(ctx, 28, 28, W - 56, H - 56, 18);
  ctx.clip();
  ctx.fillStyle = '#3b82f6';
  ctx.fillRect(28, 28, W - 56, 4);
  ctx.restore();

  // Header Row: Kicker + Right Pill Badge
  ctx.font = `700 18px ${mono}`;
  ctx.fillStyle = '#60a5fa';
  ctx.fillText(spec.kicker.toUpperCase(), 68, 92);

  ctx.font = `600 16px ${mono}`;
  const badgeW = Math.min(340, ctx.measureText(spec.badge).width + 32);
  roundRect(ctx, W - 68 - badgeW, 68, badgeW, 34, 17);
  ctx.fillStyle = 'rgba(59, 130, 246, 0.16)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(59, 130, 246, 0.42)';
  ctx.lineWidth = 1;
  ctx.stroke();
  ctx.fillStyle = '#bfdbfe';
  ctx.fillText(spec.badge, W - 68 - badgeW + 16, 90);

  // Title (1-2 crisp display lines)
  ctx.font = `800 46px ${sans}`;
  ctx.fillStyle = '#fafafa';
  const titleLines = wrapLines(ctx, spec.title, W - 140, 2);
  let y = 166;
  for (const line of titleLines) {
    ctx.fillText(line, 68, y);
    y += 58;
  }

  // Subtitle (1-2 clean lines)
  if (spec.subtitle) {
    ctx.font = `400 23px ${sans}`;
    ctx.fillStyle = '#a1a1aa';
    const subLines = wrapLines(ctx, spec.subtitle, W - 140, 2);
    y += 8;
    for (const line of subLines) {
      ctx.fillText(line, 68, y);
      y += 34;
    }
  }

  // Metrics Grid (up to 4 telemetry cells)
  if (spec.metrics.length > 0) {
    const count = spec.metrics.length;
    const gap = 18;
    const totalW = W - 136;
    const cardW = (totalW - gap * (count - 1)) / count;
    const cardY = 368;
    const cardH = 128;

    spec.metrics.forEach((m, i) => {
      const cx = 68 + i * (cardW + gap);
      roundRect(ctx, cx, cardY, cardW, cardH, 12);
      ctx.fillStyle = '#18181b';
      ctx.fill();
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.1)';
      ctx.lineWidth = 1;
      ctx.stroke();

      ctx.font = `600 15px ${mono}`;
      ctx.fillStyle = '#a1a1aa';
      ctx.fillText(m.label.slice(0, 24), cx + 20, cardY + 38);

      ctx.font = `800 32px ${mono}`;
      ctx.fillStyle = i === 0 ? '#60a5fa' : '#fafafa';
      ctx.fillText(m.value.slice(0, 18), cx + 20, cardY + 92);
    });
  }

  // Footer Bar
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.09)';
  ctx.beginPath();
  ctx.moveTo(68, 534);
  ctx.lineTo(W - 68, 534);
  ctx.stroke();

  // Geometric Brand Mark
  roundRect(ctx, 68, 551, 30, 30, 7);
  ctx.fillStyle = '#18181b';
  ctx.fill();
  ctx.strokeStyle = '#3b82f6';
  ctx.lineWidth = 1.5;
  ctx.stroke();
  ctx.fillStyle = '#60a5fa';
  ctx.fillRect(76, 560, 14, 3);
  ctx.fillRect(76, 569, 9, 3);

  ctx.font = `700 20px ${sans}`;
  ctx.fillStyle = '#fafafa';
  ctx.fillText('HPC & AI Infra', 110, 573);

  ctx.font = `500 18px ${mono}`;
  ctx.fillStyle = '#a1a1aa';
  const urlW = ctx.measureText(spec.footerUrl).width;
  ctx.fillText(spec.footerUrl, W - 68 - urlW, 573);

  return canvas;
}

export function buildLabShareCardSpec(activeLab, {
  lang = 'en',
  lab1 = null,
  lab2 = null,
  lab3 = null,
  lab4 = null,
} = {}) {
  const isZh = lang === 'zh';
  const labKey = ['bank-conflict', 'flash-attention', 'pipeline-1f1b', 'paged-attention'].includes(activeLab)
    ? activeLab
    : 'bank-conflict';
  const footerUrl = `https://learn.payai.win/tools/labs.html#${labKey}`;

  if (labKey === 'flash-attention') {
    const sim2 = lab2?.sim || {};
    const mult = Number.isFinite(sim2.ioReductionMultiple) ? sim2.ioReductionMultiple : 1;
    const sramKB = Number.isFinite(sim2.sramKB) ? sim2.sramKB : 0;
    const activeTiles = sim2.activeTiles ?? 0;
    const totalTiles = sim2.Tc ?? 0;
    return buildShareCardSpec({
      kicker: 'GPU MICRO-LAB 02 · FLASHATTENTION',
      title: isZh ? 'FlashAttention Online Softmax 显存压缩' : 'FlashAttention Online Softmax SRAM Pipeline',
      subtitle: `N=${lab2?.seqLen ?? 4096}, d=${lab2?.headDim ?? 128}, Br=${lab2?.br ?? 64}, Bc=${lab2?.bc ?? 64}, causal=${Boolean(lab2?.causal)}`,
      badge: `${mult.toFixed(1)}x HBM IO SAVED`,
      metrics: [
        { label: 'SEQ LENGTH', value: `${lab2?.seqLen ?? 4096}` },
        { label: 'SRAM FOOTPRINT', value: `${sramKB.toFixed(1)} KB` },
        { label: 'HBM IO SAVED', value: `${mult.toFixed(1)}x` },
        { label: 'ACTIVE TILES', value: `${activeTiles}/${totalTiles}` },
      ],
      footerUrl,
      lang,
    });
  }

  if (labKey === 'pipeline-1f1b') {
    const sched = String(lab3?.schedule || '1f1b');
    return buildShareCardSpec({
      kicker: 'GPU MICRO-LAB 03 · PIPELINE PARALLELISM',
      title: isZh ? '流水线并行时空气泡仿真' : 'Pipeline Parallelism Spacetime Bubble Analysis',
      subtitle: `Schedule=${sched}, P=${lab3?.stages ?? 4}, M=${lab3?.microbatches ?? 8}`,
      badge: sched.toUpperCase(),
      metrics: [
        { label: 'STAGES (P)', value: `${lab3?.stages ?? 4}` },
        { label: 'MICROBATCHES', value: `${lab3?.microbatches ?? 8}` },
        { label: 'SIM BUBBLE', value: String(lab3?.simBubble || '—') },
        { label: 'PEAK ACT', value: String(lab3?.peakAct || '—') },
      ],
      footerUrl,
      lang,
    });
  }

  if (labKey === 'paged-attention') {
    return buildShareCardSpec({
      kicker: 'GPU MICRO-LAB 04 · PAGEDATTENTION',
      title: isZh ? 'PagedAttention 与 Radix 前缀共享' : 'PagedAttention & Radix KV Cache Allocation',
      subtitle: isZh
        ? '16-Token 非连续物理块表对比传统静态连续预分配'
        : 'Non-contiguous 16-token KV block table vs static contiguous allocation',
      badge: 'VLLM / SGLANG',
      metrics: [
        { label: 'ACTIVE BATCH', value: String(lab4?.activeBatch || '—') },
        { label: 'WASTE RATIO', value: String(lab4?.wasteRatio || '—') },
        { label: 'RADIX SAVED', value: String(lab4?.radixSaved || '—') },
        { label: 'CAPACITY GAIN', value: String(lab4?.capacityGain || '—') },
      ],
      footerUrl,
      lang,
    });
  }

  const sim1 = lab1?.sim || { maxConflictWay: 1, effectiveBandwidthPct: 100, isConflictFree: true };
  const coal1 = lab1?.coal || { sectorsTouched: 4, effectiveBusUtilizationPct: 100 };
  return buildShareCardSpec({
    kicker: 'GPU MICRO-LAB 01 · SMEM & COALESCING',
    title: isZh ? '32-Bank 冲突与 Warp 合并访问实测' : '32-Bank Conflict & Warp Coalescing Snapshot',
    subtitle: `stride=${lab1?.stride ?? 1}, elem=${lab1?.elementBytes ?? 4}B, layout=${lab1?.layout ?? 'naive'}`,
    badge: sim1.isConflictFree ? 'CONFLICT-FREE' : `${sim1.maxConflictWay}-WAY CONFLICT`,
    metrics: [
      { label: 'CONFLICT DEGREE', value: `${sim1.maxConflictWay}-way` },
      { label: 'SMEM EFF BW', value: `${Number(sim1.effectiveBandwidthPct).toFixed(1)}%` },
      { label: 'HBM SECTORS', value: `${coal1.sectorsTouched} x 32B` },
      { label: 'BUS UTILIZATION', value: `${coal1.effectiveBusUtilizationPct}%` },
    ],
    footerUrl,
    lang,
  });
}

export function downloadShareCardPng(spec, filename = 'hpc-ai-infra-card.png') {
  const canvas = renderShareCardCanvas(spec);
  const url = canvas.toDataURL('image/png');
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  return url;
}
