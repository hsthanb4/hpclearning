/**
 * HPC & AI Infra Unified Learning, Telemetry, Diagnostic & Retention Engine
 * Zero external dependencies; light/dark synced; bilingual ZH/EN aware.
 *
 * Features:
 * 1. Reading progress hairline bar under 64px header on lesson/article pages
 * 2. Daily learning streak + lesson completion tracker + SM-2 due counter sync
 * 3. Live interactive Hero GPU Roofline preview (H100 / B200 / A100 / RTX 4090)
 * 4. 30-second HPC Skill Diagnostic & personalized clickable study roadmap
 * 5. Contextual Micro-Lab Bridge banner auto-injected on core lesson chapters
 * 6. 1200x630 High-DPI PNG Knowledge Card share modal (pure HTML5 Canvas)
 * 7. Keyboard shortcuts (/, D, J, K, M, S, L, ?) + command cheat-sheet modal
 */
(function () {
  'use strict';

  const COMPLETED_KEY = 'hpc_completed_lessons_v1';
  const STREAK_KEY = 'hpc_study_streak_v1';
  const LAST_VISITED_KEY = 'hpc_last_visited_v1';
  const DIAG_KEY = 'hpc_skill_diagnostic_v1';
  const DRILL_KEY = 'hpclearning_interview_drill_sm2_v1';
  const TOTAL_LESSONS = 108;

  const isEn = () => document.documentElement.lang === 'en' || location.pathname.startsWith('/en/');

  function siteRoot() {
    const meta = document.querySelector('meta[name="quarto:offset"]');
    return meta ? meta.getAttribute('content') || './' : './';
  }

  function pathKey(url) {
    try {
      const u = new URL(url, location.href);
      return u.pathname.replace(/\/index\.html$/, '/').replace(/\.html$/, '');
    } catch {
      return '';
    }
  }

  function isLessonPath(key) {
    return /\/lesson/i.test(key) || /\/en\/(cuda-|train-|triton-|ulysses-|inference-|rl-|diagnostics-|system-design-|cheatsheet|hardware-spec|interview-samples)/i.test(key);
  }

  function readJson(key, fallback) {
    try {
      const raw = localStorage.getItem(key);
      return raw ? JSON.parse(raw) : fallback;
    } catch {
      return fallback;
    }
  }

  function writeJson(key, val) {
    try {
      localStorage.setItem(key, JSON.stringify(val));
    } catch {}
  }

  function todayStr() {
    const d = new Date();
    const y = d.getFullYear();
    const m = String(d.getMonth() + 1).padStart(2, '0');
    const day = String(d.getDate()).padStart(2, '0');
    return `${y}-${m}-${day}`;
  }

  function daysBetween(a, b) {
    const ta = Date.parse(a + 'T00:00:00Z');
    const tb = Date.parse(b + 'T00:00:00Z');
    if (!Number.isFinite(ta) || !Number.isFinite(tb)) return 999;
    return Math.round((tb - ta) / 86400000);
  }

  function recordStudyActivity() {
    const today = todayStr();
    const state = readJson(STREAK_KEY, { days: [], current: 0, best: 0, last: '' });
    const days = Array.isArray(state.days) ? state.days : [];
    if (!days.includes(today)) {
      days.push(today);
      if (days.length > 90) days.splice(0, days.length - 90);
      const diff = state.last ? daysBetween(state.last, today) : 0;
      const current = diff === 1 ? (state.current || 0) + 1 : diff === 0 ? Math.max(1, state.current || 1) : 1;
      const best = Math.max(state.best || 0, current);
      writeJson(STREAK_KEY, { days, current, best, last: today });
    }
  }

  function getStreakInfo() {
    const today = todayStr();
    const state = readJson(STREAK_KEY, { days: [], current: 0, best: 0, last: '' });
    if (!state.last) return { current: 0, best: 0 };
    const diff = daysBetween(state.last, today);
    const current = diff <= 1 ? state.current || 1 : 0;
    return { current, best: Math.max(state.best || 0, current) };
  }

  function getSm2DueCount() {
    const sm2 = readJson(DRILL_KEY, {});
    const now = Date.now();
    const keys = Object.keys(sm2);
    if (keys.length === 0) return 24;
    let due = 0;
    for (const k of keys) {
      const card = sm2[k];
      if (!card || !card.dueAt || Date.parse(card.dueAt) <= now) due++;
    }
    return Math.max(due, Math.max(0, 24 - keys.length));
  }

  function getCompletedSet() {
    const arr = readJson(COMPLETED_KEY, []);
    return new Set(Array.isArray(arr) ? arr.filter((k) => isLessonPath(k)) : []);
  }

  function saveCompletedSet(set) {
    writeJson(COMPLETED_KEY, Array.from(set));
  }

  // ==========================================================================
  // 1. Reading Progress Hairline Bar
  // ==========================================================================
  function initReadingProgress() {
    if (!isLessonPath(pathKey(location.href))) return;
    if (document.getElementById('hpc-read-progress')) return;
    const bar = document.createElement('div');
    bar.id = 'hpc-read-progress';
    bar.setAttribute('aria-hidden', 'true');
    bar.innerHTML = '<div id="hpc-read-progress-fill"></div>';
    document.body.appendChild(bar);
    const fill = document.getElementById('hpc-read-progress-fill');

    let ticking = false;
    const update = () => {
      ticking = false;
      const docH = document.documentElement.scrollHeight - window.innerHeight;
      const ratio = docH > 0 ? Math.min(1, Math.max(0, window.scrollY / docH)) : 0;
      fill.style.transform = `scaleX(${ratio.toFixed(4)})`;
    };
    window.addEventListener(
      'scroll',
      () => {
        if (!ticking) {
          ticking = true;
          requestAnimationFrame(update);
        }
      },
      { passive: true }
    );
    update();
  }

  // ==========================================================================
  // 2. Live Interactive Hero Roofline Telemetry Preview (H100/B200/A100/4090)
  //    Specs 1:1 synchronized with tools/lib/gpu-specs.mjs
  // ==========================================================================
  const HERO_GPUS = [
    { id: 'H100', label: 'H100', full: 'NVIDIA H100 SXM5', arch: 'Hopper', bf16: 989.5, bw: 3.35, hbm: '80 GB' },
    { id: 'B200', label: 'B200', full: 'NVIDIA B200 SXM', arch: 'Blackwell', bf16: 2250, bw: 8.0, hbm: '180 GB' },
    { id: 'A100', label: 'A100', full: 'NVIDIA A100 SXM4', arch: 'Ampere', bf16: 312, bw: 2.04, hbm: '80 GB' },
    { id: 'RTX4090', label: 'RTX 4090', full: 'RTX 4090 (FP32-acc)', arch: 'Ada', bf16: 165.2, bw: 1.01, hbm: '24 GB' },
  ];

  function initHeroRoofline() {
    const mount = document.getElementById('hpc-hero-lab');
    if (!mount) return;
    const en = isEn();
    let activeIdx = 0;
    let ai = 128;

    const tabBtns = mount.querySelectorAll('.hpc-gpu-tab');
    const slider = mount.querySelector('#hpc-hero-ai-slider');
    const aiReadout = mount.querySelector('#hpc-hero-ai-val');
    const svgWrap = mount.querySelector('#hpc-hero-svg');
    const mPeak = mount.querySelector('#hpc-m-peak');
    const mBw = mount.querySelector('#hpc-m-bw');
    const mRidge = mount.querySelector('#hpc-m-ridge');
    const mStatus = mount.querySelector('#hpc-hero-regime');

    function renderSvg() {
      const g = HERO_GPUS[activeIdx];
      const ridge = g.bf16 / g.bw;
      const attained = Math.min(g.bf16, g.bw * ai);
      const isCompute = ai >= ridge;
      const pctPeak = Math.min(100, Math.round((attained / g.bf16) * 100));

      if (mPeak) mPeak.textContent = `${Math.round(g.bf16)} TF`;
      if (mBw) mBw.textContent = `${g.bw.toFixed(2)} TB/s`;
      if (mRidge) mRidge.textContent = `${Math.round(ridge)} F/B`;
      if (aiReadout) aiReadout.textContent = `I = ${Math.round(ai)} F/B`;
      if (mStatus) {
        mStatus.textContent = isCompute
          ? en
            ? `COMPUTE · ${Math.round(attained)} TF`
            : `算力受限 · ${Math.round(attained)} TF`
          : en
            ? `MEM-BOUND · ${Math.round(attained)} TF`
            : `访存受限 · ${Math.round(attained)} TF`;
        mStatus.style.color = isCompute ? 'var(--status-ok)' : 'var(--primary-accent)';
      }

      // Log2 coordinates: x in [1, 2048] (0..11), y in [1, 4096] (0..12)
      const W = 400;
      const H = 148;
      const padL = 34;
      const padR = 14;
      const padT = 14;
      const padB = 22;
      const plotW = W - padL - padR;
      const plotH = H - padT - padB;
      const mapX = (v) => padL + (Math.log2(Math.max(1, Math.min(2048, v))) / 11) * plotW;
      const mapY = (v) => padT + plotH - (Math.log2(Math.max(1, Math.min(4096, v))) / 12) * plotH;

      const x0 = mapX(1);
      const y0 = mapY(Math.min(g.bf16, g.bw * 1));
      const xr = mapX(ridge);
      const yr = mapY(g.bf16);
      const x1 = mapX(2048);
      const px = mapX(ai);
      const py = mapY(attained);

      const gridLines = [1, 16, 256, 2048]
        .map((v) => {
          const x = mapX(v).toFixed(1);
          return `<line x1="${x}" y1="${padT}" x2="${x}" y2="${padT + plotH}" stroke="var(--border-light)" stroke-dasharray="2 3" />
                  <text x="${x}" y="${H - 5}" text-anchor="middle" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="9">${v}</text>`;
        })
        .join('');

      const yTicks = [10, 100, 1000]
        .map((v) => {
          const y = mapY(v).toFixed(1);
          return `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="var(--border-light)" stroke-dasharray="2 3" />
                  <text x="${padL - 5}" y="${Number(y) + 3}" text-anchor="end" fill="var(--text-muted)" font-family="var(--font-mono)" font-size="9">${v}</text>`;
        })
        .join('');

      // Ghost comparison lines for non-active GPUs
      const ghostCurves = HERO_GPUS.map((og, idx) => {
        if (idx === activeIdx) return '';
        const oridge = og.bf16 / og.bw;
        return `<polyline fill="none" stroke="var(--border-strong)" stroke-width="1" stroke-dasharray="3 3" opacity="0.65" points="${mapX(1).toFixed(1)},${mapY(Math.min(og.bf16, og.bw)).toFixed(1)} ${mapX(oridge).toFixed(1)},${mapY(og.bf16).toFixed(1)} ${x1.toFixed(1)},${mapY(og.bf16).toFixed(1)}" />`;
      }).join('');

      const areaPath = `M ${x0.toFixed(1)},${(padT + plotH).toFixed(1)} L ${x0.toFixed(1)},${y0.toFixed(1)} L ${xr.toFixed(1)},${yr.toFixed(1)} L ${x1.toFixed(1)},${yr.toFixed(1)} L ${x1.toFixed(1)},${(padT + plotH).toFixed(1)} Z`;

      // Position I* ridge label cleanly without colliding with the curve or ridge dot (e.g. B200 near top edge)
      const nearTop = yr < padT + 26;
      const lblX = nearTop ? Math.min(W - padR - 44, xr + 10) : Math.min(W - 96, Math.max(padL + 4, xr - 28));
      const lblY = nearTop ? yr + 16 : Math.max(padT + 10, yr - 8);

      if (svgWrap) {
        svgWrap.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${g.full} BF16 Roofline">
          ${gridLines}
          ${yTicks}
          ${ghostCurves}
          <path d="${areaPath}" fill="var(--primary-soft)" />
          <polyline fill="none" stroke="var(--primary-accent)" stroke-width="2.4" stroke-linejoin="round" points="${x0.toFixed(1)},${y0.toFixed(1)} ${xr.toFixed(1)},${yr.toFixed(1)} ${x1.toFixed(1)},${yr.toFixed(1)}" />
          <line x1="${xr.toFixed(1)}" y1="${yr.toFixed(1)}" x2="${xr.toFixed(1)}" y2="${(padT + plotH).toFixed(1)}" stroke="var(--text-muted)" stroke-width="1" stroke-dasharray="3 3" />
          <circle cx="${xr.toFixed(1)}" cy="${yr.toFixed(1)}" r="3.5" fill="var(--bg-surface)" stroke="var(--primary-accent)" stroke-width="2" />
          <line x1="${px.toFixed(1)}" y1="${padT}" x2="${px.toFixed(1)}" y2="${(padT + plotH).toFixed(1)}" stroke="var(--primary-accent)" stroke-width="1" opacity="0.55" />
          <circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="5" fill="${isCompute ? 'var(--status-ok)' : 'var(--primary-accent)'}" stroke="var(--bg-surface)" stroke-width="2" />
          <text x="${lblX.toFixed(1)}" y="${lblY.toFixed(1)}" fill="var(--text-strong)" stroke="var(--bg-surface)" stroke-width="3.5" paint-order="stroke" stroke-linejoin="round" font-family="var(--font-mono)" font-size="9.5" font-weight="700">I*=${Math.round(ridge)}</text>
        </svg>`;
      }
    }

    tabBtns.forEach((btn, idx) => {
      btn.addEventListener('click', () => {
        activeIdx = idx;
        tabBtns.forEach((b, i) => {
          b.classList.toggle('active', i === idx);
          b.setAttribute('aria-selected', i === idx ? 'true' : 'false');
        });
        renderSvg();
      });
    });

    if (slider) {
      slider.addEventListener('input', () => {
        ai = Math.pow(2, Number(slider.value));
        renderSvg();
      });
    }
    renderSvg();
  }

  // ==========================================================================
  // 3. 30-Second HPC Skill Diagnostic & Personalized Roadmap
  // ==========================================================================
  const DIAG_QUESTIONS = {
    zh: [
      {
        pillar: 'kernel',
        q: '1/5 · GPU 共享内存：一个 Warp（32 线程）以步长 32 读取 float smem[32][32] 的同一列时，会发生什么？',
        options: [
          { title: '发生轻微 2-way 冲突，可忽略不计', sub: '依赖 L1 缓存自动合并', score: 1 },
          { title: '32-way Bank Conflict，吞吐暴跌至 1/32', sub: '需通过 +1 Padding 或 XOR Swizzle 消除', score: 3 },
          { title: '完全无冲突，广播机制 1 周期完成', sub: '所有线程共享同一地址', score: 0 },
          { title: '还不熟悉 Shared Memory Bank 映射', sub: '希望从第 1 课系统建立心智模型', score: 0 },
        ],
      },
      {
        pillar: 'train',
        q: '2/5 · 分布式训练：BF16 混合精度 + AdamW 训练 70B 模型，静态显存（权重+梯度+优化器）合计约多少字节/参数？',
        options: [
          { title: '6 Bytes / 参数（约 420 GB）', sub: '仅保存 BF16 权重与一阶动量', score: 1 },
          { title: '4 Bytes / 参数（约 280 GB）', sub: 'FP32 权重即可覆盖梯度与优化器', score: 0 },
          { title: '16 Bytes / 参数（约 1.12 TB）', sub: '2B 权重 + 2B 梯度 + 12B FP32 优化器状态', score: 3 },
          { title: '不确定，想通过显存计算器直观推导', sub: '需要建立完整的显存账本', score: 0 },
        ],
      },
      {
        pillar: 'inference',
        q: '3/5 · 推理优化：在 H100 上做 Batch=8、BF16 的 LLM Decode 阶段，主要瓶颈通常是？',
        options: [
          { title: 'Memory-Bound（受限于 3.35 TB/s HBM 带宽）', sub: '算术强度 I ≈ 8 远低于拐点 I* ≈ 295', score: 3 },
          { title: 'Compute-Bound（打满 989 TFLOPS Tensor Core）', sub: '受限于矩阵乘峰值算力', score: 0 },
          { title: 'CPU Host Dispatch 瓶颈', sub: '与 GPU 访存和算力均无关', score: 1 },
          { title: '对 Roofline 与 Decode 临界批大小还不清楚', sub: '想结合可视化工具掌握', score: 0 },
        ],
      },
      {
        pillar: 'diagnostics',
        q: '4/5 · 线上故障排查：训练集群步时间突然拉长、GPU 利用率周期性跌至 0%，第一步应优先看什么？',
        options: [
          { title: '直接增大 Tensor Parallel 切分度', sub: '先改并行配置再观察', score: 1 },
          { title: '仅用 nvidia-smi 看显存占用', sub: '显存没满说明无瓶颈', score: 0 },
          { title: '尚未实战过 Nsight Systems / Compute 剖析', sub: '希望掌握系统化诊断 SOP', score: 0 },
          { title: 'Nsight Systems Timeline + PyTorch Flight Recorder', sub: '先区分 Host/IO 气泡、慢节点还是 NCCL 集合通信阻塞', score: 3 },
        ],
      },
      {
        pillar: 'goal',
        q: '5/5 · 你未来 4 周的核心冲刺目标是？',
        options: [
          { title: '冲刺大厂 AI Infra / HPC Offer（L5–L6+ 面试）', sub: '手撕 CUDA/Triton + 5D 显存通信白板推导', goal: 'interview', score: 2 },
          { title: '手写高性能 CUDA / Triton / CuTe 算子', sub: '深入 FlashAttention、Tiled GEMM 与 DeepGEMM', goal: 'kernel', score: 2 },
          { title: '主导千卡分布式训练与 MoE / RL 后训练系统', sub: '攻克 FSDP2 / HSDP / Ulysses / GRPO 集群调优', goal: 'train', score: 2 },
          { title: '落地高并发低时延 vLLM / SGLang 推理引擎', sub: '掌握 PagedAttention、PD 分离与 KV 压缩', goal: 'inference', score: 2 },
        ],
      },
    ],
    en: [
      {
        pillar: 'kernel',
        q: '1/5 · GPU Shared Memory: What happens when a 32-thread warp reads column 0 of float smem[32][32] with stride 32?',
        options: [
          { title: 'Minor 2-way conflict absorbed by L1 cache', sub: 'Negligible performance penalty', score: 1 },
          { title: '32-way bank conflict (1/32 effective throughput)', sub: 'Resolved via +1 col padding or XOR swizzling', score: 3 },
          { title: 'Conflict-free broadcast in 1 cycle', sub: 'All lanes hit the same word address', score: 0 },
          { title: 'New to shared-memory bank mapping', sub: 'Want to learn interactively from first principles', score: 0 },
        ],
      },
      {
        pillar: 'train',
        q: '2/5 · Distributed Training: For BF16 mixed-precision + FP32 AdamW, how many static bytes/parameter are required?',
        options: [
          { title: '6 bytes / param (~420 GB for 70B)', sub: 'BF16 weights plus first-order momentum only', score: 1 },
          { title: '4 bytes / param (~280 GB for 70B)', sub: 'FP32 weights cover optimizer states', score: 0 },
          { title: '16 bytes / param (~1.12 TB for 70B)', sub: '2B weights + 2B grads + 12B FP32 master/m/v states', score: 3 },
          { title: 'Not sure yet — want exact ledger derivations', sub: 'Need structured memory accounting practice', score: 0 },
        ],
      },
      {
        pillar: 'inference',
        q: '3/5 · LLM Serving: During BF16 decode at batch size 8 on H100 SXM5, what is the primary bottleneck?',
        options: [
          { title: 'Memory-bandwidth-bound (3.35 TB/s HBM3)', sub: 'Arithmetic intensity I ≈ 8 sits far below ridge I* ≈ 295', score: 3 },
          { title: 'Compute-bound on 989 TFLOPS Tensor Cores', sub: 'Matrix math saturates peak FLOPS', score: 0 },
          { title: 'Host Python dispatch exclusively', sub: 'Independent of HBM bandwidth and FLOPS', score: 1 },
          { title: 'Still building intuition for Roofline ceilings', sub: 'Want interactive Roofline exploration', score: 0 },
        ],
      },
      {
        pillar: 'diagnostics',
        q: '4/5 · Production Profiling: Step times spike with periodic 0% GPU utilization gaps. What do you inspect first?',
        options: [
          { title: 'Increase Tensor Parallelism immediately', sub: 'Change parallelism blindly first', score: 1 },
          { title: 'Check nvidia-smi memory usage only', sub: 'Free HBM implies healthy throughput', score: 0 },
          { title: 'Need hands-on Nsight & NCCL triage SOPs', sub: 'Want systematic debugging playbooks', score: 0 },
          { title: 'Nsight Systems timeline + PyTorch Flight Recorder', sub: 'Separate host/dataloading stalls, stragglers, and NCCL hangs', score: 3 },
        ],
      },
      {
        pillar: 'goal',
        q: '5/5 · What is your primary focus for the next 4 weeks?',
        options: [
          { title: 'Crack Staff (L5–L6+) AI Infra Interviews', sub: 'Whiteboard derivations, SM-2 drill & 197 worked Q&As', goal: 'interview', score: 2 },
          { title: 'Write Saturating CUDA / Triton / CuTe Kernels', sub: 'FlashAttention, Tiled GEMM, XOR swizzle & DeepGEMM', goal: 'kernel', score: 2 },
          { title: 'Architect Multi-Node Training & RL Systems', sub: 'FSDP2, HSDP, Ulysses CP, MoE EP & GRPO', goal: 'train', score: 2 },
          { title: 'Optimize High-Throughput vLLM / SGLang Serving', sub: 'PagedAttention, PD disaggregation & MLA KV cache', goal: 'inference', score: 2 },
        ],
      },
    ],
  };

  function buildRoadmap(scores, goal, en, root) {
    const r = root || './';
    const tracks = {
      interview: en
        ? [
            { title: 'Formula Cheatsheet & Roofline Bounds', meta: '15 min', href: `${r}en/cheatsheet.html` },
            { title: 'Staff Interview Drill (SM-2 · 24 Cards)', meta: 'Daily Lab', href: `${r}tools/interview-drill.html?lang=en` },
            { title: '12 Worked Staff Interview Samples', meta: 'L4–L6 Rubric', href: `${r}en/interview-samples.html` },
            { title: 'System Design: 10k-GPU MoE & 100k RPM Inference', meta: 'Architecture', href: `${r}en/system-design-moe.html` },
          ]
        : [
            { title: '面试核心公式与推导速查表（一页纸）', meta: '15 分钟', href: `${r}cheatsheet/index.html` },
            { title: 'AI Infra 面试白板刷题（SM-2 闪卡）', meta: '每日特训', href: `${r}tools/interview-drill.html?lang=zh` },
            { title: '197 题大厂 AI Infra 高频真题题库', meta: '8 大模块', href: `${r}interview/index.html` },
            { title: '系统设计：万卡 MoE 与高并发低时延推理集群', meta: 'P7+ 架构', href: `${r}system_design/01_moe_pretrain_cluster.html` },
          ],
      kernel: en
        ? [
            { title: 'Interactive Lab: 32-Bank Conflict & XOR Swizzle', meta: 'Micro-Lab', href: `${r}tools/labs.html?lang=en#bank-conflict` },
            { title: 'CUDA: Online Softmax & Associative State', meta: 'Deep-Dive', href: `${r}en/cuda-online-softmax.html` },
            { title: 'Tiled GEMM, DeepGEMM & FlashAttention v1–v4', meta: 'Deep-Dive', href: `${r}en/cuda-flashattention-gemm.html` },
            { title: 'Triton vs CUTLASS / CuTe Layout Algebra', meta: 'Deep-Dive', href: `${r}en/triton-cutlass-kernels.html` },
          ]
        : [
            { title: '交互微实验：32-Bank 冲突热力图与 XOR Swizzle', meta: '微实验室', href: `${r}tools/labs.html?lang=zh#bank-conflict` },
            { title: 'CUDA 第 7 课：Online Softmax 与 FlashAttention', meta: '核心算子', href: `${r}cuda/lesson07_online_softmax.html` },
            { title: 'CUDA 第 10 课：共享内存 Tiled GEMM 与算术强度', meta: '核心算子', href: `${r}cuda/lesson10_gemm_tiled.html` },
            { title: 'CUTLASS / CuTe 模板库与 Triton 算子主线', meta: '16 节实战', href: `${r}cutlass/index.html` },
          ],
      train: en
        ? [
            { title: 'LLM Memory & 5D Parallelism Calculator', meta: 'Interactive', href: `${r}tools/memory-calculator.html?lang=en` },
            { title: 'ZeRO-1/2/3 & PyTorch FSDP2 Byte Accounting', meta: 'Deep-Dive', href: `${r}en/train-zero-memory.html` },
            { title: 'Ulysses SP & HSDP 2D Mesh Communication', meta: 'Deep-Dive', href: `${r}en/ulysses-hsdp.html` },
            { title: 'Cluster Architect Workbench (Megatron / TorchTitan)', meta: 'Workbench', href: `${r}tools/workbench.html?lang=en` },
          ]
        : [
            { title: '大模型显存与 5D 并行精算器（含一键修复 OOM）', meta: '交互计算器', href: `${r}tools/memory-calculator.html?lang=zh` },
            { title: '训练系统第 5 课：ZeRO-1/2/3 显存与通信账本', meta: '核心基石', href: `${r}train/lesson05.html` },
            { title: '训练系统第 22 课：Ulysses 序列并行与 HSDP', meta: '前沿通信', href: `${r}train/lesson22_ulysses_hsdp_comm.html` },
            { title: '集群架构工作台：Megatron / TorchTitan 启动配方', meta: '生产工具', href: `${r}tools/workbench.html?lang=zh` },
          ],
      inference: en
        ? [
            { title: 'GPU Spec Comparator & Log-Log Roofline Explorer', meta: 'Interactive', href: `${r}tools/gpu-compare.html?lang=en` },
            { title: 'Interactive Lab: PagedAttention & Radix Prefix Sharing', meta: 'Micro-Lab', href: `${r}tools/labs.html?lang=en#paged-attention` },
            { title: 'vLLM V1, SGLang, KV Compression & PD Serving', meta: 'Deep-Dive', href: `${r}en/inference-vllm-sglang.html` },
            { title: 'System Design: 100k+ RPM Inference Fleet', meta: 'Architecture', href: `${r}en/system-design-inference.html` },
          ]
        : [
            { title: 'GPU 硬件规格与交互式 Roofline 拐点沙盒', meta: '交互沙盒', href: `${r}tools/gpu-compare.html?lang=zh` },
            { title: '交互微实验：PagedAttention 页表与 Radix 前缀复用', meta: '微实验室', href: `${r}tools/labs.html?lang=zh#paged-attention` },
            { title: '推理引擎源码拆解：vLLM V1 / SGLang 与 PD 分离', meta: '14 节实战', href: `${r}inference/index.html` },
            { title: '系统设计 Case 2：高并发低时延推理集群架构', meta: '系统设计', href: `${r}system_design/02_low_latency_inference_cluster.html` },
          ],
    };
    return tracks[goal] || tracks.interview;
  }

  function initSkillDiagnostic() {
    const mount = document.getElementById('hpc-skill-diagnostic');
    if (!mount) return;
    const en = isEn();
    const qs = en ? DIAG_QUESTIONS.en : DIAG_QUESTIONS.zh;
    const root = siteRoot();
    let step = 0;
    let answers = readJson(DIAG_KEY, null);

    function render() {
      if (answers && answers.done) {
        const s = answers.scores;
        const total = (s.kernel || 0) + (s.train || 0) + (s.inference || 0) + (s.diagnostics || 0);
        const level =
          total >= 10
            ? en
              ? 'CALIBRATION: L6 / STAFF ARCHITECT'
              : '评估定级：L6 / 资深系统架构师冲刺'
            : total >= 6
              ? en
                ? 'CALIBRATION: L5 / SENIOR INFRA BUILDER'
                : '评估定级：L5 / AI Infra 核心工程师进阶'
              : en
                ? 'CALIBRATION: L4 / FIRST-PRINCIPLES FOUNDATION'
                : '评估定级：L4 / 第一性原理体系筑基';

        const pct = (v) => Math.max(20, Math.round((v / 3) * 100));
        const pillars = en
          ? [
              { k: 'CUDA / SMEM', v: pct(s.kernel || 0) },
              { k: '5D Training', v: pct(s.train || 0) },
              { k: 'Roofline / KV', v: pct(s.inference || 0) },
              { k: 'Profiling', v: pct(s.diagnostics || 0) },
            ]
          : [
              { k: 'CUDA / 显存', v: pct(s.kernel || 0) },
              { k: '5D 分布式训练', v: pct(s.train || 0) },
              { k: '推理 / Roofline', v: pct(s.inference || 0) },
              { k: '剖析与排障', v: pct(s.diagnostics || 0) },
            ];

        const roadmap = buildRoadmap(s, answers.goal, en, root);
        mount.innerHTML = `
          <div class="hpc-diag-top">
            <div>
              <h3>${en ? 'Your Personalized AI Infra Study Plan' : '你的专属 HPC / AI Infra 冲刺路线'}</h3>
              <p>${en ? 'Generated from your 30-second diagnostic across GPU kernels, 5D memory, Roofline, and profiling.' : '基于 30 秒能力体检的 4 维硬件与系统诊断结果，直达最优先的实战课与微实验。'}</p>
            </div>
            <div style="display:flex;gap:0.5rem;flex-wrap:wrap;">
              <button type="button" class="en-mini-btn" id="hpc-diag-share">${en ? 'Share 1200×630 PNG Card' : '生成 1200×630 能力卡 PNG'}</button>
              <button type="button" class="en-mini-btn" id="hpc-diag-reset">${en ? 'Retake Diagnostic' : '重新体检'}</button>
            </div>
          </div>
          <div class="hpc-diag-result-grid">
            <div class="hpc-diag-summary">
              <div class="hpc-diag-level">${level}</div>
              <div style="font-size:0.86rem;color:var(--text-muted);line-height:1.55;">
                ${en ? `Diagnostic score: <strong style="color:var(--text-strong);font-family:var(--font-mono);">${total} / 12</strong>. Follow the prioritized track on the right and drill 5 SM-2 cards daily.` : `技术基线得分：<strong style="color:var(--text-strong);font-family:var(--font-mono);">${total} / 12</strong>。建议按右侧顺序逐项攻克，并每天配合 5 张 SM-2 闪卡巩固。`}
              </div>
              <div class="hpc-diag-bars">
                ${pillars
                  .map(
                    (p) => `
                  <div class="hpc-diag-bar-row">
                    <span>${p.k}</span>
                    <div class="hpc-diag-bar-track"><div class="hpc-diag-bar-fill" style="width:${p.v}%"></div></div>
                    <span style="font-family:var(--font-mono);text-align:right;color:var(--text-strong);">${p.v}%</span>
                  </div>`
                  )
                  .join('')}
              </div>
            </div>
            <div class="hpc-diag-path">
              ${roadmap
                .map(
                  (item, idx) => `
                <a class="hpc-diag-step-link" href="${item.href}">
                  <span><span style="font-family:var(--font-mono);color:var(--primary-accent);margin-right:0.45rem;">0${idx + 1}</span>${item.title}</span>
                  <span class="hpc-diag-step-meta">${item.meta} →</span>
                </a>`
                )
                .join('')}
            </div>
          </div>`;

        mount.querySelector('#hpc-diag-reset')?.addEventListener('click', () => {
          answers = null;
          step = 0;
          try {
            localStorage.removeItem(DIAG_KEY);
          } catch {}
          render();
        });
        mount.querySelector('#hpc-diag-share')?.addEventListener('click', () => {
          openShareModal({
            kicker: en ? '30-SECOND HPC SKILL DIAGNOSTIC' : '30 秒 HPC / AI INFRA 能力体检报告',
            title: level.replace(/^[^：:]+[：:]\s*/, ''),
            subtitle: en
              ? 'Custom GPU kernel, 5D parallelism & Roofline roadmap generated on learn.payai.win'
              : '基于 CUDA 共享内存、5D 显存账本、Roofline 与 Nsight 排障四维实测生成',
            badge: `SCORE ${total} / 12`,
            metrics: pillars.map((p) => ({ label: p.k, value: `${p.v}%` })),
            footerUrl: 'https://learn.payai.win/',
            lang: en ? 'en' : 'zh',
          });
        });
        return;
      }

      const cur = qs[step];
      mount.innerHTML = `
        <div class="hpc-diag-top">
          <div>
            <h3>${en ? '30-Second HPC & AI Infra Skill Diagnostic' : '30 秒 HPC / AI Infra 能力体检 · 定制学习路径'}</h3>
            <p>${en ? 'Answer 5 sharp engineering questions to get your L4–L6 calibration profile and prioritized study track.' : '回答 5 道硬核工程题，立即生成 L4–L6 能力雷达与专属实战课 + 微实验冲刺清单。'}</p>
          </div>
          <div class="hpc-diag-progress" aria-label="Diagnostic progress">
            ${qs.map((_, i) => `<span class="hpc-diag-dot ${i < step ? 'done' : i === step ? 'active' : ''}"></span>`).join('')}
          </div>
        </div>
        <div class="hpc-diag-q">${cur.q}</div>
        <div class="hpc-diag-options">
          ${cur.options
            .map(
              (opt, idx) => `
            <button type="button" class="hpc-diag-opt" data-opt="${idx}">
              <strong>${opt.title}</strong>
              <span style="font-size:0.8rem;color:var(--text-muted);">${opt.sub}</span>
            </button>`
            )
            .join('')}
        </div>`;

      mount.querySelectorAll('.hpc-diag-opt').forEach((btn) => {
        btn.addEventListener('click', () => {
          const opt = cur.options[Number(btn.getAttribute('data-opt'))];
          if (!answers) answers = { scores: {}, goal: 'interview', done: false };
          if (cur.pillar === 'goal') {
            answers.goal = opt.goal || 'interview';
            answers.done = true;
            writeJson(DIAG_KEY, answers);
            recordStudyActivity();
            updateResumeStrip();
          } else {
            answers.scores[cur.pillar] = opt.score;
            step += 1;
          }
          render();
        });
      });
    }

    render();
  }

  // ==========================================================================
  // 4. Homepage Resume & Streak Strip
  // ==========================================================================
  function updateResumeStrip() {
    const strip = document.getElementById('hpc-resume-strip');
    if (!strip) return;
    const en = isEn();
    const root = siteRoot();
    const completed = getCompletedSet();
    const streak = getStreakInfo();
    const due = getSm2DueCount();
    const last = readJson(LAST_VISITED_KEY, null);
    const done = Math.min(TOTAL_LESSONS, completed.size);

    const smartClip = (str, maxLen) => {
      const s = String(str || '').trim();
      if (s.length <= maxLen) return s;
      let cut = s.slice(0, maxLen);
      if (/[A-Za-z0-9]/.test(s[maxLen] || '')) {
        const lastSpace = cut.lastIndexOf(' ');
        if (lastSpace > Math.floor(maxLen * 0.45)) cut = cut.slice(0, lastSpace);
      }
      return cut.replace(/[\s,，、:：\-–—]+$/, '') + '…';
    };

    const continueHtml =
      last && last.href && last.title
        ? `<a class="en-mini-btn" href="${last.href}">${en ? 'Continue:' : '继续学习：'} ${smartClip(last.title, 24)} →</a>`
        : `<a class="en-mini-btn" href="${root}tools/interview-drill.html?lang=${en ? 'en' : 'zh'}">${en ? `Review ${due} SM-2 Cards` : `刷 ${due} 张 SM-2 闪卡`} →</a>`;

    strip.innerHTML = `
      <div class="hpc-resume-left">
        <span class="hpc-streak-pill">
          <svg width="13" height="13" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M8.5 1.8L3.5 9h4.2l-.6 5.2L12.5 7H8.3l.2-5.2z"/></svg>
          ${en ? `${streak.current}d Streak` : `连续学习 ${streak.current} 天`}
        </span>
        <span>${en ? `Curriculum Progress: <strong style="font-family:var(--font-mono);color:var(--text-strong);">${done} / ${TOTAL_LESSONS}</strong>` : `课程通关进度：<strong style="font-family:var(--font-mono);color:var(--text-strong);">${done} / ${TOTAL_LESSONS}</strong>`}</span>
        <span>${en ? `SM-2 Queue: <strong style="font-family:var(--font-mono);color:var(--text-strong);">${due} due</strong>` : `SM-2 待复习：<strong style="font-family:var(--font-mono);color:var(--text-strong);">${due} 题</strong>`}</span>
      </div>
      <div class="hpc-resume-actions">
        ${continueHtml}
        <button type="button" class="en-mini-btn" id="hpc-strip-share">${en ? 'Share Progress PNG' : '生成学习卡 PNG'}</button>
        <button type="button" class="en-mini-btn" id="hpc-strip-kbd" title="Keyboard shortcuts">?</button>
      </div>`;

    strip.querySelector('#hpc-strip-share')?.addEventListener('click', () => openCurrentPageShareCard());
    strip.querySelector('#hpc-strip-kbd')?.addEventListener('click', () => toggleKbdModal(true));
  }

  // ==========================================================================
  // 5. Contextual Interactive Micro-Lab Bridge (Auto-Injected on Core Lessons)
  //    Zero edits required to Content Editor's chapter .qmd files!
  // ==========================================================================
  function getMatchingLab(pathname, en) {
    const r = siteRoot();
    const lq = en ? 'en' : 'zh';
    if (/\/(cuda\/lesson07|cuda\/flash_attention|en\/cuda-online-softmax|en\/cuda-flashattention)/i.test(pathname)) {
      return {
        tag: en ? 'INTERACTIVE MICRO-LAB · FLASHATTENTION' : '配套交互微实验 · FLASHATTENTION',
        title: en ? 'Step Through Online Softmax (m, l) Rescaling & HBM IO' : '亲手步进演练 FlashAttention Online Softmax 与 HBM 访存压缩',
        desc: en ? 'Watch Q_i stay pinned in SRAM while K_j / V_j stream tile-by-tile without materializing N×N.' : '直观查看 Q 分块驻留片上 SRAM、K/V 流式加载与 (m, l) 在线重标定如何省掉 O(N²) 显存读写。',
        primary: { label: en ? 'Launch Online Softmax Lab →' : '启动 Online Softmax 微实验 →', href: `${r}tools/labs.html?lang=${lq}#flash-attention` },
        secondary: { label: en ? '32-Bank Conflict Lab' : '32-Bank 冲突热力图', href: `${r}tools/labs.html?lang=${lq}#bank-conflict` },
      };
    }
    if (/\/(cuda\/|cutlass\/|triton\/|en\/triton-cutlass)/i.test(pathname)) {
      return {
        tag: en ? 'INTERACTIVE MICRO-LAB · GPU MEMORY' : '配套交互微实验 · GPU 访存与共享内存',
        title: en ? 'Visualize 32-Bank Conflicts, Warp Coalescing & XOR Swizzle' : '可视化 32-Bank 共享内存冲突、全局显存合并访问与 XOR Swizzle',
        desc: en ? 'Change 1 line of indexing (+1 padding or XOR swizzle) and watch throughput jump up to 32×.' : '一键切换步长、+1 填充与 XOR 异或混淆，亲眼看懂为何差 1 行索引代码带宽差 10–32 倍。',
        primary: { label: en ? 'Launch Bank & Coalescing Lab →' : '启动 Bank 冲突与合并访问实验 →', href: `${r}tools/labs.html?lang=${lq}#bank-conflict` },
        secondary: { label: en ? 'Roofline Explorer' : 'GPU Roofline 沙盒', href: `${r}tools/gpu-compare.html?lang=${lq}` },
      };
    }
    if (/\/(train\/|en\/train-|en\/ulysses|en\/system-design-moe|system_design\/01_)/i.test(pathname)) {
      return {
        tag: en ? 'INTERACTIVE CALCULATOR · 5D PARALLELISM' : '配套交互沙盒 · 5D 并行与显存账本',
        title: en ? 'Verify Per-GPU Memory, ZeRO/FSDP2 Sharding & 1F1B Pipeline Bubbles' : '实时验证 5D 并行显存拆解、ZeRO/FSDP2 通信与 1F1B 流水线气泡',
        desc: en ? 'Drag model size, TP/PP/DP/CP/EP, and NVLink/IB bandwidth to catch OOMs and optimize cluster recipes.' : '拖动模型参数量、SeqLen、TP/PP/DP/CP/EP 与互联带宽，实时查看显存拆解、OOM 警报与零气泡甘特图。',
        primary: { label: en ? 'Open 5D Memory Calculator →' : '打开 5D 显存与通信计算器 →', href: `${r}tools/memory-calculator.html?lang=${lq}` },
        secondary: { label: en ? '1F1B / ZeroBubble Gantt' : '1F1B / ZeroBubble 甘特图', href: `${r}tools/labs.html?lang=${lq}#pipeline-1f1b` },
      };
    }
    if (/\/(inference\/|en\/inference-|en\/system-design-inference|system_design\/02_)/i.test(pathname)) {
      return {
        tag: en ? 'INTERACTIVE MICRO-LAB · SERVING & KV CACHE' : '配套交互微实验 · 推理引擎与 KV CACHE',
        title: en ? 'Simulate PagedAttention Block Tables, Radix Prefix Sharing & Roofline TTFT/TPOT' : '演练 PagedAttention 页表碎片、Radix 前缀复用与 Decode Roofline',
        desc: en ? 'Compare legacy static allocation vs paged blocks with ref-counts and check HBM-bound decode ceilings.' : '对比静态连续分配与分页块表的显存碎片率，并在 Roofline 图上观察 Decode 临界批大小。',
        primary: { label: en ? 'Launch PagedAttention Lab →' : '启动 PagedAttention 微实验 →', href: `${r}tools/labs.html?lang=${lq}#paged-attention` },
        secondary: { label: en ? 'GPU Roofline Explorer' : 'GPU Roofline 对比', href: `${r}tools/gpu-compare.html?lang=${lq}` },
      };
    }
    if (/\/(rl\/|en\/rl-)/i.test(pathname)) {
      return {
        tag: en ? 'INTERACTIVE SANDBOX · RL & GRPO SYSTEMS' : '配套交互沙盒 · RL 后训练与 GRPO 系统',
        title: en ? 'Size Actor/Ref/Critic HBM Budgets & Rollout Fleet Economics' : '实算 PPO vs GRPO 显存开销与 Rollout-Learner 集群配比',
        desc: en ? 'Compare PPO vs GRPO HBM footprints and size vLLM/SGLang rollout engines alongside FSDP2 learners.' : '对比 PPO 与 GRPO 的显存账本，并核算训推一体 / 异步 Rollout 集群的帕累托成本与启动配方。',
        primary: { label: en ? 'Open 5D Memory Calculator →' : '打开 5D 显存计算器 →', href: `${r}tools/memory-calculator.html?lang=${lq}` },
        secondary: { label: en ? 'Cluster Workbench' : '集群架构工作台', href: `${r}tools/workbench.html?lang=${lq}` },
      };
    }
    if (/\/(diagnostics\/|cheatsheet\/|en\/hardware-spec|en\/cheatsheet|en\/diagnostics-)/i.test(pathname)) {
      return {
        tag: en ? 'INTERACTIVE SANDBOX · ROOFLINE & BENCHMARKS' : '配套交互沙盒 · ROOFLINE 与硬件拐点',
        title: en ? 'Explore H100 / B200 / A100 / RTX 4090 Log-Log Roofline Curves' : '拖动算术强度，实时观察 H100 / B200 / A100 / RTX 4090 Roofline 拐点',
        desc: en ? 'Switch BF16/FP8/FP4 precisions or enter GEMM (M,N,K) shapes to diagnose memory-bound vs compute-bound kernels.' : '自由切换 BF16/FP8/FP4 与 GEMM/Decode 负载，一眼判定 Memory-Bound 与 Compute-Bound 临界点。',
        primary: { label: en ? 'Launch Roofline Sandbox →' : '启动 GPU Roofline 沙盒 →', href: `${r}tools/gpu-compare.html?lang=${lq}` },
        secondary: { label: en ? 'Cluster Workbench' : '集群架构工作台', href: `${r}tools/workbench.html?lang=${lq}` },
      };
    }
    return null;
  }

  function initContextualLabBridge() {
    const key = pathKey(location.href);
    if (!isLessonPath(key)) return;
    if (document.querySelector('.hpc-lab-bridge')) return;
    const match = getMatchingLab(location.pathname, isEn());
    if (!match) return;

    const main = document.querySelector('main.content');
    if (!main) return;
    const anchor = main.querySelector('header#title-block-header') || main.querySelector('h1');
    if (!anchor || !anchor.parentNode) return;

    const el = document.createElement('aside');
    el.className = 'hpc-lab-bridge';
    el.setAttribute('aria-label', match.tag);
    el.innerHTML = `
      <div style="min-width:0;flex:1 1 280px;">
        <div class="hpc-lab-bridge-tag">${match.tag}</div>
        <p class="hpc-lab-bridge-title">${match.title}</p>
        <p class="hpc-lab-bridge-desc">${match.desc}</p>
      </div>
      <div class="hpc-lab-bridge-actions">
        <a class="en-btn primary" style="height:36px;padding:0 0.9rem;font-size:0.83rem;" href="${match.primary.href}">${match.primary.label}</a>
        <a class="en-btn" style="height:36px;padding:0 0.85rem;font-size:0.83rem;" href="${match.secondary.href}">${match.secondary.label}</a>
      </div>`;
    anchor.insertAdjacentElement('afterend', el);
  }

  // ==========================================================================
  // 6. 1200x630 High-DPI PNG Knowledge Card Share Modal
  // ==========================================================================
  let shareBackdrop = null;
  let activeShareSpec = null;

  function drawCardOnCanvas(spec, canvas) {
    canvas.width = 1200;
    canvas.height = 630;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const W = 1200;
    const H = 630;
    const sans = '"Inter", "Plus Jakarta Sans", -apple-system, "PingFang SC", "Microsoft YaHei", sans-serif';
    const mono = '"JetBrains Mono", "SF Mono", ui-monospace, monospace';

    const roundRect = (x, y, w, h, r) => {
      const rad = Math.max(0, Math.min(r, w / 2, h / 2));
      ctx.beginPath();
      ctx.moveTo(x + rad, y);
      ctx.arcTo(x + w, y, x + w, y + h, rad);
      ctx.arcTo(x + w, y + h, x, y + h, rad);
      ctx.arcTo(x, y + h, x, y, rad);
      ctx.arcTo(x, y, x + w, y, rad);
      ctx.closePath();
    };

    const wrap = (text, maxW, maxLines) => {
      const str = String(text || '').trim();
      if (!str) return [];
      const lines = [];
      let cur = '';
      const tokens = /\s/.test(str) ? str.split(/(\s+)/) : Array.from(str);
      for (const tok of tokens) {
        if (ctx.measureText(cur + tok).width <= maxW) {
          cur += tok;
        } else {
          if (cur.trim()) {
            lines.push(cur.trim());
            cur = tok.trimStart();
          } else {
            let chunk = '';
            for (const ch of Array.from(tok)) {
              if (ctx.measureText(chunk + ch).width > maxW && chunk) {
                lines.push(chunk);
                chunk = ch;
                if (lines.length >= maxLines) break;
              } else chunk += ch;
            }
            cur = chunk;
          }
          if (lines.length >= maxLines) break;
        }
      }
      if (cur.trim() && lines.length < maxLines) lines.push(cur.trim());
      return lines;
    };

    ctx.fillStyle = '#09090b';
    ctx.fillRect(0, 0, W, H);

    ctx.strokeStyle = 'rgba(255, 255, 255, 0.045)';
    ctx.lineWidth = 1;
    for (let x = 0; x <= W; x += 40) {
      ctx.beginPath(); ctx.moveTo(x + 0.5, 0); ctx.lineTo(x + 0.5, H); ctx.stroke();
    }
    for (let y = 0; y <= H; y += 40) {
      ctx.beginPath(); ctx.moveTo(0, y + 0.5); ctx.lineTo(W, y + 0.5); ctx.stroke();
    }

    const rad = ctx.createRadialGradient(W * 0.88, H * 0.14, 20, W * 0.88, H * 0.14, 480);
    rad.addColorStop(0, 'rgba(59, 130, 246, 0.22)');
    rad.addColorStop(1, 'rgba(59, 130, 246, 0)');
    ctx.fillStyle = rad;
    ctx.fillRect(0, 0, W, H);

    roundRect(28, 28, W - 56, H - 56, 18);
    ctx.fillStyle = 'rgba(17, 18, 21, 0.9)';
    ctx.fill();
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.11)';
    ctx.lineWidth = 1.5;
    ctx.stroke();

    ctx.save();
    roundRect(28, 28, W - 56, H - 56, 18);
    ctx.clip();
    ctx.fillStyle = '#3b82f6';
    ctx.fillRect(28, 28, W - 56, 4);
    ctx.restore();

    ctx.font = `700 18px ${mono}`;
    ctx.fillStyle = '#60a5fa';
    ctx.fillText(String(spec.kicker || 'HPC & AI INFRA').toUpperCase().slice(0, 54), 68, 92);

    const badge = String(spec.badge || 'LEARN.PAYAI.WIN').slice(0, 32);
    ctx.font = `600 16px ${mono}`;
    const badgeW = Math.min(340, ctx.measureText(badge).width + 32);
    roundRect(W - 68 - badgeW, 68, badgeW, 34, 17);
    ctx.fillStyle = 'rgba(59, 130, 246, 0.16)';
    ctx.fill();
    ctx.strokeStyle = 'rgba(59, 130, 246, 0.42)';
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.fillStyle = '#bfdbfe';
    ctx.fillText(badge, W - 68 - badgeW + 16, 90);

    ctx.font = `800 44px ${sans}`;
    ctx.fillStyle = '#fafafa';
    let y = 166;
    for (const line of wrap(spec.title, W - 140, 2)) {
      ctx.fillText(line, 68, y);
      y += 56;
    }

    if (spec.subtitle) {
      ctx.font = `400 22px ${sans}`;
      ctx.fillStyle = '#a1a1aa';
      y += 8;
      for (const line of wrap(spec.subtitle, W - 140, 2)) {
        ctx.fillText(line, 68, y);
        y += 33;
      }
    }

    const metrics = Array.isArray(spec.metrics) ? spec.metrics.slice(0, 4) : [];
    if (metrics.length > 0) {
      const gap = 18;
      const cardW = (W - 136 - gap * (metrics.length - 1)) / metrics.length;
      metrics.forEach((m, i) => {
        const cx = 68 + i * (cardW + gap);
        roundRect(cx, 368, cardW, 128, 12);
        ctx.fillStyle = '#18181b';
        ctx.fill();
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.1)';
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.font = `600 15px ${mono}`;
        ctx.fillStyle = '#a1a1aa';
        ctx.fillText(String(m.label || '').slice(0, 22), cx + 20, 406);
        ctx.font = `800 30px ${mono}`;
        ctx.fillStyle = i === 0 ? '#60a5fa' : '#fafafa';
        ctx.fillText(String(m.value || '').slice(0, 18), cx + 20, 460);
      });
    }

    ctx.strokeStyle = 'rgba(255, 255, 255, 0.09)';
    ctx.beginPath(); ctx.moveTo(68, 534); ctx.lineTo(W - 68, 534); ctx.stroke();

    roundRect(68, 551, 30, 30, 7);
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

    const footerUrl = String(spec.footerUrl || 'https://learn.payai.win/').slice(0, 84);
    ctx.font = `500 18px ${mono}`;
    ctx.fillStyle = '#a1a1aa';
    ctx.fillText(footerUrl, W - 68 - ctx.measureText(footerUrl).width, 573);
  }

  function ensureShareModal() {
    if (shareBackdrop) return shareBackdrop;
    const en = isEn();
    const div = document.createElement('div');
    div.id = 'hpc-share-modal';
    div.className = 'hpc-exp-backdrop';
    div.setAttribute('role', 'dialog');
    div.setAttribute('aria-modal', 'true');
    div.setAttribute('aria-label', en ? 'Share 1200x630 Knowledge Card' : '生成 1200×630 知识分享卡');
    div.innerHTML = `
      <div class="hpc-exp-modal">
        <div class="hpc-exp-head">
          <h3>${en ? '1200×630 High-Res Knowledge Card (PNG)' : '1200×630 高清知识卡片（PNG 分享图）'}</h3>
          <button type="button" class="hpc-exp-close" aria-label="Close">&times;</button>
        </div>
        <canvas class="hpc-share-preview" id="hpc-share-canvas" width="1200" height="630"></canvas>
        <div style="display:flex;flex-wrap:wrap;gap:0.6rem;justify-content:flex-end;">
          <button type="button" class="en-btn" id="hpc-share-copy-link">${en ? 'Copy Page Link' : '复制页面链接'}</button>
          <button type="button" class="en-btn primary" id="hpc-share-download">${en ? 'Download 1200×630 PNG' : '下载 1200×630 PNG'}</button>
        </div>
      </div>`;
    document.body.appendChild(div);
    shareBackdrop = div;

    div.querySelector('.hpc-exp-close').addEventListener('click', () => div.classList.remove('open'));
    div.addEventListener('click', (ev) => {
      if (ev.target === div) div.classList.remove('open');
    });
    div.querySelector('#hpc-share-download').addEventListener('click', () => {
      const canvas = div.querySelector('#hpc-share-canvas');
      if (!canvas) return;
      const a = document.createElement('a');
      a.href = canvas.toDataURL('image/png');
      a.download = 'hpclearning-knowledge-card.png';
      document.body.appendChild(a);
      a.click();
      a.remove();
    });
    div.querySelector('#hpc-share-copy-link').addEventListener('click', (ev) => {
      const btn = ev.currentTarget;
      const url = (activeShareSpec && activeShareSpec.footerUrl) || location.href;
      navigator.clipboard?.writeText(url).catch(() => {});
      const prev = btn.textContent;
      btn.textContent = en ? 'Copied!' : '已复制链接';
      setTimeout(() => { btn.textContent = prev; }, 1800);
    });
    return div;
  }

  function openShareModal(spec) {
    activeShareSpec = spec;
    const modal = ensureShareModal();
    const canvas = modal.querySelector('#hpc-share-canvas');
    drawCardOnCanvas(spec, canvas);
    modal.classList.add('open');
  }

  function openCurrentPageShareCard() {
    const en = isEn();
    const completed = getCompletedSet();
    const streak = getStreakInfo();
    const due = getSm2DueCount();
    const h1 = document.querySelector('main.content h1')?.textContent?.trim() || document.title.split('–')[0].trim();
    let sub =
      document.querySelector('meta[name="description"]')?.content?.trim() ||
      (en
        ? 'First-principles GPU kernels, 5D distributed training, and Staff AI Infra systems.'
        : '从第一性原理掌握 GPU 算子、5D 分布式训练与推理引擎源码。');
    if (h1 && sub.startsWith(h1)) {
      sub = sub.slice(h1.length).replace(/^[\s：:｜|\-–—]+/, '').trim() || sub;
    }
    openShareModal({
      kicker: en ? 'HPC & AI INFRA KNOWLEDGE CARD' : 'HPC & AI INFRA 工程知识卡',
      title: h1,
      subtitle: sub,
      badge: en ? `STREAK ${streak.current}D` : `连续打卡 ${streak.current} 天`,
      metrics: [
        { label: en ? 'LESSONS DONE' : '已通关课程', value: `${Math.min(TOTAL_LESSONS, completed.size)} / ${TOTAL_LESSONS}` },
        { label: en ? 'STUDY STREAK' : '连续学习', value: `${streak.current} ${en ? 'days' : '天'}` },
        { label: en ? 'SM-2 QUEUE' : 'SM-2 闪卡', value: `${due} ${en ? 'due' : '待复习'}` },
        { label: en ? 'HARDWARE BASE' : '硬件基线', value: 'H100 / B200' },
      ],
      footerUrl: `https://learn.payai.win${location.pathname}`,
      lang: en ? 'en' : 'zh',
    });
  }

  // ==========================================================================
  // 7. Keyboard Shortcuts & Cheat-Sheet Modal
  // ==========================================================================
  let kbdBackdrop = null;

  function ensureKbdModal() {
    if (kbdBackdrop) return kbdBackdrop;
    const en = isEn();
    const items = en
      ? [
          ['/', 'Focus site search'],
          ['D', 'Toggle Dark / Light theme'],
          ['J / K', 'Next / Previous lesson'],
          ['M', 'Toggle lesson complete'],
          ['S', 'Generate 1200×630 Share PNG'],
          ['L', 'Open Interactive Micro-Labs'],
          ['G H', 'Go to Home'],
          ['?', 'Show / hide shortcuts'],
        ]
      : [
          ['/', '聚焦全站搜索'],
          ['D', '切换亮色 / 暗色主题'],
          ['J / K', '下一课 / 上一课'],
          ['M', '标记本课已完成'],
          ['S', '生成 1200×630 知识卡片 PNG'],
          ['L', '打开 GPU 交互微实验室'],
          ['G H', '返回首页'],
          ['?', '打开 / 关闭快捷键面板'],
        ];

    const div = document.createElement('div');
    div.id = 'hpc-kbd-modal';
    div.className = 'hpc-exp-backdrop';
    div.setAttribute('role', 'dialog');
    div.setAttribute('aria-modal', 'true');
    div.setAttribute('aria-label', en ? 'Keyboard Shortcuts' : '键盘快捷键');
    div.innerHTML = `
      <div class="hpc-exp-modal" style="max-width:520px;">
        <div class="hpc-exp-head">
          <h3>${en ? 'Keyboard Shortcuts' : '键盘快捷键（Linear 风格极速导航）'}</h3>
          <button type="button" class="hpc-exp-close" aria-label="Close">&times;</button>
        </div>
        <div class="hpc-kbd-list">
          ${items
            .map(
              ([k, label]) =>
                `<div class="hpc-kbd-row"><span>${label}</span><kbd class="hpc-kbd-key">${k}</kbd></div>`
            )
            .join('')}
        </div>
      </div>`;
    document.body.appendChild(div);
    kbdBackdrop = div;
    div.querySelector('.hpc-exp-close').addEventListener('click', () => div.classList.remove('open'));
    div.addEventListener('click', (ev) => {
      if (ev.target === div) div.classList.remove('open');
    });
    return div;
  }

  function toggleKbdModal(forceState) {
    const m = ensureKbdModal();
    if (typeof forceState === 'boolean') m.classList.toggle('open', forceState);
    else m.classList.toggle('open');
  }

  function initKeyboardShortcuts() {
    let gPending = false;
    let gTimer = null;

    document.addEventListener('keydown', (ev) => {
      if (ev.metaKey || ev.ctrlKey || ev.altKey) return;
      const tag = (ev.target?.tagName || '').toUpperCase();
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || ev.target?.isContentEditable) return;

      if (ev.key === 'Escape') {
        if (shareBackdrop) shareBackdrop.classList.remove('open');
        if (kbdBackdrop) kbdBackdrop.classList.remove('open');
        return;
      }

      if (gPending) {
        gPending = false;
        clearTimeout(gTimer);
        if (ev.key.toLowerCase() === 'h') {
          ev.preventDefault();
          location.href = siteRoot() + (isEn() ? 'en/index.html' : 'index.html');
          return;
        }
      }

      if (ev.key === 'g' || ev.key === 'G') {
        gPending = true;
        clearTimeout(gTimer);
        gTimer = setTimeout(() => { gPending = false; }, 900);
        return;
      }

      if (ev.key === '?') {
        ev.preventDefault();
        toggleKbdModal();
        return;
      }
      if (ev.key === '/') {
        const searchBtn = document.querySelector('.aa-DetachedSearchButton, #quarto-search button');
        if (searchBtn) {
          ev.preventDefault();
          searchBtn.click();
        }
        return;
      }
      if (ev.key === 'd' || ev.key === 'D') {
        if (typeof window.quartoToggleColorScheme === 'function') {
          ev.preventDefault();
          window.quartoToggleColorScheme();
        }
        return;
      }
      if (ev.key === 's' || ev.key === 'S') {
        ev.preventDefault();
        openCurrentPageShareCard();
        return;
      }
      if (ev.key === 'l' || ev.key === 'L') {
        ev.preventDefault();
        location.href = `${siteRoot()}tools/labs.html?lang=${isEn() ? 'en' : 'zh'}`;
        return;
      }
      if (ev.key === 'm' || ev.key === 'M') {
        const btn = document.querySelector('#hpc-progress-widget .hpc-mark-btn');
        if (btn) {
          ev.preventDefault();
          btn.click();
        }
        return;
      }
      if (ev.key === 'j' || ev.key === 'J') {
        const next = document.querySelector('.nav-page-next a, .pagination-next');
        if (next && next.href) {
          ev.preventDefault();
          location.href = next.href;
        }
        return;
      }
      if (ev.key === 'k' || ev.key === 'K') {
        const prev = document.querySelector('.nav-page-previous a, .pagination-prev');
        if (prev && prev.href) {
          ev.preventDefault();
          location.href = prev.href;
        }
      }
    });
  }

  // ==========================================================================
  // 8. Lesson Progress, Streak Dock & Sidebar Checkmarks
  // ==========================================================================
  function lessonLinks() {
    const seen = new Set();
    const links = [];
    document.querySelectorAll('#quarto-sidebar a[href]').forEach((a) => {
      const key = pathKey(a.href);
      if (!key || seen.has(key) || !isLessonPath(key)) return;
      seen.add(key);
      links.push({ a, key });
    });
    return links;
  }

  function renderProgressDock() {
    const completed = getCompletedSet();
    lessonLinks().forEach(({ a, key }) => {
      a.classList.toggle('hpc-completed-link', completed.has(key));
    });
    const widget = document.getElementById('hpc-progress-widget');
    if (!widget) return;
    const en = isEn();
    const currentKey = pathKey(location.href);
    const done = Math.min(TOTAL_LESSONS, completed.size);
    const pct = Math.min(100, Math.round((done / TOTAL_LESSONS) * 100));
    const streak = getStreakInfo();

    const countEl = widget.querySelector('.hpc-progress-count');
    if (countEl) countEl.textContent = `${done} / ${TOTAL_LESSONS}`;
    const streakEl = widget.querySelector('.hpc-dock-streak');
    if (streakEl) streakEl.textContent = en ? `${streak.current}d` : `${streak.current}天`;
    const fillEl = widget.querySelector('.hpc-progress-fill');
    if (fillEl) fillEl.style.width = `${pct}%`;

    const btn = widget.querySelector('.hpc-mark-btn');
    if (btn) {
      const isDone = completed.has(currentKey);
      btn.classList.toggle('done', isDone);
      btn.textContent = isDone
        ? en
          ? 'Completed ✓'
          : '✓ 本课已完成'
        : en
          ? 'Mark Complete [M]'
          : '标记本课完成 [M]';
    }
  }

  function initProgressDock() {
    const currentKey = pathKey(location.href);
    const en = isEn();

    if (isLessonPath(currentKey)) {
      recordStudyActivity();
      const title = document.querySelector('main.content h1')?.textContent?.trim() || document.title.split('–')[0].trim();
      writeJson(LAST_VISITED_KEY, { href: location.pathname, title, at: Date.now() });
    } else {
      renderProgressDock();
      return;
    }

    if (document.getElementById('hpc-progress-widget')) return;
    const widget = document.createElement('div');
    widget.id = 'hpc-progress-widget';
    widget.setAttribute('role', 'complementary');
    widget.setAttribute('aria-label', en ? 'Learning Progress' : '学习进度');
    widget.innerHTML = `
      <div class="hpc-progress-row">
        <strong>${en ? 'Study Progress' : '学习进度'}</strong>
        <span style="display:inline-flex;align-items:center;gap:6px;">
          <span class="hpc-dock-streak" title="${en ? 'Daily study streak' : '连续学习天数'}">1d</span>
          <span class="hpc-progress-count">0 / ${TOTAL_LESSONS}</span>
        </span>
      </div>
      <div class="hpc-progress-bar"><div class="hpc-progress-fill"></div></div>
      <div class="hpc-dock-actions">
        <button type="button" class="hpc-mark-btn">${en ? 'Mark Complete [M]' : '标记本课完成 [M]'}</button>
        <button type="button" class="hpc-icon-btn" id="hpc-dock-share" title="${en ? 'Share 1200x630 PNG Card (S)' : '生成 1200×630 分享图 (S)'}" aria-label="${en ? 'Share Knowledge Card' : '生成知识分享卡'}">PNG</button>
        <button type="button" class="hpc-icon-btn" id="hpc-dock-kbd" title="${en ? 'Keyboard shortcuts (?)' : '快捷键 (?)'}" aria-label="${en ? 'Keyboard shortcuts' : '快捷键'}">?</button>
      </div>`;

    const mountTarget = document.querySelector('main.content') || document.body;
    mountTarget.appendChild(widget);

    widget.querySelector('.hpc-mark-btn').addEventListener('click', () => {
      const key = pathKey(location.href);
      if (!isLessonPath(key)) return;
      const completed = getCompletedSet();
      if (completed.has(key)) completed.delete(key);
      else {
        completed.add(key);
        recordStudyActivity();
      }
      saveCompletedSet(completed);
      renderProgressDock();
    });
    widget.querySelector('#hpc-dock-share').addEventListener('click', () => openCurrentPageShareCard());
    widget.querySelector('#hpc-dock-kbd').addEventListener('click', () => toggleKbdModal(true));

    renderProgressDock();
  }

  // Expose public lightweight hooks for homepage/tool buttons
  window.HpcExperience = Object.freeze({
    openShareCard: openShareModal,
    openCurrentPageShareCard,
    openShortcuts: () => toggleKbdModal(true),
  });

  function boot() {
    initReadingProgress();
    initHeroRoofline();
    initSkillDiagnostic();
    updateResumeStrip();
    initContextualLabBridge();
    initProgressDock();
    initKeyboardShortcuts();

    // Wire any declarative share buttons on landing pages
    document.querySelectorAll('[data-hpc-share-card]').forEach((btn) => {
      btn.addEventListener('click', () => openCurrentPageShareCard());
    });
    document.querySelectorAll('[data-hpc-open-kbd]').forEach((btn) => {
      btn.addEventListener('click', () => toggleKbdModal(true));
    });
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot);
  else boot();
})();
