import {
  reviewCard,
  isCardDue,
  previewNextIntervals,
  formatIntervalLabel,
  selectReviewQueue,
  summarizeProgress,
} from './drill-sm2.mjs';
import { DRILL_BANK, DRILL_COMPANIES, DRILL_TOPICS } from './drill-bank.mjs';
import {
  initTheme,
  getInitialLang,
  setSavedLang,
  copyText,
  showToast,
  bindNewsletterForm,
} from './ui-shell.mjs';

const STORAGE_KEY = 'hpclearning_interview_drill_sm2_v1';

const I18N = {
  en: {
    nav_hub: 'Tools Hub', nav_mem: 'Memory & Comm', nav_gpu: 'GPU & Roofline', nav_drill: 'Interview Drill', nav_course: 'English',
    page_title: 'Staff AI Infra Interview Drill (SM-2)',
    page_sub: '24 curated CUDA, Triton/CuTe, 5D Training, vLLM/SGLang, GRPO/RLVR & Nsight/NCCL whiteboard drills with deterministic SM-2 spaced repetition.',
    btn_copy_md: 'Copy Card Markdown', btn_reset: 'Reset SM-2',
    kpi_due: 'Due Today (SM-2)', kpi_reviewed: 'Cards Reviewed', kpi_mastered: 'Mastered (>=6d)', kpi_ease: 'Avg Ease Factor',
    lbl_company: 'Target Company', lbl_topic: 'Topic Pillar', lbl_queue: 'Queue Mode', lbl_timer: 'Whiteboard Timer',
    queue_due: 'Due Today', queue_all: 'All Matching',
    timer_off: 'Off', timer_start: 'Start', timer_pause: 'Pause', timer_reset: 'Reset',
    btn_hint: 'Show Hint', btn_hint_hide: 'Hide Hint',
    btn_reveal: 'Reveal Worked Solution & L4–L6 Rubric',
    scratch_placeholder: 'Optional whiteboard scratchpad: write down equations, memory byte counts, or collective volumes before revealing...',
    lbl_key_eq: 'Key Equation / Invariant', lbl_solution: 'Worked Engineering Solution',
    lbl_rubric: 'Calibration Grading Rubric', lbl_rate: 'Grade your recall (updates SM-2 schedule in localStorage):',
    rate_again: 'Again', rate_hard: 'Hard', rate_good: 'Good', rate_easy: 'Easy',
    btn_prev: 'Prev', btn_next: 'Next', btn_deep_dive: 'Read Full Deep-Dive →',
    empty_title: 'All due cards cleared for this filter',
    empty_sub: 'Switch to "All Matching" to practice ahead, or broaden your Company/Topic filter.',
    empty_cta: 'Show All Matching Cards',
    status_new: 'New Card', status_due: 'Due Now', status_sched: 'Scheduled',
    toast_copied: 'Card Markdown copied', toast_reset: 'SM-2 progress cleared', toast_mcp: 'MCP config copied',
    confirm_reset: 'Reset all SM-2 spaced repetition progress?',
    pro_title: 'Need the full 197-question Staff bank?',
    pro_desc: 'These 24 drills sample our 8-module interview bank. Unlock all 197 worked solutions, CUDA/Triton code answers, and cloud sync in Pro.',
    pro_btn: 'Explore 197-Question Pro Bank →',
    nl_title: 'AI Infra Engineering Notes',
    nl_desc: 'First-principles derivations on GPU kernels, distributed training, and inference systems. Zero fluff.',
    nl_btn: 'Subscribe',
    mcp_card_title: 'Interactive GPU & Systems Micro-Labs',
    mcp_card_desc: 'Verify bank conflicts, warp coalescing, FlashAttention Online Softmax, and 1F1B pipeline bubbles live.',
    copy_mcp: 'Launch Micro-Labs →',
  },
  zh: {
    nav_hub: '工具总览', nav_mem: '显存与通信', nav_gpu: 'GPU 与 Roofline', nav_drill: '面试刷题 (SM-2)', nav_course: '中文/英文课程',
    page_title: 'AI Infra 高频面试白板特训（SM-2 间隔重复）',
    page_sub: '精选 24 道覆盖 CUDA、Triton/CuTe、5D 分布式训练、vLLM/SGLang、GRPO/RLVR 与 Nsight/NCCL 的 Staff 级真题，内置确定性 SM-2 记忆曲线调度。',
    btn_copy_md: '复制本题 Markdown', btn_reset: '重置 SM-2 进度',
    kpi_due: '今日待复习 (SM-2)', kpi_reviewed: '已练习题数', kpi_mastered: '已掌握 (>=6天)', kpi_ease: '平均难度系数 EF',
    lbl_company: '目标大厂标签', lbl_topic: '核心技术专题', lbl_queue: '复习队列模式', lbl_timer: '白板倒计时',
    queue_due: '仅今日待复习', queue_all: '全部匹配题目',
    timer_off: '关闭', timer_start: '开始', timer_pause: '暂停', timer_reset: '复位',
    btn_hint: '查看提示', btn_hint_hide: '收起提示',
    btn_reveal: '展开参考精解与 L4–L6 评分标准',
    scratch_placeholder: '可选白板草稿区：先手推公式、显存字节数或集合通信量，再展开核对...',
    lbl_key_eq: '核心公式与不变量', lbl_solution: '工程精解',
    lbl_rubric: '大厂职级定级标尺', lbl_rate: '评估你的回忆熟练度（自动更新 localStorage 中的 SM-2 下次复习时间）：',
    rate_again: '重来', rate_hard: '困难', rate_good: '良好', rate_easy: '简单',
    btn_prev: '上一题', btn_next: '下一题', btn_deep_dive: '阅读对应深度精讲 →',
    empty_title: '当前筛选条件下今日待复习已清零',
    empty_sub: '可切换为“全部匹配题目”提前加练，或放宽目标公司与专题筛选。',
    empty_cta: '查看全部匹配题目',
    status_new: '新题', status_due: '今日到期', status_sched: '已排期',
    toast_copied: '已复制本题 Markdown', toast_reset: '已清空 SM-2 复习进度', toast_mcp: '已复制 MCP 配置',
    confirm_reset: '确定要清空所有 SM-2 间隔重复记录吗？',
    pro_title: '想要完整的 197 题大厂真题库？',
    pro_desc: '本工具内置 24 道精选核心白板题。升级 Pro 解锁全部 8 大模块 197 题全解、参考算子代码与跨设备云同步。',
    pro_btn: '解锁 197 题完整题库 →',
    nl_title: 'AI Infra 工程深度笔记',
    nl_desc: '不定期分享 GPU 算子、分布式训练与推理引擎第一性原理笔记，无营销噪音。',
    nl_btn: '订阅更新',
    mcp_card_title: 'GPU 与分布式系统交互式微实验',
    mcp_card_desc: '在浏览器直观演练 32-Bank 冲突、Warp 合并访问、FlashAttention Online Softmax 与 1F1B 甘特图。',
    copy_mcp: '打开交互微实验室 →',
  },
};

const $ = (id) => document.getElementById(id);

let lang = getInitialLang();
let progress = loadProgress();
let filters = { company: 'All', topic: 'All', dueOnly: true };
let currentIndex = 0;
let revealed = false;
let hintVisible = false;
let timerPresetMin = 0;
let timerRemainingSec = 0;
let timerHandle = null;

function loadProgress() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    return raw ? JSON.parse(raw) : {};
  } catch {
    return {};
  }
}

function saveProgress() {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(progress));
  } catch {
    // Ignore private-browsing quota errors
  }
}

function trackEvent(name, props) {
  window.HpcTelemetry?.track?.(name, props);
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function formatInlineCodeHtml(text) {
  return escapeHtml(text).replace(
    /`([^`]+)`/g,
    '<code style="font-family:var(--font-mono);font-size:0.88em;padding:1px 5px;border-radius:4px;background:var(--surface-alt);border:1px solid var(--border);">$1</code>',
  );
}

function getTopicLabel(topicId) {
  const found = DRILL_TOPICS.find((t) => t.id === topicId);
  return found ? found[lang] : topicId;
}

function formatTimer(sec) {
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
}

function stopTimer() {
  if (timerHandle) {
    clearInterval(timerHandle);
    timerHandle = null;
  }
}

function renderTimerUi() {
  const display = $('timerDisplay');
  const toggleBtn = $('timerToggleBtn');
  const resetBtn = $('timerResetBtn');
  const active = timerPresetMin > 0;
  display.textContent = active ? formatTimer(timerRemainingSec) : '--:--';
  display.classList.toggle('timer-expired', active && timerRemainingSec === 0);
  toggleBtn.disabled = !active;
  resetBtn.disabled = !active;
  toggleBtn.textContent = timerHandle ? I18N[lang].timer_pause : I18N[lang].timer_start;
}

function setTimerPreset(minutes) {
  stopTimer();
  timerPresetMin = minutes;
  timerRemainingSec = minutes * 60;
  document.querySelectorAll('.timer-preset-btn').forEach((btn) => {
    btn.classList.toggle('active', Number(btn.dataset.min) === minutes);
  });
  renderTimerUi();
}

function toggleTimer() {
  if (timerPresetMin <= 0) return;
  if (timerHandle) {
    stopTimer();
    renderTimerUi();
    return;
  }
  if (timerRemainingSec <= 0) timerRemainingSec = timerPresetMin * 60;
  timerHandle = setInterval(() => {
    timerRemainingSec = Math.max(0, timerRemainingSec - 1);
    if (timerRemainingSec === 0) stopTimer();
    renderTimerUi();
  }, 1000);
  renderTimerUi();
}

function getQueue() {
  return selectReviewQueue(DRILL_BANK, progress, filters, Date.now());
}

function renderCompanyPills() {
  const wrap = $('companyPills');
  wrap.innerHTML = '';
  DRILL_COMPANIES.forEach((co) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = `filter-pill${filters.company === co ? ' active' : ''}`;
    btn.textContent = co === 'All' && lang === 'zh' ? '全部公司' : co;
    btn.addEventListener('click', () => {
      filters.company = co;
      currentIndex = 0;
      revealed = false;
      hintVisible = false;
      render();
    });
    wrap.appendChild(btn);
  });
}

function populateTopicSelect() {
  const sel = $('topicSelect');
  const prev = filters.topic;
  sel.innerHTML = '';
  DRILL_TOPICS.forEach((t) => {
    const opt = document.createElement('option');
    opt.value = t.id;
    opt.textContent = t[lang];
    sel.appendChild(opt);
  });
  sel.value = prev;
}

function renderStats() {
  const now = Date.now();
  const s = summarizeProgress(DRILL_BANK, progress, now);
  $('kpiDue').textContent = String(s.dueToday);
  $('kpiReviewed').textContent = `${s.reviewed} / ${s.total}`;
  $('kpiMastered').textContent = `${s.mastered} / ${s.total}`;
  $('kpiEase').textContent = s.avgEase.toFixed(2);

  const pct = s.total > 0 ? Math.round((s.reviewed / s.total) * 100) : 0;
  $('progressFill').style.width = `${pct}%`;
  $('progressLabel').textContent = lang === 'zh'
    ? `整体进度 ${pct}% · 今日待复习 ${s.dueToday} 题 · 已掌握 ${s.mastered} 题`
    : `${pct}% reviewed · ${s.dueToday} due today · ${s.mastered} mastered`;

  const dueFiltered = selectReviewQueue(DRILL_BANK, progress, { ...filters, dueOnly: true }, now).length;
  const allFiltered = selectReviewQueue(DRILL_BANK, progress, { ...filters, dueOnly: false }, now).length;
  $('queueDueBtn').textContent = `${I18N[lang].queue_due} (${dueFiltered})`;
  $('queueAllBtn').textContent = `${I18N[lang].queue_all} (${allFiltered})`;
  $('queueDueBtn').classList.toggle('active', filters.dueOnly);
  $('queueAllBtn').classList.toggle('active', !filters.dueOnly);
}

function renderCard() {
  const queue = getQueue();
  const stage = $('cardStage');
  const empty = $('emptyStage');

  if (queue.length === 0) {
    stage.classList.add('hidden');
    empty.classList.remove('hidden');
    return;
  }

  stage.classList.remove('hidden');
  empty.classList.add('hidden');

  if (currentIndex >= queue.length) currentIndex = 0;
  if (currentIndex < 0) currentIndex = queue.length - 1;

  const card = queue[currentIndex];
  const content = card[lang];
  const st = progress[card.id];
  const now = Date.now();

  $('cardPosition').textContent = `${currentIndex + 1} / ${queue.length}`;
  $('cardTopicBadge').textContent = getTopicLabel(card.topic);
  $('cardDiffBadge').textContent = `${card.difficulty} · ~${card.timeEstimateMin}m`;

  const statusEl = $('cardSm2Badge');
  if (!st || st.lastReviewedAt === null) {
    statusEl.className = 'badge badge-accent';
    statusEl.textContent = I18N[lang].status_new;
  } else if (isCardDue(st, now)) {
    statusEl.className = 'badge badge-warn';
    statusEl.textContent = `${I18N[lang].status_due} · EF ${st.easeFactor.toFixed(2)}`;
  } else {
    statusEl.className = 'badge badge-ok';
    statusEl.textContent = `${I18N[lang].status_sched} (${formatIntervalLabel(st.intervalDays, lang)}) · EF ${st.easeFactor.toFixed(2)}`;
  }

  const coWrap = $('cardCompanies');
  coWrap.innerHTML = '';
  card.companies.forEach((co) => {
    const span = document.createElement('span');
    span.className = 'company-tag';
    span.textContent = co;
    coWrap.appendChild(span);
  });

  $('cardTitle').textContent = content.title;
  $('cardPrompt').innerHTML = formatInlineCodeHtml(content.prompt);

  $('hintBox').innerHTML = formatInlineCodeHtml(content.hint);
  $('hintBox').classList.toggle('hidden', !hintVisible);
  $('hintToggleBtn').textContent = hintVisible ? I18N[lang].btn_hint_hide : I18N[lang].btn_hint;

  $('deepDiveLink').href = card.docLink;

  $('revealWrap').classList.toggle('hidden', revealed);
  $('solutionWrap').classList.toggle('hidden', !revealed);

  if (revealed) {
    $('keyEquationBox').textContent = content.keyEquation;
    $('solutionText').innerHTML = formatInlineCodeHtml(content.solution);
    $('rubricL4').innerHTML = formatInlineCodeHtml(content.rubric.l4);
    $('rubricL5').innerHTML = formatInlineCodeHtml(content.rubric.l5);
    $('rubricL6').innerHTML = formatInlineCodeHtml(content.rubric.l6);

    const preview = previewNextIntervals(st, now);
    ['again', 'hard', 'good', 'easy'].forEach((rating) => {
      const el = $(`interval-${rating}`);
      if (el) el.textContent = formatIntervalLabel(preview[rating], lang);
    });
  }
}

function render() {
  renderCompanyPills();
  renderStats();
  renderCard();
  renderTimerUi();
}

function handleRate(rating) {
  const queue = getQueue();
  const card = queue[currentIndex];
  if (!card) return;

  const now = Date.now();
  progress[card.id] = reviewCard(progress[card.id], rating, now);
  saveProgress();
  trackEvent('calculator_run', { tool: 'interview_drill', topic: card.topic, rating });

  revealed = false;
  hintVisible = false;
  $('scratchpad').value = '';
  if (timerPresetMin > 0) {
    stopTimer();
    timerRemainingSec = timerPresetMin * 60;
  }

  // Advance index cleanly if staying in All mode; in Due mode the current card moves out or re-sorts
  if (!filters.dueOnly) {
    currentIndex = (currentIndex + 1) % Math.max(1, queue.length);
  } else {
    const nextQueue = getQueue();
    if (nextQueue.length > 0 && nextQueue[0].id === card.id && nextQueue.length > 1) {
      currentIndex = 1;
    } else {
      currentIndex = 0;
    }
  }
  render();
}

function buildCurrentCardMarkdown() {
  const queue = getQueue();
  const card = queue[currentIndex];
  if (!card) return '';
  const c = card[lang];
  return [
    `## [${card.id}] ${c.title} (${card.difficulty} · ${card.companies.join(', ')})`,
    '',
    `**Prompt:** ${c.prompt}`,
    '',
    `**Key Equation:** \`${c.keyEquation}\``,
    '',
    `**Worked Solution:** ${c.solution}`,
    '',
    `- **L4:** ${c.rubric.l4}`,
    `- **L5:** ${c.rubric.l5}`,
    `- **L6 / Staff:** ${c.rubric.l6}`,
  ].join('\n');
}

function applyLang() {
  setSavedLang(lang);
  const dict = I18N[lang];
  document.querySelectorAll('[data-i18n]').forEach((el) => {
    const k = el.getAttribute('data-i18n');
    if (dict[k]) el.textContent = dict[k];
  });
  $('scratchpad').placeholder = dict.scratch_placeholder;
  $('langToggle').textContent = lang === 'en' ? '中文' : 'EN';
  populateTopicSelect();
  render();
}

// Bootstrap
initTheme($('themeToggle'));

$('topicSelect').addEventListener('change', (e) => {
  filters.topic = e.target.value;
  currentIndex = 0;
  revealed = false;
  hintVisible = false;
  render();
});

$('queueDueBtn').addEventListener('click', () => {
  filters.dueOnly = true;
  currentIndex = 0;
  revealed = false;
  hintVisible = false;
  render();
});

$('queueAllBtn').addEventListener('click', () => {
  filters.dueOnly = false;
  currentIndex = 0;
  revealed = false;
  hintVisible = false;
  render();
});

$('emptyShowAllBtn').addEventListener('click', () => {
  filters.dueOnly = false;
  currentIndex = 0;
  render();
});

document.querySelectorAll('.timer-preset-btn').forEach((btn) => {
  btn.addEventListener('click', () => setTimerPreset(Number(btn.dataset.min)));
});
$('timerToggleBtn').addEventListener('click', toggleTimer);
$('timerResetBtn').addEventListener('click', () => setTimerPreset(timerPresetMin));

$('hintToggleBtn').addEventListener('click', () => {
  hintVisible = !hintVisible;
  renderCard();
});

$('revealBtn').addEventListener('click', () => {
  revealed = true;
  renderCard();
});

document.querySelectorAll('[data-rate]').forEach((btn) => {
  btn.addEventListener('click', () => handleRate(btn.dataset.rate));
});

$('prevCardBtn').addEventListener('click', () => {
  const len = getQueue().length;
  if (len === 0) return;
  currentIndex = (currentIndex - 1 + len) % len;
  revealed = false;
  hintVisible = false;
  renderCard();
});

$('nextCardBtn').addEventListener('click', () => {
  const len = getQueue().length;
  if (len === 0) return;
  currentIndex = (currentIndex + 1) % len;
  revealed = false;
  hintVisible = false;
  renderCard();
});

$('copyCardBtn').addEventListener('click', () => {
  const md = buildCurrentCardMarkdown();
  if (!md) return;
  copyText(md, I18N[lang].toast_copied);
  trackEvent('report_copied', { tool: 'interview_drill' });
});

$('resetSm2Btn').addEventListener('click', () => {
  if (!window.confirm(I18N[lang].confirm_reset)) return;
  progress = {};
  saveProgress();
  currentIndex = 0;
  revealed = false;
  hintVisible = false;
  render();
  showToast(I18N[lang].toast_reset);
});

$('langToggle').addEventListener('click', () => {
  lang = lang === 'en' ? 'zh' : 'en';
  applyLang();
});

document.addEventListener('keydown', (ev) => {
  const tag = ev.target && ev.target.tagName;
  if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
  if (ev.code === 'Space' && !revealed) {
    ev.preventDefault();
    revealed = true;
    renderCard();
  } else if (revealed && ['1', '2', '3', '4'].includes(ev.key)) {
    const map = { '1': 'again', '2': 'hard', '3': 'good', '4': 'easy' };
    handleRate(map[ev.key]);
  }
});

bindNewsletterForm($('newsletterForm'), $('newsletterStatus'), () => lang);
applyLang();
