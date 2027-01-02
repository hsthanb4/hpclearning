/**
 * Shared lightweight UI helpers for standalone tools:
 * - Bidirectional theme sync with Quarto (`quarto-color-scheme` <-> `hpclearning_tools_theme`)
 * - Responsive mobile slide-down navigation drawer (<= 900px)
 * - Bilingual EN / ZH state, unified navbar i18n, and dynamic EN/ZH link routing
 * - Clipboard copy with non-blocking toast notification
 * - Honest updates / newsletter handler (real API when configured, GitHub Releases/Changelog otherwise)
 */

const THEME_KEY = 'hpclearning_tools_theme';
const QUARTO_THEME_KEY = 'quarto-color-scheme';
const LANG_KEY = 'hpclearning_tools_lang';

const SHELL_I18N = {
  en: {
    nav_hub: 'Tools Hub',
    nav_labs: 'Micro-Labs',
    nav_wb: 'Workbench',
    nav_mem: 'Memory',
    nav_gpu: 'Roofline',
    nav_drill: 'Drill',
    nav_curriculum: 'Curriculum',
    nav_pricing: 'Pricing',
    updates_releases: 'Watch GitHub Releases',
    updates_changelog: 'Changelog',
  },
  zh: {
    nav_hub: '工具总览',
    nav_labs: '微实验',
    nav_wb: '工作台',
    nav_mem: '显存精算',
    nav_gpu: 'Roofline',
    nav_drill: '面试刷题',
    nav_curriculum: '系统课程',
    nav_pricing: '定价方案',
    updates_releases: '订阅 GitHub Releases',
    updates_changelog: '更新日志',
  },
};

let mobileNavBound = false;

function readSyncedTheme() {
  try {
    const quartoSaved = localStorage.getItem(QUARTO_THEME_KEY);
    if (quartoSaved === 'alternate') return 'dark';
    if (quartoSaved === 'default') return 'light';
    const saved = localStorage.getItem(THEME_KEY);
    if (saved === 'dark' || saved === 'light') return saved;
  } catch {
    // Ignore restricted storage contexts
  }
  const prefersDark = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
  return prefersDark ? 'dark' : 'light';
}

function persistTheme(theme) {
  try {
    localStorage.setItem(THEME_KEY, theme);
    localStorage.setItem(QUARTO_THEME_KEY, theme === 'dark' ? 'alternate' : 'default');
  } catch {
    // Ignore restricted storage contexts
  }
}

export function initTheme(toggleBtn) {
  const initial = readSyncedTheme();
  applyTheme(initial, toggleBtn);
  initMobileNav();

  if (toggleBtn && !toggleBtn.dataset.themeBound) {
    toggleBtn.dataset.themeBound = '1';
    toggleBtn.addEventListener('click', () => {
      const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
      persistTheme(next);
      applyTheme(next, toggleBtn);
    });
  }

  if (!window.__hpcThemeStorageBound) {
    window.__hpcThemeStorageBound = true;
    window.addEventListener('storage', (ev) => {
      if (ev.key === QUARTO_THEME_KEY || ev.key === THEME_KEY) {
        applyTheme(readSyncedTheme(), toggleBtn);
      }
    });
  }
}

const SUN_ICON = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M4.93 19.07l1.41-1.41M17.66 6.34l1.41-1.41"/></svg>';
const MOON_ICON = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>';

function applyTheme(theme, toggleBtn) {
  document.documentElement.dataset.theme = theme;
  document.documentElement.style.colorScheme = theme;
  if (toggleBtn) {
    const isDark = theme === 'dark';
    const isZh = document.documentElement.lang === 'zh-CN';
    const label = isDark ? (isZh ? '浅色' : 'Light') : (isZh ? '暗色' : 'Dark');
    toggleBtn.innerHTML = `${isDark ? SUN_ICON : MOON_ICON}<span>${label}</span>`;
    toggleBtn.title = isDark ? 'Switch to light mode' : 'Switch to dark mode';
    toggleBtn.setAttribute('aria-label', isDark ? 'Switch to light mode' : 'Switch to dark mode');
  }
}

function initMobileNav() {
  if (mobileNavBound) return;
  const topbar = document.querySelector('.topbar');
  const toggleBtn = document.getElementById('mobileNavToggle');
  const nav = topbar?.querySelector('.nav-links');
  if (!topbar || !toggleBtn || !nav) return;

  mobileNavBound = true;

  const setOpen = (open) => {
    topbar.classList.toggle('nav-open', open);
    toggleBtn.setAttribute('aria-expanded', open ? 'true' : 'false');
  };

  toggleBtn.addEventListener('click', (ev) => {
    ev.stopPropagation();
    setOpen(!topbar.classList.contains('nav-open'));
  });

  nav.addEventListener('click', (ev) => {
    if (ev.target.closest('a')) setOpen(false);
  });

  document.addEventListener('click', (ev) => {
    if (topbar.classList.contains('nav-open') && !topbar.contains(ev.target)) {
      setOpen(false);
    }
  });

  document.addEventListener('keydown', (ev) => {
    if (ev.key === 'Escape' && topbar.classList.contains('nav-open')) {
      setOpen(false);
      toggleBtn.focus();
    }
  });

  window.addEventListener('resize', () => {
    if (window.innerWidth > 900 && topbar.classList.contains('nav-open')) {
      setOpen(false);
    }
  });
}

export function getInitialLang() {
  const params = new URLSearchParams(window.location.search);
  const qLang = params.get('lang');
  if (qLang === 'en' || qLang === 'zh') return qLang;
  try {
    const saved = localStorage.getItem(LANG_KEY);
    if (saved === 'en' || saved === 'zh') return saved;
  } catch {
    // Ignore restricted storage contexts
  }
  return 'en';
}

export function setSavedLang(lang) {
  const normalized = lang === 'zh' ? 'zh' : 'en';
  try {
    localStorage.setItem(LANG_KEY, normalized);
  } catch {
    // Ignore restricted storage contexts
  }
  document.documentElement.lang = normalized === 'zh' ? 'zh-CN' : 'en';

  const dict = SHELL_I18N[normalized];
  document.querySelectorAll('[data-shell-i18n]').forEach((el) => {
    const key = el.getAttribute('data-shell-i18n');
    if (dict[key]) el.textContent = dict[key];
  });

  document.querySelectorAll('a[data-href-en][data-href-zh]').forEach((el) => {
    const target = normalized === 'zh' ? el.getAttribute('data-href-zh') : el.getAttribute('data-href-en');
    if (target) el.setAttribute('href', target);
  });

  const themeBtn = document.getElementById('themeToggle');
  if (themeBtn) {
    applyTheme(document.documentElement.dataset.theme === 'dark' ? 'dark' : 'light', themeBtn);
  }
}

export function showToast(message) {
  let el = document.getElementById('hpc-toast');
  if (!el) {
    el = document.createElement('div');
    el.id = 'hpc-toast';
    el.className = 'toast';
    el.setAttribute('role', 'status');
    document.body.appendChild(el);
  }
  el.textContent = message;
  el.classList.add('show');
  clearTimeout(el._timer);
  el._timer = setTimeout(() => el.classList.remove('show'), 2200);
}

export async function copyText(text, successMsg) {
  try {
    await navigator.clipboard.writeText(text);
    showToast(successMsg);
  } catch {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.style.position = 'fixed';
    ta.style.opacity = '0';
    document.body.appendChild(ta);
    ta.select();
    document.execCommand('copy');
    ta.remove();
    showToast(successMsg);
  }
}

export function bindNewsletterForm(formEl, statusEl, getLang) {
  if (!formEl) return;

  const endpoint = window.HPC_NEWSLETTER_ENDPOINT || formEl.getAttribute('data-newsletter-endpoint') || '';
  const hasBillingApi = Boolean(
    window.HpcBilling && typeof window.HpcBilling.subscribeNewsletter === 'function' && window.HPC_BILLING_API_BASE
  );
  const hasEndpoint = typeof endpoint === 'string' && /^https?:\/\//.test(endpoint);

  if (!hasBillingApi && !hasEndpoint) {
    // Honest static fallback: replace inert email form with direct Release Alert links.
    const lang = getLang() === 'zh' ? 'zh' : 'en';
    const dict = SHELL_I18N[lang];
    formEl.innerHTML = `
      <div class="updates-actions">
        <a class="btn btn-primary btn-sm" href="https://github.com/hsthanb4/hpclearning/releases" target="_blank" rel="noopener" data-shell-i18n="updates_releases">${dict.updates_releases}</a>
        <a class="btn btn-sm" href="../changelog.html" data-shell-i18n="updates_changelog">${dict.updates_changelog}</a>
      </div>`;
    if (statusEl) statusEl.textContent = '';
    return;
  }

  formEl.addEventListener('submit', async (e) => {
    e.preventDefault();
    const input = formEl.querySelector('input[type="email"]');
    const email = (input?.value || '').trim();
    const lang = getLang() === 'zh' ? 'zh' : 'en';
    if (!email || !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)) {
      if (statusEl) {
        statusEl.style.color = 'var(--danger)';
        statusEl.textContent = lang === 'zh' ? '请输入有效的邮箱地址。' : 'Please enter a valid email address.';
      }
      return;
    }

    if (statusEl) {
      statusEl.style.color = 'var(--ink-muted)';
      statusEl.textContent = lang === 'zh' ? '正在提交订阅...' : 'Submitting subscription...';
    }

    try {
      if (hasBillingApi) {
        const res = await window.HpcBilling.subscribeNewsletter(email, 'tools_footer');
        if (!res || !res.ok) throw new Error('Subscribe failed');
      } else {
        const res = await fetch(endpoint, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
          body: JSON.stringify({ email, lang, source: 'tools_footer' }),
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
      }
      input.value = '';
      if (statusEl) {
        statusEl.style.color = 'var(--ok)';
        statusEl.textContent =
          lang === 'zh'
            ? '订阅成功，请查收确认邮件。'
            : 'Subscribed. Check your inbox for the welcome dispatch.';
      }
    } catch {
      if (statusEl) {
        statusEl.style.color = 'var(--warn)';
        statusEl.textContent =
          lang === 'zh'
            ? '订阅服务暂不可达，可直接关注 GitHub Releases 获取更新。'
            : 'Subscription endpoint is temporarily unreachable. Watch GitHub Releases for updates.';
      }
    }
  });
}
