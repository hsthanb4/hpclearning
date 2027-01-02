/**
 * hpclearning Global Auth, Entitlements, Checkout & Agent API Client
 * Zero-dependency vanilla JS drop-in widget for Quarto / static sites.
 */
(function () {
  'use strict';

  const TOKEN_KEY = 'hpc_billing_token';
  const DEVICE_KEY = 'hpc_device_fp';
  const scriptEl = document.currentScript;

  const config = Object.assign(
    {
      apiBase: scriptEl?.dataset?.apiBase || '',
      paddleClientToken: scriptEl?.dataset?.paddleClientToken || '',
      paddlePrices: {
        pro_monthly: scriptEl?.dataset?.priceProMonthly || '',
        pro_yearly: scriptEl?.dataset?.priceProYearly || '',
        team_yearly: scriptEl?.dataset?.priceTeamYearly || '',
        credits_pack: scriptEl?.dataset?.priceCreditsPack || '',
      },
      checkoutUrls: {
        pro_monthly: scriptEl?.dataset?.checkoutProMonthly || '',
        pro_yearly: scriptEl?.dataset?.checkoutProYearly || '',
        team_yearly: scriptEl?.dataset?.checkoutTeamYearly || '',
        credits_pack: scriptEl?.dataset?.checkoutCreditsPack || '',
      },
    },
    window.HPC_BILLING_CONFIG || {},
  );

  const state = { me: null, keys: [], lastCreatedKey: null };

  function esc(str) {
    return String(str ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function getDeviceFingerprint() {
    let fp = localStorage.getItem(DEVICE_KEY);
    if (!fp) {
      fp = 'web_' + Math.random().toString(36).slice(2) + Date.now().toString(36);
      localStorage.setItem(DEVICE_KEY, fp);
    }
    return fp;
  }

  function getToken() {
    return localStorage.getItem(TOKEN_KEY) || '';
  }

  function setToken(token) {
    if (token) localStorage.setItem(TOKEN_KEY, token);
    else localStorage.removeItem(TOKEN_KEY);
  }

  async function api(path, opts = {}) {
    const headers = Object.assign(
      { 'X-Device-Fingerprint': getDeviceFingerprint() },
      opts.headers || {},
    );
    const token = getToken();
    if (token && !headers.Authorization) headers.Authorization = `Bearer ${token}`;
    if (opts.body && !headers['Content-Type']) headers['Content-Type'] = 'application/json';

    const res = await fetch(`${config.apiBase.replace(/\/$/, '')}${path}`, {
      method: opts.method || 'GET',
      credentials: 'include',
      headers,
      body: opts.body ? JSON.stringify(opts.body) : undefined,
    });
    const data = await res.json().catch(() => ({}));
    return { ok: res.ok, status: res.status, data };
  }

  function injectStyles() {
    if (document.getElementById('hpc-billing-styles')) return;
    const style = document.createElement('style');
    style.id = 'hpc-billing-styles';
    style.textContent = `
      .hpc-pill{position:fixed;right:18px;bottom:18px;z-index:9990;display:flex;gap:8px;align-items:center;
        background:#09090b;color:#fafafa;border:1px solid rgba(255,255,255,.16);border-radius:9999px;padding:8px 14px;
        font:500 13px/1.2 var(--font-sans,system-ui,-apple-system,sans-serif);box-shadow:0 8px 24px rgba(0,0,0,.22);cursor:pointer}
      .hpc-pill .hpc-badge{background:#1d4ed8;color:#fff;border-radius:9999px;padding:2px 8px;font-size:11px;font-weight:600}
      .hpc-backdrop{position:fixed;inset:0;z-index:9995;background:rgba(9,9,11,.62);backdrop-filter:blur(4px);display:none;
        align-items:center;justify-content:center;padding:16px}
      .hpc-backdrop.open{display:flex}
      .hpc-modal{background:#fff;color:#09090b;width:100%;max-width:440px;border-radius:12px;padding:22px;
        border:1px solid rgba(9,9,11,.09);box-shadow:0 20px 50px rgba(0,0,0,.28);font:400 14px/1.5 var(--font-sans,system-ui,-apple-system,sans-serif)}
      .hpc-drawer-wrap{justify-content:flex-end;padding:0}
      .hpc-drawer{background:#fff;color:#09090b;width:100%;max-width:440px;height:100vh;overflow:auto;
        padding:22px;border-left:1px solid rgba(9,9,11,.09);box-shadow:-12px 0 36px rgba(0,0,0,.24);font:400 14px/1.5 var(--font-sans,system-ui,-apple-system,sans-serif)}
      .hpc-tabs{display:flex;gap:6px;margin:12px 0 16px;border-bottom:1px solid rgba(9,9,11,.09)}
      .hpc-tab{border:none;background:none;padding:8px 12px;cursor:pointer;font-weight:600;color:#71717a;
        border-bottom:2px solid transparent}
      .hpc-tab.active{color:#1d4ed8;border-bottom-color:#1d4ed8}
      .hpc-input{width:100%;box-sizing:border-box;padding:9px 11px;border:1px solid rgba(9,9,11,.16);border-radius:8px;
        background:#fff;color:#09090b;margin:6px 0 12px;font-size:14px}
      .hpc-input:focus{outline:2px solid rgba(29,78,216,.25);border-color:#1d4ed8}
      .hpc-btn{background:#1d4ed8;color:#fff;border:1px solid transparent;border-radius:8px;padding:8px 14px;font-weight:600;
        cursor:pointer;font-size:13px;text-decoration:none;display:inline-flex;align-items:center;justify-content:center}
      .hpc-btn:hover{background:#1e40af;color:#fff}
      .hpc-btn.secondary{background:#f4f4f5;color:#09090b;border-color:rgba(9,9,11,.12)}
      .hpc-btn.secondary:hover{background:#e4e4e7;color:#09090b}
      .hpc-btn.danger{background:#dc2626;color:#fff}
      .hpc-btn.danger:hover{background:#b91c1c}
      .hpc-row{display:flex;justify-content:space-between;align-items:center;gap:8px}
      .hpc-card{border:1px solid rgba(9,9,11,.09);border-radius:10px;padding:12px;margin:12px 0;background:#fafafa}
      .hpc-muted{color:#71717a;font-size:13px}
      .hpc-msg{font-size:13px;margin:8px 0;color:#15803d}
      .hpc-msg.err{color:#b91c1c}
      .hpc-pro-gate{border:1px dashed #1d4ed8;border-radius:12px;padding:18px;margin:16px 0;background:#eff6ff;
        color:#09090b;font:400 14px/1.5 var(--font-sans,system-ui,-apple-system,sans-serif)}
      .hpc-code{font-family:var(--font-mono,ui-monospace,SFMono-Regular,Menlo,monospace);font-size:12px;word-break:break-all;
        background:#18181b;color:#f4f4f5;padding:8px 10px;border-radius:8px;margin:6px 0;border:1px solid rgba(255,255,255,.1)}
      body.quarto-dark .hpc-pill{background:#18181b;color:#fafafa;border-color:rgba(255,255,255,.16)}
      body.quarto-dark .hpc-pill .hpc-badge{background:#3b82f6;color:#fff}
      body.quarto-dark .hpc-backdrop{background:rgba(0,0,0,.72)}
      body.quarto-dark .hpc-modal,
      body.quarto-dark .hpc-drawer{background:#111215;color:#fafafa;border-color:rgba(255,255,255,.12);box-shadow:0 20px 50px rgba(0,0,0,.65)}
      body.quarto-dark .hpc-tabs{border-bottom-color:rgba(255,255,255,.1)}
      body.quarto-dark .hpc-tab{color:#a1a1aa}
      body.quarto-dark .hpc-tab.active{color:#60a5fa;border-bottom-color:#3b82f6}
      body.quarto-dark .hpc-input{background:#18181b;color:#fafafa;border-color:rgba(255,255,255,.17)}
      body.quarto-dark .hpc-input::placeholder{color:#71717a}
      body.quarto-dark .hpc-input:focus{outline-color:rgba(59,130,246,.35);border-color:#3b82f6}
      body.quarto-dark .hpc-btn{background:#3b82f6;color:#fff}
      body.quarto-dark .hpc-btn:hover{background:#2563eb}
      body.quarto-dark .hpc-btn.secondary{background:#18181b;color:#fafafa;border-color:rgba(255,255,255,.15)}
      body.quarto-dark .hpc-btn.secondary:hover{background:#27272a;color:#fafafa}
      body.quarto-dark .hpc-btn.danger{background:#dc2626;color:#fff}
      body.quarto-dark .hpc-card{background:#18181b;border-color:rgba(255,255,255,.09);color:#d4d4d8}
      body.quarto-dark .hpc-muted{color:#a1a1aa}
      body.quarto-dark .hpc-msg{color:#4ade80}
      body.quarto-dark .hpc-msg.err{color:#f87171}
      body.quarto-dark .hpc-pro-gate{background:rgba(59,130,246,.1);border-color:#3b82f6;color:#fafafa}
      body.quarto-dark .hpc-code{background:#09090b;color:#e4e4e7;border-color:rgba(255,255,255,.12)}
    `;
    document.head.appendChild(style);
  }

  function renderPill() {
    let pill = document.getElementById('hpc-account-pill');
    if (!pill) {
      pill = document.createElement('button');
      pill.id = 'hpc-account-pill';
      pill.type = 'button';
      pill.className = 'hpc-pill';
      document.body.appendChild(pill);
    }
    if (state.me) {
      const planLabel = state.me.entitlement?.active ? state.me.entitlement.plan : 'Free';
      const usd = (state.me.credits?.balance_usd ?? 0).toFixed(2);
      pill.innerHTML = `<span>${esc(state.me.user.email)}</span><span class="hpc-badge">${esc(planLabel)} · $${usd}</span>`;
      pill.onclick = () => openDashboard();
    } else {
      pill.innerHTML = `<span>Sign In</span><span class="hpc-badge">Pro / API</span>`;
      pill.onclick = () => openAuthModal('magic');
    }
  }

  function ensureAuthModal() {
    let el = document.getElementById('hpc-auth-backdrop');
    if (el) return el;
    el = document.createElement('div');
    el.id = 'hpc-auth-backdrop';
    el.className = 'hpc-backdrop';
    el.innerHTML = `
      <div class="hpc-modal" role="dialog" aria-modal="true" aria-label="Sign in">
        <div class="hpc-row">
          <strong style="font-size:16px">HPC Learning Account</strong>
          <button type="button" class="hpc-btn secondary" id="hpc-auth-close">Close</button>
        </div>
        <div class="hpc-tabs">
          <button type="button" class="hpc-tab active" data-tab="magic">Email Magic Link</button>
          <button type="button" class="hpc-tab" data-tab="legacy">Legacy VIP Card</button>
        </div>
        <form id="hpc-magic-form">
          <label>Email address</label>
          <input class="hpc-input" type="email" name="email" required placeholder="you@company.com" />
          <button type="submit" class="hpc-btn" style="width:100%">Send Sign-In Link</button>
        </form>
        <form id="hpc-legacy-form" style="display:none">
          <label>Legacy Weidian / Xianyu Card Code</label>
          <input class="hpc-input" type="text" name="card" required placeholder="HPC-XXXX-XXXX" />
          <label>Bind to Email</label>
          <input class="hpc-input" type="email" name="email" required placeholder="you@company.com" />
          <button type="submit" class="hpc-btn" style="width:100%">Migrate Card & Unlock</button>
        </form>
        <div id="hpc-auth-msg" class="hpc-msg"></div>
      </div>`;
    document.body.appendChild(el);

    el.addEventListener('click', (e) => {
      if (e.target === el || e.target.id === 'hpc-auth-close') el.classList.remove('open');
    });
    el.querySelectorAll('.hpc-tab').forEach((btn) => {
      btn.onclick = () => switchAuthTab(btn.dataset.tab);
    });
    el.querySelector('#hpc-magic-form').onsubmit = async (e) => {
      e.preventDefault();
      const email = e.target.email.value.trim();
      const msg = el.querySelector('#hpc-auth-msg');
      msg.className = 'hpc-msg';
      msg.textContent = 'Sending magic link...';
      window.HpcTelemetry?.track('signin_started', { method: 'magic_link' });
      const r = await api('/v1/auth/magic-link', { method: 'POST', body: { email } });
      if (!r.ok) {
        msg.className = 'hpc-msg err';
        msg.textContent = r.data.message || 'Failed to send magic link';
        return;
      }
      msg.innerHTML = r.data.dev_token
        ? `Dev mode link ready: <a href="#" id="hpc-dev-verify">Click to verify now</a>`
        : 'Check your inbox for your one-time sign-in link.';
      const devBtn = el.querySelector('#hpc-dev-verify');
      if (devBtn) {
        devBtn.onclick = async (ev) => {
          ev.preventDefault();
          await verifyMagicToken(r.data.dev_token);
          el.classList.remove('open');
        };
      }
    };
    el.querySelector('#hpc-legacy-form').onsubmit = async (e) => {
      e.preventDefault();
      const card = e.target.card.value.trim();
      const email = e.target.email.value.trim();
      const msg = el.querySelector('#hpc-auth-msg');
      msg.className = 'hpc-msg';
      msg.textContent = 'Verifying legacy card envelope...';
      window.HpcTelemetry?.track('signin_started', { method: 'legacy_card' });
      const r = await api('/v1/auth/redeem-legacy-card', { method: 'POST', body: { card, email } });
      if (!r.ok) {
        msg.className = 'hpc-msg err';
        msg.textContent = r.data.message || 'Card redemption failed';
        return;
      }
      if (r.data.token) setToken(r.data.token);
      msg.textContent = 'Legacy card migrated! Unlocking content...';
      await refreshSession();
      setTimeout(() => el.classList.remove('open'), 600);
    };
    return el;
  }

  function switchAuthTab(tab) {
    const el = ensureAuthModal();
    el.querySelectorAll('.hpc-tab').forEach((b) => b.classList.toggle('active', b.dataset.tab === tab));
    el.querySelector('#hpc-magic-form').style.display = tab === 'magic' ? 'block' : 'none';
    el.querySelector('#hpc-legacy-form').style.display = tab === 'legacy' ? 'block' : 'none';
    el.querySelector('#hpc-auth-msg').textContent = '';
  }

  function openAuthModal(tab = 'magic') {
    const el = ensureAuthModal();
    switchAuthTab(tab);
    el.classList.add('open');
  }

  function launchCheckout(plan = 'pro_yearly') {
    window.HpcTelemetry?.track('checkout_clicked', { plan });
    const email = state.me?.user?.email || '';
    const priceId = config.paddlePrices?.[plan];
    if (window.Paddle && config.paddleClientToken && priceId) {
      window.Paddle.Checkout.open({
        items: [{ priceId, quantity: 1 }],
        customer: email ? { email } : undefined,
        customData: { email, plan },
      });
      return;
    }
    const baseUrl = config.checkoutUrls?.[plan];
    if (!baseUrl) {
      openAuthModal('magic');
      return;
    }
    const u = new URL(baseUrl, window.location.origin);
    if (email) u.searchParams.set('checkout[email]', email);
    u.searchParams.set('checkout[custom][plan]', plan);
    window.open(u.toString(), '_blank', 'noopener');
  }

  async function unlockAll() {
    const nodes = document.querySelectorAll('[data-pro-slug]');
    for (const node of nodes) {
      const slug = node.getAttribute('data-pro-slug');
      if (!slug) continue;
      const r = await api(`/v1/content/${encodeURIComponent(slug)}`);
      if (r.ok && r.data?.html) {
        node.innerHTML = r.data.html;
        node.classList.add('hpc-pro-unlocked');
      } else {
        node.innerHTML = `
          <div class="hpc-pro-gate">
            <strong>Pro Content Locked (${esc(slug)})</strong>
            <p style="margin:6px 0 12px">Sign in with an active Pro/Team plan, or migrate your legacy Weidian/Xianyu VIP card.</p>
            <div style="display:flex;gap:8px;flex-wrap:wrap">
              <button type="button" class="hpc-btn" data-act="signin">Sign In</button>
              <button type="button" class="hpc-btn secondary" data-act="legacy">Migrate Legacy Card</button>
              <button type="button" class="hpc-btn secondary" data-act="upgrade">Upgrade to Pro</button>
            </div>
          </div>`;
        node.querySelector('[data-act="signin"]').onclick = () => openAuthModal('magic');
        node.querySelector('[data-act="legacy"]').onclick = () => openAuthModal('legacy');
        node.querySelector('[data-act="upgrade"]').onclick = () => launchCheckout('pro_yearly');
      }
    }
  }

  async function renderDashboardContent(drawer) {
    const me = state.me;
    if (!me) return;
    const keysRes = await api('/v1/keys');
    state.keys = keysRes.ok ? keysRes.data.keys || [] : [];

    const activeKeys = state.keys.filter((k) => !k.revoked_at);
    const sub = me.subscription;
    const team = me.team;

    drawer.innerHTML = `
      <div class="hpc-row">
        <strong style="font-size:16px">Account & Agent API</strong>
        <button type="button" class="hpc-btn secondary" id="hpc-dash-close">Close</button>
      </div>
      <div class="hpc-card">
        <div><strong>${esc(me.user.email)}</strong></div>
        <div class="hpc-muted" style="margin-top:4px">
          Plan: <b>${esc(me.entitlement?.active ? me.entitlement.plan : 'Free')}</b>
          ${me.entitlement?.expires_at ? ` · until ${esc(me.entitlement.expires_at.slice(0, 10))}` : ''}
        </div>
        <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:10px">
          ${!me.entitlement?.active ? `<button type="button" class="hpc-btn" id="hpc-up-pro">Upgrade Pro</button>
            <button type="button" class="hpc-btn secondary" id="hpc-up-team">Team Plan</button>` : ''}
          ${sub?.portal_url ? `<a class="hpc-btn secondary" target="_blank" rel="noopener" href="${esc(sub.portal_url)}">Billing Portal</a>` : ''}
          ${sub?.invoice_url ? `<a class="hpc-btn secondary" target="_blank" rel="noopener" href="${esc(sub.invoice_url)}">Invoice</a>` : ''}
        </div>
      </div>
      <div class="hpc-card">
        <div class="hpc-row">
          <div><strong>Agent API Credits</strong><div>$${(me.credits?.balance_usd ?? 0).toFixed(4)} USD</div></div>
          <button type="button" class="hpc-btn" id="hpc-topup-btn">Top Up</button>
        </div>
      </div>
      ${team ? `
      <div class="hpc-card">
        <strong>Team Seats (${team.seats_used}/${team.seats_total})</strong>
        <form id="hpc-team-form" style="display:flex;gap:6px;margin:8px 0">
          <input class="hpc-input" style="margin:0" type="email" name="email" required placeholder="teammate@company.com" />
          <button type="submit" class="hpc-btn">Add</button>
        </form>
        ${team.members.map((m) => `
          <div class="hpc-row" style="margin:6px 0">
            <span>${esc(m.member_email)} (${esc(m.status)})</span>
            <button type="button" class="hpc-btn danger" data-rm-member="${esc(m.member_email)}">Remove</button>
          </div>`).join('')}
      </div>` : ''}
      <div class="hpc-card">
        <strong>API Keys (MCP / Kernel Grader)</strong>
        <form id="hpc-key-form" style="display:flex;gap:6px;margin:8px 0">
          <input class="hpc-input" style="margin:0" type="text" name="label" placeholder="Key label (e.g. cursor-mcp)" />
          <button type="submit" class="hpc-btn">Create</button>
        </form>
        ${state.lastCreatedKey ? `<div class="hpc-code">Save now (shown once): ${esc(state.lastCreatedKey)}</div>` : ''}
        ${activeKeys.map((k) => `
          <div class="hpc-row" style="margin:6px 0">
            <span><code>${esc(k.key_prefix)}...</code> · ${esc(k.label)}</span>
            <button type="button" class="hpc-btn danger" data-rm-key="${esc(k.id)}">Revoke</button>
          </div>`).join('') || '<div class="hpc-muted">No active API keys yet.</div>'}
      </div>
      <button type="button" class="hpc-btn secondary" id="hpc-logout-btn" style="width:100%">Sign Out</button>
    `;

    drawer.querySelector('#hpc-dash-close').onclick = () => closeDashboard();
    drawer.querySelector('#hpc-up-pro')?.addEventListener('click', () => launchCheckout('pro_yearly'));
    drawer.querySelector('#hpc-up-team')?.addEventListener('click', () => launchCheckout('team_yearly'));
    drawer.querySelector('#hpc-topup-btn')?.addEventListener('click', () => launchCheckout('credits_pack'));
    drawer.querySelector('#hpc-logout-btn').onclick = () => logout();

    drawer.querySelector('#hpc-key-form').onsubmit = async (e) => {
      e.preventDefault();
      const label = e.target.label.value.trim() || 'default';
      const r = await api('/v1/keys', { method: 'POST', body: { label } });
      if (r.ok) {
        state.lastCreatedKey = r.data.key;
        await renderDashboardContent(drawer);
      }
    };
    drawer.querySelectorAll('[data-rm-key]').forEach((btn) => {
      btn.onclick = async () => {
        await api(`/v1/keys/${encodeURIComponent(btn.dataset.rmKey)}`, { method: 'DELETE' });
        state.lastCreatedKey = null;
        await renderDashboardContent(drawer);
      };
    });
    drawer.querySelector('#hpc-team-form')?.addEventListener('submit', async (e) => {
      e.preventDefault();
      await api('/v1/team/members', { method: 'POST', body: { email: e.target.email.value.trim() } });
      await refreshSession();
      await renderDashboardContent(drawer);
    });
    drawer.querySelectorAll('[data-rm-member]').forEach((btn) => {
      btn.onclick = async () => {
        await api(`/v1/team/members/${encodeURIComponent(btn.dataset.rmMember)}`, { method: 'DELETE' });
        await refreshSession();
        await renderDashboardContent(drawer);
      };
    });
  }

  function closeDashboard() {
    document.getElementById('hpc-dash-backdrop')?.classList.remove('open');
  }

  async function openDashboard() {
    if (!state.me) return openAuthModal('magic');
    let el = document.getElementById('hpc-dash-backdrop');
    if (!el) {
      el = document.createElement('div');
      el.id = 'hpc-dash-backdrop';
      el.className = 'hpc-backdrop hpc-drawer-wrap';
      el.innerHTML = `<div class="hpc-drawer" role="dialog" aria-modal="true"></div>`;
      el.addEventListener('click', (e) => { if (e.target === el) closeDashboard(); });
      document.body.appendChild(el);
    }
    el.classList.add('open');
    await renderDashboardContent(el.querySelector('.hpc-drawer'));
  }

  async function verifyMagicToken(token) {
    const r = await api(`/v1/auth/verify?token=${encodeURIComponent(token)}`);
    if (r.ok && r.data.token) {
      setToken(r.data.token);
      await refreshSession();
      return true;
    }
    return false;
  }

  async function refreshSession() {
    const r = await api('/v1/me');
    state.me = r.ok ? r.data : null;
    if (!r.ok && r.status === 401) setToken('');
    renderPill();
    await unlockAll();
  }

  async function logout() {
    await api('/v1/auth/logout', { method: 'POST' });
    setToken('');
    state.me = null;
    state.lastCreatedKey = null;
    closeDashboard();
    renderPill();
    await unlockAll();
  }

  async function subscribeNewsletter(email, source = 'web') {
    return api('/v1/newsletter/subscribe', { method: 'POST', body: { email, source } });
  }

  async function init() {
    injectStyles();
    if (window.Paddle && config.paddleClientToken) {
      window.Paddle.Initialize({ token: config.paddleClientToken });
    }
    const params = new URLSearchParams(window.location.search);
    const urlToken = params.get('auth_token') || params.get('token');
    if (urlToken) {
      await verifyMagicToken(urlToken);
      params.delete('auth_token');
      params.delete('token');
      const next = window.location.pathname + (params.toString() ? `?${params}` : '') + window.location.hash;
      window.history.replaceState({}, document.title, next);
    } else {
      await refreshSession();
    }
  }

  window.HpcBilling = {
    init,
    openAuthModal,
    openDashboard,
    launchCheckout,
    unlockAll,
    logout,
    subscribeNewsletter,
  };

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
