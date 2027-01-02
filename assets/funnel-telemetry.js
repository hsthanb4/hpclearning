/**
 * hpclearning Privacy-Respecting Conversion Funnel Telemetry (<4KB, zero PII).
 * Respects Do Not Track / GPC; sends beacons to GA4 gtag (if loaded) and
 * window.HPC_BILLING_API_BASE + '/v1/telemetry/event' (if configured).
 */
(function () {
  'use strict';

  var ALLOWED = {
    calculator_run: 1,
    report_copied: 1,
    pricing_viewed: 1,
    ld_email_copied: 1,
    checkout_clicked: 1,
    signin_started: 1,
    mcp_tool_called: 1,
    http_402_triggered: 1,
    credits_purchased: 1,
  };
  var BLOCKED_KEYS = { email: 1, phone: 1, ip: 1, password: 1, token: 1, api_key: 1, secret: 1 };
  var SESSION_KEY = 'hpc_ft_sid';
  var scriptEl = document.currentScript;
  var memSid = '';

  function isDntEnabled() {
    return (
      navigator.doNotTrack === '1' ||
      window.doNotTrack === '1' ||
      navigator.msDoNotTrack === '1' ||
      navigator.globalPrivacyControl === true
    );
  }

  function getSessionId() {
    try {
      var sid = sessionStorage.getItem(SESSION_KEY);
      if (sid) return sid;
      sid = 's_' + Date.now().toString(36) + '_' + Math.random().toString(36).slice(2, 10);
      sessionStorage.setItem(SESSION_KEY, sid);
      return sid;
    } catch (_) {
      if (!memSid) memSid = 's_' + Date.now().toString(36) + '_' + Math.random().toString(36).slice(2, 10);
      return memSid;
    }
  }

  function cleanProps(raw) {
    var out = {};
    if (!raw || typeof raw !== 'object') return out;
    var keys = Object.keys(raw);
    for (var i = 0; i < keys.length; i++) {
      var k = keys[i];
      if (BLOCKED_KEYS[k.toLowerCase()]) continue;
      var v = raw[k];
      if (typeof v === 'string') out[k] = v.slice(0, 128);
      else if (typeof v === 'number' || typeof v === 'boolean') out[k] = v;
    }
    return out;
  }

  function getApiBase() {
    var base = window.HPC_BILLING_API_BASE || (scriptEl && scriptEl.dataset && scriptEl.dataset.apiBase) || '';
    return String(base).trim().replace(/\/+$/, '');
  }

  function track(eventName, props) {
    if (!ALLOWED[eventName] || isDntEnabled()) return false;
    var clean = cleanProps(props);
    var path = (window.location && window.location.pathname) || '/';
    var dispatched = false;

    if (typeof window.gtag === 'function') {
      try {
        window.gtag('event', eventName, Object.assign({ page_path: path }, clean));
        dispatched = true;
      } catch (_) {}
    }

    var apiBase = getApiBase();
    if (apiBase) {
      var url = apiBase + '/v1/telemetry/event';
      var body = JSON.stringify({
        event_name: eventName,
        session_id: getSessionId(),
        path: path,
        props: clean,
      });
      try {
        if (typeof fetch === 'function') {
          fetch(url, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: body,
            keepalive: true,
            mode: 'cors',
          }).catch(function () {});
          dispatched = true;
        } else if (navigator.sendBeacon) {
          navigator.sendBeacon(url, new Blob([body], { type: 'application/json' }));
          dispatched = true;
        }
      } catch (_) {}
    }

    return dispatched;
  }

  document.addEventListener(
    'click',
    function (e) {
      var el = e.target && e.target.closest ? e.target.closest('[data-hpc-event]') : null;
      if (!el) return;
      var name = el.getAttribute('data-hpc-event');
      var plan = el.getAttribute('data-hpc-plan');
      track(name, plan ? { plan: plan } : undefined);
    },
    true,
  );

  window.HpcTelemetry = Object.freeze({
    track: track,
    isDntEnabled: isDntEnabled,
    allowedEvents: Object.keys(ALLOWED),
  });
})();
