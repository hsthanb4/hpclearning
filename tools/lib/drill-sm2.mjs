/**
 * Pure deterministic SM-2 spaced repetition scheduler for Staff AI Infra interview drills.
 * Zero external dependencies; safe for browser ESM and Node.js test execution.
 */

export const MS_PER_DAY = 86_400_000;
export const DEFAULT_EASE_FACTOR = 2.5;
export const MIN_EASE_FACTOR = 1.3;

export const VALID_RATINGS = Object.freeze(['again', 'hard', 'good', 'easy']);

const RATING_QUALITY = Object.freeze({
  again: 1,
  hard: 3,
  good: 4,
  easy: 5,
});

function round2(n) {
  return Math.round(n * 100) / 100;
}

export function createInitialCardState(nowMs = Date.now()) {
  return {
    repetitions: 0,
    intervalDays: 0,
    easeFactor: DEFAULT_EASE_FACTOR,
    lapses: 0,
    dueAt: nowMs,
    lastReviewedAt: null,
    lastRating: null,
  };
}

/**
 * Compute next SM-2 card state immutably.
 * - again (q=1): reset repetitions to 0, due immediately (intervalDays = 0), increment lapses
 * - hard  (q=3): gentle growth (1d if new, else max(1, round(interval * 1.2))), ef -= 0.15
 * - good  (q=4): canonical SM-2 (1d -> 6d -> round(interval * ef)), ef unchanged
 * - easy  (q=5): accelerated growth (4d -> 8d -> max(interval + 1, round(interval * ef * 1.3))), ef += 0.15
 */
export function reviewCard(prevState, rating, nowMs = Date.now()) {
  if (!Object.prototype.hasOwnProperty.call(RATING_QUALITY, rating)) {
    throw new RangeError(`Invalid SM-2 rating "${rating}". Expected one of: ${VALID_RATINGS.join(', ')}`);
  }

  const base = prevState || createInitialCardState(nowMs);
  const prevReps = Number(base.repetitions) || 0;
  const prevInterval = Number(base.intervalDays) || 0;
  const prevEf = Math.max(MIN_EASE_FACTOR, Number(base.easeFactor) || DEFAULT_EASE_FACTOR);
  const prevLapses = Number(base.lapses) || 0;

  let repetitions;
  let intervalDays;
  let easeFactor;
  let lapses = prevLapses;

  if (rating === 'again') {
    repetitions = 0;
    intervalDays = 0;
    lapses += 1;
    easeFactor = Math.max(MIN_EASE_FACTOR, round2(prevEf - 0.2));
  } else if (rating === 'hard') {
    repetitions = prevReps + 1;
    intervalDays = prevReps === 0 ? 1 : Math.max(1, Math.round(prevInterval * 1.2));
    easeFactor = Math.max(MIN_EASE_FACTOR, round2(prevEf - 0.15));
  } else if (rating === 'good') {
    repetitions = prevReps + 1;
    if (prevReps === 0) intervalDays = 1;
    else if (prevReps === 1) intervalDays = 6;
    else intervalDays = Math.max(prevInterval + 1, Math.round(prevInterval * prevEf));
    easeFactor = round2(prevEf);
  } else {
    // easy
    repetitions = prevReps + 1;
    if (prevReps === 0) intervalDays = 4;
    else if (prevReps === 1) intervalDays = 8;
    else intervalDays = Math.max(prevInterval + 2, Math.round(prevInterval * prevEf * 1.3));
    easeFactor = Math.max(MIN_EASE_FACTOR, round2(prevEf + 0.15));
  }

  return {
    repetitions,
    intervalDays,
    easeFactor,
    lapses,
    dueAt: nowMs + intervalDays * MS_PER_DAY,
    lastReviewedAt: nowMs,
    lastRating: rating,
  };
}

export function isCardDue(state, nowMs = Date.now()) {
  if (!state || state.lastReviewedAt === null) return true;
  return Number(state.dueAt) <= nowMs;
}

export function previewNextIntervals(state, nowMs = Date.now()) {
  const out = {};
  for (const rating of VALID_RATINGS) {
    out[rating] = reviewCard(state, rating, nowMs).intervalDays;
  }
  return out;
}

export function formatIntervalLabel(days, lang = 'en') {
  if (days <= 0) return lang === 'zh' ? '立即重练' : 'Now';
  if (days === 1) return lang === 'zh' ? '1 天' : '1d';
  if (days < 30) return lang === 'zh' ? `${days} 天` : `${days}d`;
  const months = +(days / 30).toFixed(1);
  return lang === 'zh' ? `${months} 月` : `${months}mo`;
}

export function selectReviewQueue(cards, progressMap = {}, filters = {}, nowMs = Date.now()) {
  const company = filters.company || 'All';
  const topic = filters.topic || 'All';
  const dueOnly = Boolean(filters.dueOnly);

  const filtered = cards.filter((card) => {
    if (company !== 'All' && !card.companies.includes(company)) return false;
    if (topic !== 'All' && card.topic !== topic) return false;
    if (dueOnly && !isCardDue(progressMap[card.id], nowMs)) return false;
    return true;
  });

  // Sort order: lapsed/overdue reviewed cards -> unseen new cards -> future scheduled cards by dueAt
  const rankBucket = (card) => {
    const st = progressMap[card.id];
    if (!st || st.lastReviewedAt === null) return 1;
    return isCardDue(st, nowMs) ? 0 : 2;
  };

  return filtered.slice().sort((a, b) => {
    const ba = rankBucket(a);
    const bb = rankBucket(b);
    if (ba !== bb) return ba - bb;
    const sa = progressMap[a.id];
    const sb = progressMap[b.id];
    if (ba !== 1 && sa && sb && sa.dueAt !== sb.dueAt) {
      return sa.dueAt - sb.dueAt;
    }
    return a.id.localeCompare(b.id);
  });
}

export function summarizeProgress(cards, progressMap = {}, nowMs = Date.now()) {
  let reviewed = 0;
  let mastered = 0;
  let dueToday = 0;
  let newCards = 0;
  let easeSum = 0;

  for (const card of cards) {
    const st = progressMap[card.id];
    if (!st || st.lastReviewedAt === null) {
      newCards += 1;
      dueToday += 1;
      continue;
    }
    reviewed += 1;
    easeSum += Number(st.easeFactor) || DEFAULT_EASE_FACTOR;
    if (st.repetitions >= 2 && st.intervalDays >= 6) mastered += 1;
    if (isCardDue(st, nowMs)) dueToday += 1;
  }

  return {
    total: cards.length,
    reviewed,
    mastered,
    dueToday,
    newCards,
    avgEase: reviewed > 0 ? round2(easeSum / reviewed) : DEFAULT_EASE_FACTOR,
  };
}
