/**
 * Deterministic Simulation & Math Kernel for HPC / AI Infra Interactive Micro-Labs.
 * Pure ES module with zero DOM dependencies (browser + Node test parity).
 *
 * Labs:
 * 1. Shared Memory 32-Bank Conflict & Warp Coalescing Simulator
 * 2. FlashAttention Online Softmax Step-by-Step Pipeline & HBM IO Accounting
 * 3. Pipeline Parallelism Spacetime Gantt Scheduler (GPipe, 1F1B, Interleaved 1F1B, ZeroBubble-H1)
 * 4. PagedAttention Block Table, Radix Prefix Sharing & Continuous Batching Allocator
 */

export const NUM_BANKS = 32;
export const WARP_SIZE = 32;
export const BANK_WIDTH_BYTES = 4;

// ============================================================================
// LAB 1: Shared Memory 32-Bank Conflict & Warp Coalescing
// ============================================================================

function computePhysicalIndex(t, stride, layout, tileRow, tileCol) {
  const logicalLinear = tileRow * 32 + tileCol + t * stride;
  const row = Math.floor(logicalLinear / 32);
  const col = logicalLinear % 32;

  if (layout === 'pad1') {
    return { row, col, physicalIdx: row * 33 + col, swizzledCol: col };
  }
  if (layout === 'xor_swizzle') {
    const swizzledCol = col ^ (row & 31);
    return { row, col, physicalIdx: row * 32 + swizzledCol, swizzledCol };
  }
  return { row, col, physicalIdx: logicalLinear, swizzledCol: col };
}

function buildBankCudaSnippet(layout, elementBytes, stride, tileRow, tileCol) {
  const ctype = elementBytes === 2 ? 'half' : elementBytes === 8 ? 'double' : 'float';
  const accessComment =
    stride === 32
      ? `// Column access (stride=32, col=${tileCol})`
      : stride === 1
        ? `// Unit-stride row access (row=${tileRow})`
        : `// Strided access (stride=${stride}, base=(${tileRow},${tileCol}))`;

  if (layout === 'pad1') {
    return [
      `__shared__ ${ctype} smem[32][33]; // +1 col padding breaks 32-bank aliasing`,
      `int tid = threadIdx.x; // warp lane 0..31`,
      accessComment,
      `int idx = ${tileRow} * 32 + ${tileCol} + tid * ${stride};`,
      `int row = idx >> 5, col = idx & 31;`,
      `${ctype} val = smem[row][col]; // pitch = 33 -> bank = (row + col) % 32`,
    ].join('\n');
  }
  if (layout === 'xor_swizzle') {
    return [
      `__shared__ ${ctype} smem[32][32]; // Zero extra SMEM via XOR swizzle`,
      `int tid = threadIdx.x; // warp lane 0..31`,
      accessComment,
      `int idx = ${tileRow} * 32 + ${tileCol} + tid * ${stride};`,
      `int row = idx >> 5, col = idx & 31;`,
      `${ctype} val = smem[row][col ^ (row & 31)]; // bijective bank map`,
    ].join('\n');
  }
  return [
    `__shared__ ${ctype} smem[32][32]; // Naive 32-wide row pitch`,
    `int tid = threadIdx.x; // warp lane 0..31`,
    accessComment,
    `int idx = ${tileRow} * 32 + ${tileCol} + tid * ${stride};`,
    `int row = idx >> 5, col = idx & 31;`,
    `${ctype} val = smem[row][col]; // bank = (idx * ${elementBytes} / 4) % 32`,
  ].join('\n');
}

function evaluatePhaseConflicts(wordAccesses) {
  const bankWords = Array.from({ length: NUM_BANKS }, () => new Set());
  for (const { bankId, wordAddr } of wordAccesses) {
    bankWords[bankId].add(wordAddr);
  }
  let maxWay = 1;
  for (let b = 0; b < NUM_BANKS; b++) {
    if (bankWords[b].size > maxWay) maxWay = bankWords[b].size;
  }
  return { maxWay, bankWords };
}

export function simulateBankConflicts({
  stride = 32,
  elementBytes = 4,
  layout = 'naive',
  tileRow = 0,
  tileCol = 0,
} = {}) {
  const s = Math.max(1, Math.min(64, Math.round(stride)));
  const elemBytes = elementBytes === 2 || elementBytes === 8 ? elementBytes : 4;
  const r0 = Math.max(0, Math.min(31, Math.round(tileRow)));
  const c0 = Math.max(0, Math.min(31, Math.round(tileCol)));

  const threads = [];
  const banks = Array.from({ length: NUM_BANKS }, (_, bankId) => ({
    bankId,
    threads: [],
    distinctWords: 0,
    conflictWay: 0,
  }));

  const phase0 = [];
  const phase1 = [];

  for (let tid = 0; tid < WARP_SIZE; tid++) {
    const { row, col, physicalIdx, swizzledCol } = computePhysicalIndex(tid, s, layout, r0, c0);
    const byteAddr = physicalIdx * elemBytes;

    if (elemBytes === 8) {
      const w0 = Math.floor(byteAddr / BANK_WIDTH_BYTES);
      const w1 = w0 + 1;
      const b0 = w0 % NUM_BANKS;
      const b1 = w1 % NUM_BANKS;
      const targetPhase = tid < 16 ? phase0 : phase1;
      targetPhase.push({ tid, bankId: b0, wordAddr: w0 });
      targetPhase.push({ tid, bankId: b1, wordAddr: w1 });

      threads.push({ tid, row, col, swizzledCol, physicalIdx, byteAddr, wordAddr: w0, bankId: b0, bankIds: [b0, b1] });
      banks[b0].threads.push({ tid, wordAddr: w0, physicalIdx, row, col, half: tid < 16 ? 0 : 1 });
      banks[b1].threads.push({ tid, wordAddr: w1, physicalIdx, row, col, half: tid < 16 ? 0 : 1 });
    } else {
      const wordAddr = Math.floor(byteAddr / BANK_WIDTH_BYTES);
      const bankId = wordAddr % NUM_BANKS;
      phase0.push({ tid, bankId, wordAddr });

      threads.push({ tid, row, col, swizzledCol, physicalIdx, byteAddr, wordAddr, bankId, bankIds: [bankId] });
      banks[bankId].threads.push({ tid, wordAddr, physicalIdx, row, col, half: 0 });
    }
  }

  let maxConflictWay;
  let replayTransactions;
  let idealTransactions;

  if (elemBytes === 8) {
    const res0 = evaluatePhaseConflicts(phase0);
    const res1 = evaluatePhaseConflicts(phase1);
    idealTransactions = 2;
    replayTransactions = res0.maxWay + res1.maxWay;
    maxConflictWay = Math.max(res0.maxWay, res1.maxWay);
    for (let b = 0; b < NUM_BANKS; b++) {
      const way = Math.max(res0.bankWords[b].size, res1.bankWords[b].size);
      banks[b].distinctWords = way;
      banks[b].conflictWay = way;
    }
  } else {
    const res = evaluatePhaseConflicts(phase0);
    idealTransactions = 1;
    replayTransactions = res.maxWay;
    maxConflictWay = res.maxWay;
    for (let b = 0; b < NUM_BANKS; b++) {
      const way = res.bankWords[b].size;
      banks[b].distinctWords = way;
      banks[b].conflictWay = way;
    }
  }

  const effectiveBandwidthPct = (idealTransactions / replayTransactions) * 100;
  const activeBanks = banks.filter((b) => b.threads.length > 0).length;
  const broadcastBanks = banks.filter((b) => b.threads.length > 1 && b.distinctWords === 1).length;

  return {
    params: { stride: s, elementBytes: elemBytes, layout, tileRow: r0, tileCol: c0 },
    banks,
    threads,
    maxConflictWay,
    replayTransactions,
    idealTransactions,
    effectiveBandwidthPct,
    activeBanks,
    broadcastBanks,
    isConflictFree: maxConflictWay === 1,
    cudaSnippet: buildBankCudaSnippet(layout, elemBytes, s, r0, c0),
  };
}

/**
 * Global Memory Warp Coalescing & 32B L2 Sector / 128B L1 Cache-Line Simulator.
 * Demonstrates why 1 line of index striding (stride=1 vs stride=32) degrades effective HBM bus
 * utilization from 100% down to 12.5% (8x over-fetch on 4B float loads).
 */
export function simulateWarpCoalescing({
  stride = 1,
  elementBytes = 4,
  offsetElements = 0,
} = {}) {
  const s = Math.max(1, Math.min(64, Math.round(stride)));
  const elemBytes = elementBytes === 2 || elementBytes === 8 ? elementBytes : 4;
  const off = Math.max(0, Math.min(63, Math.round(offsetElements)));
  const SECTOR_BYTES = 32;
  const CACHELINE_BYTES = 128;

  const sectorSet = new Set();
  const cacheLineSet = new Set();
  const sectorMap = new Map();
  const threads = [];

  for (let tid = 0; tid < WARP_SIZE; tid++) {
    const elemIdx = off + tid * s;
    const byteAddr = elemIdx * elemBytes;
    const sectorId = Math.floor(byteAddr / SECTOR_BYTES);
    const cacheLineId = Math.floor(byteAddr / CACHELINE_BYTES);
    sectorSet.add(sectorId);
    cacheLineSet.add(cacheLineId);
    if (!sectorMap.has(sectorId)) sectorMap.set(sectorId, []);
    sectorMap.get(sectorId).push(tid);
    threads.push({ tid, elemIdx, byteAddr, sectorId, cacheLineId });
  }

  const requestedBytes = WARP_SIZE * elemBytes;
  const idealSectors = Math.ceil(requestedBytes / SECTOR_BYTES);
  const sectorsTouched = sectorSet.size;
  const cacheLinesTouched = cacheLineSet.size;
  const fetchedBytes = sectorsTouched * SECTOR_BYTES;
  const effectiveBusUtilizationPct = Number(((requestedBytes / fetchedBytes) * 100).toFixed(1));
  const overfetchFactor = Number((fetchedBytes / requestedBytes).toFixed(2));
  const isCoalesced = sectorsTouched === idealSectors;

  const sectors = Array.from(sectorMap.entries())
    .sort((a, b) => a[0] - b[0])
    .map(([sectorId, lanes]) => ({ sectorId, lanes }));

  return {
    params: { stride: s, elementBytes: elemBytes, offsetElements: off },
    requestedBytes,
    fetchedBytes,
    idealSectors,
    sectorsTouched,
    cacheLinesTouched,
    effectiveBusUtilizationPct,
    overfetchFactor,
    isCoalesced,
    sectors,
    threads,
  };
}

// ============================================================================
// LAB 2: FlashAttention Online Softmax Step-by-Step Pipeline
// ============================================================================

function mulberry32(seed) {
  let a = seed >>> 0;
  return function next() {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Exact 2-pass reference softmax weighted sum + FlashAttention tiled Online Softmax stepper.
 * Numerically stable across extreme logit ranges (e.g. [-500, +500]).
 */
export function runOnlineSoftmaxTiles({ scores, values, tileSize = 64, activeKeyCount = null }) {
  const n = scores.length;
  const bc = Math.max(1, Math.round(tileSize));
  const limit = activeKeyCount == null ? n : Math.max(1, Math.min(n, Math.round(activeKeyCount)));
  const vDim = Array.isArray(values[0]) ? values[0].length : 1;
  const getVal = (idx, c) => (Array.isArray(values[idx]) ? values[idx][c] : values[idx]);

  // Reference exact 2-pass safe softmax over active (non-causally-masked) keys [0..limit-1]
  let refMax = -Infinity;
  for (let i = 0; i < limit; i++) {
    if (scores[i] > refMax) refMax = scores[i];
  }
  let refDenom = 0;
  const refExp = new Float64Array(limit);
  for (let i = 0; i < limit; i++) {
    const e = Math.exp(scores[i] - refMax);
    refExp[i] = e;
    refDenom += e;
  }
  const refOutput = new Array(vDim).fill(0);
  for (let i = 0; i < limit; i++) {
    const w = refExp[i] / refDenom;
    for (let c = 0; c < vDim; c++) {
      refOutput[c] += w * getVal(i, c);
    }
  }

  // FlashAttention tiled online softmax (1-pass streaming over K_j, V_j tiles; skips upper-triangular causal tiles)
  let m = -Infinity;
  let l = 0;
  const oAcc = new Array(vDim).fill(0);
  const steps = [];
  const numTiles = Math.ceil(n / bc);
  let activeTiles = 0;
  let skippedTiles = 0;

  for (let j = 0; j < numTiles; j++) {
    const start = j * bc;
    const end = Math.min(n, start + bc);

    if (start >= limit) {
      skippedTiles++;
      const oNormalized = l > 0 ? oAcc.map((v) => v / l) : new Array(vDim).fill(0);
      let maxErrVsFinal = 0;
      for (let c = 0; c < vDim; c++) {
        const err = Math.abs(oNormalized[c] - refOutput[c]);
        if (err > maxErrVsFinal) maxErrVsFinal = err;
      }
      steps.push({
        tileIndex: j,
        keyStart: start,
        keyEnd: end - 1,
        tileLen: end - start,
        skipped: true,
        mOld: m,
        tileMax: -Infinity,
        mNew: m,
        rescaleFactor: 1,
        lOld: l,
        tileSum: 0,
        lNew: l,
        oNormalized,
        maxErrVsFinal,
      });
      continue;
    }

    activeTiles++;
    const effEnd = Math.min(end, limit);
    let tileMax = -Infinity;
    for (let k = start; k < effEnd; k++) {
      if (scores[k] > tileMax) tileMax = scores[k];
    }

    const mOld = m;
    const lOld = l;
    const mNew = Math.max(mOld, tileMax);
    const rescaleFactor = mOld === -Infinity ? 0 : Math.exp(mOld - mNew);

    let tileSum = 0;
    const tileWeightedV = new Array(vDim).fill(0);
    for (let k = start; k < effEnd; k++) {
      const p = Math.exp(scores[k] - mNew);
      tileSum += p;
      for (let c = 0; c < vDim; c++) {
        tileWeightedV[c] += p * getVal(k, c);
      }
    }

    const lNew = rescaleFactor * lOld + tileSum;
    for (let c = 0; c < vDim; c++) {
      oAcc[c] = rescaleFactor * oAcc[c] + tileWeightedV[c];
    }
    const oNormalized = oAcc.map((v) => v / lNew);

    let maxErrVsFinal = 0;
    for (let c = 0; c < vDim; c++) {
      const err = Math.abs(oNormalized[c] - refOutput[c]);
      if (err > maxErrVsFinal) maxErrVsFinal = err;
    }

    steps.push({
      tileIndex: j,
      keyStart: start,
      keyEnd: end - 1,
      tileLen: effEnd - start,
      skipped: false,
      mOld,
      tileMax,
      mNew,
      rescaleFactor,
      lOld,
      tileSum,
      lNew,
      oNormalized,
      maxErrVsFinal,
    });

    m = mNew;
    l = lNew;
  }

  const finalStep = steps[steps.length - 1];
  return {
    numTiles,
    activeTiles,
    skippedTiles,
    activeKeyCount: limit,
    refMax,
    refDenom,
    refOutput,
    finalOutput: finalStep ? finalStep.oNormalized : [],
    maxAbsError: finalStep ? finalStep.maxErrVsFinal : 0,
    steps,
  };
}

export function simulateFlashAttention({
  seqLen = 4096,
  headDim = 128,
  br = 64,
  bc = 64,
  causal = true,
  bytesPerElem = 2,
  logitSpan = 14,
  seed = 1337,
} = {}) {
  const N = Math.max(64, Math.round(seqLen));
  const d = headDim === 64 ? 64 : 128;
  const Br = Math.max(16, Math.round(br));
  const Bc = Math.max(16, Math.round(bc));
  const b = bytesPerElem;

  const Tr = Math.ceil(N / Br);
  const Tc = Math.ceil(N / Bc);

  // Standard Eager Attention HBM IO per head (BF16 Q,K,V,O + FP32 S materialization + BF16 P):
  // Read Q,K (2Ndb) + Write S (4N^2) + Read S (4N^2) + Write P (2N^2) + Read P (2N^2) + Read V (Ndb) + Write O (Ndb)
  const standardIoBytes = 4 * N * d * b + 12 * N * N;

  // FlashAttention-2 HBM IO per head (outer loop over Tr Q-blocks, inner loop streams K_j, V_j):
  // Read Q once (Ndb), Write O once (Ndb), Write LSE (4N), Stream K,V across Tr Q-blocks.
  // Note: Br controls Tr = ceil(N/Br) (number of HBM K/V passes), while Bc controls Tc = ceil(N/Bc)
  // (inner-loop tile granularity, S_ij/K_j/V_j SRAM footprint, and Online Softmax rescaling cadence).
  // With causal masking, average K/V tiles processed per Q block is (Tr + 1) / (2 * Tr) * N.
  const kvPassFactor = causal ? (Tr + 1) / 2 : Tr;
  const flashIoBytes = 2 * N * d * b + 2 * N * d * b * kvPassFactor + 4 * N;

  const standardIoMB = standardIoBytes / (1024 * 1024);
  const flashIoMB = flashIoBytes / (1024 * 1024);
  const ioReductionMultiple = standardIoBytes / flashIoBytes;
  const ioRatio = flashIoBytes / standardIoBytes;

  // On-chip SRAM footprint per threadblock: Q_i(Br*d*b) + K_j(Bc*d*b) + V_j(Bc*d*b) + S_ij(Br*Bc*4) + O_i(Br*d*4)
  const sramBytes = (Br * d + 2 * Bc * d) * b + (Br * Bc + Br * d) * 4;
  const sramKB = sramBytes / 1024;
  const hopperSramLimitKB = 228;

  // Representative mid-sequence query block Q_i so causal masking visibly skips upper-triangular K/V blocks
  const qBlockIdx = Math.floor(Tr / 2);
  const activeKeyCount = causal ? Math.min(N, (qBlockIdx + 1) * Br) : N;
  const activeTileBound = Math.ceil(activeKeyCount / Bc);

  // Run genuine Online Softmax across Tc tiles (skipping upper-triangular tiles when causal=true)
  const rng = mulberry32(seed);
  const scores = new Float64Array(N);
  const values = new Array(N);
  // Inject realistic attention spikes inside the active tile range so rescaling factors visibly jump
  const spikeTile1 = Math.max(1, Math.floor(activeTileBound * 0.35));
  const spikeTile2 = Math.max(spikeTile1 + 1, Math.floor(activeTileBound * 0.75));

  for (let i = 0; i < N; i++) {
    const tIdx = Math.floor(i / Bc);
    let logit = (rng() - 0.5) * logitSpan;
    if (tIdx === spikeTile1 && i % Bc === 3) logit += logitSpan * 0.55;
    if (tIdx === spikeTile2 && i % Bc === 7) logit += logitSpan * 0.9;
    scores[i] = logit;
    values[i] = [
      Number((rng() * 2 - 1).toFixed(4)),
      Number((rng() * 2 - 1).toFixed(4)),
      Number((rng() * 2 - 1).toFixed(4)),
      Number((rng() * 2 - 1).toFixed(4)),
    ];
  }

  const online = runOnlineSoftmaxTiles({ scores, values, tileSize: Bc, activeKeyCount });

  return {
    params: { seqLen: N, headDim: d, br: Br, bc: Bc, causal, bytesPerElem: b },
    Tr,
    Tc,
    qBlockIdx,
    activeKeyCount,
    activeTiles: online.activeTiles,
    skippedTiles: online.skippedTiles,
    standardIoBytes,
    flashIoBytes,
    standardIoMB,
    flashIoMB,
    ioReductionMultiple,
    ioRatio,
    sramKB,
    hopperSramLimitKB,
    fitsHopperSram: sramKB <= hopperSramLimitKB,
    online,
  };
}

// ============================================================================
// LAB 3: Pipeline Parallelism Spacetime Gantt Scheduler
// ============================================================================

function buildStageOrderInterleaved(stages, microbatches, chunks) {
  const fwdOrder = Array.from({ length: stages }, () => []);
  const bwdOrder = Array.from({ length: stages }, () => []);

  for (let gStart = 0; gStart < microbatches; gStart += stages) {
    const gEnd = Math.min(microbatches, gStart + stages);
    for (let v = 0; v < chunks; v++) {
      for (let m = gStart; m < gEnd; m++) {
        for (let s = 0; s < stages; s++) {
          fwdOrder[s].push({ m, v });
        }
      }
    }
    for (let v = chunks - 1; v >= 0; v--) {
      for (let m = gStart; m < gEnd; m++) {
        for (let s = 0; s < stages; s++) {
          bwdOrder[s].push({ m, v });
        }
      }
    }
  }
  return { fwdOrder, bwdOrder };
}

function simulateGPipe(P, M) {
  // Normalized time units: F = 1u, B = 2u (dX 1u + dW 1u), matching ZeroBubble-H1 (F=1, B=1, W=1)
  const events = [];
  for (let s = 0; s < P; s++) {
    for (let m = 0; m < M; m++) {
      const fStart = s + m;
      events.push({ stage: s, microbatch: m, chunk: 0, phase: 'F', start: fStart, end: fStart + 1 });
    }
    const bBase = M + (P - 1) + 2 * (P - 1 - s);
    for (let m = 0; m < M; m++) {
      const bStart = bBase + 2 * m;
      events.push({ stage: s, microbatch: m, chunk: 0, phase: 'B', start: bStart, end: bStart + 2 });
    }
  }
  const totalTime = 3 * (M + P - 1);
  const usefulTimePerStage = 3 * M;
  const theoreticalBubble = (P - 1) / (M + P - 1);
  return { events, totalTime, usefulTimePerStage, theoreticalBubble, peakActivations: M, timeScale: 1 };
}

function simulate1F1B(P, M) {
  // Normalized time units: F = 1u, B = 2u (dX 1u + dW 1u), directly comparable to ZeroBubble-H1
  const events = [];
  const fDone = Array.from({ length: M }, () => new Int32Array(P).fill(-1));
  const bDone = Array.from({ length: M }, () => new Int32Array(P).fill(-1));
  const nextF = new Int32Array(P).fill(0);
  const nextB = new Int32Array(P).fill(0);
  const inFlight = new Int32Array(P).fill(0);
  const busyUntil = new Int32Array(P).fill(0);
  let peakActivations = 0;
  let remaining = 2 * P * M;
  let t = 0;

  while (remaining > 0) {
    const completions = [];
    for (let s = 0; s < P; s++) {
      if (busyUntil[s] > t) continue;

      const mB = nextB[s];
      const bReady =
        mB < M &&
        fDone[mB][s] !== -1 &&
        fDone[mB][s] <= t &&
        (s === P - 1 || (bDone[mB][s + 1] !== -1 && bDone[mB][s + 1] <= t));

      const mF = nextF[s];
      const maxInFlight = P - s;
      const fReady =
        mF < M &&
        inFlight[s] < maxInFlight &&
        (s === 0 || (fDone[mF][s - 1] !== -1 && fDone[mF][s - 1] <= t));

      if (bReady) {
        events.push({ stage: s, microbatch: mB, chunk: 0, phase: 'B', start: t, end: t + 2 });
        completions.push({ type: 'B', s, m: mB, end: t + 2 });
        busyUntil[s] = t + 2;
        nextB[s]++;
        inFlight[s]--;
        remaining--;
      } else if (fReady) {
        events.push({ stage: s, microbatch: mF, chunk: 0, phase: 'F', start: t, end: t + 1 });
        completions.push({ type: 'F', s, m: mF, end: t + 1 });
        busyUntil[s] = t + 1;
        nextF[s]++;
        inFlight[s]++;
        if (inFlight[s] > peakActivations) peakActivations = inFlight[s];
        remaining--;
      }
    }
    for (const c of completions) {
      if (c.type === 'F') fDone[c.m][c.s] = c.end;
      else bDone[c.m][c.s] = c.end;
    }
    t++;
    if (t > 15 * (M + P) + 50) throw new Error('1F1B scheduler stalled');
  }

  const totalTime = Math.max(...busyUntil);
  const usefulTimePerStage = 3 * M;
  const theoreticalBubble = (P - 1) / (M + P - 1);
  return { events, totalTime, usefulTimePerStage, theoreticalBubble, peakActivations, timeScale: 1 };
}

function simulateInterleaved1F1B(P, M, V) {
  // Normalized time units: F_chunk = 1/V u (1 tick), B_chunk = 2/V u (2 ticks) -> 3M useful work/stage
  const { fwdOrder, bwdOrder } = buildStageOrderInterleaved(P, M, V);
  const totalVStages = P * V;
  const fDone = Array.from({ length: M }, () => new Int32Array(totalVStages).fill(-1));
  const bDone = Array.from({ length: M }, () => new Int32Array(totalVStages).fill(-1));

  const fIdx = new Int32Array(P).fill(0);
  const bIdx = new Int32Array(P).fill(0);
  const inFlightChunks = new Int32Array(P).fill(0);
  const busyUntil = new Int32Array(P).fill(0);
  const lastPhase = Array(P).fill('F');
  let peakChunks = 0;

  const events = [];
  let remaining = 2 * P * V * M;
  let tick = 0;

  while (remaining > 0) {
    const completions = [];
    for (let s = 0; s < P; s++) {
      if (busyUntil[s] > tick) continue;

      let bReady = false;
      let bTask = null;
      if (bIdx[s] < bwdOrder[s].length) {
        const { m, v } = bwdOrder[s][bIdx[s]];
        const vStage = v * P + s;
        const fReadySelf = fDone[m][vStage] !== -1 && fDone[m][vStage] <= tick;
        const bPrevReady =
          vStage === totalVStages - 1 || (bDone[m][vStage + 1] !== -1 && bDone[m][vStage + 1] <= tick);
        if (fReadySelf && bPrevReady) {
          bReady = true;
          bTask = { m, v, vStage };
        }
      }

      let fReady = false;
      let fTask = null;
      if (fIdx[s] < fwdOrder[s].length) {
        const { m, v } = fwdOrder[s][fIdx[s]];
        const vStage = v * P + s;
        const fPrevReady = vStage === 0 || (fDone[m][vStage - 1] !== -1 && fDone[m][vStage - 1] <= tick);
        if (fPrevReady) {
          fReady = true;
          fTask = { m, v, vStage };
        }
      }

      // True 1F1B alternation when both F and B are ready (prevents B-bursts from starving next chunk F)
      const chooseF = fReady && (!bReady || lastPhase[s] === 'B');
      const chooseB = bReady && !chooseF;

      if (chooseB) {
        events.push({
          stage: s,
          microbatch: bTask.m,
          chunk: bTask.v,
          phase: 'B',
          start: tick / V,
          end: (tick + 2) / V,
        });
        completions.push({ type: 'B', m: bTask.m, vStage: bTask.vStage, end: tick + 2 });
        busyUntil[s] = tick + 2;
        bIdx[s]++;
        inFlightChunks[s]--;
        lastPhase[s] = 'B';
        remaining--;
      } else if (chooseF) {
        events.push({
          stage: s,
          microbatch: fTask.m,
          chunk: fTask.v,
          phase: 'F',
          start: tick / V,
          end: (tick + 1) / V,
        });
        completions.push({ type: 'F', m: fTask.m, vStage: fTask.vStage, end: tick + 1 });
        busyUntil[s] = tick + 1;
        fIdx[s]++;
        inFlightChunks[s]++;
        lastPhase[s] = 'F';
        if (inFlightChunks[s] > peakChunks) peakChunks = inFlightChunks[s];
        remaining--;
      }
    }

    for (const c of completions) {
      if (c.type === 'F') fDone[c.m][c.vStage] = c.end;
      else bDone[c.m][c.vStage] = c.end;
    }
    tick++;
    if (tick > 30 * V * (M + P) + 100) throw new Error('Interleaved 1F1B scheduler stalled');
  }

  const totalTime = Math.max(...busyUntil) / V;
  const usefulTimePerStage = 3 * M;
  const theoreticalBubble = (P - 1) / (V * M + P - 1);
  // Each virtual chunk holds 1/V of a stage's activation memory
  const peakActivations = Number((peakChunks / V).toFixed(2));
  return { events, totalTime, usefulTimePerStage, theoreticalBubble, peakActivations, timeScale: V };
}

function simulateZeroBubbleH1(P, M) {
  // Qi et al. (ICLR 2024) ZeroBubble-H1: unit costs F=1, B=1, W=1, per-stage activation cap = P
  const events = [];
  const fDone = Array.from({ length: M }, () => new Int32Array(P).fill(-1));
  const bDone = Array.from({ length: M }, () => new Int32Array(P).fill(-1));
  const nextF = new Int32Array(P).fill(0);
  const nextB = new Int32Array(P).fill(0);
  const pendingW = Array.from({ length: P }, () => []);
  const retained = new Int32Array(P).fill(0);
  const lastPhase = Array(P).fill('');
  let peakActivations = 0;
  let remaining = 3 * P * M;
  let t = 0;

  while (remaining > 0) {
    const completions = [];
    for (let s = 0; s < P; s++) {
      const mB = nextB[s];
      const bReady =
        mB < M &&
        fDone[mB][s] !== -1 &&
        fDone[mB][s] <= t &&
        (s === P - 1 || (bDone[mB][s + 1] !== -1 && bDone[mB][s + 1] <= t));

      const mF = nextF[s];
      const fDepReady = mF < M && (s === 0 || (fDone[mF][s - 1] !== -1 && fDone[mF][s - 1] <= t));
      const fAllowed = fDepReady && retained[s] < P;
      const wReady = pendingW[s].length > 0;

      // ZB-H1 priority (keeps per-stage retained <= P and avoids B starving W->F steady state):
      // 1) If at memory cap (retained === P) and W is ready, run W immediately to free a slot for F
      // 2) If W just freed a slot and F is ready, launch F immediately to sustain the 3-tick F-B-W cadence
      // 3) Otherwise run B (critical backward path) > F (forward fill) > W (bubble/cooldown fill)
      let choice = null;
      if (retained[s] >= P && wReady && mF < M) choice = 'W';
      else if (lastPhase[s] === 'W' && fAllowed) choice = 'F';
      else if (bReady) choice = 'B';
      else if (fAllowed) choice = 'F';
      else if (wReady) choice = 'W';

      if (choice === 'B') {
        events.push({ stage: s, microbatch: mB, chunk: 0, phase: 'B', start: t, end: t + 1 });
        completions.push({ type: 'B', s, m: mB, end: t + 1 });
        nextB[s]++;
        lastPhase[s] = 'B';
        remaining--;
      } else if (choice === 'F') {
        events.push({ stage: s, microbatch: mF, chunk: 0, phase: 'F', start: t, end: t + 1 });
        completions.push({ type: 'F', s, m: mF, end: t + 1 });
        nextF[s]++;
        retained[s]++;
        lastPhase[s] = 'F';
        if (retained[s] > peakActivations) peakActivations = retained[s];
        remaining--;
      } else if (choice === 'W') {
        const mW = pendingW[s].shift();
        events.push({ stage: s, microbatch: mW, chunk: 0, phase: 'W', start: t, end: t + 1 });
        retained[s]--;
        lastPhase[s] = 'W';
        remaining--;
      }
    }

    for (const c of completions) {
      if (c.type === 'F') fDone[c.m][c.s] = c.end;
      else {
        bDone[c.m][c.s] = c.end;
        pendingW[c.s].push(c.m);
      }
    }
    t++;
    if (t > 12 * (M + P) + 50) throw new Error('ZeroBubble-H1 scheduler stalled');
  }

  const totalTime = t;
  const usefulTimePerStage = 3 * M;
  const theoreticalBubble = (P - 1) / (3 * M + P - 1);
  return { events, totalTime, usefulTimePerStage, theoreticalBubble, peakActivations, timeScale: 1 };
}

export function simulatePipelineSchedule({
  schedule = '1f1b',
  stages = 4,
  microbatches = 8,
  chunks = 2,
} = {}) {
  const P = Math.max(2, Math.min(8, Math.round(stages)));
  const M = Math.max(2, Math.min(24, Math.round(microbatches)));
  const V = schedule === 'interleaved_1f1b' ? Math.max(2, Math.min(4, Math.round(chunks))) : 1;

  let res;
  if (schedule === 'gpipe') res = simulateGPipe(P, M);
  else if (schedule === 'interleaved_1f1b') res = simulateInterleaved1F1B(P, M, V);
  else if (schedule === 'zerobubble_h1') res = simulateZeroBubbleH1(P, M);
  else res = simulate1F1B(P, M);

  const simulatedBubble = (res.totalTime - res.usefulTimePerStage) / res.totalTime;
  const memoryVsGPipe = res.peakActivations / M;

  return {
    params: { schedule, stages: P, microbatches: M, chunks: V },
    events: res.events,
    totalTime: res.totalTime,
    usefulTimePerStage: res.usefulTimePerStage,
    simulatedBubblePct: simulatedBubble * 100,
    theoreticalBubblePct: res.theoreticalBubble * 100,
    peakActivations: res.peakActivations,
    memoryVsGPipe,
  };
}

/**
 * Verifies zero stage overlaps and zero F -> B -> W or cross-stage dependency violations.
 */
export function validatePipelineSchedule(sim) {
  const { stages: P, microbatches: M, chunks: V, schedule } = sim.params;
  const eps = 1e-9;
  const byStage = Array.from({ length: P }, () => []);
  const fMap = new Map();
  const bMap = new Map();
  const wMap = new Map();

  for (const ev of sim.events) {
    byStage[ev.stage].push(ev);
    const key = `${ev.microbatch}:${ev.chunk}:${ev.stage}`;
    if (ev.phase === 'F') fMap.set(key, ev);
    else if (ev.phase === 'B') bMap.set(key, ev);
    else if (ev.phase === 'W') wMap.set(key, ev);
  }

  const violations = [];
  for (let s = 0; s < P; s++) {
    byStage[s].sort((a, b) => a.start - b.start);
    for (let i = 1; i < byStage[s].length; i++) {
      if (byStage[s][i].start + eps < byStage[s][i - 1].end) {
        violations.push(`Stage ${s} overlap between ticks ${byStage[s][i - 1].end} and ${byStage[s][i].start}`);
      }
    }
  }

  for (let m = 0; m < M; m++) {
    for (let v = 0; v < V; v++) {
      for (let s = 0; s < P; s++) {
        const f = fMap.get(`${m}:${v}:${s}`);
        const b = bMap.get(`${m}:${v}:${s}`);
        if (!f || !b) {
          violations.push(`Missing F or B for m=${m}, v=${v}, s=${s}`);
          continue;
        }
        if (b.start + eps < f.end) {
          violations.push(`B starts before F finishes for m=${m}, v=${v}, s=${s}`);
        }
        const vStage = v * P + s;
        if (vStage > 0) {
          const prevV = Math.floor((vStage - 1) / P);
          const prevS = (vStage - 1) % P;
          const fPrev = fMap.get(`${m}:${prevV}:${prevS}`);
          if (fPrev && f.start + eps < fPrev.end) {
            violations.push(`F dependency violated at m=${m}, v=${v}, s=${s}`);
          }
        }
        if (vStage < P * V - 1) {
          const nextV = Math.floor((vStage + 1) / P);
          const nextS = (vStage + 1) % P;
          const bNext = bMap.get(`${m}:${nextV}:${nextS}`);
          if (bNext && b.start + eps < bNext.end) {
            violations.push(`B dependency violated at m=${m}, v=${v}, s=${s}`);
          }
        }
        if (schedule === 'zerobubble_h1') {
          const w = wMap.get(`${m}:${v}:${s}`);
          if (!w) violations.push(`Missing W for m=${m}, s=${s}`);
          else if (w.start + eps < b.end) violations.push(`W starts before B finishes for m=${m}, s=${s}`);
        }
      }
    }
  }

  return { valid: violations.length === 0, violations };
}

// ============================================================================
// LAB 4: PagedAttention Block Table, Radix Prefix Sharing & Continuous Batching
// ============================================================================

const REQ_COLORS = ['#1d4ed8', '#0284c7', '#4f46e5', '#059669', '#d97706', '#dc2626', '#7c3aed', '#0d9488'];

export function createPagedSimState({
  totalBlocks = 32,
  blockSize = 16,
  maxSeqLen = 128,
  sharedPrefixTokens = 32,
} = {}) {
  const blocks = Math.max(8, Math.min(64, Math.round(totalBlocks)));
  const bSize = Math.max(4, Math.min(64, Math.round(blockSize)));
  const maxLen = Math.max(bSize * 2, Math.round(maxSeqLen));
  const prefixTokens = Math.min(maxLen - bSize, Math.max(bSize, Math.round(sharedPrefixTokens)));
  const prefixBlocksCount = Math.floor(prefixTokens / bSize);

  return {
    config: {
      totalBlocks: blocks,
      blockSize: bSize,
      maxSeqLen: maxLen,
      sharedPrefixTokens: prefixBlocksCount * bSize,
      prefixBlocksCount,
    },
    nextReqId: 1,
    stepCount: 0,
    // PagedAttention + Radix Prefix pool
    physicalBlocks: Array.from({ length: blocks }, (_, id) => ({
      id,
      status: 'free',
      refCount: 0,
      isPrefix: false,
      prefixSlot: -1,
      ownerIds: [],
      tokensUsed: 0,
    })),
    prefixBlockIds: [], // Shared Radix system-prompt physical block IDs when cached
    pagedRequests: [],
    pagedOomCount: 0,
    pagedPreemptCount: 0,
    // Legacy Contiguous Static Allocator (reserves maxSeqLen / blockSize contiguous blocks)
    legacySlots: Array.from({ length: blocks }, (_, id) => ({
      id,
      reqId: null,
      state: 'free', // 'free' | 'used' | 'wasted'
    })),
    legacyRequests: [],
    legacyOomCount: 0,
    eventLog: [],
  };
}

function cloneState(state) {
  return {
    ...state,
    physicalBlocks: state.physicalBlocks.map((b) => ({ ...b, ownerIds: [...b.ownerIds] })),
    prefixBlockIds: [...state.prefixBlockIds],
    pagedRequests: state.pagedRequests.map((r) => ({ ...r, pageTable: [...r.pageTable] })),
    legacySlots: state.legacySlots.map((s) => ({ ...s })),
    legacyRequests: state.legacyRequests.map((r) => ({ ...r })),
    eventLog: [...state.eventLog],
  };
}

function pickFreePhysicalBlock(physicalBlocks, preferSpreadIdx) {
  const freeIds = [];
  for (let i = 0; i < physicalBlocks.length; i++) {
    if (physicalBlocks[i].status === 'free') freeIds.push(i);
  }
  if (freeIds.length === 0) return -1;
  // Deterministic stride pick across free list to illustrate realistic non-contiguous allocation
  return freeIds[(preferSpreadIdx * 3) % freeIds.length];
}

function syncLegacySlotUsage(next) {
  const { blockSize } = next.config;
  for (const slot of next.legacySlots) {
    slot.reqId = null;
    slot.state = 'free';
  }
  for (const req of next.legacyRequests) {
    const usedBlocks = Math.ceil(req.tokens / blockSize);
    for (let i = 0; i < req.reservedBlocks; i++) {
      const slot = next.legacySlots[req.startBlock + i];
      slot.reqId = req.id;
      slot.state = i < usedBlocks ? 'used' : 'wasted';
    }
  }
}

function findContiguousRange(legacySlots, needed) {
  let run = 0;
  for (let i = 0; i < legacySlots.length; i++) {
    if (legacySlots[i].state === 'free') {
      run++;
      if (run === needed) return i - needed + 1;
    } else {
      run = 0;
    }
  }
  return -1;
}

export function addPagedRequest(state, { sharedPrefix = false, promptTokens = null } = {}) {
  const next = cloneState(state);
  const { blockSize, maxSeqLen, prefixBlocksCount, sharedPrefixTokens } = next.config;
  const reqId = next.nextReqId++;
  const color = REQ_COLORS[(reqId - 1) % REQ_COLORS.length];
  const initialTokens =
    promptTokens !== null
      ? Math.max(1, Math.min(maxSeqLen, Math.round(promptTokens)))
      : sharedPrefix
        ? sharedPrefixTokens + 10
        : 20 + ((reqId * 7) % 18);

  // 1. Legacy Contiguous Static Allocation: must reserve full maxSeqLen upfront
  const legacyNeed = Math.ceil(maxSeqLen / blockSize);
  const startBlock = findContiguousRange(next.legacySlots, legacyNeed);
  let legacyAdmitted = false;
  if (startBlock !== -1) {
    next.legacyRequests.push({
      id: reqId,
      color,
      sharedPrefix,
      tokens: initialTokens,
      maxSeqLen,
      startBlock,
      reservedBlocks: legacyNeed,
    });
    syncLegacySlotUsage(next);
    legacyAdmitted = true;
  } else {
    next.legacyOomCount++;
  }

  // 2. PagedAttention + Radix Prefix Sharing
  let pagedAdmitted = false;
  const pageTable = [];
  const totalBlocksNeeded = Math.ceil(initialTokens / blockSize);
  const canReusePrefix = sharedPrefix && next.prefixBlockIds.length === prefixBlocksCount;
  const reusablePrefixBlocks = canReusePrefix ? prefixBlocksCount : 0;
  const newBlocksNeeded = totalBlocksNeeded - reusablePrefixBlocks;
  const freeCount = next.physicalBlocks.filter((b) => b.status === 'free').length;

  if (freeCount >= newBlocksNeeded) {
    let remainingTokens = initialTokens;

    if (canReusePrefix) {
      for (const bid of next.prefixBlockIds) {
        const blk = next.physicalBlocks[bid];
        blk.refCount++;
        blk.ownerIds.push(reqId);
        pageTable.push(bid);
        remainingTokens = Math.max(0, remainingTokens - blockSize);
      }
    }

    for (let i = reusablePrefixBlocks; i < totalBlocksNeeded; i++) {
      const bid = pickFreePhysicalBlock(next.physicalBlocks, reqId + i);
      const blk = next.physicalBlocks[bid];
      const isPrefixBlk = sharedPrefix && i < prefixBlocksCount;
      const usedHere = Math.min(blockSize, remainingTokens);
      blk.status = 'allocated';
      blk.refCount = 1;
      blk.isPrefix = isPrefixBlk;
      blk.prefixSlot = isPrefixBlk ? i : -1;
      blk.ownerIds = [reqId];
      blk.tokensUsed = usedHere;
      remainingTokens = Math.max(0, remainingTokens - usedHere);
      pageTable.push(bid);
      if (isPrefixBlk) next.prefixBlockIds.push(bid);
    }

    next.pagedRequests.push({
      id: reqId,
      color,
      sharedPrefix,
      prefixHits: reusablePrefixBlocks,
      tokens: initialTokens,
      maxSeqLen,
      pageTable,
    });
    pagedAdmitted = true;
  } else {
    next.pagedOomCount++;
  }

  next.eventLog.unshift({
    type: 'add',
    reqId,
    sharedPrefix,
    prefixHit: canReusePrefix,
    legacyAdmitted,
    pagedAdmitted,
  });
  if (next.eventLog.length > 8) next.eventLog.pop();
  return next;
}

export function stepPagedDecode(state, deltaTokens = 4) {
  const next = cloneState(state);
  const { blockSize } = next.config;
  const step = Math.max(1, Math.round(deltaTokens));
  next.stepCount++;

  // Advance legacy requests
  for (const req of next.legacyRequests) {
    req.tokens = Math.min(req.maxSeqLen, req.tokens + step);
  }
  syncLegacySlotUsage(next);

  // Advance PagedAttention requests (allocate new physical blocks on demand)
  let newlyAllocated = 0;
  for (const req of next.pagedRequests) {
    if (req.tokens >= req.maxSeqLen) continue;
    const targetTokens = Math.min(req.maxSeqLen, req.tokens + step);
    const neededBlocks = Math.ceil(targetTokens / blockSize);

    while (req.pageTable.length < neededBlocks) {
      const bid = pickFreePhysicalBlock(next.physicalBlocks, req.id + next.stepCount + req.pageTable.length);
      if (bid === -1) {
        next.pagedPreemptCount++;
        break;
      }
      const blk = next.physicalBlocks[bid];
      blk.status = 'allocated';
      blk.refCount = 1;
      blk.isPrefix = false;
      blk.prefixSlot = -1;
      blk.ownerIds = [req.id];
      blk.tokensUsed = 0;
      req.pageTable.push(bid);
      newlyAllocated++;
    }

    const maxSupported = req.pageTable.length * blockSize;
    req.tokens = Math.min(targetTokens, maxSupported);

    // Update token fill on private blocks owned by this request
    let rem = req.tokens;
    for (const bid of req.pageTable) {
      const blk = next.physicalBlocks[bid];
      const fill = Math.min(blockSize, rem);
      if (!blk.isPrefix) blk.tokensUsed = fill;
      rem = Math.max(0, rem - fill);
    }
  }

  next.eventLog.unshift({ type: 'decode', deltaTokens: step, newlyAllocated });
  if (next.eventLog.length > 8) next.eventLog.pop();
  return next;
}

export function completeOldestPagedRequest(state) {
  const next = cloneState(state);
  let completedPagedId = null;
  let completedLegacyId = null;

  if (next.legacyRequests.length > 0) {
    const removed = next.legacyRequests.shift();
    completedLegacyId = removed.id;
    syncLegacySlotUsage(next);
  }

  if (next.pagedRequests.length > 0) {
    const removed = next.pagedRequests.shift();
    completedPagedId = removed.id;
    for (const bid of removed.pageTable) {
      const blk = next.physicalBlocks[bid];
      blk.refCount = Math.max(0, blk.refCount - 1);
      blk.ownerIds = blk.ownerIds.filter((id) => id !== removed.id);
      if (blk.refCount === 0) {
        blk.status = 'free';
        blk.isPrefix = false;
        blk.prefixSlot = -1;
        blk.tokensUsed = 0;
        next.prefixBlockIds = next.prefixBlockIds.filter((id) => id !== bid);
      }
    }
  }

  next.eventLog.unshift({ type: 'complete', completedPagedId, completedLegacyId });
  if (next.eventLog.length > 8) next.eventLog.pop();
  return next;
}

export function getPagedMetrics(state) {
  const { totalBlocks, blockSize } = state.config;
  const totalTokenCap = totalBlocks * blockSize;

  // Legacy metrics
  const legacyReservedBlocks = state.legacyRequests.reduce((acc, r) => acc + r.reservedBlocks, 0);
  const legacyReservedTokens = legacyReservedBlocks * blockSize;
  const legacyActiveTokens = state.legacyRequests.reduce((acc, r) => acc + r.tokens, 0);
  const legacyWastedTokens = Math.max(0, legacyReservedTokens - legacyActiveTokens);
  const legacyFragPct = legacyReservedTokens > 0 ? (legacyWastedTokens / legacyReservedTokens) * 100 : 0;

  // Paged metrics
  const allocatedBlocks = state.physicalBlocks.filter((b) => b.status === 'allocated').length;
  const freeBlocks = totalBlocks - allocatedBlocks;
  const sharedPrefixBlocks = state.physicalBlocks.filter((b) => b.isPrefix && b.refCount > 1).length;
  const prefixBlocksSaved = state.physicalBlocks.reduce(
    (acc, b) => acc + (b.isPrefix && b.refCount > 1 ? b.refCount - 1 : 0),
    0,
  );
  const pagedAllocatedTokens = allocatedBlocks * blockSize;
  const pagedLogicalTokens = state.pagedRequests.reduce((acc, r) => acc + r.tokens, 0);
  // Internal waste only occurs in the last partial block of each request
  const pagedWastedTokens = state.pagedRequests.reduce((acc, r) => {
    const rem = r.tokens % blockSize;
    return acc + (rem === 0 ? 0 : blockSize - rem);
  }, 0);
  const pagedTotalLogicalSlotTokens = pagedLogicalTokens + pagedWastedTokens;
  const pagedFragPct =
    pagedTotalLogicalSlotTokens > 0 ? (pagedWastedTokens / pagedTotalLogicalSlotTokens) * 100 : 0;

  const avgBlocksPerPagedReq =
    state.pagedRequests.length > 0 ? allocatedBlocks / state.pagedRequests.length : 2;
  const legacyMaxBatch = Math.floor(totalBlocks / Math.ceil(state.config.maxSeqLen / blockSize));
  const pagedEstMaxBatch = Math.floor(totalBlocks / Math.max(1, avgBlocksPerPagedReq));
  const capacityGainRatio = legacyMaxBatch > 0 ? pagedEstMaxBatch / legacyMaxBatch : 1;

  return {
    totalTokenCap,
    legacy: {
      activeRequests: state.legacyRequests.length,
      rejectedOom: state.legacyOomCount,
      reservedBlocks: legacyReservedBlocks,
      freeBlocks: totalBlocks - legacyReservedBlocks,
      activeTokens: legacyActiveTokens,
      reservedTokens: legacyReservedTokens,
      wastedTokens: legacyWastedTokens,
      fragPct: legacyFragPct,
      maxBatch: legacyMaxBatch,
    },
    paged: {
      activeRequests: state.pagedRequests.length,
      rejectedOom: state.pagedOomCount,
      preemptCount: state.pagedPreemptCount,
      allocatedBlocks,
      freeBlocks,
      sharedPrefixBlocks,
      prefixBlocksSaved,
      logicalTokens: pagedLogicalTokens,
      allocatedTokens: pagedAllocatedTokens,
      wastedTokens: pagedWastedTokens,
      fragPct: pagedFragPct,
      estMaxBatch: pagedEstMaxBatch,
      capacityGainRatio,
    },
  };
}
