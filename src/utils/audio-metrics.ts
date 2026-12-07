/**
 * Read-only audio measurement for renders that Premiere produced.
 *
 * Nothing here writes or alters media: it decodes a PCM WAV, measures it, and
 * returns numbers an agent can gate on. Loudness follows ITU-R BS.1770-4 /
 * EBU Tech 3341-3342 (K-weighting, 400 ms momentary blocks, absolute -70 LUFS
 * and relative -10 LU gates; LRA from 3 s short-term blocks, -20 LU relative
 * gate, 10th-95th percentile). True peak uses 4x windowed-sinc oversampling.
 */
import { closeSync, openSync, readSync, statSync } from 'node:fs';

export interface WavInfo {
  sampleRate: number;
  channels: number;
  bitsPerSample: number;
  format: 'int' | 'float';
  dataOffset: number;
  dataBytes: number;
  durationSeconds: number;
}

export interface DecodedAudio {
  info: WavInfo;
  startSeconds: number;
  channels: Float32Array[];
}

const DB_FLOOR = -150;
const db = (x: number): number => (x > 0 ? 20 * Math.log10(x) : DB_FLOOR);
const powDb = (p: number): number => (p > 0 ? 10 * Math.log10(p) : DB_FLOOR);
const r1 = (x: number): number => Math.round(x * 10) / 10;
const r2 = (x: number): number => Math.round(x * 100) / 100;

function readBytes(fd: number, offset: number, length: number): Buffer {
  const buf = Buffer.alloc(length);
  const n = readSync(fd, buf, 0, length, offset);
  return n === length ? buf : buf.subarray(0, n);
}

/** Parse RIFF/WAVE headers (PCM int 16/24/32, float 32/64, WAVE_FORMAT_EXTENSIBLE). */
export function readWavInfo(path: string): WavInfo {
  const fd = openSync(path, 'r');
  try {
    const size = statSync(path).size;
    const head = readBytes(fd, 0, 12);
    if (head.length < 12 || head.toString('ascii', 0, 4) !== 'RIFF' || head.toString('ascii', 8, 12) !== 'WAVE') {
      throw new Error('Not a RIFF/WAVE file. Render the sequence with a Waveform Audio (.wav) preset first.');
    }
    let pos = 12;
    let fmt: { tag: number; channels: number; rate: number; bits: number } | null = null;
    while (pos + 8 <= size) {
      const ch = readBytes(fd, pos, 8);
      const id = ch.toString('ascii', 0, 4);
      const len = ch.readUInt32LE(4);
      if (id === 'fmt ') {
        const f = readBytes(fd, pos + 8, Math.min(len, 40));
        let tag = f.readUInt16LE(0);
        if (tag === 0xfffe && f.length >= 26) tag = f.readUInt16LE(24);
        fmt = { tag, channels: f.readUInt16LE(2), rate: f.readUInt32LE(4), bits: f.readUInt16LE(14) };
      } else if (id === 'data') {
        if (!fmt) throw new Error('WAV data chunk appears before fmt chunk.');
        if (fmt.tag !== 1 && fmt.tag !== 3) throw new Error('Unsupported WAV encoding tag ' + fmt.tag + ' (PCM or IEEE float only).');
        const dataBytes = Math.min(len, size - pos - 8);
        const frameBytes = (fmt.bits / 8) * fmt.channels;
        return {
          sampleRate: fmt.rate,
          channels: fmt.channels,
          bitsPerSample: fmt.bits,
          format: fmt.tag === 3 ? 'float' : 'int',
          dataOffset: pos + 8,
          dataBytes,
          durationSeconds: dataBytes / frameBytes / fmt.rate,
        };
      }
      pos += 8 + len + (len % 2);
    }
    throw new Error('WAV file has no data chunk.');
  } finally {
    closeSync(fd);
  }
}

/** Decode a time window of a WAV into de-interleaved float channels. */
export function decodeWav(path: string, startSeconds = 0, durationSeconds?: number): DecodedAudio {
  const info = readWavInfo(path);
  const bps = info.bitsPerSample / 8;
  const frameBytes = bps * info.channels;
  const totalFrames = Math.floor(info.dataBytes / frameBytes);
  const startFrame = Math.max(0, Math.min(totalFrames, Math.round(startSeconds * info.sampleRate)));
  const wanted = durationSeconds === undefined ? totalFrames - startFrame : Math.round(durationSeconds * info.sampleRate);
  const frames = Math.max(0, Math.min(totalFrames - startFrame, wanted));
  const out = Array.from({ length: info.channels }, () => new Float32Array(frames));
  const fd = openSync(path, 'r');
  try {
    const chunkFrames = 1 << 16;
    for (let f0 = 0; f0 < frames; f0 += chunkFrames) {
      const n = Math.min(chunkFrames, frames - f0);
      const buf = readBytes(fd, info.dataOffset + (startFrame + f0) * frameBytes, n * frameBytes);
      const got = Math.floor(buf.length / frameBytes);
      for (let i = 0; i < got; i++) {
        for (let c = 0; c < info.channels; c++) {
          const o = i * frameBytes + c * bps;
          let v: number;
          if (info.format === 'float') v = bps === 4 ? buf.readFloatLE(o) : buf.readDoubleLE(o);
          else if (bps === 2) v = buf.readInt16LE(o) / 32768;
          else if (bps === 3) v = buf.readIntLE(o, 3) / 8388608;
          else if (bps === 4) v = buf.readInt32LE(o) / 2147483648;
          else v = (buf.readUInt8(o) - 128) / 128;
          out[c]![f0 + i] = v;
        }
      }
    }
  } finally {
    closeSync(fd);
  }
  return { info, startSeconds: startFrame / info.sampleRate, channels: out };
}

interface Biquad { b0: number; b1: number; b2: number; a1: number; a2: number }

function biquad(type: 'highshelf' | 'highpass' | 'lowpass', fc: number, q: number, fs: number, gainDb = 0): Biquad {
  const w0 = (2 * Math.PI * Math.min(fc, fs * 0.49)) / fs;
  const cos = Math.cos(w0);
  const alpha = Math.sin(w0) / (2 * q);
  let b0: number, b1: number, b2: number, a0: number, a1: number, a2: number;
  if (type === 'highshelf') {
    const A = Math.pow(10, gainDb / 40);
    const s = 2 * Math.sqrt(A) * alpha;
    b0 = A * (A + 1 + (A - 1) * cos + s);
    b1 = -2 * A * (A - 1 + (A + 1) * cos);
    b2 = A * (A + 1 + (A - 1) * cos - s);
    a0 = A + 1 - (A - 1) * cos + s;
    a1 = 2 * (A - 1 - (A + 1) * cos);
    a2 = A + 1 - (A - 1) * cos - s;
  } else if (type === 'highpass') {
    b0 = (1 + cos) / 2; b1 = -(1 + cos); b2 = (1 + cos) / 2;
    a0 = 1 + alpha; a1 = -2 * cos; a2 = 1 - alpha;
  } else {
    b0 = (1 - cos) / 2; b1 = 1 - cos; b2 = (1 - cos) / 2;
    a0 = 1 + alpha; a1 = -2 * cos; a2 = 1 - alpha;
  }
  return { b0: b0 / a0, b1: b1 / a0, b2: b2 / a0, a1: a1 / a0, a2: a2 / a0 };
}

function filter(x: Float32Array, stages: Biquad[]): Float32Array {
  let cur = x;
  for (const f of stages) {
    const y = new Float32Array(cur.length);
    let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
    for (let i = 0; i < cur.length; i++) {
      const xi = cur[i]!;
      const yi = f.b0 * xi + f.b1 * x1 + f.b2 * x2 - f.a1 * y1 - f.a2 * y2;
      x2 = x1; x1 = xi; y2 = y1; y1 = yi;
      y[i] = yi;
    }
    cur = y;
  }
  return cur;
}

/** K-weighting for any sample rate (libebur128 form; equals the BS.1770 table at 48 kHz). */
function kWeight(fs: number): Biquad[] {
  let K = Math.tan((Math.PI * 1681.974450955533) / fs);
  const Q1 = 0.7071752369554196;
  const Vh = Math.pow(10, 3.999843853973347 / 20);
  const Vb = Math.pow(Vh, 0.4996667741545416);
  let a0 = 1 + K / Q1 + K * K;
  const shelf: Biquad = { b0: (Vh + (Vb * K) / Q1 + K * K) / a0, b1: (2 * (K * K - Vh)) / a0, b2: (Vh - (Vb * K) / Q1 + K * K) / a0, a1: (2 * (K * K - 1)) / a0, a2: (1 - K / Q1 + K * K) / a0 };
  K = Math.tan((Math.PI * 38.13547087602444) / fs);
  const Q2 = 0.5003270373238773;
  a0 = 1 + K / Q2 + K * K;
  const hp: Biquad = { b0: 1, b1: -2, b2: 1, a1: (2 * (K * K - 1)) / a0, a2: (1 - K / Q2 + K * K) / a0 };
  return [shelf, hp];
}

/** Prefix sum of channel-weighted K-weighted power, for O(1) window energy. */
function loudnessPrefix(chs: Float32Array[], fs: number): Float64Array {
  const n = chs[0]?.length ?? 0;
  const pre = new Float64Array(n + 1);
  const weights = chs.map((_, i) => (chs.length > 4 && (i === 4 || i === 5) ? 1.41 : chs.length > 4 && i === 3 ? 0 : 1));
  const kw = chs.map((c) => filter(c, kWeight(fs)));
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let c = 0; c < kw.length; c++) { const v = kw[c]![i]!; s += weights[c]! * v * v; }
    pre[i + 1] = pre[i]! + s;
  }
  return pre;
}

const lufsOf = (meanPower: number): number => (meanPower > 0 ? -0.691 + 10 * Math.log10(meanPower) : DB_FLOOR);

function blockLoudness(pre: Float64Array, fs: number, blockS: number, hopS: number, from = 0, to = pre.length - 1): number[] {
  const len = Math.round(blockS * fs);
  const hop = Math.max(1, Math.round(hopS * fs));
  const out: number[] = [];
  for (let s = from; s + len <= to; s += hop) out.push(lufsOf((pre[s + len]! - pre[s]!) / len));
  return out;
}

function gatedIntegrated(blocks: number[]): number {
  const abs = blocks.filter((l) => l > -70);
  if (!abs.length) return DB_FLOOR;
  const meanP = (ls: number[]) => ls.reduce((a, l) => a + Math.pow(10, (l + 0.691) / 10), 0) / ls.length;
  const rel = lufsOf(meanP(abs)) - 10;
  const gated = abs.filter((l) => l > rel);
  return gated.length ? lufsOf(meanP(gated)) : DB_FLOOR;
}

function percentile(sorted: number[], p: number): number {
  if (!sorted.length) return NaN;
  const idx = Math.min(sorted.length - 1, Math.max(0, (p / 100) * (sorted.length - 1)));
  const lo = Math.floor(idx), hi = Math.ceil(idx);
  return sorted[lo]! + (sorted[hi]! - sorted[lo]!) * (idx - lo);
}

function loudnessRange(shortTerm: number[]): number {
  const abs = shortTerm.filter((l) => l > -70);
  if (abs.length < 2) return 0;
  const meanP = abs.reduce((a, l) => a + Math.pow(10, (l + 0.691) / 10), 0) / abs.length;
  const rel = lufsOf(meanP) - 20;
  const g = abs.filter((l) => l > rel).sort((a, b) => a - b);
  return percentile(g, 95) - percentile(g, 10);
}

/** Phase taps for 4x oversampling (Hann-windowed sinc, 24 taps per phase, unity DC gain). */
const TP_TAPS: number[][] = [1, 2, 3].map((p) => {
  const taps: number[] = [];
  for (let k = -12; k < 12; k++) {
    const t = k + p / 4;
    const sinc = Math.sin(Math.PI * t) / (Math.PI * t);
    const w = 0.5 * (1 + Math.cos((Math.PI * t) / 12.5));
    taps.push(sinc * w);
  }
  const sum = taps.reduce((a, b) => a + b, 0);
  return taps.map((v) => v / sum);
});

function truePeak(x: Float32Array, samplePeak: number): number {
  let tp = samplePeak;
  const gate = samplePeak * 0.5;
  for (let n = 12; n < x.length - 12; n++) {
    if (Math.abs(x[n]!) < gate && Math.abs(x[n + 1]!) < gate) continue;
    for (const taps of TP_TAPS) {
      let y = 0;
      for (let j = 0; j < 24; j++) y += x[n + 12 - j]! * taps[j]!; // k = j - 12  => x[n - k]
      const a = Math.abs(y);
      if (a > tp) tp = a;
    }
  }
  return tp;
}

export interface AnalyzeOptions {
  segments?: { label: string; start: number; end: number }[];
  maxEvents?: number;
  jumpThresholdLu?: number;
  transientProminenceDb?: number;
}

export const BANDS: [string, number, number][] = [
  ['sub_20_60', 20, 60],
  ['low_60_250', 60, 250],
  ['lowmid_250_2k', 250, 2000],
  ['presence_2k_5k', 2000, 5000],
  ['high_5k_10k', 5000, 10000],
  ['air_10k_20k', 10000, 20000],
];

/** Measure decoded audio. Every number is rounded so results stay small. */
export function analyzeDecoded(audio: DecodedAudio, opts: AnalyzeOptions = {}): Record<string, unknown> {
  const fs = audio.info.sampleRate;
  const chs = audio.channels;
  const n = chs[0]?.length ?? 0;
  const t0 = audio.startSeconds;
  const maxEvents = opts.maxEvents ?? 25;
  if (n < fs * 0.5) throw new Error('Need at least 0.5 s of audio to measure.');

  // Loudness
  const pre = loudnessPrefix(chs, fs);
  const momentary = blockLoudness(pre, fs, 0.4, 0.1);
  const shortTerm = blockLoudness(pre, fs, 3, 0.1);
  const integrated = gatedIntegrated(momentary);
  const lra = loudnessRange(shortTerm);

  // Peaks, RMS, clipping, stereo
  const perChannel = chs.map((c) => {
    let peak = 0, sq = 0, clipped = 0;
    for (let i = 0; i < c.length; i++) { const a = Math.abs(c[i]!); if (a > peak) peak = a; sq += a * a; if (a >= 0.999) clipped++; }
    return { peak, rms: Math.sqrt(sq / c.length), clipped, tp: truePeak(c, peak) };
  });
  let stereo: Record<string, number> | null = null;
  if (chs.length >= 2) {
    const L = chs[0]!, R = chs[1]!;
    let sl = 0, sr = 0, slr = 0, sm = 0, ss = 0;
    for (let i = 0; i < n; i++) {
      const l = L[i]!, r = R[i]!;
      sl += l * l; sr += r * r; slr += l * r;
      const m = (l + r) / 2, s = (l - r) / 2; sm += m * m; ss += s * s;
    }
    stereo = {
      correlation: r2(sl > 0 && sr > 0 ? slr / Math.sqrt(sl * sr) : 0),
      balanceDb: r1(powDb(sl / n) - powDb(sr / n)),
      sideToMidDb: r1(powDb(ss / n) - powDb(sm / n)),
    };
  }

  // Mono analysis signal
  const mono = new Float32Array(n);
  for (const c of chs) for (let i = 0; i < n; i++) mono[i] = mono[i]! + c[i]! / chs.length;

  // Noise floor + microdynamics (50 ms RMS blocks, 400 ms crest blocks)
  const blk = Math.round(0.05 * fs);
  const rmsDb: number[] = [];
  for (let s = 0; s + blk <= n; s += blk) {
    let q = 0; for (let i = s; i < s + blk; i++) q += mono[i]! * mono[i]!;
    rmsDb.push(powDb(q / blk));
  }
  const sortedRms = [...rmsDb].sort((a, b) => a - b);
  const noiseFloor = percentile(sortedRms, 10);
  const crestBlk = Math.round(0.4 * fs);
  const crests: number[] = [];
  for (let s = 0; s + crestBlk <= n; s += crestBlk) {
    let pk = 0, q = 0;
    for (let i = s; i < s + crestBlk; i++) { const a = Math.abs(mono[i]!); if (a > pk) pk = a; q += a * a; }
    const r = powDb(q / crestBlk);
    if (r > noiseFloor + 10) crests.push(db(pk) - r);
  }
  crests.sort((a, b) => a - b);

  // Band levels + HF envelope variability (the 5 kHz+ envelope is tied to tingle ratings)
  const total = mono.reduce((a, v) => a + v * v, 0) / n;
  const bands: Record<string, number> = {};
  let hfEnvStd = 0;
  for (const [name, lo, hi] of BANDS) {
    if (lo >= fs / 2) continue;
    const stages = [biquad('highpass', lo, Math.SQRT1_2, fs), biquad('highpass', lo, Math.SQRT1_2, fs)];
    if (hi < fs * 0.45) stages.push(biquad('lowpass', hi, Math.SQRT1_2, fs), biquad('lowpass', hi, Math.SQRT1_2, fs));
    const y = filter(mono, stages);
    let q = 0; for (let i = 0; i < n; i++) q += y[i]! * y[i]!;
    bands[name] = r1(powDb(q / n) - powDb(total));
    if (name === 'high_5k_10k') {
      const env: number[] = [];
      for (let s = 0; s + blk <= n; s += blk) { let e = 0; for (let i = s; i < s + blk; i++) e += y[i]! * y[i]!; const d = powDb(e / blk); if (d > -100) env.push(d); }
      const mean = env.reduce((a, b) => a + b, 0) / Math.max(1, env.length);
      hfEnvStd = Math.sqrt(env.reduce((a, b) => a + (b - mean) * (b - mean), 0) / Math.max(1, env.length));
    }
  }

  // Transient events on a 3 kHz high-passed signal: 1 ms peaks vs a 200 ms RMS baseline.
  const hp = filter(mono, [biquad('highpass', 3000, Math.SQRT1_2, fs), biquad('highpass', 3000, Math.SQRT1_2, fs)]);
  const hpPre = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) hpPre[i + 1] = hpPre[i]! + hp[i]! * hp[i]!;
  const ms = Math.max(1, Math.round(fs / 1000));
  const half = Math.round(0.1 * fs);
  const prom = opts.transientProminenceDb ?? 18;
  const events: { t: number; prominenceDb: number; widthMs: number }[] = [];
  let run: { start: number; peakDb: number; prominence: number; width: number } | null = null;
  for (let s = 0; s + ms <= n; s += ms) {
    let pk = 0; for (let i = s; i < s + ms; i++) { const a = Math.abs(hp[i]!); if (a > pk) pk = a; }
    const a = Math.max(0, s - half), b = Math.min(n, s + half);
    const base = Math.sqrt((hpPre[b]! - hpPre[a]!) / (b - a));
    const p = db(pk) - db(base);
    if (p >= prom && db(pk) > noiseFloor + 6) {
      if (run && s - (run.start + run.width * ms) <= 20 * ms) { run.width = Math.round((s - run.start) / ms) + 1; run.prominence = Math.max(run.prominence, p); }
      else { if (run) events.push({ t: r2(t0 + run.start / fs), prominenceDb: r1(run.prominence), widthMs: run.width }); run = { start: s, peakDb: db(pk), prominence: p, width: 1 }; }
    }
  }
  if (run) events.push({ t: r2(t0 + run.start / fs), prominenceDb: r1(run.prominence), widthMs: run.width });
  const shortImpulses = events.filter((e) => e.widthMs <= 2).length;

  // Digital silence (all channels below -90 dBFS for >= 20 ms) -- a dropout in room tone.
  const silences: { start: number; end: number }[] = [];
  const thr = Math.pow(10, -90 / 20);
  let sStart = -1;
  for (let i = 0; i <= n; i++) {
    const quiet = i < n && chs.every((c) => Math.abs(c[i]!) < thr);
    if (quiet && sStart < 0) sStart = i;
    if (!quiet && sStart >= 0) { if (i - sStart >= 0.02 * fs) silences.push({ start: r2(t0 + sStart / fs), end: r2(t0 + i / fs) }); sStart = -1; }
  }

  // Sudden loudness jumps: short-term (3 s, 1 s apart) and momentary spikes over the preceding 10 s.
  const jumpLu = opts.jumpThresholdLu ?? 6;
  const jumps: { t: number; deltaLu: number }[] = [];
  for (let i = 10; i < shortTerm.length; i += 10) {
    const a = shortTerm[i - 10]!, b = shortTerm[i]!;
    if (a > -70 && b > -70 && Math.abs(b - a) >= jumpLu) jumps.push({ t: r1(t0 + i * 0.1 + 3), deltaLu: r1(b - a) });
  }
  const spikes: { t: number; overLu: number }[] = [];
  for (let i = 100; i < momentary.length; i++) {
    const prev = momentary.slice(i - 100, i).filter((l) => l > -70).sort((a, b) => a - b);
    if (prev.length < 20) continue;
    const over = momentary[i]! - percentile(prev, 50);
    if (over >= 10 && (!spikes.length || t0 + i * 0.1 - spikes[spikes.length - 1]!.t > 1)) spikes.push({ t: r1(t0 + i * 0.1), overLu: r1(over) });
  }

  const segs = (opts.segments ?? []).map((sg) => {
    const a = Math.max(0, Math.round((sg.start - t0) * fs)), b = Math.min(n, Math.round((sg.end - t0) * fs));
    if (b - a < 0.4 * fs) return { label: sg.label, error: 'segment shorter than 400 ms or outside the analysed window' };
    const mom = blockLoudness(pre, fs, 0.4, 0.1, a, b);
    let pk = 0; for (const c of chs) for (let i = a; i < b; i++) { const v = Math.abs(c[i]!); if (v > pk) pk = v; }
    const segRms: number[] = [];
    for (let s = a; s + blk <= b; s += blk) { let q = 0; for (let i = s; i < s + blk; i++) q += mono[i]! * mono[i]!; segRms.push(powDb(q / blk)); }
    segRms.sort((x, y) => x - y);
    return { label: sg.label, start: sg.start, end: sg.end, integratedLufs: r1(gatedIntegrated(mom)), samplePeakDbfs: r1(db(pk)), noiseFloorDbfs: r1(percentile(segRms, 10)) };
  });

  const samplePeak = Math.max(...perChannel.map((c) => c.peak));
  const tp = Math.max(...perChannel.map((c) => c.tp));
  return {
    window: { startSeconds: r2(t0), durationSeconds: r2(n / fs), sampleRate: fs, channels: chs.length, bitsPerSample: audio.info.bitsPerSample, fileDurationSeconds: r2(audio.info.durationSeconds) },
    loudness: {
      integratedLufs: r1(integrated),
      shortTermMaxLufs: r1(Math.max(DB_FLOOR, ...shortTerm)),
      momentaryMaxLufs: r1(Math.max(DB_FLOOR, ...momentary)),
      loudnessRangeLu: r1(lra),
    },
    peaks: { samplePeakDbfs: r1(db(samplePeak)), truePeakDbtp: r1(db(tp)), clippedSamples: perChannel.reduce((a, c) => a + c.clipped, 0) },
    channels: perChannel.map((c, i) => ({ channel: i + 1, rmsDbfs: r1(db(c.rms)), peakDbfs: r1(db(c.peak)) })),
    stereo,
    dynamics: {
      noiseFloorDbfs: r1(noiseFloor),
      medianLevelDbfs: r1(percentile(sortedRms, 50)),
      loudLevelDbfs: r1(percentile(sortedRms, 95)),
      floorToLoudDb: r1(percentile(sortedRms, 95) - noiseFloor),
      crestMedianDb: crests.length ? r1(percentile(crests, 50)) : null,
      crestP10Db: crests.length ? r1(percentile(crests, 10)) : null,
    },
    spectrum: { bandsRelDb: bands, hfEnvelopeStdDb: r1(hfEnvStd) },
    transients: { count: events.length, perMinute: r1((events.length / (n / fs)) * 60), shortImpulses, events: events.slice(0, maxEvents) },
    digitalSilence: { count: silences.length, runs: silences.slice(0, maxEvents) },
    loudnessJumps: { count: jumps.length, events: jumps.slice(0, maxEvents) },
    suddenSpikes: { count: spikes.length, events: spikes.slice(0, maxEvents) },
    segments: segs,
  };
}

export interface CompareThresholds {
  crestDropDb: number;
  hfDropDb: number;
  correlationDelta: number;
  balanceShiftDb: number;
  lraDropLu: number;
  transientDropRatio: number;
  truePeakMaxDbtp: number;
}

export const DEFAULT_COMPARE: CompareThresholds = {
  crestDropDb: 2,
  hfDropDb: 2,
  correlationDelta: 0.1,
  balanceShiftDb: 1,
  lraDropLu: 3,
  transientDropRatio: 0.25,
  truePeakMaxDbtp: -1,
};

type M = any;

/** Before/after deltas plus over-processing flags. Flags are evidence for a reviewer, not verdicts. */
export function compareMetrics(before: M, after: M, t: CompareThresholds = DEFAULT_COMPARE): Record<string, unknown> {
  const d = (a: number | null | undefined, b: number | null | undefined) => (typeof a === 'number' && typeof b === 'number' ? r1(b - a) : null);
  const hfRel = (m: M) => {
    const b = m.spectrum.bandsRelDb;
    const mid = b.lowmid_250_2k ?? 0;
    return { high: (b.high_5k_10k ?? 0) - mid, air: (b.air_10k_20k ?? b.high_5k_10k ?? 0) - mid };
  };
  const hb = hfRel(before), ha = hfRel(after);
  const deltas = {
    integratedLufs: d(before.loudness.integratedLufs, after.loudness.integratedLufs),
    loudnessRangeLu: d(before.loudness.loudnessRangeLu, after.loudness.loudnessRangeLu),
    truePeakDbtp: d(before.peaks.truePeakDbtp, after.peaks.truePeakDbtp),
    noiseFloorDbfs: d(before.dynamics.noiseFloorDbfs, after.dynamics.noiseFloorDbfs),
    floorToLoudDb: d(before.dynamics.floorToLoudDb, after.dynamics.floorToLoudDb),
    crestMedianDb: d(before.dynamics.crestMedianDb, after.dynamics.crestMedianDb),
    highVsMidDb: r1(ha.high - hb.high),
    airVsMidDb: r1(ha.air - hb.air),
    hfEnvelopeStdDb: d(before.spectrum.hfEnvelopeStdDb, after.spectrum.hfEnvelopeStdDb),
    correlation: before.stereo && after.stereo ? r2(after.stereo.correlation - before.stereo.correlation) : null,
    balanceDb: before.stereo && after.stereo ? r1(after.stereo.balanceDb - before.stereo.balanceDb) : null,
    transientCount: after.transients.count - before.transients.count,
  };
  const flags: { flag: string; detail: string }[] = [];
  if ((deltas.crestMedianDb ?? 0) <= -t.crestDropDb) flags.push({ flag: 'microdynamics_reduced', detail: 'median block crest fell ' + -deltas.crestMedianDb! + ' dB' });
  if (deltas.highVsMidDb <= -t.hfDropDb || deltas.airVsMidDb <= -t.hfDropDb) flags.push({ flag: 'hf_detail_reduced', detail: '5-10k vs mid ' + deltas.highVsMidDb + ' dB, 10-20k vs mid ' + deltas.airVsMidDb + ' dB' });
  if (deltas.correlation !== null && Math.abs(deltas.correlation) >= t.correlationDelta) flags.push({ flag: 'stereo_image_changed', detail: 'L/R correlation moved ' + deltas.correlation });
  if (deltas.balanceDb !== null && Math.abs(deltas.balanceDb) >= t.balanceShiftDb) flags.push({ flag: 'balance_shifted', detail: 'L-R balance moved ' + deltas.balanceDb + ' dB' });
  if ((deltas.loudnessRangeLu ?? 0) <= -t.lraDropLu) flags.push({ flag: 'dynamic_range_reduced', detail: 'LRA fell ' + -deltas.loudnessRangeLu! + ' LU' });
  if (before.transients.count > 4 && deltas.transientCount <= -t.transientDropRatio * before.transients.count) flags.push({ flag: 'transients_removed', detail: before.transients.count + ' -> ' + after.transients.count + ' transient events (intended if only mouth clicks were targeted)' });
  if (after.peaks.truePeakDbtp > t.truePeakMaxDbtp) flags.push({ flag: 'true_peak_over', detail: 'true peak ' + after.peaks.truePeakDbtp + ' dBTP' });
  if (after.digitalSilence.count > before.digitalSilence.count) flags.push({ flag: 'new_digital_silence', detail: (after.digitalSilence.count - before.digitalSilence.count) + ' new dropout(s) below -90 dBFS' });
  return { deltas, flags, thresholds: t };
}
