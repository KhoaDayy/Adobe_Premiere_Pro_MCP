import { mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { deflateSync } from 'node:zlib';
import { analyzeDecoded, compareMetrics, decodeWav, DEFAULT_COMPARE } from '../../utils/audio-metrics.js';
import { analyzeImageFile } from '../../utils/image-metrics.js';
import { postTools } from '../../tools/domains/post.js';

const dir = mkdtempSync(join(tmpdir(), 'post-metrics-'));
const FS = 48000;

function writeWav(name: string, chans: Float32Array[], bits: 16 | 24 | 32 = 24): string {
  const n = chans[0]!.length, c = chans.length, bps = bits / 8;
  const buf = Buffer.alloc(44 + n * c * bps);
  buf.write('RIFF', 0); buf.writeUInt32LE(36 + n * c * bps, 4); buf.write('WAVE', 8);
  buf.write('fmt ', 12); buf.writeUInt32LE(16, 16); buf.writeUInt16LE(bits === 32 ? 3 : 1, 20); buf.writeUInt16LE(c, 22);
  buf.writeUInt32LE(FS, 24); buf.writeUInt32LE(FS * c * bps, 28); buf.writeUInt16LE(c * bps, 32); buf.writeUInt16LE(bits, 34);
  buf.write('data', 36); buf.writeUInt32LE(n * c * bps, 40);
  let o = 44;
  for (let i = 0; i < n; i++) for (let k = 0; k < c; k++) {
    const v = Math.max(-1, Math.min(1, chans[k]![i]!));
    if (bits === 32) buf.writeFloatLE(v, o);
    else if (bits === 24) buf.writeIntLE(Math.round(v * 8388607), o, 3);
    else buf.writeInt16LE(Math.round(v * 32767), o);
    o += bps;
  }
  const p = join(dir, name); writeFileSync(p, buf); return p;
}

const sine = (sec: number, hz: number, amp: number, phase = 0) => Float32Array.from({ length: Math.round(sec * FS) }, (_, i) => amp * Math.sin((2 * Math.PI * hz * i) / FS + phase));
let seed = 7;
const rnd = () => { seed = (seed * 1103515245 + 12345) % 2147483648; return seed / 2147483648 - 0.5; };
const noise = (sec: number, amp: number) => Float32Array.from({ length: Math.round(sec * FS) }, () => amp * rnd() * 2);
const dbAmp = (d: number) => Math.pow(10, d / 20);
const m = (p: string, s = 0, d?: number) => analyzeDecoded(decodeWav(p, s, d)) as any;

describe('audio metrics (BS.1770 / EBU Tech 3341 reference signals)', () => {
  it('stereo 1 kHz sine at -23 dBFS reads -23.0 LUFS', () => {
    const s = sine(20, 1000, dbAmp(-23));
    const r = m(writeWav('ref.wav', [s, s]));
    expect(r.loudness.integratedLufs).toBeGreaterThanOrEqual(-23.2);
    expect(r.loudness.integratedLufs).toBeLessThanOrEqual(-22.8);
    expect(r.stereo.correlation).toBeCloseTo(1, 2);
    expect(r.loudness.loudnessRangeLu).toBeLessThan(0.5);
  });

  it('reads a 20 dB step as roughly the right LRA and short-term jump', () => {
    const a = sine(20, 1000, dbAmp(-36)), b = sine(20, 1000, dbAmp(-16));
    const s = new Float32Array(a.length + b.length); s.set(a); s.set(b, a.length);
    const r = m(writeWav('step.wav', [s, s]));
    expect(r.loudness.loudnessRangeLu).toBeGreaterThan(15);
    expect(r.loudnessJumps.count).toBeGreaterThan(0);
  });

  it('true peak exceeds sample peak on an intersample-peak sine', () => {
    const s = sine(2, FS / 4, 0.5, Math.PI / 4);
    const r = m(writeWav('tp.wav', [s, s], 32));
    expect(r.peaks.samplePeakDbfs).toBeCloseTo(-9.0, 0);
    expect(r.peaks.truePeakDbtp).toBeGreaterThan(-6.6);
    expect(r.peaks.truePeakDbtp).toBeLessThan(-5.4);
  });

  it('measures anti-phase as negative correlation and a one-sided signal as imbalance', () => {
    const s = sine(3, 440, 0.2);
    const inv = Float32Array.from(s, (v) => -v);
    expect(m(writeWav('anti.wav', [s, inv])).stereo.correlation).toBeCloseTo(-1, 2);
    const quiet = Float32Array.from(s, (v) => v * 0.5);
    expect(m(writeWav('bal.wav', [s, quiet])).stereo.balanceDb).toBeCloseTo(6, 0);
  });

  it('finds short clicks, digital-silence dropouts and the noise floor', () => {
    const base = noise(6, dbAmp(-60));
    for (const t of [1, 2.5, 4]) base[Math.round(t * FS)] = 0.5;
    base.fill(0, Math.round(5 * FS), Math.round(5.2 * FS));
    const r = m(writeWav('clicks.wav', [base, base], 32));
    expect(r.transients.shortImpulses).toBeGreaterThanOrEqual(3);
    expect(r.transients.events.map((e: any) => Math.round(e.t * 10) / 10)).toEqual(expect.arrayContaining([1, 2.5, 4]));
    expect(r.digitalSilence.count).toBe(1);
    expect(r.dynamics.noiseFloorDbfs).toBeLessThan(-60);
  });

  it('flags lost HF detail and microdynamics when a "processed" render is dulled and squashed', () => {
    const len = 8 * FS;
    const before = new Float32Array(len), after = new Float32Array(len);
    let lp = 0;
    for (let i = 0; i < len; i++) {
      const burst = (i % FS) < FS * 0.05 ? 1 : 0.1; // taps: 50 ms bursts once a second
      const v = rnd() * 0.3 * burst;
      before[i] = v;
      lp = lp + 0.15 * (v - lp); // one-pole low-pass ~1.2 kHz
      after[i] = Math.tanh(lp * 6) / 6 * 3;
    }
    const pb = writeWav('before.wav', [before, before], 32), pa = writeWav('after.wav', [after, after], 32);
    const cmp = compareMetrics(m(pb), m(pa), DEFAULT_COMPARE) as any;
    const flags = cmp.flags.map((f: any) => f.flag);
    expect(flags).toContain('hf_detail_reduced');
    expect(cmp.deltas.highVsMidDb).toBeLessThan(-2);
  });

  it('pages long files and reports segments', () => {
    const s = sine(30, 500, dbAmp(-30));
    const p = writeWav('long.wav', [s, s], 16);
    const r = m(p, 10, 10);
    expect(r.window.startSeconds).toBe(10);
    expect(r.window.durationSeconds).toBe(10);
    const seg = analyzeDecoded(decodeWav(p), { segments: [{ label: 'a', start: 0, end: 10 }] }) as any;
    // K-weighting is ~-0.7 dB relative to 1 kHz at 500 Hz, so a -30 dBFS 500 Hz stereo sine reads about -30.6 LUFS.
    expect(seg.segments[0].integratedLufs).toBeGreaterThan(-30.9);
    expect(seg.segments[0].integratedLufs).toBeLessThan(-30.3);
  });
});

function writePng(name: string, w: number, h: number, px: (x: number, y: number) => [number, number, number]): string {
  const raw = Buffer.alloc((w * 3 + 1) * h);
  for (let y = 0; y < h; y++) { raw[y * (w * 3 + 1)] = y % 2 ? 1 : 0; let prev = [0, 0, 0];
    for (let x = 0; x < w; x++) { const c = px(x, y); for (let k = 0; k < 3; k++) { const v = y % 2 ? (c[k]! - prev[k]! + 256) & 255 : c[k]!; raw[y * (w * 3 + 1) + 1 + x * 3 + k] = v; } prev = c; } }
  const chunk = (type: string, body: Buffer) => { const b = Buffer.alloc(12 + body.length); b.writeUInt32BE(body.length, 0); b.write(type, 4); body.copy(b, 8); return b; };
  const ihdr = Buffer.alloc(13); ihdr.writeUInt32BE(w, 0); ihdr.writeUInt32BE(h, 4); ihdr[8] = 8; ihdr[9] = 2;
  const png = Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', ihdr), chunk('IDAT', deflateSync(raw)), chunk('IEND', Buffer.alloc(0))]);
  const p = join(dir, name); writeFileSync(p, png); return p;
}

describe('frame scope metrics', () => {
  it('reads a gradient, clipping and a warm cast', () => {
    const r = analyzeImageFile(writePng('grad.png', 64, 32, (x) => [Math.min(255, x * 5), Math.min(255, x * 5), Math.max(0, x * 5 - 20)])) as any;
    expect(r.luma.p50).toBeGreaterThan(0.4);
    expect(r.clipping.highlightClippedPct).toBeGreaterThan(10);
    expect(r.color.castRedMinusBlue).toBeGreaterThan(0.05);
    expect(r.exposureGrid3x3[0]).toBeLessThan(r.exposureGrid3x3[2]);
  });
  it('refuses non-PNG input with a usable message', () => {
    const p = join(dir, 'x.jpg'); writeFileSync(p, Buffer.from([0xff, 0xd8, 0xff]));
    expect(() => analyzeImageFile(p)).toThrow(/export_frame/);
  });
});

describe('post tools', () => {
  const tool = (n: string) => postTools.find((t) => t.name === n)!;
  const ctx = (effects: string[]) => ({ bridge: { executeScript: async () => ({ success: true, effects }) } }) as any;

  it('apply_audio_effect_chain refuses unknown effects before touching a clip', async () => {
    const r: any = await tool('apply_audio_effect_chain').run(ctx(['Parametric Equalizer']), { clipIds: ['1'], chain: [{ effectName: 'RX 12 Voice De-noise' }] });
    expect(r.success).toBe(false);
    expect(r.unknown).toEqual(['RX 12 Voice De-noise']);
  });
  it('apply_audio_effect_chain dryRun resolves names case-insensitively', async () => {
    const r: any = await tool('apply_audio_effect_chain').run(ctx(['Parametric Equalizer', 'Hard Limiter']), { clipIds: ['1', '2'], chain: [{ effectName: 'parametric equalizer' }, { effectName: 'Hard Limiter', parameters: { 'Maximum Amplitude': -1 } }], dryRun: true });
    expect(r).toMatchObject({ success: true, dryRun: true, clips: 2 });
    expect(r.chain[0].effect).toBe('Parametric Equalizer');
  });
  it('export_sequence_direct refuses relative paths, missing presets and overwrites before calling Premiere', async () => {
    let called = 0;
    const c = { bridge: { executeScript: async () => { called++; return { success: true }; } } } as any;
    const t = tool('export_sequence_direct');
    const existing = writeWav('exists.wav', [sine(1, 440, 0.1)]);
    const preset = join(dir, 'p.epr'); writeFileSync(preset, '<preset/>');
    expect(((await t.run(c, { sequenceId: 's', outputPath: 'rel.wav', presetPath: preset })) as any).success).toBe(false);
    expect(((await t.run(c, { sequenceId: 's', outputPath: join(dir, 'o.wav'), presetPath: join(dir, 'missing.epr') })) as any).error).toMatch(/Preset not found/);
    expect(((await t.run(c, { sequenceId: 's', outputPath: existing, presetPath: preset })) as any).error).toMatch(/allowOverwrite/);
    expect(called).toBe(0);
  });
  it('export_sequence_direct trusts the finished file when the heartbeat pauses during a render', async () => {
    const out = join(dir, 'late.wav');
    let calls = 0;
    writeFileSync(out, Buffer.alloc(24)); // encoder placeholder that must not count as the result
    const c = { bridge: { executeScript: async () => {
      calls++;
      if (calls === 1) { setTimeout(() => writeFileSync(out, Buffer.alloc(1024)), 2500); throw new Error('MCP Bridge is not running.'); }
      if (calls < 3) throw new Error('MCP Bridge is not running.'); // host still busy rendering
      return { success: true };
    } } } as any;
    const preset = join(dir, 'p4.epr'); writeFileSync(preset, '<preset/>');
    const r: any = await tool('export_sequence_direct').run(c, { sequenceId: 's', outputPath: out, presetPath: preset, timeoutSeconds: 20, allowOverwrite: true });
    expect(r).toMatchObject({ success: true, verified: true, bytes: 1024 });
  }, 30000);
  it('export_sequence_direct passes native separators to Premiere', async () => {
    let script = '';
    const c = { bridge: { executeScript: async (s: string) => { script = s; return { success: true, hostResult: '0' }; } } } as any;
    const preset = join(dir, 'p3.epr'); writeFileSync(preset, '<preset/>');
    await tool('export_sequence_direct').run(c, { sequenceId: 's', outputPath: dir.replace(/\\/g, '/') + '/x.wav', presetPath: preset.replace(/\\/g, '/') });
    if (process.platform === 'win32') expect(script).not.toMatch(/exportAsMediaDirect\("[A-Za-z]:\//);
  });
  it('export_sequence_direct reports a render that wrote nothing as a failure', async () => {
    const c = { bridge: { executeScript: async () => ({ success: true, hostResult: '0' }) } } as any;
    const preset = join(dir, 'p2.epr'); writeFileSync(preset, '<preset/>');
    const r: any = await tool('export_sequence_direct').run(c, { sequenceId: 's', outputPath: join(dir, 'never.wav'), presetPath: preset });
    expect(r.success).toBe(false);
    expect(r.error).toMatch(/without writing/);
  });
  it('analyze_audio_file aligns an in/out render against a window of the full reference', async () => {
    const full = new Float32Array(10 * FS); full.set(sine(5, 1000, 0.05), 0); full.set(sine(5, 1000, 0.2), 5 * FS);
    const pf = writeWav('full.wav', [full, full]);
    const part = writeWav('part.wav', [sine(5, 1000, 0.2), sine(5, 1000, 0.2)]);
    const r: any = await tool('analyze_audio_file').run({} as any, { path: part, comparePath: pf, compareStartSeconds: 5, durationSeconds: 5 });
    expect(Math.abs(r.comparison.deltas.integratedLufs)).toBeLessThan(0.3);
  });
  it('analyze_audio_file compares before/after in one call', async () => {
    const s = sine(4, 1000, 0.1);
    const a = writeWav('ca.wav', [s, s]); const b = writeWav('cb.wav', [s, Float32Array.from(s, (v) => v * 0.5)]);
    const r: any = await tool('analyze_audio_file').run({} as any, { path: b, comparePath: a });
    expect(r.success).toBe(true);
    expect(r.comparison.flags.map((f: any) => f.flag)).toContain('balance_shifted');
  });
});
