/**
 * Post-production verification tools: capability discovery for an audio-post
 * session, ordered effect chains in one call, and read-only measurement of the
 * renders and frames Premiere exports.
 *
 * The measurement tools never alter media and never spawn ffmpeg: they read a
 * WAV / PNG that Premiere itself rendered (export_sequence with a Waveform Audio
 * preset, export_frame as png) and return numbers an agent can gate on.
 */
import { z } from 'zod';
import { existsSync, readdirSync, statSync } from 'node:fs';
import { isAbsolute, normalize } from 'node:path';
import { join } from 'node:path';
import { platform } from 'node:os';
import type { ToolContext, ToolModule } from '../context.js';
import { applyEffect } from './effects.js';
import { analyzeDecoded, compareMetrics, decodeWav, DEFAULT_COMPARE, readWavInfo } from '../../utils/audio-metrics.js';
import { analyzeImageFile } from '../../utils/image-metrics.js';

const MAX_WINDOW_SECONDS = 1800;
const DEFAULT_WINDOW_SECONDS = 1200;

export const postTools: ToolModule[] = [
  {
    name: 'get_audio_post_capabilities',
    description:
      'One read-only call that reports what an audio/colour post session can rely on: Premiere version, every audio effect, audio transition and video effect name QE exposes (VST3 plugins appear here only if Premiere scanned them), which requested effects/plugins resolve, whether Lumetri Color exists, installed VST3 bundles on disk, whether Adobe Audition and Media Encoder are installed, and Waveform Audio (.wav) export presets for analysis renders. Use it before planning so the plan only names capabilities that exist.',
    inputSchema: z.object({
      requiredAudioEffects: z.array(z.string()).optional().describe('Effect names the plan wants, e.g. ["Parametric Equalizer", "RX 12 Voice De-noise"]. Each is matched case-insensitively (exact, then substring).'),
      vst3NameFilter: z.string().optional().describe('Case-insensitive substring filter for the on-disk VST3 list (default: all, capped at 300).'),
      includeLists: z.boolean().optional().describe('Include the full effect/transition name lists (default false: only counts and matches, to save tokens).'),
    }),
    run: (ctx, args) => getAudioPostCapabilities(ctx, args.requiredAudioEffects ?? [], args.vst3NameFilter, Boolean(args.includeLists)),
  },
  {
    name: 'apply_audio_effect_chain',
    description:
      'Applies an ordered chain of audio effects (native or VST3, by the display name list_available_audio_effects / get_audio_post_capabilities reports) to one or more audio clips, each effect with optional parameters set by property display name and read back. Effects append after whatever the clip already has; nothing is removed. Returns a compact per-clip, per-effect status. Use dryRun to check names without touching the timeline.',
    inputSchema: z.object({
      clipIds: z.array(z.string()).min(1).max(200).describe('Audio clip nodeIds (from list_sequence_tracks / get_clip_at_position)'),
      chain: z.array(z.object({
        effectName: z.string().describe('Audio effect display name'),
        parameters: z.record(z.string(), z.any()).optional().describe('Property display name -> value'),
      })).min(1).max(12).describe('Effects in processing order'),
      dryRun: z.boolean().optional().describe('Only resolve effect names against Premiere; change nothing'),
      stopOnError: z.boolean().optional().describe('Stop at the first failed effect (default true)'),
    }),
    run: (ctx, args) => applyAudioEffectChain(ctx, args.clipIds, args.chain, Boolean(args.dryRun), args.stopOnError !== false),
  },
  {
    name: 'analyze_audio_file',
    description:
      'Read-only measurement of a PCM WAV that Premiere rendered (export_sequence with a "Waveform Audio" .epr): BS.1770 integrated / short-term / momentary loudness, loudness range, sample and 4x true peak, clipped samples, per-channel RMS, L/R correlation, balance and side/mid ratio, noise floor (10th percentile of 50 ms RMS), median block crest factor (microdynamics), band levels relative to full band, high-band envelope variability, transient events (clicks are <= 2 ms, taps/crinkles are wider), digital-silence dropouts, loudness jumps and sudden spikes, plus per-segment numbers. With comparePath it measures both files and returns deltas and over-processing flags (microdynamics, HF detail, stereo image, LRA, transients, true peak). Measures at most one window per call (default 1200 s, max 1800 s): page long renders with startSeconds.',
    inputSchema: z.object({
      path: z.string().describe('Absolute path of the rendered WAV (the processed / after version)'),
      comparePath: z.string().optional().describe('Absolute path of a reference WAV (the unprocessed / before render of the same range)'),
      startSeconds: z.number().min(0).optional().describe('Window start in file seconds (default 0)'),
      compareStartSeconds: z.number().min(0).optional().describe('Window start in the comparePath file (default: startSeconds). Use it when the processed file is an in/out render that starts at 0 while the reference is the full programme.'),
      durationSeconds: z.number().positive().max(MAX_WINDOW_SECONDS).optional().describe('Window length (default 1200, max 1800)'),
      segments: z.array(z.object({ label: z.string(), start: z.number(), end: z.number() })).max(50).optional().describe('Labelled ranges in file seconds, e.g. first and last 10 minutes, or each trigger section'),
      maxEvents: z.number().int().min(0).max(200).optional().describe('Most events listed per category (default 25)'),
      jumpThresholdLu: z.number().positive().optional().describe('Short-term change reported as a jump (default 6 LU)'),
      transientProminenceDb: z.number().positive().optional().describe('Prominence over the local 3 kHz+ baseline for a transient event (default 18 dB)'),
      thresholds: z.object({
        crestDropDb: z.number().optional(), hfDropDb: z.number().optional(), correlationDelta: z.number().optional(),
        balanceShiftDb: z.number().optional(), lraDropLu: z.number().optional(), transientDropRatio: z.number().optional(), truePeakMaxDbtp: z.number().optional(),
      }).optional().describe('Override comparison flag thresholds'),
    }),
    run: (_ctx, args) => analyzeAudioFile(args),
  },
  {
    name: 'analyze_frame_image',
    description:
      'Read-only scope numbers for PNG frames exported by export_frame: Rec.709 luma percentiles and 16-bin histogram, highlight-clipped and crushed-black share, mean RGB, colour cast measured on near-neutral pixels (red-minus-blue, green-minus-magenta), saturation mean/p95 and a 3x3 exposure grid. Pass several paths to measure a before/after or shot-matching set in one call.',
    inputSchema: z.object({
      paths: z.array(z.string()).min(1).max(24).describe('Absolute PNG paths'),
    }),
    run: (_ctx, args) => analyzeFrames(args.paths),
  },
  {
    name: 'export_sequence_direct',
    description:
      'Renders a sequence inside Premiere itself with Sequence.exportAsMediaDirect (no Adobe Media Encoder needed) using an absolute .epr preset, then checks the output file exists and is non-empty. Use a "Waveform Audio" preset (get_audio_post_capabilities lists them) for analysis renders and a video preset for review/delivery renders. Premiere is busy until the render ends; render an in/out range (set_sequence_in_out_points, range "in_out") instead of a whole long session when only a section needs checking. Refuses to overwrite unless allowOverwrite is true.',
    inputSchema: z.object({
      sequenceId: z.string().describe('Sequence ID (or exact name) to render'),
      outputPath: z.string().describe('Absolute output path; the extension should match the preset (.wav for Waveform Audio)'),
      presetPath: z.string().describe('Absolute path to an .epr preset'),
      range: z.enum(['entire', 'in_out', 'work_area']).optional().describe('What to render (default entire)'),
      allowOverwrite: z.boolean().optional().describe('Allow replacing an existing file (default false)'),
      timeoutSeconds: z.number().int().min(10).max(7200).optional().describe('How long to wait for Premiere (default 1800)'),
    }),
    run: (ctx, args) => exportSequenceDirect(ctx, args),
  },
];

function fail(error: string, extra: Record<string, unknown> = {}) {
  return { success: false, error, ...extra };
}

function listDirSafe(dir: string): string[] {
  try { return readdirSync(dir); } catch { return []; }
}

function findInstalled(prefix: string): string[] {
  const roots = platform() === 'win32'
    ? [join(process.env.ProgramFiles || 'C:\\Program Files', 'Adobe')]
    : ['/Applications'];
  return roots.flatMap((root) => listDirSafe(root).filter((d) => d.toLowerCase().startsWith(prefix.toLowerCase())).map((d) => join(root, d)));
}

function vst3Inventory(filter?: string): { root: string; plugins: string[]; truncated: boolean } {
  const root = platform() === 'win32'
    ? join(process.env.CommonProgramFiles || 'C:\\Program Files\\Common Files', 'VST3')
    : '/Library/Audio/Plug-Ins/VST3';
  const found: string[] = [];
  const walk = (dir: string, depth: number) => {
    for (const name of listDirSafe(dir)) {
      const full = join(dir, name);
      if (name.toLowerCase().endsWith('.vst3')) { found.push(name.replace(/\.vst3$/i, '')); continue; }
      if (depth < 2) { try { if (statSync(full).isDirectory()) walk(full, depth + 1); } catch { /* unreadable */ } }
    }
  };
  walk(root, 0);
  const f = filter?.toLowerCase();
  const uniq = [...new Set(found)].filter((n) => !f || n.toLowerCase().includes(f)).sort();
  return { root, plugins: uniq.slice(0, 300), truncated: uniq.length > 300 };
}

function wavPresets(premiereDirs: string[]): string[] {
  const out: string[] = [];
  for (const dir of premiereDirs) {
    const sys = join(dir, 'MediaIO', 'systempresets');
    for (const sub of listDirSafe(sys)) {
      for (const f of listDirSafe(join(sys, sub))) {
        if (/^waveform audio.*\.epr$/i.test(f)) out.push(join(sys, sub, f));
      }
    }
  }
  return out;
}

function matchName(wanted: string, names: string[]): string | null {
  const w = wanted.toLowerCase();
  return names.find((n) => n.toLowerCase() === w) ?? names.find((n) => n.toLowerCase().includes(w)) ?? null;
}

async function getAudioPostCapabilities(ctx: ToolContext, required: string[], vstFilter: string | undefined, includeLists: boolean): Promise<any> {
  const script = `
      try {
        app.enableQE();
        function arr(x) { var o = []; if (!x) return o; var n = x.length !== undefined ? x.length : (x.numItems || 0); for (var i = 0; i < n; i++) { o.push(String(x[i])); } return o; }
        var ver = ""; try { ver = String(app.version); } catch (e0) {}
        var proj = null; try { proj = app.project ? String(app.project.name) : null; } catch (e1) {}
        var seq = null; try { seq = app.project.activeSequence ? String(app.project.activeSequence.name) : null; } catch (e2) {}
        return JSON.stringify({
          success: true,
          premiereVersion: ver,
          project: proj,
          activeSequence: seq,
          audioEffects: arr(qe.project.getAudioEffectList()),
          audioTransitions: arr(qe.project.getAudioTransitionList()),
          videoEffects: arr(qe.project.getVideoEffectList())
        });
      } catch (e) {
        return JSON.stringify({ success: false, error: e.toString() });
      }
    `;
  let host: any;
  try { host = await ctx.bridge.executeScript(script); } catch (e: any) { host = { success: false, error: String(e?.message || e) }; }
  const premiereDirs = findInstalled('Adobe Premiere Pro');
  const local = {
    vst3: vst3Inventory(vstFilter),
    audition: { installed: findInstalled('Adobe Audition').length > 0, paths: findInstalled('Adobe Audition') },
    mediaEncoder: { installed: findInstalled('Adobe Media Encoder').length > 0 },
    premiereInstalls: premiereDirs,
    wavExportPresets: wavPresets(premiereDirs),
  };
  if (!host || host.success === false) {
    return { success: false, error: host?.error || 'Premiere did not answer (is the MCP Bridge (CEP) panel started?)', local };
  }
  const audioEffects: string[] = host.audioEffects || [];
  const videoEffects: string[] = host.videoEffects || [];
  const transitions: string[] = host.audioTransitions || [];
  const requiredMatches = required.map((r) => ({ requested: r, resolved: matchName(r, audioEffects) }));
  const vstInPremiere = local.vst3.plugins.filter((p) => matchName(p, audioEffects));
  return {
    success: true,
    premiereVersion: host.premiereVersion,
    project: host.project,
    activeSequence: host.activeSequence,
    counts: { audioEffects: audioEffects.length, audioTransitions: transitions.length, videoEffects: videoEffects.length },
    required: requiredMatches,
    missing: requiredMatches.filter((m) => !m.resolved).map((m) => m.requested),
    lumetri: { available: Boolean(matchName('Lumetri Color', videoEffects)) },
    audioTransitions: transitions,
    vst3: { onDisk: local.vst3.plugins.length, exposedInPremiere: vstInPremiere, notExposed: local.vst3.plugins.filter((p) => !vstInPremiere.includes(p)).slice(0, 60) },
    audition: local.audition,
    mediaEncoder: local.mediaEncoder,
    wavExportPresets: local.wavExportPresets,
    ...(includeLists ? { audioEffects, videoEffects } : {}),
  };
}

async function applyAudioEffectChain(ctx: ToolContext, clipIds: string[], chain: { effectName: string; parameters?: Record<string, any> }[], dryRun: boolean, stopOnError: boolean): Promise<any> {
  const listed: any = await ctx.bridge.executeScript(`
      try { app.enableQE(); var l = qe.project.getAudioEffectList(); var o = []; for (var i = 0; i < l.length; i++) o.push(String(l[i])); return JSON.stringify({ success: true, effects: o }); }
      catch (e) { return JSON.stringify({ success: false, error: e.toString() }); }
    `);
  if (!listed || listed.success === false) return fail(listed?.error || 'Could not list audio effects');
  const names: string[] = listed.effects || [];
  const resolved = chain.map((c) => ({ ...c, resolved: names.find((n) => n.toLowerCase() === c.effectName.toLowerCase()) ?? null }));
  const unknown = resolved.filter((c) => !c.resolved).map((c) => c.effectName);
  if (unknown.length) return fail('Audio effect(s) not available in this Premiere: ' + unknown.join(', '), { unknown, hint: 'Use get_audio_post_capabilities to see exact names; VST3 plugins must be scanned by Premiere (Preferences > Audio > Audio Plug-in Manager).' });
  if (dryRun) return { success: true, dryRun: true, clips: clipIds.length, chain: resolved.map((c) => ({ effect: c.resolved, parameters: Object.keys(c.parameters || {}) })) };

  const results: any[] = [];
  let failures = 0;
  outer: for (const clipId of clipIds) {
    const perEffect: any[] = [];
    for (const c of resolved) {
      const r: any = await applyEffect(ctx, clipId, c.resolved!, c.parameters);
      const params = Array.isArray(r?.parameterResults) ? r.parameterResults : Array.isArray(r?.paramResults) ? r.paramResults : [];
      const badParams = params.filter((p: any) => p && p.ok === false).map((p: any) => p.name || p.parameter);
      const ok = Boolean(r && r.success !== false) && badParams.length === 0;
      perEffect.push({ effect: c.resolved, ok, status: r?.status, ...(badParams.length ? { failedParams: badParams } : {}), ...(r?.success === false ? { error: r.error } : {}) });
      if (!ok) { failures++; if (stopOnError) { results.push({ clipId, effects: perEffect }); break outer; } }
    }
    results.push({ clipId, effects: perEffect });
  }
  return { success: failures === 0, failures, clips: results };
}

function analyzeAudioFile(args: any): any {
  if (!existsSync(args.path)) return fail('File not found: ' + args.path);
  if (args.comparePath && !existsSync(args.comparePath)) return fail('File not found: ' + args.comparePath);
  try {
    const info = readWavInfo(args.path);
    const start = args.startSeconds ?? 0;
    const dur = Math.min(args.durationSeconds ?? DEFAULT_WINDOW_SECONDS, MAX_WINDOW_SECONDS);
    const opts = { segments: args.segments, maxEvents: args.maxEvents, jumpThresholdLu: args.jumpThresholdLu, transientProminenceDb: args.transientProminenceDb };
    const after = analyzeDecoded(decodeWav(args.path, start, dur), opts);
    const truncated = start + dur < info.durationSeconds - 0.01;
    if (!args.comparePath) return { success: true, path: args.path, windowTruncated: truncated, metrics: after };
    const before: any = analyzeDecoded(decodeWav(args.comparePath, args.compareStartSeconds ?? start, dur), opts);
    const thresholds = { ...DEFAULT_COMPARE, ...(args.thresholds || {}) };
    return {
      success: true, path: args.path, comparePath: args.comparePath, windowTruncated: truncated, after,
      before: { loudness: before.loudness, peaks: before.peaks, stereo: before.stereo, dynamics: before.dynamics, spectrum: before.spectrum, transients: { count: before.transients.count } },
      comparison: compareMetrics(before, after, thresholds),
    };
  } catch (e: any) {
    return fail(String(e?.message || e));
  }
}

function analyzeFrames(paths: string[]): any {
  const frames = paths.map((p) => {
    if (!existsSync(p)) return { path: p, success: false, error: 'File not found' };
    try { return { path: p, success: true, ...analyzeImageFile(p) }; } catch (e: any) { return { path: p, success: false, error: String(e?.message || e) }; }
  });
  return { success: frames.every((f) => f.success), frames };
}

/**
 * The render is over when Premiere answers scripts again (it cannot while exportAsMediaDirect runs).
 * Only then is the file size meaningful: an encoder writes a small placeholder first (a 24-byte MP4
 * header stayed unchanged for seconds on 26.5.2), so a size that is merely stable proves nothing.
 */
async function waitForRenderEnd(ctx: ToolContext, path: string, budgetMs: number): Promise<number> {
  const end = Date.now() + budgetMs;
  while (Date.now() < end) {
    let free = false;
    try { const r: any = await (ctx.bridge as any).executeScript('return JSON.stringify({ success: true });', 10000); free = Boolean(r && r.success !== false); } catch { free = false; }
    if (free) return waitForStableFile(path, Math.min(10000, Math.max(0, end - Date.now())));
    await new Promise((res) => setTimeout(res, 2000));
  }
  return 0;
}

async function waitForStableFile(path: string, budgetMs: number): Promise<number> {
  const end = Date.now() + budgetMs;
  let last = -1, stableFor = 0;
  while (Date.now() < end) {
    const size = existsSync(path) ? statSync(path).size : -1;
    if (size > 0 && size === last) { stableFor++; if (stableFor >= 3) return size; } else stableFor = 0;
    last = size;
    await new Promise((res) => setTimeout(res, 1000));
  }
  return 0;
}

async function exportSequenceDirect(ctx: ToolContext, args: any): Promise<any> {
  const { sequenceId } = args;
  // Premiere's exporter rejects forward slashes on Windows ("Unable to initialize export!"), so
  // hand it native separators (seen live on Premiere Pro 26.5.2).
  const outputPath = normalize(String(args.outputPath));
  const presetPath = normalize(String(args.presetPath));
  if (!isAbsolute(outputPath) || !isAbsolute(presetPath)) return fail('outputPath and presetPath must be absolute paths');
  if (!/\.epr$/i.test(presetPath) || !existsSync(presetPath)) return fail('Preset not found or not an .epr: ' + presetPath);
  if (existsSync(outputPath) && !args.allowOverwrite) return fail('Output exists; pass allowOverwrite: true or choose a new name (render each correction round to a new file).', { outputPath });
  const rangeCode = { entire: 0, in_out: 1, work_area: 2 }[(args.range || 'entire') as 'entire' | 'in_out' | 'work_area'];
  const timeoutMs = (args.timeoutSeconds ?? 1800) * 1000;
  const script = `
      try {
        var seq = __findSequence(${JSON.stringify(sequenceId)});
        if (!seq) return JSON.stringify({ success: false, error: "Sequence not found" });
        if (typeof seq.exportAsMediaDirect !== "function") return JSON.stringify({ success: false, error: "Sequence.exportAsMediaDirect is not available in this Premiere build" });
        var t0 = new Date().getTime();
        var res = seq.exportAsMediaDirect(${JSON.stringify(outputPath)}, ${JSON.stringify(presetPath)}, ${rangeCode});
        return JSON.stringify({ success: true, sequenceName: String(seq.name), hostResult: res === undefined ? null : String(res), renderMs: new Date().getTime() - t0 });
      } catch (e) {
        return JSON.stringify({ success: false, error: e.toString() });
      }
    `;
  let r: any;
  const started = Date.now();
  try { r = await (ctx.bridge as any).executeScript(script, timeoutMs); } catch (e: any) { r = { success: false, error: String(e?.message || e) }; }
  // exportAsMediaDirect is synchronous: while it runs the CEP panel cannot write its heartbeat, so the
  // bridge can report "not running" although the render goes on (seen live on 26.5.2). In that case
  // wait for the file itself: it must appear and stop growing.
  if ((!r || r.success === false) && /not running|timeout|timed out/i.test(String(r?.error))) {
    const settled = await waitForRenderEnd(ctx, outputPath, Math.max(0, timeoutMs - (Date.now() - started)));
    if (settled) return { success: true, verified: true, verifiedBy: 'output file (bridge heartbeat paused during the synchronous render)', outputPath, bytes: settled, range: args.range || 'entire' };
  }
  if (!r || r.success === false) return fail(r?.error || 'Render failed', { hostResult: r?.hostResult });
  const exists = existsSync(outputPath);
  const bytes = exists ? statSync(outputPath).size : 0;
  if (!exists || bytes === 0) return fail('Premiere returned without writing the file', { hostResult: r.hostResult, outputPath });
  return { success: true, verified: true, outputPath, bytes, sequenceName: r.sequenceName, renderMs: r.renderMs, range: args.range || 'entire' };
}
