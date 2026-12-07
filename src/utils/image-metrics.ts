/**
 * Read-only "scope" numbers for a frame Premiere exported (PNG).
 *
 * The equivalent of glancing at Lumetri Scopes: luma distribution (Rec.709),
 * clipped / crushed share, colour cast in near-neutral pixels, saturation and a
 * 3x3 exposure grid for framing balance. Nothing is written.
 */
import { readFileSync } from 'node:fs';
import { inflateSync } from 'node:zlib';

export interface DecodedImage { width: number; height: number; channels: number; data: Uint8Array }

export function decodePng(buf: Buffer): DecodedImage {
  const sig = [137, 80, 78, 71, 13, 10, 26, 10];
  if (buf.length < 8 || sig.some((v, i) => buf[i] !== v)) {
    throw new Error('Not a PNG. Export the frame with format "png" (export_frame) before analyzing it.');
  }
  let pos = 8, width = 0, height = 0, depth = 0, ctype = 0, interlace = 0;
  let palette: Buffer | null = null;
  const idat: Buffer[] = [];
  while (pos + 8 <= buf.length) {
    const len = buf.readUInt32BE(pos);
    const type = buf.toString('ascii', pos + 4, pos + 8);
    const body = buf.subarray(pos + 8, pos + 8 + len);
    if (type === 'IHDR') { width = body.readUInt32BE(0); height = body.readUInt32BE(4); depth = body[8]!; ctype = body[9]!; interlace = body[12]!; }
    else if (type === 'PLTE') palette = Buffer.from(body);
    else if (type === 'IDAT') idat.push(Buffer.from(body));
    else if (type === 'IEND') break;
    pos += 12 + len;
  }
  if (interlace) throw new Error('Interlaced PNG is not supported.');
  const spp = ({ 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 } as Record<number, number>)[ctype];
  if (!spp || (depth !== 8 && depth !== 16) || (ctype === 3 && depth !== 8)) throw new Error('Unsupported PNG (color type ' + ctype + ', depth ' + depth + ').');
  const bpp = spp * (depth / 8);
  const stride = width * bpp;
  const raw = inflateSync(Buffer.concat(idat));
  const px = new Uint8Array(stride * height);
  for (let y = 0; y < height; y++) {
    const f = raw[y * (stride + 1)]!;
    const src = y * (stride + 1) + 1;
    const dst = y * stride;
    for (let x = 0; x < stride; x++) {
      const a = x >= bpp ? px[dst + x - bpp]! : 0;
      const b = y > 0 ? px[dst - stride + x]! : 0;
      const c = x >= bpp && y > 0 ? px[dst - stride + x - bpp]! : 0;
      const v = raw[src + x]!;
      let o: number;
      if (f === 0) o = v;
      else if (f === 1) o = v + a;
      else if (f === 2) o = v + b;
      else if (f === 3) o = v + ((a + b) >> 1);
      else { const p = a + b - c, pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c); o = v + (pa <= pb && pa <= pc ? a : pb <= pc ? b : c); }
      px[dst + x] = o & 255;
    }
  }
  // Normalise to 8-bit RGB
  const out = new Uint8Array(width * height * 3);
  for (let i = 0; i < width * height; i++) {
    const s = i * bpp;
    const sample = (k: number) => (depth === 16 ? px[s + k * 2]! : px[s + k]!);
    let r: number, g: number, b: number;
    if (ctype === 3) { const p = px[s]! * 3; r = palette![p]!; g = palette![p + 1]!; b = palette![p + 2]!; }
    else if (ctype === 0 || ctype === 4) { r = g = b = sample(0); }
    else { r = sample(0); g = sample(1); b = sample(2); }
    out[i * 3] = r; out[i * 3 + 1] = g; out[i * 3 + 2] = b;
  }
  return { width, height, channels: 3, data: out };
}

const r3 = (x: number) => Math.round(x * 1000) / 1000;

export function analyzeImage(img: DecodedImage, maxPixels = 2_000_000): Record<string, unknown> {
  const { width, height, data } = img;
  const step = Math.max(1, Math.ceil(Math.sqrt((width * height) / maxPixels)));
  const hist = new Array(256).fill(0) as number[];
  const zones = Array.from({ length: 9 }, () => ({ sum: 0, n: 0 }));
  let n = 0, clipped = 0, crushed = 0, sr = 0, sg = 0, sb = 0, satSum = 0;
  const sats: number[] = [];
  let neutralN = 0, castRB = 0, castGM = 0;
  for (let y = 0; y < height; y += step) {
    for (let x = 0; x < width; x += step) {
      const i = (y * width + x) * 3;
      const r = data[i]!, g = data[i + 1]!, b = data[i + 2]!;
      const luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      hist[Math.min(255, Math.round(luma))]! += 1;
      n++;
      if (r >= 254 || g >= 254 || b >= 254) clipped++;
      if (luma <= 5) crushed++;
      sr += r; sg += g; sb += b;
      const mx = Math.max(r, g, b), mn = Math.min(r, g, b);
      const sat = mx > 0 ? (mx - mn) / mx : 0;
      satSum += sat;
      if (n % 7 === 0) sats.push(sat);
      if (sat < 0.15 && luma > 40 && luma < 220) { neutralN++; castRB += (r - b) / 255; castGM += (g - (r + b) / 2) / 255; }
      const z = Math.min(2, Math.floor((3 * y) / height)) * 3 + Math.min(2, Math.floor((3 * x) / width));
      zones[z]!.sum += luma; zones[z]!.n++;
    }
  }
  const pct = (p: number) => { let acc = 0; const target = (p / 100) * n; for (let v = 0; v < 256; v++) { acc += hist[v]!; if (acc >= target) return r3(v / 255); } return 1; };
  sats.sort((a, b) => a - b);
  const hist16 = Array.from({ length: 16 }, (_, k) => r3(hist.slice(k * 16, k * 16 + 16).reduce((a, b) => a + b, 0) / n));
  return {
    size: { width, height, sampledPixels: n },
    luma: { p1: pct(1), p5: pct(5), p50: pct(50), p95: pct(95), p99: pct(99), histogram16: hist16 },
    clipping: { highlightClippedPct: r3((clipped / n) * 100), crushedBlacksPct: r3((crushed / n) * 100) },
    color: {
      meanRgb: [r3(sr / n / 255), r3(sg / n / 255), r3(sb / n / 255)],
      neutralPixelsPct: r3((neutralN / n) * 100),
      castRedMinusBlue: neutralN ? r3(castRB / neutralN) : null,
      castGreenMinusMagenta: neutralN ? r3(castGM / neutralN) : null,
      saturationMean: r3(satSum / n),
      saturationP95: sats.length ? r3(sats[Math.floor(0.95 * (sats.length - 1))]!) : null,
    },
    exposureGrid3x3: zones.map((z) => r3(z.n ? z.sum / z.n / 255 : 0)),
  };
}

export function analyzeImageFile(path: string): Record<string, unknown> {
  return analyzeImage(decodePng(readFileSync(path)));
}
