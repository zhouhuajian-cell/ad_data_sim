// Presentation only. The requested route and rendered object poses are unchanged.
export const PLANNING_COLORS = ['#ffad32', '#d69aff', '#ff76b5', '#fff075', '#ff735c', '#bdc0ff'];

export function planningLineStyle(kind, selected = false) {
  if (kind === 'real') return {width: 2.1, opacity: .82};
  if (kind === 'ego') return {width: 2.2, opacity: .9};
  return {width: selected ? 3.2 : 2.8, opacity: selected ? 1 : .94};
}

// Short observed tracks must remain visible without inventing future motion.
export function observedPlanningPath(track, options = {}) {
  const points = forwardPlanningPath(track, {...options, frontOffset: 0});
  if (points.length < 2) return [];
  const available = points.slice(1).reduce((sum, p, i) => sum + distance(points[i], p), 0);
  const offset = Math.min(options.frontOffset ?? 2.5, available * .2);
  return forwardPlanningPath(track, {...options, frontOffset: offset});
}

const valid = p => Array.isArray(p) && Number.isFinite(p[0]) && Number.isFinite(p[1]);
const distance = (a, b) => Math.hypot(b[0] - a[0], b[1] - a[1]);
const lerp = (a, b, t) => a.map((v, i) => Number.isFinite(v) && Number.isFinite(b[i]) ? v + (b[i] - v) * t : v);

export function forwardPlanningPath(track, options = {}) {
  const index = options.index ?? 0;
  if (!valid(track?.[index])) return [];
  const skip = Math.max(0, options.frontOffset ?? 2.5);
  const length = Math.max(0, options.maxDistance ?? 45);
  const times = options.times;
  const horizon = options.horizonSeconds ?? 3;
  const timed = Number.isFinite(times?.[index]);
  const deadline = timed ? times[index] + horizon : Infinity;
  const last = options.timeline && !timed ? index + 30 : track.length - 1;
  const result = [];
  let travelled = 0;
  for (let j = index + 1; j < track.length && j <= last; j++) {
    const a = track[j - 1], b = track[j];
    // Missing observations are gaps, never an invitation to connect to a later pose.
    if (!valid(a) || !valid(b)) break;
    if (timed && (!Number.isFinite(times[j]) || times[j] <= times[j - 1])) break;
    const d = distance(a, b);
    let end = 1;
    if (timed && times[j] > deadline) end = Math.max(0, (deadline - times[j - 1]) / (times[j] - times[j - 1]));
    if (d > 1e-6) {
      const lo = Math.max(0, (skip - travelled) / d);
      const hi = Math.min(end, (skip + length - travelled) / d, 1);
      if (hi > lo && lo <= 1) {
        if (!result.length) result.push(lerp(a, b, lo));
        result.push(lerp(a, b, hi));
      }
    }
    travelled += d * end;
    if (end < 1 || travelled >= skip + length) break;
  }
  return result.length > 1 ? result : [];
}

export function drawForwardPlanningLine(ctx, points, project, {color, width = 1.5, opacity = .85} = {}) {
  if (points.length < 2) return;
  const dense = [points[0]];
  points.slice(1).forEach((b, i) => {
    const a = points[i], count = Math.min(100, Math.max(1, Math.ceil(distance(a, b) / 1.5)));
    for (let j = 1; j <= count; j++) dense.push(lerp(a, b, j / count));
  });
  points = dense;
  const lengths = points.slice(1).map((p, i) => distance(points[i], p));
  const total = lengths.reduce((a, b) => a + b, 0);
  if (total < .01) return;
  ctx.save();
  ctx.setLineDash([]);
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.strokeStyle = color;
  let walked = 0, previous = project(points[0]);
  lengths.forEach((length, i) => {
    const next = project(points[i + 1]);
    const fade = Math.max(0, 1 - (walked + length / 2) / total);
    walked += length;
    if (previous && next) {
      ctx.globalAlpha = opacity * Math.pow(fade, .8);
      ctx.lineWidth = width * (.65 + .35 * fade);
      ctx.beginPath(); ctx.moveTo(...previous); ctx.lineTo(...next); ctx.stroke();
    }
    previous = next;
  });
  ctx.restore();
}
