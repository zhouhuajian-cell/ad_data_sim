const assert = require('node:assert/strict');
const path = require('node:path');
const {pathToFileURL} = require('node:url');

(async () => {
  const {forwardPlanningPath: forward, drawForwardPlanningLine: draw, observedPlanningPath: observed, planningLineStyle: style, PLANNING_COLORS: colors} = await import(pathToFileURL(path.resolve(__dirname, '../dashboard/static/obj_planning_overlay.js')));
  const track = Array.from({length: 70}, (_, i) => [i, 0, 0, .1]);
  const times = track.map((_, i) => i / 10);
  const before = JSON.stringify(track);
  const p = forward(track, {index: 20, frontOffset: 2.5, maxDistance: 10, timeline: true, times});
  assert.equal(p[0][0], 22.5); assert.equal(p.at(-1)[0], 32.5);
  assert(p.every(q => q[0] > track[20][0]));
  assert.deepEqual(forward(track, {index: 69}), []);
  const short = forward(track, {index: 3, frontOffset: 0, times, horizonSeconds: .25});
  assert(Math.abs(short.at(-1)[0] - 5.5) < 1e-7);
  const gap = track.map(p => p.slice()); gap[24] = null;
  assert(forward(gap, {index: 20, frontOffset: 0}).every(q => q[0] <= 23));
  assert.deepEqual(forward(gap, {index: 24}), []);
  assert.deepEqual(forward([[1, 0], [1, 0], [1, 0]], {frontOffset: 0}), []);
  const second = track.map(p => [p[0] + 10, 5, 0, .1]);
  assert.equal(forward(second, {index: 20, frontOffset: 2.5})[0][1], 5);
  assert.equal(JSON.stringify(track), before);
  assert(observed([[0,0],[.2,0],[.4,0]], {frontOffset:2.5}).length >= 2);
  assert.deepEqual(observed([[0,0],null,[1,0]]), []);
  assert.deepEqual(observed([[0,0],[0,0]]), []);
  assert(style('real').width >= 2 && style('real').opacity >= .8);
  assert(style('synthetic').width > style('ego').width);
  assert(!colors.includes('#55aaff') && !colors.includes('#39cfff'));
  const strokes = [];
  const ctx = {save(){},restore(){},setLineDash(){},beginPath(){},moveTo(){},lineTo(){},
    stroke(){strokes.push({width:this.lineWidth, alpha:this.globalAlpha});}};
  draw(ctx, [[0, 0, 0, .1], [30, 0, 0, .1]], p => [p[0], p[1]], {color:'#39cfff',width:1.6});
  assert(strokes.length >= 20);
  assert(strokes.every(s => s.width <= 1.6 && s.width >= 1.0));
  assert(strokes.at(-1).alpha < strokes[0].alpha / 5);
  console.log('PASS: forward-only, bumper offset, horizon, distance cap, gaps, stopped/end, independent vehicles, route immutability, thin fading stroke');
})().catch(e => {console.error(e);process.exit(1);});
