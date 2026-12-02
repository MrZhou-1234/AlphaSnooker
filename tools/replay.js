import {TableScene} from '/assets/scene.js';
import {renderStrokeLabels} from '/assets/stroke_labels.js';

const $ = id => document.getElementById(id);
const colours = {red:'红球', white:'母球', yellow:'黄球', green:'绿球', brown:'棕球', blue:'蓝球', pink:'粉球', black:'黑球'};
const phases = {red:'红球回合', colour:'彩球回合', clearance:'依序清彩', respotted_black:'争黑', finished:'本局结束'};
const intents = {attack:'进攻', safety:'防守', snooker:'做斯诺克', escape:'解球', breakoff:'开球'};
let scene;
try {
  scene = new TableScene($('viewport'), () => {}, () => {});
} catch (error) {
  status('无法显示 3D 球桌：浏览器未能初始化 WebGL2。请开启图形加速或换用支持 WebGL2 的浏览器。');
  throw error;
}
let record, meta, stroke, index = 0, time = -.65, duration = 0, playing = false;
let generation = 0, loading = false, playWhenReady = false, settled = false;
let actualPaths = {}, trailPaths = {}, lastTrailTime = -1, cueVisible = false;
const wait = ms => new Promise(resolve => setTimeout(resolve, ms));

async function jsonRequest(url, options) {
  const response = await fetch(url, options);
  const body = await response.json();
  if (!response.ok) throw Error(body.error || '读取失败');
  return body;
}

function status(text) {
  $('status').textContent = text;
}

function stateBefore(i) {
  return record.strokes[i].state_before || (i === 0 ? record.initial_state : record.strokes[i - 1].state_after);
}

function updateControls() {
  $('prev').disabled = loading || index <= 0;
  $('next').disabled = loading || index >= record.strokes.length - 1;
  $('play').disabled = !stroke;
  $('restart').disabled = !stroke;
  $('scrub').disabled = !stroke || !duration;
  $('play').textContent = playing || playWhenReady ? '暂停' : '播放';
}

function updateScore(state) {
  if (!state) return;
  for (let seat = 0; seat < 2; seat++) {
    $('score' + seat).textContent = state.scores?.[seat] ?? '—';
    $('player' + seat).classList.toggle('active', state.player === seat);
    const activeBreak = state.player === seat && state.phase !== 'finished' && state.break_points > 0;
    $('break' + seat).hidden = !activeBreak;
    $('break' + seat).textContent = 'BREAK ' + state.break_points;
  }
  $('phase').textContent = phases[state.phase] || state.phase;
}

function showDetails() {
  const row = record.strokes[index], shot = row.executed_shot || row.shot || {};
  const target = stateBefore(index)?.balls?.find(ball => ball.id === shot.target_id);
  $('shotCount').textContent = `${index + 1} / ${record.strokes.length}`;
  $('progressLabel').textContent = `第 ${index + 1} 杆 · ${intents[shot.intent] || (shot.decision ? '裁判决定' : '击球')}`;
  $('turnBadge').textContent = `玩家 ${(row.player ?? stateBefore(index)?.player ?? 0) + 1}`;
  $('policy').textContent = row.policy || '';
  $('intent').textContent = `${intents[shot.intent] || '—'} / ${colours[target?.colour] || shot.target_id || shot.decision || '—'}`;
  $('angle').textContent = shot.phi_deg == null ? '—' : shot.phi_deg.toFixed(2) + '°';
  $('replaySpeed').textContent = shot.cue_speed_mps == null ? '—' : shot.cue_speed_mps.toFixed(3) + ' m/s';
  $('replaySpin').textContent = `${(shot.side || 0).toFixed(3)} / ${(shot.top || 0).toFixed(3)}`;
  $('replayElevation').textContent = (shot.elevation_deg || 0).toFixed(2) + '°';
  $('result').textContent = row.foul_points ? `犯规，罚 ${row.foul_points} 分` : `得 ${row.points || 0} 分`;
  $('result').title = (row.foul_reasons || []).join('、');
  renderStrokeLabels($('strokeLabels'), row.shot_metrics);
  $('strokeSelect').value = index;
}

function resetCue(visible) {
  if (cueVisible === visible) return;
  cueVisible = visible;
  scene.cue(stroke?.before, stroke?.shot, visible);
  scene.cueGroup.position.set(0, 0, 0);
}

function pathsOf(outcome) {
  if (!outcome) return {};
  return Object.keys(outcome.trajectories_3d || {}).length ? outcome.trajectories_3d : outcome.trajectories || {};
}

// Binary search preserves actual timestamps, including nonuniform collision samples.
function segment(path, t) {
  let low = 0, high = path.length - 1;
  while (low < high) {
    const middle = Math.ceil((low + high) / 2);
    if (path[middle][0] <= t) low = middle;
    else high = middle - 1;
  }
  return low;
}

function position(path, t) {
  if (!path?.length) return null;
  const i = segment(path, t), a = path[i], b = path[Math.min(i + 1, path.length - 1)];
  const mix = Math.max(0, Math.min(1, (t - a[0]) / (b[0] - a[0] || 1)));
  return a.slice(1).map((value, axis) => value + mix * (b[axis + 1] - value));
}

function renderMotion(force = false) {
  if (!stroke) return;
  const t = Math.max(0, Math.min(duration, time));
  $('scrub').value = duration ? Math.round(t / duration * 1000) : 0;
  $('timeLabel').textContent = `${t.toFixed(2)} / ${duration.toFixed(2)} s`;
  if (settled) {
    scene.setBalls(stroke.after);
    updateScore(stroke.after);
    resetCue(false);
    return;
  }
  if (!stroke.actual) {
    scene.setBalls(time > 0 ? stroke.after : stroke.before);
    updateScore(time > 0 ? stroke.after : stroke.before);
    return;
  }
  const positions = {}, pocketed = new Set();
  for (const [id, path] of Object.entries(actualPaths)) {
    const p = position(path, t);
    if (p) positions[id] = p;
  }
  for (const event of stroke.actual.events || []) {
    if (['ball_pocket', 'ball_off_table'].includes(event.type) && event.time <= t) pocketed.add(event.ids[0]);
  }
  if (t >= duration) {
    for (const id of [...(stroke.actual.potted || []), ...(stroke.actual.off_table || [])]) pocketed.add(id);
  }
  scene.setBalls(stroke.before, positions, pocketed);
  updateScore(stroke.before);
  resetCue(time < .06);
  if (cueVisible && time < 0) {
    const angle = stroke.shot.phi_deg * Math.PI / 180;
    const offset = time < -.12 ? .025 + .09 * Math.sin((time + .65) / .53 * Math.PI) : -time * .5;
    scene.cueGroup.position.copy(scene.direction(-Math.cos(angle) * offset, -Math.sin(angle) * offset));
  }
  if (force || Math.abs(t - lastTrailTime) >= 1 / 30) {
    const visible = {};
    if ($('actual').checked) {
      for (const [id, path] of Object.entries(trailPaths)) {
        visible[id] = path.slice(0, segment(path, t) + 1);
        const p = position(actualPaths[id], t);
        if (p) visible[id].push([t, ...p]);
      }
    }
    scene.paths(scene.actualGroup, visible, 0xf1ab6f, false);
    lastTrailTime = t;
  }
}

function refreshIdeal() {
  scene.paths(scene.idealGroup, $('ideal').checked ? pathsOf(stroke?.ideal) : {}, 0x7bdef4, true);
}

async function selectStroke(i, autoplay = false) {
  const ticket = ++generation;
  index = Math.max(0, Math.min(record.strokes.length - 1, i));
  playing = false;
  playWhenReady = autoplay;
  loading = true;
  stroke = null;
  cueVisible = false;
  settled = false;
  time = -.65;
  duration = 0;
  scene.setPaths({}, {});
  scene.cue(null, null, false);
  const before = stateBefore(index);
  if (before) { scene.setBalls(before); updateScore(before); }
  showDetails();
  $('source').textContent = '准备中';
  $('comparison').textContent = '';
  $('timeLabel').textContent = '0.00 / 0.00 s';
  $('scrub').value = 0;
  status('正在重建本杆运动，首次加载需要初始化物理引擎…');
  updateControls();
  try {
    let result;
    while (ticket === generation) {
      const response = await fetch(`/api/stroke?index=${index}&revision=${meta.revision}`);
      result = await response.json();
      if (!response.ok) throw Error(result.error || '重建失败');
      if (response.status !== 202) break;
      await wait(200);
    }
    if (ticket !== generation) return;
    stroke = result;
    renderStrokeLabels($('strokeLabels'), stroke.shot_metrics);
    actualPaths = pathsOf(stroke.actual);
    trailPaths = {};
    for (const [id, path] of Object.entries(actualPaths)) {
      // Drop repeated positions from drawn trails, while retaining timed samples for motion.
      const unique = [];
      for (const point of path) {
        const previous = unique[unique.length - 1];
        if (!previous || Math.hypot(point[1] - previous[1], point[2] - previous[2]) > .00001) unique.push(point);
      }
      if (unique.length > 1) trailPaths[id] = unique;
    }
    duration = Math.max(0, stroke.actual?.duration || 0, ...Object.values(actualPaths).map(path => path.at(-1)?.[0] || 0));
    if (stroke.status === 'decision') duration = .8;
    $('source').textContent = {recorded_trajectory:'记录的轨迹', physics_reconstruction:'物理重建', recorded_states:'裁判决定'}[stroke.source] || '—';
    status(stroke.note + (stroke.ideal_warning ? ' 理想路线无法重建。' : ''));
    const check = stroke.comparison;
    $('comparison').classList.toggle('warning', !!check && !check.matches);
    $('comparison').textContent = check ? `${check.matches ? '已核对原记录' : '与原记录有差异'} · 杆后球位最大偏差 ${check.max_position_error_mm.toFixed(3)} mm${check.ball_set_difference.length ? ' · 球集合不同' : ''}` : '';
    refreshIdeal();
    lastTrailTime = -1;
    playing = playWhenReady;
    renderMotion(true);
  } catch (error) {
    if (ticket !== generation) return;
    status(error.message + ' 可切换其他杆或查看记录的杆后局面。');
    $('source').textContent = '重建未完成';
  } finally {
    if (ticket === generation) { loading = false; playWhenReady = false; updateControls(); }
  }
}

function renderStats() {
  const aSeat = record.result?.a_seat ?? 0;
  const players = record.game_metrics?.players;
  const shotStats = record.result?.a_b_shot_statistics;
  const breaks = record.result?.a_b_break_metrics;
  const pct = value => value == null ? '—' : (value * 100).toFixed(1) + '%';
  const values = [0, 1].map(seat => {
    const player = players?.find(p => p.seat === seat);
    const gamePlayer = record.match_statistics?.[seat];
    const identity = seat === aSeat ? 0 : 1;
    if (gamePlayer) return {...gamePlayer, single_break_max:gamePlayer.max_break};
    return player || {...shotStats?.[identity], single_break_max:breaks?.[identity]?.max_break, single_break_mean:breaks?.[identity]?.mean_break};
  });
  const rows = [
    ['最高单杆', p => p.single_break_max ?? '—'],
    ['平均非零单杆', p => p.single_break_mean == null ? '—' : p.single_break_mean.toFixed(1)],
    ['进攻进球率', p => pct(p.pot_success_rate)],
    ['长台进球率', p => pct(p.long_pot_success_rate)],
    ['安全球成功率', p => pct(p.safety_success_rate)],
    ['斯诺克成功率', p => pct(p.snooker_success_rate)]
  ];
  const table = document.createElement('table');
  for (const [label, format] of [['', (_, i) => `玩家 ${i + 1}`], ...rows]) {
    const row = table.insertRow();
    row.insertCell().textContent = label;
    values.forEach((player, seat) => { row.insertCell().textContent = format(player, seat); });
  }
  $('stats').replaceChildren(table);
  if (values.some(value => value.shot_metric_version && value.shot_metric_version !== meta.shot_metric_version)) {
    const note = document.createElement('p');
    note.className = 'help';
    note.textContent = '汇总沿用原文件的统计口径，旧记录的逐杆标签按当前规则判定。';
    $('stats').append(note);
  }
}

async function loadFrame() {
  ++generation;
  playing = false;
  [record, meta] = await Promise.all([jsonRequest('/frame.json'), jsonRequest('/api/meta')]);
  scene.build(meta.table, meta.physics, meta.geometry);
  $('fileName').textContent = meta.filename;
  $('tableInfo').textContent = `${meta.table.length.toFixed(3)} × ${meta.table.width.toFixed(3)} m · 球径 ${(meta.physics.radius * 2000).toFixed(1)} mm`;
  $('frameNumber').textContent = (record.result?.frame ?? 0) + 1;
  const aSeat = record.result?.a_seat ?? 0;
  for (let seat = 0; seat < 2; seat++) {
    $('name' + seat).textContent = `PLAYER ${seat === aSeat ? 'A' : 'B'} · SEAT ${seat}`;
    const policy = record.strokes.find(row => row.player === seat)?.policy;
    $('label' + seat).textContent = policy ? policy.split(/[\\/]/).pop() : '玩家 ' + (seat + 1);
    $('label' + seat).title = policy || '';
  }
  $('strokeSelect').replaceChildren(...record.strokes.map((row, i) => {
    const option = document.createElement('option');
    option.value = i;
    option.textContent = `第 ${i + 1} 杆 · 玩家 ${(row.player ?? 0) + 1} · ${row.foul_points ? '犯规 +' + row.foul_points : '得 ' + (row.points || 0) + ' 分'}`;
    return option;
  }));
  renderStats();
  await selectStroke(0);
}

scene.tick = dt => {
  if (!playing || !stroke) return;
  time += dt * Number($('playSpeed').value);
  if (time >= duration + .6) {
    settled = true;
    renderMotion(true);
    playing = false;
    updateControls();
    if ($('autoNext').checked && index < record.strokes.length - 1) selectStroke(index + 1, true);
  } else renderMotion();
};

$('play').onclick = () => {
  if (playing) playing = false;
  else {
    if (settled || time >= duration) { time = -.65; settled = false; lastTrailTime = -1; }
    playing = true;
  }
  updateControls();
};
$('restart').onclick = () => { time = -.65; settled = false; lastTrailTime = -1; playing = true; updateControls(); };
$('prev').onclick = () => selectStroke(index - 1);
$('next').onclick = () => selectStroke(index + 1);
$('strokeSelect').onchange = event => selectStroke(Number(event.target.value));
$('scrub').oninput = event => {
  playing = false;
  settled = false;
  time = Number(event.target.value) / 1000 * duration;
  renderMotion(true);
  updateControls();
};
$('startPose').onclick = () => {
  playing = false; settled = false; time = -.65;
  if (stroke) renderMotion(true);
  else if (record && stateBefore(index)) scene.setBalls(stateBefore(index));
  updateControls();
};
$('endPose').onclick = () => {
  playing = false;
  if (stroke) { settled = true; time = duration; renderMotion(true); }
  else {
    const after = record?.strokes[index]?.state_after;
    if (after) { scene.setBalls(after); updateScore(after); }
  }
  updateControls();
};
$('ideal').onchange = refreshIdeal;
$('actual').onchange = () => {
  if (!$('actual').checked) scene.paths(scene.actualGroup, {}, 0xf1ab6f, false);
  else { const wasSettled = settled; settled = false; renderMotion(true); settled = wasSettled; if (settled) renderMotion(); }
};
$('brightness').oninput = event => { scene.setBrightness(Number(event.target.value)); $('brightnessValue').textContent = Math.round(event.target.value * 100) + '%'; };
$('zoom').oninput = event => { scene.setViewZoom(Number(event.target.value)); $('zoomValue').textContent = Math.round(event.target.value * 100) + '%'; };
for (const button of document.querySelectorAll('[data-camera]')) button.onclick = () => {
  scene.cameraPreset(button.dataset.camera, stroke?.before || stateBefore(index), stroke?.shot || record.strokes[index].shot);
  document.querySelectorAll('[data-camera]').forEach(other => other.classList.toggle('active', other === button));
};
$('resetCamera').onclick = () => { scene.cameraPreset('broadcast'); document.querySelector('[data-camera="broadcast"]').click(); };
$('fullscreen').onclick = () => document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen();
$('file').onchange = async event => {
  const file = event.target.files[0];
  if (!file) return;
  playing = false;
  try {
    const frame = JSON.parse(await file.text());
    await jsonRequest('/api/frame', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({frame, filename:file.name})});
    await loadFrame();
  } catch (error) { status(error.message); }
  finally { event.target.value = ''; }
};
window.addEventListener('keydown', event => {
  if (['INPUT', 'SELECT', 'TEXTAREA'].includes(event.target.tagName)) return;
  if (event.code === 'Space') { event.preventDefault(); if (!$('play').disabled) $('play').click(); }
});
window.snookerReplay = {scene, get state() { return {index, time, duration, playing, loading, settled, stroke}; }};
loadFrame().catch(error => status(error.message));
