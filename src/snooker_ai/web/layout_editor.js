const element = id => document.getElementById(id);
const labels = {
  red: '红球', yellow: '黄球', green: '绿球', brown: '咖啡球',
  blue: '蓝球', pink: '粉球', black: '黑球', white: '母球',
};

export class LayoutEditor {
  constructor(command, syncInteraction, blocked) {
    this.command = command;
    this.syncInteraction = syncInteraction;
    this.blocked = blocked;
    this.active = false;
    this.colour = null;
    this.selected = null;
    this.contextKey = null;
    this.palette = new Map();
    for (const [colour, name] of Object.entries(labels)) {
      if (colour === 'white') continue;
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'layout-colour';
      const swatch = document.createElement('i');
      swatch.dataset.colour = colour;
      swatch.setAttribute('aria-hidden', 'true');
      button.append(swatch, name);
      button.onclick = () => {
        this.colour = this.colour === colour ? null : colour;
        this.render(this.data);
      };
      this.palette.set(colour, button);
      element('layoutPalette').append(button);
    }
    element('layoutEditMode').onchange = () => {
      this.colour = null;
      this.syncInteraction();
      this.render(this.data);
    };
    element('layoutRemove').onclick = () => this.perform('layout_remove', {id:this.selected});
    element('layoutClear').onclick = () => this.perform('layout_reset', {preset:'empty'});
    element('layoutRack').onclick = () => this.perform('layout_reset', {preset:'breakoff'});
    element('layoutApply').onclick = () => this.perform('layout_context', {
      player: Number(element('layoutPlayer').value),
      scores: [0, 1].map(seat => Number(element('layoutScore'+seat).value)),
      phase: element('layoutPhase').value,
    });
  }

  get editing() {
    return this.active && element('layoutEditMode').checked;
  }

  async perform(action, data) {
    if (!this.active || this.blocked()) return;
    try {
      return await this.command(action, data);
    } catch {
      return undefined;
    }
  }

  select(id) {
    this.selected = id ?? null;
    this.colour = null;
    this.render(this.data);
  }

  async selectPoint(xy, id) {
    if (this.blocked()) return;
    if (id || !this.colour) {
      this.select(id);
      return;
    }
    const existing = new Set(this.data.state.balls.map(ball => ball.id));
    const result = await this.perform('layout_add', {colour:this.colour, xy});
    if (result) {
      this.selected = result.state.balls.find(ball => !existing.has(ball.id))?.id ?? null;
      this.render(result);
    }
  }

  render(data) {
    const active = data.mode === 'layout_lab';
    if (this.active !== active) {
      this.selected = null;
      this.colour = null;
      this.contextKey = null;
      if (active) element('layoutEditMode').checked = true;
    }
    this.active = active;
    this.data = data;
    element('layoutEditor').hidden = !active;
    if (!active) return;
    const state = data.state, editor = data.layout_editor || {};
    const available = new Set(editor.available_colours || []);
    if (this.colour && !available.has(this.colour)) this.colour = null;
    const blocked = data.busy;
    for (const [colour, button] of this.palette) {
      button.disabled = blocked || !this.editing || !available.has(colour);
      button.setAttribute('aria-pressed', String(colour === this.colour));
    }
    const selected = state.balls.find(ball => ball.id === this.selected);
    if (!selected) this.selected = null;
    const selectedName = selected && (labels[selected.colour] + (selected.colour === 'red' ? ' ' + selected.id.replace(/^red_?/, '') : ''));
    element('layoutCounts').textContent = `红球 ${editor.red_count ?? 0}/${editor.max_reds ?? 15} · 彩球 ${state.balls.filter(ball => !['white','red'].includes(ball.colour)).length}/6`;
    element('layoutInstructions').textContent = this.colour
      ? '单击台面空处放置' + labels[this.colour] + (this.colour === 'red' ? '，可连续添加。' : '。')
      : this.editing ? (selectedName ? '已选中' + selectedName + '。' : '') + '拖动调整球位，单击选择球。'
      : '编辑已关闭，可瞄准及试打。';
    element('layoutPlanHint').textContent = editor.plan_error || '可在设置中载入模型。分析持续到手动停止。';
    element('layoutRemove').disabled = blocked || !this.editing || !selected || selected.id === 'cue';
    for (const id of ['layoutEditMode','layoutClear','layoutRack','layoutApply',
                      'layoutPhase','layoutPlayer','layoutScore0','layoutScore1']) {
      element(id).disabled = blocked;
    }
    const contextKey = JSON.stringify([state.phase, state.player, state.scores]);
    if (this.contextKey !== contextKey) {
      this.contextKey = contextKey;
      element('layoutPhase').value = state.phase === 'colour' ? 'colour' : state.phase === 'red' ? 'red' : 'clearance';
      element('layoutPlayer').value = state.player;
      for (const seat of [0, 1]) element('layoutScore'+seat).value = state.scores[seat];
    }
  }
}
