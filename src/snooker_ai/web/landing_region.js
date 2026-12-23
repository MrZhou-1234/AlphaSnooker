import * as THREE from 'three';

const ROWS = 384;
const MAX_SHAPES = 64;
const MIN_SIZE = .035;
const DRAG_TYPE = 'application/x-snooker-landing-shape';
const byId = id => document.getElementById(id);
const clamp = (value, low, high) => Math.max(low, Math.min(high, value));
const sameSize = (a, b) => a?.width === b?.width && a?.length === b?.length;

function inside([x, y], table) {
  return x >= 0 && x <= table.width && y >= 0 && y <= table.length;
}

function contains(shape, [x, y]) {
  if (shape.kind === 'circle') return Math.hypot(x - shape.x, y - shape.y) <= shape.radius;
  return x >= shape.x && x <= shape.x + shape.width && y >= shape.y && y <= shape.y + shape.height;
}

function handles(shape) {
  const {x, y, width, height, radius} = shape;
  if (shape.kind === 'circle') return [[x + radius, y]];
  return [[x, y], [x + width, y], [x + width, y + height], [x, y + height]];
}

function move(shape, x, y, table) {
  if (shape.kind === 'circle') {
    const r = shape.radius;
    return {...shape, x:clamp(x, r, table.width - r), y:clamp(y, r, table.length - r)};
  }
  return {...shape, x:clamp(x, 0, table.width - shape.width), y:clamp(y, 0, table.length - shape.height)};
}

function resize(shape, handle, [x, y], table) {
  if (shape.kind === 'circle') {
    const limit = Math.min(shape.x, table.width - shape.x, shape.y, table.length - shape.y);
    return {...shape, radius:clamp(Math.hypot(x - shape.x, y - shape.y), Math.min(MIN_SIZE / 2, limit), limit)};
  }
  const [anchorX, anchorY] = handles(shape)[(handle + 2) % 4];
  const left = handle === 0 || handle === 3, bottom = handle < 2;
  const minimumX = Math.min(MIN_SIZE, left ? anchorX : table.width-anchorX);
  const minimumY = Math.min(MIN_SIZE, bottom ? anchorY : table.length-anchorY);
  x = left ? clamp(x, 0, anchorX - minimumX) : clamp(x, anchorX + minimumX, table.width);
  y = bottom ? clamp(y, 0, anchorY - minimumY) : clamp(y, anchorY + minimumY, table.length);
  return {...shape, x:Math.min(x, anchorX), y:Math.min(y, anchorY),
          width:Math.abs(x - anchorX), height:Math.abs(y - anchorY)};
}

export class LandingRegionEditor {
  constructor(scene, blocked, onChange) {
    this.scene = scene;
    this.blocked = blocked;
    this.onChange = onChange;
    this.canvas = document.createElement('canvas');
    this.brushCanvas = document.createElement('canvas');
    this.shapes = [];
    this.mode = null;
    this.selected = -1;
    this.active = false;
    this.bind();
  }

  sync(table, context, initialRegion=null) {
    const changedSize = !sameSize(table, this.table);
    if (changedSize) this.configure(table);
    if (!changedSize && context === this.context) return;
    this.context = context;
    this.active = context !== null;
    this.shapes = (initialRegion?.shapes || []).map(shape => ({...shape}));
    this.cells.fill(0);
    this.ink = 0;
    const brush = initialRegion?.brush;
    if (brush?.columns === this.columns && brush.rows === ROWS) {
      const bytes = atob(brush.mask);
      for (let i = 0; i < this.cells.length; i++) {
        const value = (bytes.charCodeAt(i >> 3) >> (i & 7)) & 1;
        this.cells[i] = value;
        this.ink += value;
      }
    }
    this.selected = -1;
    this.refreshBrush();
    this.setMode(null);
  }

  configure(table) {
    this.table = table;
    this.columns = clamp(Math.ceil(table.width / table.length * ROWS), 1, ROWS);
    this.cells = new Uint8Array(this.columns * ROWS);
    this.canvas.width = this.columns * 2;
    this.canvas.height = ROWS * 2;
    this.brushCanvas.width = this.columns;
    this.brushCanvas.height = ROWS;
    const corners = [[0,0], [table.width,0], [table.width,table.length], [0,table.length]];
    const geometry = new THREE.BufferGeometry();
    const positions = corners.flatMap(xy => this.scene.world(...xy, .005).toArray());
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    geometry.setAttribute('uv', new THREE.Float32BufferAttribute([0,1,1,1,1,0,0,0], 2));
    geometry.setIndex([0,1,2,0,2,3]);
    if (this.overlay) {
      this.scene.scene.remove(this.overlay);
      this.overlay.geometry.dispose();
      this.overlay.material.map.dispose();
      this.overlay.material.dispose();
    }
    const map = new THREE.CanvasTexture(this.canvas);
    map.colorSpace = THREE.SRGBColorSpace;
    const material = new THREE.MeshBasicMaterial({map, side:THREE.DoubleSide, transparent:true,
      depthWrite:false, toneMapped:false});
    this.overlay = new THREE.Mesh(geometry, material);
    this.overlay.name = 'desired-landing-region';
    this.overlay.visible = false;
    this.scene.scene.add(this.overlay);
  }

  get hasRegion() { return this.shapes.length > 0 || this.ink > 0; }

  includes(point) {
    if (!point || !inside(point, this.table)) return false;
    if (this.shapes.some(shape => contains(shape, point))) return true;
    const [x, y] = point;
    const col = Math.min(this.columns - 1, Math.floor(x / this.table.width * this.columns));
    const row = Math.min(ROWS - 1, Math.floor(y / this.table.length * ROWS));
    return !!this.cells[row * this.columns + col];
  }

  data() {
    if (!this.hasRegion) return null;
    let brush = null;
    if (this.ink) {
      const bytes = new Uint8Array(Math.ceil(this.cells.length / 8));
      this.cells.forEach((value, i) => { if (value) bytes[i >> 3] |= 1 << (i & 7); });
      brush = {columns:this.columns, rows:ROWS, mask:btoa(String.fromCharCode(...bytes))};
    }
    return {shapes:this.shapes.map(shape => ({...shape})), brush};
  }

  setMode(mode, pendingShape=null) {
    this.mode = mode;
    this.pendingShape = pendingShape;
    this.cursor = null;
    const pointer = this.gesture?.pointer;
    this.gesture = null;
    if (pointer !== undefined && this.element.hasPointerCapture(pointer)) this.element.releasePointerCapture(pointer);
    this.element.style.cursor = mode ? 'crosshair' : '';
    this.render();
  }

  add(kind, [x, y]) {
    if (this.shapes.length >= MAX_SHAPES) {
      byId('landingHint').textContent = `最多可添加 ${MAX_SHAPES} 个图形，可先删除不需要的图形。`;
      return;
    }
    const shape = kind === 'circle'
      ? {kind, x, y, radius:Math.min(.18, this.table.width / 2, this.table.length / 2)}
      : {kind, x:x-.18, y:y-.13, width:Math.min(.36, this.table.width), height:Math.min(.26, this.table.length)};
    this.shapes.push(move(shape, shape.x, shape.y, this.table));
    this.selected = this.shapes.length - 1;
    this.pendingShape = null;
    this.render();
    this.onChange();
  }

  get brushRadius() { return Number(byId('landingBrushSize').value) / 100; }

  stroke(from, to) {
    const {width, length} = this.table, radius = this.brushRadius, value = Number(this.mode === 'paint');
    const dx = width / this.columns, dy = length / ROWS;
    const col0 = clamp(Math.floor((Math.min(from[0], to[0]) - radius) / dx), 0, this.columns - 1);
    const col1 = clamp(Math.floor((Math.max(from[0], to[0]) + radius) / dx), 0, this.columns - 1);
    const row0 = clamp(Math.floor((Math.min(from[1], to[1]) - radius) / dy), 0, ROWS - 1);
    const row1 = clamp(Math.floor((Math.max(from[1], to[1]) + radius) / dy), 0, ROWS - 1);
    const sx = to[0] - from[0], sy = to[1] - from[1], squared = sx*sx + sy*sy;
    for (let row = row0; row <= row1; row++) {
      for (let col = col0; col <= col1; col++) {
        const x = (col+.5)*dx-from[0], y = (row+.5)*dy-from[1];
        const t = squared ? clamp((x*sx+y*sy)/squared, 0, 1) : 0;
        if ((x-t*sx)**2+(y-t*sy)**2 > radius*radius) continue;
        const i = row*this.columns+col;
        this.ink += value - this.cells[i];
        this.cells[i] = value;
      }
    }
    this.refreshBrush();
  }

  refreshBrush() {
    const ctx = this.brushCanvas.getContext('2d');
    const image = ctx.createImageData(this.columns, ROWS);
    this.cells.forEach((value, i) => { if (value) image.data.set([67, 205, 188, 118], i*4); });
    ctx.putImageData(image, 0, 0);
  }

  render() {
    if (!this.overlay) return;
    this.overlay.visible = this.active && (this.hasRegion || !!this.cursor);
    const ctx = this.canvas.getContext('2d');
    ctx.setTransform(1,0,0,1,0,0);
    ctx.clearRect(0,0,this.canvas.width,this.canvas.height);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(this.brushCanvas, 0, 0, this.canvas.width, this.canvas.height);
    ctx.setTransform(this.canvas.width/this.table.width,0,0,this.canvas.height/this.table.length,0,0);
    for (const [i, shape] of this.shapes.entries()) {
      ctx.beginPath();
      if (shape.kind === 'circle') ctx.arc(shape.x, shape.y, shape.radius, 0, 2*Math.PI);
      else ctx.rect(shape.x, shape.y, shape.width, shape.height);
      ctx.fillStyle = 'rgba(252,199,96,.33)';
      ctx.strokeStyle = '#ffcf71';
      ctx.lineWidth = .010;
      ctx.fill();
      ctx.stroke();
      if (this.mode === 'shapes' && i === this.selected) {
        ctx.fillStyle = '#fff1c6';
        for (const [x, y] of handles(shape)) ctx.fillRect(x-.017,y-.017,.034,.034);
      }
    }
    if (this.cursor) {
      ctx.beginPath();
      ctx.arc(...this.cursor, this.brushRadius, 0, 2*Math.PI);
      ctx.strokeStyle = this.mode === 'erase' ? '#ffcec0' : '#c4fff2';
      ctx.lineWidth = .008;
      ctx.stroke();
    }
    this.overlay.material.map.needsUpdate = true;
    byId('landingEdit').setAttribute('aria-pressed', this.mode === 'shapes');
    byId('landingPaint').setAttribute('aria-pressed', this.mode === 'paint');
    byId('landingErase').setAttribute('aria-pressed', this.mode === 'erase');
    byId('landingDelete').disabled = this.selected < 0;
    byId('landingClearBrush').disabled = !this.ink;
    byId('landingFinish').hidden = !this.mode;
    byId('landingHint').textContent = this.pendingShape ? '在台面单击一次放置图形。'
      : this.mode === 'shapes' ? '拖图形内部移动，拖浅色控制点调整大小。'
      : this.mode === 'paint' ? '按住鼠标在台面涂抹。' : this.mode === 'erase' ? '按住鼠标擦除涂层。'
      : this.hasRegion ? `已标记 ${this.shapes.length} 个图形${this.ink?'及手绘范围':''}。`
      : '可从这里拖入图形，也可用圆刷直接标记台面。';
  }

  bind() {
    const el = this.element = this.scene.renderer.domElement;
    const point = event => this.scene.intersection(event)?.xy;
    const available = () => this.active && !this.blocked();
    for (const button of document.querySelectorAll('[data-landing-shape]')) {
      const kind = button.dataset.landingShape;
      button.addEventListener('dragstart', event => {
        if (!available()) { event.preventDefault(); return; }
        event.dataTransfer.setData(DRAG_TYPE, kind);
        event.dataTransfer.effectAllowed = 'copy';
        this.setMode('shapes');
      });
      button.onclick = () => { if (available()) this.setMode('shapes', kind); };
    }
    el.addEventListener('dragover', event => {
      if (available() && event.dataTransfer.types.includes(DRAG_TYPE)) {
        event.preventDefault();
        event.dataTransfer.dropEffect = 'copy';
      }
    });
    el.addEventListener('drop', event => {
      const kind = event.dataTransfer.getData(DRAG_TYPE);
      if (!available() || !['rectangle','circle'].includes(kind)) return;
      event.preventDefault();
      const xy = point(event);
      if (xy && inside(xy, this.table)) this.add(kind, xy);
    });
    for (const [id,mode] of [['landingEdit','shapes'],['landingPaint','paint'],['landingErase','erase']]) {
      byId(id).onclick = () => { if (available()) this.setMode(this.mode === mode ? null : mode); };
    }
    byId('landingFinish').onclick = () => this.setMode(null);
    byId('landingBrushSize').oninput = () => {
      byId('landingBrushValue').textContent = `${byId('landingBrushSize').value} 厘米`;
      this.render();
    };
    byId('landingDelete').onclick = () => {
      if (!available() || this.selected < 0) return;
      this.shapes.splice(this.selected, 1);
      this.selected = -1;
      this.render();
      this.onChange();
    };
    byId('landingClearBrush').onclick = () => {
      if (!available()) return;
      this.cells.fill(0);
      this.ink = 0;
      this.refreshBrush();
      this.render();
      this.onChange();
    };
    el.addEventListener('pointerdown', event => {
      if (!this.active || !this.mode || event.button !== 0) return;
      event.stopImmediatePropagation();
      const xy = point(event);
      if (!available() || !xy || !inside(xy, this.table)) return;
      const pointer = event.pointerId;
      if (this.mode === 'shapes') {
        if (this.pendingShape) { this.add(this.pendingShape, xy); return; }
        const handle = this.selected < 0 ? -1 : handles(this.shapes[this.selected])
          .findIndex(([x,y]) => Math.hypot(x-xy[0],y-xy[1]) < .043);
        if (handle < 0) this.selected = this.shapes.findLastIndex(shape => contains(shape, xy));
        if (this.selected >= 0) this.gesture = {pointer, xy, shape:{...this.shapes[this.selected]}, handle};
      } else {
        this.gesture = {pointer, xy};
        this.cursor = xy;
        this.stroke(xy, xy);
        this.onChange();
      }
      if (this.gesture) el.setPointerCapture(pointer);
      this.render();
    }, true);
    el.addEventListener('pointermove', event => {
      if (!this.active || !this.mode || !available()) return;
      const xy = point(event), drag = this.gesture;
      if (!xy || drag && drag.pointer !== event.pointerId) return;
      if (this.mode === 'shapes') {
        if (!drag) return;
        const {shape, handle} = drag;
        this.shapes[this.selected] = handle >= 0 ? resize(shape, handle, xy, this.table)
          : move(shape, shape.x + xy[0] - drag.xy[0], shape.y + xy[1] - drag.xy[1], this.table);
      } else {
        this.cursor = inside(xy, this.table) ? xy : null;
        if (drag) {
          const clipped = [clamp(xy[0],0,this.table.width), clamp(xy[1],0,this.table.length)];
          this.stroke(drag.xy, clipped);
          drag.xy = clipped;
        }
      }
      this.render();
      if (drag) this.onChange();
    }, true);
    const end = event => {
      if (!this.active || !this.mode || event.type === 'pointerup' && event.button !== 0) return;
      event.stopImmediatePropagation();
      if (this.gesture?.pointer === event.pointerId) this.gesture = null;
    };
    el.addEventListener('pointerup', end, true);
    el.addEventListener('pointercancel', end, true);
    el.addEventListener('pointerleave', () => { if (this.cursor) { this.cursor = null; this.render(); } });
  }
}
