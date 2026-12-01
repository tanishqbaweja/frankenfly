// Hit and pop effects, ours and game-style. In the simulation the enemies are visual only and pass through the fly.
// At each recorded hit (MuJoCo contact of the enemy sphere with the fly's head or thorax), on screen:
//  - a small pop at the contact: a white-gold burst with short rays that widens and fades in 0.1 s (sim);
//  - the enemy squashes about its feet and vanishes (level.js updateEnemy), with a small puff tinted like its cap at the
//    contact point, gone within poplen (0.3 s of video at the base speed) (fix pass F8: the run-1 pass puff sat at the
//    sphere centre, 6 mm up, big, soft and white, and read as a sky cloud);
//  - the fly flashes red (fly.setFlash, from Game.flash).
// At each dodge (fix pass F2, dodgepop=1): once the dodge is counted, the enemy shrinks about its feet (level.js) with
// the same kind of small tinted puff at its body, so it never walks back across the fly.
// The fly's body is never moved: it follows the recorded motion exactly (no knock-back). Pure functions of sim time.
import * as THREE from 'three';
import { smoothstep, rng } from './util.js';

let burstTex = null, puffTex = null;
function burstTexture() {
  if (burstTex) return burstTex;
  const c = document.createElement('canvas');
  c.width = c.height = 128;
  const g = c.getContext('2d');
  g.translate(64, 64);
  // soft core
  const core = g.createRadialGradient(0, 0, 0, 0, 0, 34);
  core.addColorStop(0, 'rgba(255,255,248,1)');
  core.addColorStop(0.45, 'rgba(255,236,170,0.85)');
  core.addColorStop(1, 'rgba(255,170,80,0)');
  g.fillStyle = core;
  g.beginPath(); g.arc(0, 0, 34, 0, 2 * Math.PI); g.fill();
  // eight short tapered rays
  for (let i = 0; i < 8; i++) {
    const a = (i / 8) * 2 * Math.PI + 0.2, L = i % 2 ? 46 : 60, w = i % 2 ? 4.5 : 6.5;
    g.save(); g.rotate(a);
    const gr = g.createLinearGradient(14, 0, L, 0);
    gr.addColorStop(0, 'rgba(255,250,230,0.95)');
    gr.addColorStop(1, 'rgba(255,190,90,0)');
    g.fillStyle = gr;
    g.beginPath(); g.moveTo(12, -w); g.lineTo(L, 0); g.lineTo(12, w); g.closePath(); g.fill();
    g.restore();
  }
  burstTex = new THREE.CanvasTexture(c);
  burstTex.colorSpace = THREE.SRGBColorSpace;
  return burstTex;
}
// a small round puff with a firm edge (tinted per sprite through the material colour)
function puffTexture() {
  if (puffTex) return puffTex;
  const c = document.createElement('canvas');
  c.width = c.height = 64;
  const g = c.getContext('2d');
  const gr = g.createRadialGradient(30, 28, 0, 32, 32, 30);
  gr.addColorStop(0, 'rgba(255,255,255,1)');
  gr.addColorStop(0.62, 'rgba(255,255,255,0.92)');
  gr.addColorStop(0.86, 'rgba(255,255,255,0.45)');
  gr.addColorStop(1, 'rgba(255,255,255,0)');
  g.fillStyle = gr;
  g.fillRect(0, 0, 64, 64);
  puffTex = new THREE.CanvasTexture(c);
  puffTex.colorSpace = THREE.SRGBColorSpace;
  return puffTex;
}

// the enemy's cap red-brown and a warm gold, alternating
const TINTS = ['#c4532a', '#f2b33a', '#a8401f', '#ffd25e', '#d8643a', '#f6c04a', '#b84a26', '#ffe08a'];

export class HitFX {
  // hits: [{t, at: Vector3 (contact, three.js mm), enemyCentre, enemyR (mm)}]; pops: [{t, at: Vector3, size (mm)}]
  // (dodge pops); popLen: sim s a puff lasts; layer: drawn after the blur with the focus look
  constructor(hits, layer = 0, pops = [], popLen = 0.075) {
    this.hits = hits;
    this.pops = pops;
    this.popLen = Math.max(0.02, popLen);
    this.group = new THREE.Group();
    this.group.name = 'hit-fx';
    const sprite = (tex, order, colour = null) => {
      const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, transparent: true, depthWrite: false,
        depthTest: false, toneMapped: false, color: colour ? new THREE.Color(colour) : 0xffffff }));
      s.visible = false; s.renderOrder = order; s.layers.set(layer); s.frustumCulled = false;
      this.group.add(s);
      return s;
    };
    const puffs = (seed, n, spread, size) => {
      const r = rng(seed);
      const out = [];
      for (let i = 0; i < n; i++) {
        const a = (i / n) * 2 * Math.PI + 0.6 * r();
        out.push({ s: sprite(puffTexture(), 5, TINTS[i % TINTS.length]), dir: new THREE.Vector2(Math.cos(a), Math.sin(a) * 0.85 + 0.15),
          size: size * (0.75 + 0.5 * r()), dist: spread * (0.6 + 0.4 * r()), delay: 0.1 * r() });
      }
      return out;
    };
    for (const h of hits) {
      h.burst = sprite(burstTexture(), 6);
      h.puffs = puffs(91001 + Math.round(h.t * 1000), 7, 1.3, 0.5);
    }
    for (const p of pops) p.puffs = puffs(93001 + Math.round(p.t * 1000), 8, (p.size || 5) * 0.42, (p.size || 5) * 0.16);
  }

  addTo(parent) { parent.add(this.group); }

  // a puff cloud at `at`, progress v (0..1 over popLen): blobs fly out a little, shrink and fade; gone at v = 1
  drawPuffs(list, at, v) {
    for (const p of list) {
      const w = (v - p.delay) / (1 - p.delay);
      if (!(w >= 0 && w < 1)) { p.s.visible = false; continue; }
      const e = 1 - (1 - w) * (1 - w);
      p.s.visible = true;
      p.s.position.set(at.x + p.dir.x * p.dist * e, at.y + p.dir.y * p.dist * e + 0.15 * p.dist * w, at.z + 0.4);
      const sz = p.size * (0.55 + 0.6 * Math.sin(Math.PI * Math.min(1, w * 1.2)) + 0.1) * (1 - 0.5 * w);
      p.s.scale.set(sz, sz, 1);
      p.s.material.opacity = 0.95 * smoothstep(0, 0.12, w) * (1 - smoothstep(0.55, 1, w));
    }
  }

  update(t) {
    for (const h of this.hits) {
      const d = t - h.t;
      // burst at the contact: 0 -> 1.7 mm across over 0.1 s, fading
      const u = d / 0.1;
      if (u >= 0 && u < 1) {
        h.burst.visible = true;
        h.burst.position.copy(h.at);
        const s = 0.5 + 1.2 * (1 - (1 - u) * (1 - u));
        h.burst.scale.set(s, s, 1);
        h.burst.material.rotation = 0.6 * u;
        h.burst.material.opacity = smoothstep(0, 0.08, u) * (1 - smoothstep(0.45, 1, u));
      } else h.burst.visible = false;
      // the small tinted puff at the contact, from 10 ms after it, gone within popLen
      this.drawPuffs(h.puffs, h.at, (d - 0.01) / this.popLen);
    }
    for (const p of this.pops) this.drawPuffs(p.puffs, p.at, (t - p.t) / this.popLen);
  }
}
