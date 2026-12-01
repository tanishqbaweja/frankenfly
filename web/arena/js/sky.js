// The sky stripes of level run 2 (run-2 pass, 2026-11-02; game/RUN2_BUILD_NOTES.txt): our stimulus, drawn in the
// game's sky so a viewer sees what moved. In the simulation it is a band of 15 deg dark / 15 deg bright stripes on the
// sky (elevation 0-60 deg, 30 deg period, at infinity), drifting front to back at 100 deg/s in the recorded windows
// (sky_drift; per frame "sky" = the shift in deg). Here:
//   - it sits at infinity, as in the sim: fixed on the screen (the camera's pans and zooms never move it), behind every
//     layer of the level (the hills, trees and clouds pass in front of it), drawn into the sky like the gradient;
//   - one dark + one light stripe = period px at 1080p (our design choice); the recorded shift moves it by
//     shift / 30 deg x period, toward the screen's left: the fly faces right, so front to back = right to left;
//   - the band rises from the ground line by band x the frame height, with a soft top edge (the stimulus' blurred top)
//     and soft stripe edges (its 5 deg blur); dark stripes at opacity dark, the light ones a little lighter than the
//     sky, so it reads as a striped backdrop in the normal framing and in the intro's wide shot;
//   - outside the drift windows the shift is held, so it sits still.
// Everything is a pure function of the recorded shift (deterministic in render mode).
import * as THREE from 'three';

const VS = /* glsl */`
void main() {
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}`;

const FS = /* glsl */`
uniform vec2 uRes;          // canvas px
uniform float uPeriod;      // px at 1080p
uniform float uShift;       // px at 1080p (recorded shift / 30 deg x period)
uniform float uGround;      // ground line, canvas px from the bottom
uniform float uBand;        // band height, canvas px
uniform float uDark;        // dark-stripe opacity
uniform float uLight;       // light-stripe whitening
uniform float uFade;        // overall opacity (0..1)
uniform vec3 uDarkCol;
void main() {
  float s = 1080.0 / uRes.y;                      // canvas px -> px at 1080p
  float x = gl_FragCoord.x * s;
  float y = gl_FragCoord.y;
  // phase: u from the screen centre toward the left (front at the right), minus the shift; dark where it is in [0, 0.5)
  float ph = fract((0.5 * uRes.x * s - x - uShift) / uPeriod);
  float e = 0.06;                                 // soft stripe edges (the stimulus' 5 deg blur on a 30 deg period)
  float dark = smoothstep(-e, e, ph) * (1.0 - smoothstep(0.5 - e, 0.5 + e, ph)) + smoothstep(1.0 - e, 1.0 + e, ph);
  dark = clamp(dark, 0.0, 1.0);
  // the band: from the ground line up by uBand, a soft top (the stimulus' blurred top edge) and a short soft bottom
  float top = uGround + uBand;
  float vb = smoothstep(uGround - 0.02 * uRes.y, uGround + 0.02 * uRes.y, y) * (1.0 - smoothstep(top - 0.07 * uRes.y, top, y));
  float a = vb * uFade * mix(uLight, uDark, dark);
  vec3 col = mix(vec3(1.0, 1.0, 1.0), uDarkCol, dark);
  gl_FragColor = vec4(col, a);
}`;

export class SkyStripes {
  // opts: {period (px at 1080p), band (share of the frame height), dark (opacity), light, colour}
  constructor(W, H, opts = {}) {
    this.W = W; this.H = H;
    this.period = opts.period || 240;
    this.uniforms = {
      uRes: { value: new THREE.Vector2(W, H) }, uPeriod: { value: this.period }, uShift: { value: 0 },
      uGround: { value: 0.2 * H }, uBand: { value: (opts.band ?? 0.42) * H }, uDark: { value: opts.dark ?? 0.78 },
      uLight: { value: opts.light ?? 0.14 }, uFade: { value: 1 }, uDarkCol: { value: new THREE.Color(opts.colour || '#27305e') },
    };
    this.mat = new THREE.ShaderMaterial({ vertexShader: VS, fragmentShader: FS, uniforms: this.uniforms, transparent: true,
      depthWrite: false, depthTest: true, toneMapped: false });
    this.mesh = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), this.mat);
    this.mesh.name = 'sky-stripes';
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = -10;
    this.mesh.castShadow = false;
    this.mesh.receiveShadow = false;
  }

  // the screen shift (px at 1080p) for a recorded shift (deg): one period per 30 deg
  shiftPx(deg) {
    return (deg / 30) * this.period;
  }

  // place the plane far behind the level, covering the view; shiftDeg = the recorded shift; groundPx = the ground line
  // (canvas px from the bottom); fade = overall opacity
  update(camera, target, back, vw, vh, shiftDeg, groundPx, fade = 1) {
    const m = this.mesh;
    m.position.copy(target).addScaledVector(back, -680);
    m.quaternion.copy(camera.quaternion);
    m.scale.set(vw * 1.2, vh * 1.2, 1);
    m.updateMatrixWorld(true);
    this.uniforms.uShift.value = this.shiftPx(shiftDeg);
    this.uniforms.uGround.value = groundPx;
    this.uniforms.uFade.value = fade;
  }
}
