// The audio monitor of an electrophysiology rig: one click per spike of the read-out you choose.
// The engine reads spike counts back per window (a few tens of ms of brain time), not exact spike times, so each
// window's clicks are spread at random over it: the rate you hear is the model's; the exact click times are not.
const MAX_PER_WINDOW = 400;       // past this a lane is a roar anyway

export class SpikeAudio {
  constructor() {
    this.ctx = null;
    this.on = false;
  }

  /** Must run from a click (browsers start audio only on a user gesture). */
  async start() {
    if (!this.ctx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) throw new Error('this browser has no Web Audio');
      this.ctx = new AC();
      // one click: 4 ms of noise with a 0.6 ms decay, high-passed, like a spike on an electrode
      const sr = this.ctx.sampleRate, n = Math.round(sr * 0.004);
      this.buf = this.ctx.createBuffer(1, n, sr);
      const d = this.buf.getChannelData(0);
      for (let i = 0; i < n; i++) d[i] = (Math.random() * 2 - 1) * Math.exp(-i / (sr * 0.0006));
      this.hp = this.ctx.createBiquadFilter();
      this.hp.type = 'highpass';
      this.hp.frequency.value = 700;
      this.gain = this.ctx.createGain();
      this.gain.gain.value = 0.3;
      // a busy lane (the bitter runaway, a big "Your pick" type) stacks hundreds of clicks: limit, never clip
      this.limit = this.ctx.createDynamicsCompressor();
      this.limit.threshold.value = -14; this.limit.knee.value = 6; this.limit.ratio.value = 12;
      this.limit.attack.value = 0.002; this.limit.release.value = 0.12;
      this.hp.connect(this.gain).connect(this.limit).connect(this.ctx.destination);
    }
    await this.ctx.resume();
    this.on = true;
    this.until = 0;
  }

  stop() {
    this.on = false;
    if (this.ctx && this.ctx.state === 'running') this.ctx.suspend();
  }

  /** `n` spikes from a window that lasts `wallMs` of real time: scheduled just ahead, spread over that window. */
  clicks(n, wallMs) {
    if (!this.on || !this.ctx || n <= 0 || wallMs <= 0) return;
    const now = this.ctx.currentTime;
    const t0 = Math.max(now + 0.06, this.until);      // queue behind the last window, never in the past
    const span = wallMs / 1000;
    this.until = t0 + span;
    if (this.until > now + 0.6) this.until = now + 0.6; // a stalled tab must not build up seconds of backlog
    const m = Math.min(n, MAX_PER_WINDOW);
    for (let i = 0; i < m; i++) {
      const s = this.ctx.createBufferSource();
      s.buffer = this.buf;
      s.connect(this.hp);
      s.start(t0 + Math.random() * span);
    }
  }
}
