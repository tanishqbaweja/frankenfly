// The arena: the prior-work replay engine in a same-origin iframe, driven through window.REPLAY.control (embed.js).
export class Arena {
  constructor(iframe) {
    this.iframe = iframe;
    this.run = null;
    this.rate = 1;              // the recorded run at its own pace (the engine already slows 10x at every event)
    this.look = 'v2';
    this._loadToken = 0;
    this._size = null;
    window.addEventListener('resize', () => this._onResize());
  }

  get win() { return this.iframe.contentWindow; }
  get replay() { try { return this.win && this.win.REPLAY; } catch (e) { return null; } }
  get doc() { try { return this.iframe.contentDocument; } catch (e) { return null; } }
  get ready() { const r = this.replay; return !!(r && r.ready && r.control); }

  /** Sim clock of the arena, or null before it is ready. */
  now() { const r = this.replay; return r && r.now ? r.now : null; }

  url(run) {
    const base = `arena/index.html?embed=1&neutral=1&speed=1&hud=0&inset=0&cue=0`;
    // phones keep the labels too (label=0 hid them all): the page shows them under the replay, readable (app.js)
    const look = this.look === 'v1' ? '&look=v1' : '';
    // the engine scales its labels with the frame's height (16 px at 1080); on a laptop the frame is about 490 px tall,
    // which made the "whose is it" labels 7 px. Keep them at about 11 px or more.
    const h = this._size ? this._size.h : 0;
    const ui = h > 0 && h < 756 ? `&uiscale=${Math.max(h / 1080, 0.7).toFixed(3)}` : '';
    return `${base}&rec=../data/${run.dir}rec.json&level=../data/${run.dir}level.json&${run.arena}${look}${ui}`;
  }

  /** Load a run; resolves when the engine is ready (paused at the start). */
  load(run, onProgress) {
    const token = ++this._loadToken;
    this.run = run;
    this.iframe.hidden = false;
    this._size = this._measure();
    // a nonce in the URL: until the new document has committed, contentWindow is still the old (ready) page
    const nonce = `n${Date.now().toString(36)}${token}`;
    const src = `${this.url(run)}&_=${nonce}`;
    // after the first run, replace the replay's page instead of navigating the frame: each new src added an entry to
    // the browser's history, so Back first stepped the replay back to the previous run (two Backs to leave the Lab)
    let replaced = false;
    try {
      const w = this.iframe.contentWindow;
      if (this.iframe.getAttribute('src') && w && w.location.href !== 'about:blank') { w.location.replace(new URL(src, document.baseURI).href); replaced = true; }
    } catch (e) { replaced = false; }
    if (!replaced) this.iframe.src = src;
    return new Promise((resolve, reject) => {
      const t0 = performance.now();
      const poll = () => {
        if (token !== this._loadToken) return reject(new Error('superseded'));
        let fresh = false;
        try { fresh = this.win.location.search.includes(nonce); } catch (e) { fresh = false; }
        if (!fresh) { setTimeout(poll, 60); return; }
        const r = this.replay;
        if (r && r.error) return reject(new Error(String(r.error).split('\n')[0]));
        if (r && r.ready && r.control) {
          r.control.setRate(this.rate);
          r.sleeping = !!this.asleep;              // a replay that finished loading after the Lab was left stays asleep
          return resolve(r.now || null);
        }
        if (performance.now() - t0 > 60000) return reject(new Error('the replay did not start within 60 s'));
        if (onProgress) onProgress(performance.now() - t0);
        setTimeout(poll, 80);
      };
      poll();
    });
  }

  play() { if (this.ready) this.replay.control.play(); }
  pause() { if (this.ready) this.replay.control.pause(); }
  toggle() { if (this.ready) this.replay.control.toggle(); }
  restart() { if (this.ready) { this.replay.control.restart(); this.replay.control.play(); } }
  seekSim(t) { if (this.ready) this.replay.control.seekSim(t); }
  setRate(r) { this.rate = r; if (this.ready) this.replay.control.setRate(r); }
  /** Stop drawing while the Lab is not on screen (the Operating table needs the graphics card); wake to draw again. */
  sleep(on) { this.asleep = !!on; const r = this.replay; if (r) r.sleeping = this.asleep; }

  _measure() { const b = this.iframe.getBoundingClientRect(); return { w: Math.round(b.width), h: Math.round(b.height) }; }

  // The engine frames its camera from the window size at load, so a big resize reloads the run at the same time.
  _onResize() {
    clearTimeout(this._rt);
    this._rt = setTimeout(async () => {
      if (!this.run || !this._size) return;
      const s = this._measure();
      const big = Math.abs(s.w - this._size.w) / Math.max(1, this._size.w) > 0.12;
      if (!big || !this.ready) return;
      const now = this.now();
      const wasPlaying = now && !now.paused;
      try {
        await this.load(this.run);
        if (now) this.seekSim(now.t);
        if (wasPlaying) this.play();
      } catch (e) { /* superseded */ }
    }, 400);
  }
}
