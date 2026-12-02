// The Operating Table: the whole MaleCNS v1.0 brain running live on the visitor's GPU (engine.js), with our electrodes,
// surgery tools, live read-outs (scope.js) and eight experiments. Nothing downloads until "Assemble the brain".
import { Scope } from './scope.js';
import { SpikeAudio } from './audio.js';
import { bolts } from '../fx.js';
import { SCREENS, candidates, setWiring, setCondition, runScreen } from './screen.js';
import { announce, keyboardClick, focusQuietly, focusLostIn } from '../a11y.js';

const CHUNK_MS = 1.8;
const $ = (id) => document.getElementById(id);

const ELECTRODES = {
  sugar_mouth: { label: 'Sugar · mouthparts', sub: 'LB3b + LB3c sugar cells: the cells our coin rule drove', max: 300 },
  sugar_leg: { label: 'Sugar · legs', sub: 'LgLG4 leg sugar cells', max: 300 },
  bitter: { label: 'Bitter · mouthparts', sub: 'LB1 bitter cells: never used in the recorded runs', max: 300 },
  danger_L: { label: 'Danger · left eye', sub: 'LC4 + LPLC2 looming cells: our shortcut drove these', max: 40 },
  danger_R: { label: 'Danger · right eye', sub: 'LC4 + LPLC2 looming cells', max: 40 },
};
const DISCONNECT = {
  GF: 'Escape neurons (giant fibres)', DNg100: 'Walking neurons (DNg100)', stop: 'Stop-signal candidates',
  MN9: 'Tongue neurons (MN9)', danger: 'All danger cells',
};
// the read-out lanes each Disconnect box silences (their cells keep firing; their spikes reach no one)
const DISCONNECT_LANES = { GF: ['GF_L', 'GF_R'], DNg100: ['DNg100'], stop: ['STOP'], MN9: ['MN9'] };
// names the page itself uses for cell types, and common nicknames, to their MaleCNS types (checked in types.json)
const TYPE_ALIAS = { foxglove: 'GNG458', bluebell: 'DNg60', gf: 'DNp01', 'giant fibre': 'DNp01', 'giant fiber': 'DNp01',
  moonwalker: 'MDN', p9: 'DNp09', pen1: 'PEN_a(PEN1)', pen2: 'PEN_b(PEN2)' };
// Activity that outlives every input, measured with this engine (every input off after 1 s, then 10 s more): after the
// stripes the brain kept firing at about 43,000 spikes/s, the walking neurons at 18.6 to 20.8 Hz (2 to 6 s, 4 runs), carried mostly by the
// head-direction cells PEN_a, PEN_b, EPG and Delta7 (the same after stripes and sugar together); after bitter the runaway
// went on at about 465,000 spikes/s, mostly in Kenyon cells; after sugar or looming it died out within 2 s.
const PERSIST = {
  stripes: 'No input is on, yet it keeps firing. The stripes set its head-direction cells going (EPG, PEN and Delta7), '
    + 'and in this model they keep themselves going, with the walking neurons. In real flies these cells keep track of '
    + 'heading, even in the dark. Restart begins again from rest.',
  bitter: 'No input is on, yet it keeps firing: the runaway the bitter cells set off keeps itself going, mostly in the '
    + 'Kenyon cells of the mushroom body. This model has none of the slow brakes real neurons have, such as tiring and '
    + 'adaptation. Restart begins again from rest.',
  other: 'No input is on, yet it keeps firing: some of this model\'s circuits keep themselves going once started. Restart '
    + 'begins again from rest.',
};
// Every number below was measured with this engine (npm run cards; its last run is in engine/live_cards.jsonl): 4 runs per
// experiment (1 s of brain time; 1.5 s with the stripes, 2 s for bitter, 6 s for what outlives the stripes),
// each with different random input. They are what to expect, not a promise: the read-outs show the run in front of you.
const EXPERIMENTS = [
  { id: 'sugar', title: 'Sugar on the mouthparts', on: { sugar_mouth: 200 },
    what: 'Drive the mouthpart sugar cells at 200 Hz: the same input our coin rule used in the recorded runs.',
    watch: 'The tongue neuron (MN9) fires at about 77 Hz, and so does one stop-signal candidate (Foxglove).' },
  { id: 'stripes', title: 'Moving stripes', on: {}, stripes: true,
    what: 'Play back what our eye model fed the motion cells during the 1 s of moving sky stripes in a recorded run.',
    watch: 'The walking neurons (DNg100) switch on within 0.4 s: first spike at 180 to 373 ms, in 4 of 4 runs. When the '
      + 'stripes end they keep firing, at about 20 Hz in 4 of 4 runs: the stripes also start its head-direction cells, which '
      + 'in this model keep themselves going.' },
  { id: 'both', title: 'Stripes and sugar together', on: { sugar_mouth: 200 }, stripes: true,
    what: 'The same stripes, with the sugar cells on: the input that stopped the fly at every coin.',
    watch: 'The tongue neuron fires at about 80 Hz, and the walking neurons never switch on while the sugar is on (4 of 4 runs).' },
  { id: 'who', title: 'What keeps it still?', on: { sugar_mouth: 200 }, stripes: true, silence: ['stop'],
    what: 'Stripes and sugar again, with the two stop-signal candidates (Foxglove, Bluebell) disconnected.',
    watch: 'The walking neurons still stay off: no spikes in 3 of 4 runs, 2 stray spikes in the fourth (with the stripes alone they fire 41 to 65 times). In this model those two cells are not what keeps it still; something else in the wiring is.' },
  { id: 'loom', title: 'Looming on the left', on: { danger_L: 8 },
    what: "Drive the left eye's danger cells at 8 Hz each: the level our shortcut used.",
    watch: 'Both escape neurons fire, the left one harder: about 75 Hz left, 46 Hz right.' },
  { id: 'snip', title: 'Cut the direct line', on: { danger_L: 8 }, snip: true,
    what: 'Same looming, but snip all 311 direct connections from the danger cells to the escape neurons.',
    watch: 'The left escape neuron drops to about 7 Hz. The right one stays at about 43 Hz: its drive came through longer routes.' },
  { id: 'scramble', title: 'Scramble the wiring', on: { sugar_mouth: 200 }, stripes: true, scramble: true,
    what: 'The same stripes and sugar, but every connection goes to a random partner. Each neuron keeps its number of connections.',
    watch: 'The tongue neuron and the walking neurons stay silent (4 of 4 runs): the routes that carried the input to them are gone.' },
  { id: 'bitter', title: 'Where the model breaks', on: { bitter: 200 },
    what: 'Drive the mouthpart bitter cells at 200 Hz. The recorded runs never used them.',
    watch: 'Activity runs away across the brain: within 0.26 s in 3 of 4 runs, at 1.6 s in the fourth. Real flies do not seize up from bitter food: this model has no adaptation and treats every synapse alike.' },
];

export class OperatingTable {
  constructor({ reduced = false, hasGL2 = true } = {}) {
    this.reduced = reduced;
    this.hasGL2 = hasGL2;
    this.audio = new SpikeAudio();
    this._listen = null;         // the read-out lane whose spikes click, or null
    this.visible = false;
    this.running = false;
    this.speed = 1;
    this.gen = 0;
    this.inflight = 0;
    this.simTarget = 0;
    this.lastChunk = 0;
    this.hist = [];            // [brain ms, spikes, active neurons, window ms]
    this.pace = [];            // [wall ms, brain ms]
    this.on = {};
    this.started = false;
    requestAnimationFrame((t) => this._loop(t));
  }

  async show() {
    this.visible = true;
    this._jarPause();
    if (this._listen) this.audio.start().catch(() => { /* the browser wants a new click */ });
    if (!this._gated) { this._gated = true; await this._gate(); } else this._gateLinkNote();
    if (this.brain && this._resume) this.setRunning(true);
    this._followHash();
  }

  /** A link into the table (#table/<experiment>, #table/screen-<id>) after the brain is assembled: run it, once. */
  _followHash() {
    if (!this.brain || this._screening || $('tableLive').classList.contains('assembling')) return;
    const want = location.hash.split('/')[1] || '';
    if (!want || want === this._lastLink) return;
    this._lastLink = want;
    if (EXPERIMENTS.some((e) => e.id === want)) this.runExperiment(want);
    else if (want.startsWith('screen-') && this.types) this.runScreen(want.slice(7));
    else if (want.startsWith('setup?')) this._applySetup(new URLSearchParams(want.slice(6)));
  }

  /** Before assembly: say which experiment or screen the link will set up. */
  _gateLinkNote() {
    if (this.brain || $('assemble').disabled) return;
    const want = location.hash.split('/')[1] || '';
    const xi = EXPERIMENTS.findIndex((e) => e.id === want);
    const sc = SCREENS.find((s) => `screen-${s.id}` === want);
    $('gateNote').textContent = xi >= 0 ? `This link sets up experiment ${xi + 1}, "${EXPERIMENTS[xi].title}", as soon as the brain is assembled.`
      : sc ? `This link runs the screen "${sc.title}" as soon as the brain is assembled.`
        : want.startsWith('setup?') ? 'This link sets up the same inputs and cuts as the person who sent it, as soon as the brain is assembled.' : '';
  }

  hide() {
    this.visible = false;
    this._jarPause();
    this.audio.stop();
    if (this.brain) { this._resume = this.running; this.setRunning(false); }
  }

  async _gate() {
    // a click on Assemble before the description below has loaded waits for it (it used to fail at once)
    let ready;
    this._gateDone = new Promise((r) => { ready = r; });
    $('assemble').addEventListener('click', () => this.assemble());
    this._gateLinkNote();                                   // at once: it needs only the link (it used to wait for the checks)
    try { await this._gateChecks(); } finally { ready(); }
  }

  async _gateChecks() {
    try {
      this.meta = await (await fetch('data/live/live.json')).json();
    } catch (e) {
      $('gateNote').textContent = `Could not load the brain's description: ${e.message}`;
      $('assemble').disabled = true;
      return;
    }
    let ok = !!navigator.gpu;
    if (ok) {
      try {
        const a = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
        ok = !!a && a.limits.maxStorageBufferBindingSize >= this.meta.nnz * 4 && a.limits.maxBufferSize >= this.meta.nnz * 4;
      } catch (e) { ok = false; }
    }
    if (ok) { this._gateLinkNote(); this._gateCached(); }
    if (!ok) {
      $('assemble').disabled = true;
      $('gateNote').innerHTML = 'This needs <b>WebGPU</b> with room for a 100 MB buffer, which this browser or device does not '
        + 'offer. The recording here shows what it does; to run it yourself, open this page in a recent Chrome, Edge or Firefox on a '
        + 'desktop or laptop. The <a href="#lab">Lab</a> replays work in this browser.';
      $('assemble').lastChild.textContent = 'Needs WebGPU';
      const v = $('gateVideo');
      v.closest('.gate-rec').classList.add('no-gpu');
      v.preload = 'auto';
      v.play().catch(() => { /* autoplay refused: the controls are there */ });
    }
  }

  /** A returning visitor: the pack is in Cache Storage (decode.worker.js's keys), so the gate says no download. */
  async _gateCached() {
    try {
      const c = await caches.open('frankenfly-live-v1');
      const base = new URL('data/live/', location.href).href;
      const names = ['deg.bin', 'col.bin', 'wgt.bin', 'perm.bin', 'stripes.bin'].filter((f) => this.meta.files[f]);
      const hits = await Promise.all(names.map((f) => c.match(`${base}${f}?sha=${this.meta.files[f].sha256}`)));
      if (hits.every(Boolean)) $('gateSize').textContent = 'Cached on this device: no download this time';
    } catch (e) { /* no Cache Storage (a private window): the download note stays */ }
  }

  async assemble() {
    if (this.started) return;
    this.started = true;
    await this._gateDone;
    if ($('assemble').disabled || !this.meta) { this.started = false; return; }   // no WebGPU here: the gate says so
    const msg = (m, f) => {
      $('tveilMsg').textContent = m;
      $('tveilBar').style.width = `${Math.round(f * 100)}%`;
      this._reveal = f;
      if (this.jar) this.jar.setReveal(f);
    };
    try {
      $('gateVideo').pause();
      // the live layout opens at once: the glass brain fills with its neurons as the wiring downloads (a reveal, not
      // activity), the controls wait dimmed, and the run starts when the brain is on the graphics card
      if (!this._built) this._build();
      $('tableGate').hidden = true;
      $('tableLive').hidden = false;
      $('tableLive').classList.add('assembling');
      this._inert('.tcontrols, .texps, .tscreen', true);
      $('tableHint').hidden = true;
      $('tveil').hidden = false;
      focusQuietly($('tveilMsg'));
      announce('Assembling the brain. This takes up to a minute the first time.');
      this.scope._resize();
      $('tveilSub').textContent = `${this.meta.n.toLocaleString('en-US')} neurons · ${this.meta.nnz.toLocaleString('en-US')} connections`;
      msg('Assembling the brain', 0.02);
      const jarP = this._initJar().then(() => { if (this.jar) this.jar.setReveal(this._reveal || 0); }).catch(() => null);
      const { rowptr, edges, stripes } = await new Promise((res, rej) => {
        const w = new Worker('js/live/decode.worker.js', { type: 'module' });
        w.onmessage = (ev) => {
          const d = ev.data;
          if (d.type === 'progress') {
            if (d.phase === 'download') msg(`Downloading the wiring · ${Math.floor(100 * d.done / d.total)}%`, 0.9 * d.done / d.total);
            else msg(`Stitching ${this.meta.nnz.toLocaleString('en-US')} connections`, 0.93);
          } else if (d.type === 'done') { w.terminate(); res(d); } else if (d.type === 'error') { w.terminate(); rej(new Error(d.message)); }
        };
        w.onerror = (e) => rej(new Error(e.message || 'the decoder failed'));
        w.postMessage({ base: new URL('data/live/', location.href).href, meta: this.meta });
      });
      msg('Sending it to your graphics card', 0.97);
      const { LiveBrain } = await import('./engine.js');
      // a graphics card that never answers becomes an explained failure (and the recording), not an endless veil
      const minute = (p, what) => Promise.race([p, new Promise((_, no) => setTimeout(() => no(new Error(what)), 60000))]);
      const creating = LiveBrain.create(this.meta, rowptr, edges, stripes);
      this.brain = await minute(creating, 'the graphics card did not answer within a minute').catch((e) => {
        creating.then((late) => late.destroy()).catch(() => {});   // if it answers later, let it go
        throw e;
      });
      await minute(this.brain.done(), 'the graphics card did not finish loading the brain within a minute');
      await jarP;
      msg('Charging', 1);
      if (!this.reduced) { bolts($('tbolt2'), { duration: 1100 }); await new Promise((r) => setTimeout(r, 900)); }
      $('tveil').hidden = true;
      $('tableLive').classList.remove('assembling');
      this._inert('.tcontrols, .texps, .tscreen', false);
      if (this.jar) this.jar.endAssembly();
      this._syncUI();
      this.setRunning(true);
      announce('The brain is assembled: all 166,700 neurons, live. Switch an electrode on, or set up an experiment.');
      const want = location.hash.split('/')[1] || '';
      if (focusLostIn($('view-table')) || document.activeElement === $('tveilMsg')) {
        // no link to follow: the "nothing fires" hint shows at once, its first experiment focused; else the run button
        if (!want) { $('tableHint').hidden = false; focusQuietly($('tableHint').querySelector('[data-exp]')); } else focusQuietly($('tPlay'));
      }
      this._lastLink = want;
      if (EXPERIMENTS.some((e) => e.id === want)) this.runExperiment(want);
      else if (want.startsWith('screen-') && this.types) this.runScreen(want.slice(7));
      else if (want.startsWith('setup?')) this._applySetup(new URLSearchParams(want.slice(6)));
    } catch (e) {
      this.started = false;
      $('tveil').hidden = true;
      $('tableLive').classList.remove('assembling');
      this._inert('.tcontrols, .texps, .tscreen', false);
      $('tableLive').hidden = true;
      $('tableGate').hidden = false;
      $('gateNote').textContent = `Could not assemble the brain: ${e.message}. Reload to try again. The recording here shows `
        + 'what it does, and a recent Chrome, Edge or Firefox on a desktop or laptop runs it live.';
      const v = $('gateVideo');
      v.closest('.gate-rec').classList.add('no-gpu');
      v.play().catch(() => { /* autoplay refused: the controls are there */ });
      if (this.brain) { this.brain.destroy(); this.brain = null; }
      console.error(e);
    }
  }

  /** Panels that wait (assembling, screening): no clicks, no focus, no typing. */
  _inert(sel, on) { document.querySelectorAll(sel).forEach((el) => { el.inert = on; }); }

  async _initJar() {
    if (!this.hasGL2) { $('tjarSub').textContent = 'the 3D view needs WebGL2'; return; }
    const { BrainJar } = await import('../brainjar.js');
    this.jar = new BrainJar($('tjar'), $('tjarTags'), { reducedMotion: this.reduced });
    await this.jar.init();
    this.jar.setLive(this.meta);
    // the jar draws only while it is on screen: the brain and the jar share the graphics card, and an unseen jar
    // drawing 166,700 neurons slowed the silencing screen (below it) from about 20 s to over a minute on a large window
    this._jarOnScreen = true;
    new IntersectionObserver(([e]) => { this._jarOnScreen = e.isIntersecting; this._jarPause(); }).observe($('tjarWrap'));
    this._jarPause();
  }

  _jarPause() { if (this.jar) this.jar.setPaused(!this.visible || !this._jarOnScreen); }

  // ---------- controls ----------
  _build() {
    this._built = true;
    const m = this.meta;
    const eh = Object.entries(ELECTRODES).filter(([k]) => m.electrodes[k]).map(([k, e]) => {
      const n = m.electrodes[k].idx.length, hz = m.electrodes[k].hz;
      return `<div class="erow" data-key="${k}">
        <button type="button" class="etog" aria-pressed="false" aria-label="${e.label}: on or off"><i></i></button>
        <div class="elabel"><b>${e.label}</b><span>${e.sub} · ${n} cells</span></div>
        <input type="range" min="0" max="${e.max}" step="${e.max > 100 ? 5 : 1}" value="${hz}" aria-label="${e.label}: rate in Hz">
        <output>${hz} Hz</output></div>`;
    }).join('');
    const sh = m.stripes ? `<div class="erow stripes" data-key="stripes">
        <button type="button" class="etog" aria-pressed="false" aria-label="Moving stripes: play or stop"><i></i></button>
        <div class="elabel"><b>Moving stripes · eye model</b><span>the recorded input of ${m.stripes.idx.length.toLocaleString('en-US')} T4/T5 motion cells, played back</span></div>
        <div class="eprog" aria-hidden="true"><i id="stripesBar"></i></div>
        <output>1 s</output></div>` : '';
    $('electrodes').innerHTML = eh + sh;
    // the quiet-brain hint offers a first experiment and the way down to all of them
    $('tableHint').querySelector('[data-exp]').addEventListener('click', (ev) => this.runExperiment(ev.currentTarget.dataset.exp));
    $('hintExps').addEventListener('click', () => {
      document.querySelector('.texps').scrollIntoView({ behavior: this.reduced ? 'auto' : 'smooth', block: 'start' });
      focusQuietly(document.querySelector('.texps [role="heading"]'));
    });
    $('stripesAgainBtn').addEventListener('click', () => this.replayStripes());
    const srow = $('electrodes').querySelector('.erow.stripes');
    if (srow) srow.querySelector('.etog').addEventListener('click', () => this.setStripes(!((this.on.stripes || 0) > 0)));
    $('electrodes').querySelectorAll('.erow:not(.stripes)').forEach((row) => {
      const k = row.dataset.key, tog = row.querySelector('.etog'), rng = row.querySelector('input'), out = row.querySelector('output');
      tog.addEventListener('click', () => this.setElectrode(k, tog.getAttribute('aria-pressed') !== 'true' ? +rng.value : 0));
      rng.addEventListener('input', () => { out.textContent = `${rng.value} Hz`; if ((this.on[k] || 0) > 0) this.setElectrode(k, +rng.value); });
    });
    $('disconnect').innerHTML = Object.entries(DISCONNECT).filter(([k]) => m.silence[k]).map(([k, label]) =>
      `<label class="chk"><input type="checkbox" data-key="${k}" aria-label="Disconnect: ${label}"><span>${label}</span></label>`).join('');
    $('disconnect').querySelectorAll('input').forEach((c) => c.addEventListener('change', () => {
      this.brain.setSilenced(c.dataset.key, c.checked); this._activeExp(null); this._markDisconnected();
    }));
    $('snipBox').addEventListener('change', () => this.setSnip($('snipBox').checked));
    document.querySelectorAll('#wiringSeg button').forEach((b) => b.addEventListener('click', () => this.setScramble(b.dataset.w === 'scrambled')));
    $('rescramble').addEventListener('click', () => this.setScramble(true, true));
    $('tPlay').addEventListener('click', () => this.setRunning(!this.running));
    // a mouse click leaves no button focused, so Space then pauses or runs the brain (Space on a focused "Set it up"
    // restarted the experiment); a keyboard click (detail 0) keeps its focus
    $('tableLive').addEventListener('click', (ev) => { const btn = ev.target.closest('button'); if (btn && ev.detail > 0) btn.blur(); });
    $('tReset').addEventListener('click', () => this.restart());
    $('tAllOff').addEventListener('click', () => this.allOff());
    $('tShare').addEventListener('click', async () => {
      const url = this._shareUrl();
      try { await navigator.clipboard.writeText(url); $('tstatus').textContent = `Link copied: ${url}`; }
      catch (e) { $('tstatus').textContent = `Copy this link: ${url}`; }
    });
    document.querySelectorAll('#speedSeg button').forEach((b) => b.addEventListener('click', () => {
      this.speed = +b.dataset.speed;
      document.querySelectorAll('#speedSeg button').forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
    }));
    window.addEventListener('keydown', (ev) => {
      if (!this.visible || !this.brain || ev.target.closest('input, textarea, button, select')) return;
      if (ev.code === 'Space') { this.setRunning(!this.running); ev.preventDefault(); }
    });
    // read-outs: the neurons the recorded runs read
    const g = (...ks) => ks.flatMap((k) => m.readouts[k] ? m.readouts[k].idx : []);
    this.scope = new Scope($('scope'), [
      { key: 'MN9', label: 'Tongue neuron', sub: 'MN9, left', colour: '#f6c34e', idx: g('MN9_L') },
      { key: 'GF_L', label: 'Escape neuron, left', sub: 'giant fibre DNp01', colour: '#ef7462', idx: g('GF_L') },
      { key: 'GF_R', label: 'Escape neuron, right', sub: 'giant fibre DNp01', colour: '#ff9d8a', idx: g('GF_R') },
      { key: 'DNg100', label: 'Walking neurons', sub: 'DNg100, both sides', colour: '#7fd59b', idx: g('DNg100_L', 'DNg100_R') },
      { key: 'STOP', label: 'Stop candidates', sub: 'Foxglove + Bluebell, right', colour: '#c49af2', idx: g('Foxglove_R', 'Bluebell_R') },
      { key: 'custom', label: 'Your pick', sub: 'any cell type', colour: '#5fe3c6', idx: [], empty: 'pick one under "Any cell type"' },
    ]);
    this._laneSub = Object.fromEntries(this.scope.channels.map((c) => [c.key, c.sub]));
    // the strip of rates at the bottom (phones, tablets) shows while the read-out panel is out of view
    this._scopeInView = true;
    new IntersectionObserver((es) => { this._scopeInView = es[0].isIntersecting; }, { threshold: 0.2 }).observe(document.querySelector('.tscope'));
    $('expGrid').innerHTML = EXPERIMENTS.map((x, i) => `<article class="exp" data-id="${x.id}">
      <header><span class="n">${i + 1}</span><h3>${x.title}</h3></header>
      <p class="what">${x.what}</p><p class="watch"><b>Watch:</b> ${x.watch}</p>
      <button type="button" class="btn" aria-label="Set up experiment ${i + 1}: ${x.title}">Set it up</button></article>`).join('');
    $('expGrid').querySelectorAll('.exp').forEach((el) => el.querySelector('button').addEventListener('click', () => this.runExperiment(el.dataset.id)));
    // Listen: the read-out lanes, as an electrophysiology rig's audio monitor
    $('tListen').innerHTML = '<option value="">off</option>'
      + this.scope.channels.map((c) => `<option value="${c.key}">${c.label}</option>`).join('');
    $('tListen').addEventListener('change', async () => {
      const k = $('tListen').value || null;
      if (!k) { this._listen = null; this.audio.stop(); return; }
      try { await this.audio.start(); this._listen = k; } catch (e) { $('tListen').value = ''; $('tstatus').textContent = `No sound: ${e.message}.`; }
    });
    this.driveOn = false;
    $('driveType').addEventListener('change', () => {
      if (this._typeOf($('driveType').value) !== null && !this.driveOn) { this.driveOn = true; this._driveAutoT = performance.now(); }
      this._applyDrive();
    });
    $('driveTog').addEventListener('click', () => {
      // the click that left the name box already switched it on (its change event fires first): keep it on
      if (this.driveOn && performance.now() - (this._driveAutoT || 0) < 600) return;
      this.driveOn = !this.driveOn; this._applyDrive();
    });
    $('driveHz').addEventListener('input', () => { $('driveOut').textContent = `${$('driveHz').value} Hz`; if (this.driveOn) this._applyDrive(); });
    $('watchType').addEventListener('change', () => this._applyWatch());
    $('screenPick').addEventListener('click', () => this.screenPick());
    $('scrPick').innerHTML = SCREENS.map((s) => `<button type="button" class="scr-card" data-id="${s.id}" disabled>
      <b>${s.title}</b><span>${s.what}</span></button>`).join('');
    $('scrPick').querySelectorAll('.scr-card').forEach((b) => b.addEventListener('click', () => this.runScreen(b.dataset.id)));
    $('scrStop').addEventListener('click', () => { this._scrAbort = true; });
    $('xsilClear').addEventListener('click', () => {
      this._clearScreenSilence();
      if (!this._liveSay || $('tstatus').textContent !== this._liveSay) return;
      if (this._lastScreen) { this._liveSay = this._liveText(this._lastScreen, null); $('tstatus').textContent = this._liveSay; }
      else { $('tstatus').textContent = ''; this._liveSay = null; }   // a type silenced by a set-up link: that status no longer holds
    });
    this._initTypes();
    this._syncUI();
  }

  /** Screen readers: the read-outs' canvas label carries the current rates (every 2 s, not spoken by itself), and an
   * experiment's rates are said once, 1.5 s of brain time after it is set up. */
  _sayReadouts(tMs) {
    const lanes = this.scope.channels.filter((c) => c.key !== 'custom' || c.idx.length);
    const rate = (c) => `${c.label} ${Math.round(this.scope.current(c.key))} hertz`;
    const now = performance.now();
    if (!this._labelT || now - this._labelT > 2000) {
      this._labelT = now;
      $('scope').setAttribute('aria-label', `Live firing rates, per second of brain time: ${lanes.map(rate).join(', ')}.`);
    }
    if (this._sayRatesAt !== null && this._sayRatesAt !== undefined && tMs >= this._sayRatesAt) {
      this._sayRatesAt = null;
      const firing = lanes.filter((c) => this.scope.current(c.key) >= 1);
      const quiet = lanes.length - firing.length;
      announce(`${this._sayTitle}, after ${(tMs / 1000).toFixed(1)} s: ${firing.length ? firing.map(rate).join(', ') : 'no read-out fires'}${firing.length && quiet ? `; the other ${quiet === 1 ? 'one is' : `${quiet} are`} silent` : ''}.`);
    }
  }

  /** The read-outs' rates in the strip at the bottom of a phone or tablet screen, while their panel is out of view. */
  _miniReadouts() {
    const mini = $('miniRo');
    const show = !this._scopeInView && this.visible && !this._screening && innerWidth <= 1100;
    mini.hidden = !show;
    if (!show) return;
    const off = new Set([...document.querySelectorAll('#disconnect input:checked')].map((c) => c.dataset.key));
    const offLanes = new Set(Object.entries(DISCONNECT_LANES).filter(([k]) => off.has(k)).flatMap(([, v]) => v));
    const short = { MN9: 'Tongue', GF_L: 'Escape L', GF_R: 'Escape R', DNg100: 'Walking', STOP: 'Stop' };
    const esc = (v) => String(v).replace(/&/g, '&amp;').replace(/</g, '&lt;');
    mini.innerHTML = this.scope.channels.filter((c) => short[c.key] || (c.key === 'custom' && c.idx.length)).map((c) =>
      `<span class="${offLanes.has(c.key) ? 'off' : ''}" style="color:${c.colour}">${esc(short[c.key] || c.label)} <b>${Math.round(this.scope.current(c.key))}</b></span>`).join('')
      + '<span>Hz</span>';
  }

  /** Lanes whose cells a Disconnect box silences say so: they still fire, but their spikes reach no one. */
  _markDisconnected() {
    if (!this.scope || !this._laneSub) return;
    const off = new Set([...document.querySelectorAll('#disconnect input:checked')].map((c) => c.dataset.key));
    for (const [key, lanes] of Object.entries(DISCONNECT_LANES)) {
      for (const lane of lanes) this.scope.setSub(lane, off.has(key) ? 'disconnected: reaches no one' : this._laneSub[lane]);
    }
  }

  /** The status line for a screen's condition, live: with a row's cell type silenced, or nothing silenced. */
  _liveText(s, row) {
    if (row) return `Live: the ${s.targetLabel} with ${row.name} silenced`;
    return s.custom ? 'Live: the inputs you had on, nothing silenced' : "Live: the screen's experiment, nothing silenced";
  }

  // ---------- the silencing screen ----------
  _clearScreenSilence() {
    if (this.brain) this.brain.setSilencedCells([]);
    $('xsil').hidden = true;
    this._xsilName = null;
  }

  // ---------- set-up links (#table/setup?...) ----------
  /** The link Copy link gives: an experiment's or a screen's own link while one is on as set up, else this set-up
   * (a custom set-up used to copy a bare #table, which opened a silent brain). */
  _shareUrl() {
    const base = location.href.split('#')[0];
    // an experiment's or a screen's own link has no Watch in it: with one set, the link carries the whole set-up
    const watch = this._typeOf($('watchType').value) !== null;
    if (this.exp && !watch) return base + '#table/' + this.exp;
    if (this._lastLink && this._lastLink.startsWith('screen-') && !this._xsilName && !watch) return base + '#table/' + this._lastLink;
    const q = this._setupParams();
    return q.toString() ? base + '#table/setup?' + q : base + '#table';
  }

  /** Every input and cut on the table now, as link parameters. */
  _setupParams() {
    const m = this.meta, q = new URLSearchParams();
    const on = Object.keys(m.electrodes).filter((k) => (this.on[k] || 0) > 0).map((k) => k + ':' + this.on[k]);
    if (on.length) q.set('e', on.join(','));
    if ((this.on.stripes || 0) > 0 || !$('stripesAgain').hidden) q.set('st', '1');
    const dk = this.driveOn ? this._typeOf($('driveType').value) : null;
    if (dk !== null) { q.set('dr', this.types.names[dk]); q.set('drhz', $('driveHz').value); }
    const wk = this._typeOf($('watchType').value);
    if (wk !== null) q.set('w', this.types.names[wk]);
    if ($('snipBox').checked) q.set('sn', '1');
    const dc = [...document.querySelectorAll('#disconnect input:checked')].map((c) => c.dataset.key);
    if (dc.length) q.set('dc', dc.join(','));
    if (this._xsilName) q.set('sil', this._xsilName);
    if (this.brain.scrambleSeed !== null) q.set('sc', String(this.brain.scrambleSeed));
    return q;
  }

  /** Set the table up from a set-up link, from rest. A drive, a watch or a silenced type needs the cell-type table. */
  _applySetup(q) {
    if (!this.brain || this._screening) return;
    if (!this.types && (q.has('dr') || q.has('w') || q.has('sil'))) { this._pendingSetup = q; return; }
    const m = this.meta;
    $('stripesAgain').hidden = true;
    this._clearScreenSilence();
    this._lastScreen = null;                                // a type silenced from the link is not a screen's row
    const on = {};
    for (const s of (q.get('e') || '').split(',')) { const [k, hz] = s.split(':'); if (m.electrodes[k] && +hz > 0) on[k] = Math.min(+hz, 400); }
    for (const k of Object.keys(m.electrodes)) {
      const hz = on[k] || 0;
      this.on[k] = hz; this.brain.setElectrode(k, hz);
      const row = document.querySelector('.erow[data-key="' + k + '"]');
      if (row && hz) { row.querySelector('input').value = hz; row.querySelector('output').textContent = hz + ' Hz'; }
    }
    this.on.stripes = 0;
    if (q.has('dr')) {
      $('driveType').value = q.get('dr');
      $('driveHz').value = Math.max(0, Math.min(200, +q.get('drhz') || 100));
      $('driveOut').textContent = $('driveHz').value + ' Hz';
      this.driveOn = true;
    } else this.driveOn = false;
    this._applyDrive();
    if (q.has('w')) { $('watchType').value = q.get('w'); this._applyWatch(); }
    const dc = (q.get('dc') || '').split(',').filter((k) => m.silence[k]);
    for (const k of Object.keys(m.silence)) this.brain.setSilenced(k, dc.includes(k));
    document.querySelectorAll('#disconnect input').forEach((c) => { c.checked = dc.includes(c.dataset.key); });
    this._markDisconnected();
    const sk = q.has('sil') ? this._typeOf(q.get('sil')) : null;
    if (sk !== null) {
      this.brain.setSilencedCells(this.types.members[sk]);
      this._xsilName = this.types.names[sk];
      const n = this.types.counts[sk];
      $('xsilName').textContent = this.types.names[sk] + ' (' + n + ' cell' + (n > 1 ? 's' : '') + ')';
      $('xsil').hidden = false;
    }
    const seed = q.has('sc') ? (+q.get('sc') >>> 0) : null, snip = q.get('sn') === '1';
    const done = () => {
      this.brain.scrambleSeed = seed;                        // one upload: snip() applies the wiring and the snips together
      const cut = this.brain.snip('danger_gf', [...m.electrodes.danger_L.idx, ...m.electrodes.danger_R.idx], m.silence.GF.idx, snip);
      $('snipBox').checked = snip;
      $('snipCount').textContent = snip ? cut + ' cut' : '';
      document.querySelectorAll('#wiringSeg button').forEach((b) => b.setAttribute('aria-pressed', String((b.dataset.w === 'scrambled') === (seed !== null))));
      $('rescramble').hidden = seed === null;
      if (this.jar) this.jar.setLiveElectrodes(this.on);
      this.resetBrain();
      if (q.get('st') === '1') this.replayStripes();
      this._activeExp(null);
      this._syncUI();
      this.setRunning(true);
      this._liveSay = 'Set up from a link: the same inputs and cuts, from rest.';   // registered, so the next change clears it
      $('tstatus').textContent = this._liveSay;
    };
    if (seed !== null) { $('tstatus').textContent = 'Rewiring 25,582,837 connections…'; setTimeout(done, 30); } else done();
  }

  /** id: one of SCREENS, or a screen object built for the visitor's own pick (screenPick()). */
  async runScreen(id) {
    const s = typeof id === 'string' ? SCREENS.find((x) => x.id === id) : id;
    if (!s || this._screening || !this.types || !this.brain) return;
    id = s.id;
    this._scrNoBase = false;
    this._screening = true; this._scrAbort = false; this._scrAll = false;
    $('stripesAgain').hidden = true;
    this.setRunning(false);
    this.gen++;
    $('tableLive').classList.add('screening');
    this._inert('.tcontrols, .texps', true);
    document.querySelectorAll('#scrPick .scr-card').forEach((b) => { b.classList.toggle('active', b.dataset.id === id); b.disabled = true; });
    $('scrStatus').hidden = false; $('scrNote').hidden = false; $('scrOut').innerHTML = ''; $('scrStop').hidden = false;
    // started from a link (the tour, the README) the screen panel is far below: show it, so its bars are seen filling in
    // and when it is in view but low (its results would fill in below the fold), bring the screen cards to the top: the
    // screen that runs, its progress and its ranked results are then seen together
    // (.screening reserves room for the results below, or the page would end too soon to bring the cards up)
    const pt = $('scrPick').getBoundingClientRect().top;
    if (!keyboardClick() && (pt < 56 || pt > innerHeight * 0.3)) $('scrPick').scrollIntoView({ behavior: this.reduced ? 'auto' : 'smooth', block: 'start' });
    announce(`Running the screen: ${s.title}. Its result is read out when it ends.`);
    if (!s.custom) {                                   // the three screens have links; a screen on your pick does not
      if (location.hash.startsWith('#table')) history.replaceState(null, '', `#table/screen-${id}`);
      this._lastLink = `screen-${id}`;
    } else {                                           // (an earlier screen's link would send, or re-run, that screen)
      this._lastLink = '';
      if (location.hash.startsWith('#table') && location.hash !== '#table') history.replaceState(null, '', '#table');
    }
    const cands = candidates(this.brain, this.types.code, this.types.names,
      s.targetIdx || s.target.flatMap((k) => this.meta.readouts[k].idx), s.top);
    const rows = [];
    let base = null;
    const t0 = performance.now();
    $('scrMsg').textContent = s.custom ? `Baseline run for ${s.targetLabel}, with the inputs that are on: nothing silenced`
      : 'Baseline run: nothing silenced';
    $('scrBar').style.width = '0%';
    try {
      await runScreen(this.brain, this.meta, s, cands, {
        onBaseline: (b) => {
          base = b;
          // nothing to silence away: the pick does not fire under these inputs
          if (s.custom && b < 1) { this._scrNoBase = true; this._scrAbort = true; return; }
          this._renderScreen(s, base, rows);
        },
        onResult: (r) => {
          rows.push(r);
          this._renderScreen(s, base, rows);
          $('scrMsg').textContent = `${rows.length} of ${cands.length} cell types silenced: last ${r.name}`;
          $('scrBar').style.width = `${(100 * rows.length / cands.length).toFixed(1)}%`;
        },
        onCounts: (counts) => { if (this.jar) this.jar.pushLive(counts); },
        aborted: () => this._scrAbort,
      });
      const secs = ((performance.now() - t0) / 1000).toFixed(0);
      $('scrMsg').textContent = this._scrNoBase
        ? `${s.targetLabel} does not fire with the inputs that are on (${base.toFixed(1)} Hz). Switch on an input that makes it fire, then screen it again.`
        : this._scrAbort ? `Stopped after ${rows.length} of ${cands.length} cell types`
          : `Done: ${s.custom ? s.title + ", with the inputs that were on: " : ""}${cands.length} cell types, ${2 * (cands.length + 1)} runs in ${secs} s on your graphics card`;
      if (this._scrNoBase) base = null;
    } catch (e) {
      $('scrMsg').textContent = `The screen stopped: ${e.message}`;
    } finally {
      this._screening = false;
      $('scrStop').hidden = true;
      $('tableLive').classList.remove('screening');
      this._inert('.tcontrols, .texps', false);
      document.querySelectorAll('#scrPick .scr-card').forEach((b) => { b.disabled = false; });
      this._renderScreen(s, base, rows);
      this._watchScreenRow(s, null);                     // back to the screen's own condition, live
      const take = document.querySelector('#scrOut .scr-take');
      announce(`${$('scrMsg').textContent}. ${take ? take.textContent : ''}`);
    }
  }

  _renderScreen(s, base, rows) {
    if (base === null) { $('scrOut').innerHTML = ''; return; }
    const esc = (v) => String(v).replace(/&/g, '&amp;').replace(/"/g, '&quot;').replace(/</g, '&lt;');
    const sorted = [...rows].sort((a, b) => a.hz - b.hz);
    const max = Math.max(base, ...rows.map((r) => r.hz), 1) * 1.06;
    const pct = (v) => `${Math.max(0, Math.min(100, 100 * v / max)).toFixed(1)}%`;
    const show = this._scrAll ? sorted : sorted.slice(0, 12);
    const busy = this._screening;
    const row = (r) => {
      const ch = base > 0 ? `${r.hz < base ? '−' : '+'}${Math.abs(100 * (1 - r.hz / base)).toFixed(0)}%` : '';
      const tip = `${r.name}: ${r.cells.length} cell${r.cells.length > 1 ? 's' : ''}, ${r.syn} synapses onto the ${s.targetLabel}. `
        + `With them silenced: ${r.hz.toFixed(1)} Hz (baseline ${base.toFixed(1)} Hz, ${ch}).`;
      return `<li class="scr-row${r.input ? ' ctrl' : ''}" title="${esc(tip)}">`
        + `<span class="nm">${esc(r.name)}${r.input ? '<em>our input cells</em>' : r.self ? '<em>includes the read-out</em>' : ''}</span>`
        + `<span class="r mono">${r.cells.length}</span>`
        + `<span class="scr-track"><i style="width:${pct(r.hz)};background:${r.input ? '#5b6876' : s.colour}"></i><b style="left:${pct(base)}"></b></span>`
        + `<span class="r mono">${r.hz.toFixed(0)}</span>`
        + `<button type="button" class="btn small" data-ty="${r.ty}"${busy ? ' disabled' : ''}>Watch</button></li>`;
    };
    // the finding in one sentence, once the screen is done: the biggest drop among cell types that are neither our
    // input (a check that the screen works) nor the read-out itself
    let takeaway = '';
    const real = sorted.filter((r) => !r.input && !r.self);
    if (!busy && real.length && base > 0) {
      const t = real[0], drop = Math.round(100 * (1 - t.hz / base));
      takeaway = drop >= 15
        ? `<p class="scr-take"><b>Biggest effect:</b> silencing <b>${esc(t.name)}</b> (${t.cells.length} cell${t.cells.length > 1 ? 's' : ''}) takes the ${esc(s.targetLabel)} from ${base.toFixed(0)} to ${t.hz.toFixed(0)} Hz (−${drop}%). In this model, it carries part of that drive.</p>`
        : `<p class="scr-take"><b>No single cell type stands out:</b> the biggest drop, from silencing ${esc(t.name)}, is ${Math.max(0, drop)}%. In this model the drive is spread over many routes.</p>`;
    }
    $('scrOut').innerHTML = takeaway + `<div class="scr-head"><span>Silenced cell type</span><span class="r">Cells</span>`
      + `<span>${esc(s.targetLabel)} with that type silenced<i class="scr-key"></i>baseline ${base.toFixed(0)} Hz</span><span class="r">Hz</span><span></span></div>`
      + `<ol class="scr-list">${show.map(row).join('')}</ol>`
      + (sorted.length > 12 ? `<button type="button" class="btn small" id="scrMore">${this._scrAll ? 'Show the top 12' : `Show all ${sorted.length}`}</button>` : '');
    $('scrOut').querySelectorAll('.scr-row button').forEach((b) => b.addEventListener('click', () =>
      this._watchScreenRow(s, rows.find((r) => String(r.ty) === b.dataset.ty))));
    const more = $('scrMore');
    if (more) more.addEventListener('click', () => { this._scrAll = !this._scrAll; this._renderScreen(s, base, rows); });
  }

  /** Run a screen's condition live, with one row's cell type silenced (or none). */
  _watchScreenRow(s, row) {
    if (this._screening || !this.brain) return;
    const m = this.meta;
    const cut = setWiring(this.brain, m, s);
    const cu = s.stim.custom;                          // a screen on your pick keeps your "any cell type" drive
    this.driveOn = !!cu; this.on.custom = cu ? cu.hz : 0;
    $('driveTog').setAttribute('aria-pressed', String(!!cu));
    if (this.jar) this.jar.setLiveCustom(cu ? cu.idx : []);
    for (const k of Object.keys(m.electrodes)) {
      const hz = s.stim.on[k] || 0;
      this.on[k] = hz;
      const el = document.querySelector(`.erow[data-key="${k}"]`);
      if (el && hz) { el.querySelector('input').value = hz; el.querySelector('output').textContent = `${hz} Hz`; }
    }
    document.querySelectorAll('#disconnect input').forEach((c) => { c.checked = false; });
    $('snipBox').checked = !!s.stim.snip;
    $('snipCount').textContent = s.stim.snip ? `${cut} cut` : '';
    document.querySelectorAll('#wiringSeg button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.w === 'real')));
    $('rescramble').hidden = true;
    this._freshCounters();
    setCondition(this.brain, m, s, row ? row.cells : []);
    this.on.stripes = s.stim.stripes ? 1 : 0;
    if (this.jar) this.jar.setLiveElectrodes(this.on);
    $('xsil').hidden = !row;
    if (row) $('xsilName').textContent = `${row.name} (${row.cells.length} cell${row.cells.length > 1 ? 's' : ''})`;
    this._xsilName = row ? row.name : null;
    this.exp = null;
    document.querySelectorAll('#expGrid .exp').forEach((el) => el.classList.remove('active'));
    if (!s.custom && location.hash.startsWith('#table')) {   // back on the screen's condition: Copy link sends the screen
      history.replaceState(null, '', `#table/screen-${s.id}`);
      this._lastLink = `screen-${s.id}`;
    }
    this._syncUI();
    this.setRunning(true);
    this._lastScreen = s;
    this._markDisconnected();
    this._liveSay = this._liveText(s, row);
    $('tstatus').textContent = this._liveSay;
    if (row && !keyboardClick()) $('tjarWrap').scrollIntoView({ behavior: this.reduced ? 'auto' : 'smooth', block: 'start' });
    if (row) announce(`${this._liveSay}.`);
  }

  // ---------- any cell type ----------
  async _initTypes() {
    try {
      const [tj, tb] = await Promise.all([fetch('data/live/types.json').then((r) => r.json()),
        fetch('data/live/types.bin').then((r) => r.arrayBuffer())]);
      const code = new Uint16Array(tb);
      const members = tj.names.map(() => []);
      for (let i = 0; i < code.length; i++) if (code[i]) members[code[i] - 1].push(i);
      this.types = { names: tj.names, counts: tj.counts, sup: tj.superclass.map((s) => s.replace(/_/g, ' ')), members, code,
        lower: new Map(tj.names.map((s, k) => [s.toLowerCase(), k])) };
      document.querySelectorAll('#scrPick .scr-card').forEach((b) => { b.disabled = false; });
      const want = location.hash.split('/')[1] || '';
      if (want.startsWith('screen-') && SCREENS.some((s) => `screen-${s.id}` === want)) this.runScreen(want.slice(7));
      if (this._pendingSetup) { const q = this._pendingSetup; this._pendingSetup = null; this._applySetup(q); }
      const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/"/g, '&quot;').replace(/</g, '&lt;');
      $('typeList').innerHTML = tj.names.map((s, k) => `<option value="${esc(s)}" label="${tj.counts[k]} cell${tj.counts[k] > 1 ? 's' : ''} · ${esc(this.types.sup[k])}"></option>`).join('');
      $('typeCount').textContent = `drive or watch any of its ${tj.names.length.toLocaleString('en-US')} named types`;
      $('anyType').hidden = false;
    } catch (e) { /* without the type table the panel stays hidden */ }
  }

  _typeOf(s) {
    if (!this.types) return null;
    const q = String(s || '').trim().toLowerCase();
    let k = this.types.lower.get(q);
    if (k === undefined && TYPE_ALIAS[q]) k = this.types.lower.get(TYPE_ALIAS[q].toLowerCase());   // a name the page uses
    return k === undefined ? null : k;
  }

  /** Up to n type names for a name that matched none: those that start with it, then those that contain it. */
  _typeSuggest(s, n = 6) {
    const q = String(s || '').trim().toLowerCase();
    if (!this.types || q.length < 2) return [];
    const pre = [], mid = [];
    this.types.names.forEach((name, k) => { const l = name.toLowerCase(); if (l.startsWith(q)) pre.push(k); else if (l.includes(q)) mid.push(k); });
    return [...pre, ...mid].slice(0, n);
  }

  /** "No cell type by that name", with the nearest names to click (typing PEN found nothing: the types are PEN_a(PEN1)…). */
  _noTypeNote(el, input) {
    const esc = (v) => String(v).replace(/&/g, '&amp;').replace(/"/g, '&quot;').replace(/</g, '&lt;');
    const sug = this._typeSuggest(input.value);
    el.innerHTML = 'No cell type by that name.' + (sug.length ? ` Did you mean ${sug.map((k) => `<button type="button" class="sugg" data-name="${esc(this.types.names[k])}">${esc(this.types.names[k])}</button>`).join(', ')}?` : '');
    // mousedown keeps the focus in the name box: its blur would fire change, re-render this note and lose the click
    el.querySelectorAll('.sugg').forEach((b) => {
      b.addEventListener('mousedown', (ev) => ev.preventDefault());
      b.addEventListener('click', () => { input.value = b.dataset.name; input.dispatchEvent(new Event('change')); });
    });
  }

  /** A type's label, led by its MaleCNS name when it was found through a name the page uses (Foxglove is GNG458). */
  _typeNote(k, typed) {
    const name = this.types.names[k];
    return String(typed || '').trim().toLowerCase() === name.toLowerCase() ? this._typeLabel(k) : `${name}: ${this._typeLabel(k)}`;
  }

  _typeLabel(k) { const n = this.types.counts[k]; return `${n} cell${n > 1 ? 's' : ''} · ${this.types.sup[k]}`; }

  _applyDrive() {
    const k = this._typeOf($('driveType').value);
    if (k === null) this.driveOn = false;
    const on = k !== null && this.driveOn, hz = on ? +$('driveHz').value : 0;
    const cells = on ? this.types.members[k] : [];
    if (k !== null) $('driveNote').textContent = this._typeNote(k, $('driveType').value);
    else if ($('driveType').value.trim()) this._noTypeNote($('driveNote'), $('driveType'));
    else $('driveNote').textContent = '';
    this.brain.setCustom(cells, hz);
    if (this.jar) this.jar.setLiveCustom(cells);
    this.on.custom = hz;
    $('driveTog').disabled = k === null;
    $('driveTog').setAttribute('aria-pressed', String(on));
    this._activeExp(null);
    this._syncUI();
  }

  _applyWatch() {
    const k = this._typeOf($('watchType').value);
    $('screenPick').disabled = k === null;
    if (k === null) {
      if ($('watchType').value.trim()) this._noTypeNote($('watchNote'), $('watchType'));
      else $('watchNote').textContent = '';
      this.scope.setChannel('custom', { label: 'Your pick', sub: 'any cell type', idx: [] });
      const opt = $('tListen').querySelector('option[value="custom"]');
      if (opt) opt.textContent = 'Your pick';
      return;
    }
    $('watchNote').textContent = `${this._typeNote(k, $('watchType').value)}: the bottom read-out lane shows their mean rate. Screen it to rank which cell types it needs.`;
    this.scope.setChannel('custom', { label: this.types.names[k], sub: this._typeLabel(k), idx: this.types.members[k] });
    const opt = $('tListen').querySelector('option[value="custom"]');
    if (opt) opt.textContent = this.types.names[k];
  }

  /** The silencing screen on the watched cell type, under the inputs that are on now. The stripes, a one-second playback,
   * are included when they were part of the set-up (0.8 s runs, as in the walking screen; without them the walking
   * neurons "did not fire"). Its top 30 input types are silenced one at a time, 2 seeds each, as in the three screens. */
  screenPick() {
    const k = this._typeOf($('watchType').value);
    if (k === null || this._screening) return;
    const name = this.types.names[k];
    const on = {};
    for (const key of Object.keys(this.meta.electrodes)) if ((this.on[key] || 0) > 0) on[key] = this.on[key];
    const dk = this.driveOn ? this._typeOf($('driveType').value) : null;
    const custom = dk !== null ? { idx: this.types.members[dk], hz: +$('driveHz').value } : undefined;
    const x = this.exp && EXPERIMENTS.find((e) => e.id === this.exp);
    const stripes = (this.on.stripes || 0) > 0 || !$('stripesAgain').hidden || !!(x && x.stripes);
    this.runScreen({ id: 'pick', custom: true, title: `What ${name} needs`, targetLabel: name, colour: '#5fe3c6',
      targetIdx: this.types.members[k], stim: { on, snip: $('snipBox').checked, custom, stripes }, ms: stripes ? 800 : 500, top: 30 });
  }

  setElectrode(k, hz) {
    $('stripesAgain').hidden = true;
    this.on[k] = hz;
    this.brain.setElectrode(k, hz);
    if (this.jar) this.jar.setLiveElectrodes(this.on);
    this._activeExp(null);
    this._syncUI();
  }

  /** Play the recorded stripe input once (1 s of brain time), or stop it. */
  /** The stripes once more, keeping every other input and the experiment as they are. */
  replayStripes() {
    if (!this.brain || !this.brain.stripes) return;
    $('stripesAgain').hidden = true;
    if ($('stripesBar')) $('stripesBar').style.width = '0%';
    this.brain.setStripes(true);
    this.on.stripes = 1;
    if (this.jar) this.jar.setLiveElectrodes(this.on);
    this._syncUI();
  }

  setStripes(on) {
    if (!this.brain || !this.brain.stripes) return;
    $('stripesAgain').hidden = true;
    if ($('stripesBar')) $('stripesBar').style.width = '0%';
    this.brain.setStripes(on);
    this.on.stripes = on ? 1 : 0;
    if (this.jar) this.jar.setLiveElectrodes(this.on);
    this._activeExp(null);
    this._syncUI();
  }

  setSnip(on) {
    const m = this.meta;
    const danger = [...m.electrodes.danger_L.idx, ...m.electrodes.danger_R.idx];
    const cut = this.brain.snip('danger_gf', danger, m.silence.GF.idx, on);
    $('snipCount').textContent = on ? `${cut} cut` : '';
    $('snipBox').checked = on;
    this._activeExp(null);
    announce(on ? `${cut} direct connections from the danger cells to the escape neurons cut.` : 'The snipped connections are back.');
  }

  setScramble(on, reroll = false) {
    if (!on && this.brain.scrambleSeed === null) return;
    if (on && this.brain.scrambleSeed !== null && !reroll) return;
    $('tstatus').textContent = on ? 'Rewiring 25,582,837 connections…' : 'Restoring the real wiring…';
    setTimeout(() => {
      this.brain.scramble(on ? (Math.random() * 2 ** 32) >>> 0 : null);
      this._shuffles = on ? (this._shuffles || 0) + 1 : 0;
      $('tstatus').textContent = !on ? 'The real wiring is back.'
        : reroll ? `New shuffle (#${this._shuffles}): every connection sent to a new random partner; each neuron keeps its number of connections.`
          : 'Scrambled: every connection now goes to a random partner; each neuron keeps its number of connections. A scrambled brain goes nearly silent.';
      this._syncUI();
    }, 30);
    document.querySelectorAll('#wiringSeg button').forEach((b) => b.setAttribute('aria-pressed', String((b.dataset.w === 'scrambled') === on)));
    $('rescramble').hidden = !on;
    this._activeExp(null);
  }

  setRunning(on) {
    this.running = on && !!this.brain;
    const b = $('tPlay');
    if (b) {
      b.setAttribute('aria-label', this.running ? 'Pause' : 'Run');
      b.querySelector('path').setAttribute('d', this.running ? 'M7 5h4v14H7zM13 5h4v14h-4z' : 'M7 5v14l12-7z');
    }
    this._lastNow = null;
  }

  resetBrain() {
    this.brain.reset();                                     // this also stops a stripes playback: its bar goes back to empty
    if ($('stripesBar')) $('stripesBar').style.width = '0%';
    this._freshCounters();
  }

  /** Restart: the same inputs and surgery from rest. A one-second stripes playback that was part of it starts over. */
  restart() {
    if (!this.brain || this._screening) return;
    const stripes = (this.on.stripes || 0) > 0 || !$('stripesAgain').hidden;
    this.resetBrain();
    if (stripes) this.replayStripes();
    this.setRunning(true);
  }

  /** All off: no input, no surgery, the real wiring. With nothing driving it, this brain goes quiet. */
  allOff() {
    if (!this.brain || this._screening) return;
    const m = this.meta;
    $('stripesAgain').hidden = true;
    if ($('stripesBar')) $('stripesBar').style.width = '0%';
    this.driveOn = false;
    this._applyDrive();                                     // the any-type electrode off (its name stays typed in)
    this._clearScreenSilence();
    this._lastScreen = null;
    for (const k of Object.keys(m.electrodes)) { this.on[k] = 0; this.brain.setElectrode(k, 0); }
    this.on.stripes = 0;
    for (const k of Object.keys(m.silence)) this.brain.setSilenced(k, false);
    document.querySelectorAll('#disconnect input').forEach((c) => { c.checked = false; });
    this._markDisconnected();
    const done = () => {
      this.brain.scrambleSeed = null;                       // one upload: snip() applies the wiring and the snips together
      this.brain.snip('danger_gf', [...m.electrodes.danger_L.idx, ...m.electrodes.danger_R.idx], m.silence.GF.idx, false);
      $('snipBox').checked = false;
      $('snipCount').textContent = '';
      document.querySelectorAll('#wiringSeg button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.w === 'real')));
      $('rescramble').hidden = true;
      if (this.jar) this.jar.setLiveElectrodes(this.on);
      this.resetBrain();
      this._activeExp(null);
      this._syncUI();
      this.setRunning(true);
      this._liveSay = 'All off: no inputs, no surgery, the real wiring.';   // registered, so the next change clears it
      $('tstatus').textContent = this._liveSay;
    };
    if (this.brain.scrambleSeed !== null) { $('tstatus').textContent = 'Restoring the real wiring…'; setTimeout(done, 30); } else done();
  }

  _freshCounters() {
    this.gen++;
    this.simTarget = 0; this.lastChunk = 0; this.hist = []; this.pace = [];
    this._statT = 0;                                        // the clock shows the fresh run at its first read-back
    this._offSince = null; this._hadStripes = false; this._hadBitter = false;
    if ($('persistNote')) { $('persistNote').hidden = true; $('persistNote').parentElement.classList.remove('has-note'); }
    this.scope.clear();
    if (this.jar) this.jar.clearLive();
  }

  runExperiment(id) {
    const x = EXPERIMENTS.find((e) => e.id === id);
    if (!x || this._screening) return;
    $('stripesAgain').hidden = true;
    const m = this.meta;
    this.driveOn = false;                                   // experiments start without the any-type electrode
    this._applyDrive();
    this._clearScreenSilence();
    for (const k of Object.keys(m.electrodes)) {
      const hz = x.on[k] || 0;
      this.on[k] = hz;
      this.brain.setElectrode(k, hz);
      const row = document.querySelector(`.erow[data-key="${k}"]`);
      if (row && hz) { row.querySelector('input').value = hz; row.querySelector('output').textContent = `${hz} Hz`; }
    }
    for (const k of Object.keys(m.silence)) this.brain.setSilenced(k, (x.silence || []).includes(k));
    document.querySelectorAll('#disconnect input').forEach((c) => { c.checked = (x.silence || []).includes(c.dataset.key); });
    this._markDisconnected();
    this.on.stripes = 0;
    const scr = !!x.scramble;
    const fresh = () => {
      this.brain.scrambleSeed = scr ? 0x5eed0001 : null;      // one upload: snip() applies scramble + snips together
      const cut = this.brain.snip('danger_gf', [...m.electrodes.danger_L.idx, ...m.electrodes.danger_R.idx], m.silence.GF.idx, !!x.snip);
      $('snipBox').checked = !!x.snip;
      $('snipCount').textContent = x.snip ? `${cut} cut` : '';
      document.querySelectorAll('#wiringSeg button').forEach((b) => b.setAttribute('aria-pressed', String((b.dataset.w === 'scrambled') === scr)));
      $('rescramble').hidden = !scr;
      if (this.jar) this.jar.setLiveElectrodes(this.on);
      this.resetBrain();
      if (x.stripes) this.setStripes(true);
      this._activeExp(id);
      this._syncUI();
      this.setRunning(true);
      $('tstatus').textContent = '';
    };
    if (scr || this.brain.scrambleSeed !== null) { $('tstatus').textContent = scr ? 'Rewiring 25,582,837 connections…' : 'Restoring the real wiring…'; setTimeout(fresh, 30); } else fresh();
    // the cards sit below the jar: bring the jar and its read-outs back into view whenever the jar's top is off screen
    const jt = $('tjarWrap').getBoundingClientRect().top;
    if (!keyboardClick() && (jt < 0 || jt > innerHeight * 0.6)) $('tjarWrap').scrollIntoView({ behavior: this.reduced ? 'auto' : 'smooth', block: 'start' });
    announce(`Set up: ${x.title}. The read-outs are read out after a second and a half.`);
    this._sayRatesAt = 1500; this._sayTitle = x.title;
    if (focusLostIn($('view-table'))) focusQuietly($('scope'));   // "Try: looming" hid itself: focus goes to the read-outs
  }

  _activeExp(id) {
    this.exp = id;
    // "Live: the screen's experiment…" stops being true as soon as the set-up changes
    if (this._liveSay && $('tstatus').textContent === this._liveSay) $('tstatus').textContent = '';
    this._liveSay = null;
    document.querySelectorAll('#expGrid .exp').forEach((el) => el.classList.toggle('active', el.dataset.id === id));
    // a set-up experiment gets its own link (#table/<id>), so a teacher can send a class straight to it
    this._lastLink = id || '';
    const want = id ? `#table/${id}` : '#table';
    if (location.hash.startsWith('#table') && location.hash !== want) history.replaceState(null, '', want);
  }

  _syncUI() {
    document.querySelectorAll('.erow').forEach((row) => {
      const on = (this.on[row.dataset.key] || 0) > 0;
      row.querySelector('.etog').setAttribute('aria-pressed', String(on));
      row.classList.toggle('on', on);
    });
    // the "nothing fires" hint: hidden while any input is on; _stats() brings it back once the brain has gone quiet
    if (Object.values(this.on).some((v) => v > 0)) $('tableHint').hidden = true;
  }

  // ---------- the loop ----------
  _loop(now) {
    requestAnimationFrame((t) => this._loop(t));
    if (this.scope && this.visible) this.scope.draw();
    const B = this.brain;
    if (!B || !this.running || !this.visible || this._screening) { this._lastNow = null; return; }
    if (B.lost) { this.setRunning(false); $('tstatus').textContent = `The graphics card stopped the brain (${B.lost}). Reload the page to try again.`; return; }
    const dtw = this._lastNow === null ? 0 : Math.min(100, now - this._lastNow);
    this._lastNow = now;
    this.simTarget = Math.min(this.simTarget + dtw * this.speed, B.simMs + 40 * CHUNK_MS);
    const due = Math.floor(this.simTarget / CHUNK_MS) - B.chunks;
    if (due <= 0 || this.inflight >= 2) return;
    const k = Math.min(due, 40);
    const gen = this.gen;
    const st = B.run(k);
    this.inflight++;
    B.done().then(() => { this.inflight--; });
    if (st) B.read(st).then((r) => { if (gen === this.gen) this._onCounts(r, now); });
  }

  _onCounts(r, now) {
    const ms = (r.chunk - this.lastChunk) * CHUNK_MS;
    this.lastChunk = r.chunk;
    if (ms <= 0) return;
    const tMs = r.chunk * CHUNK_MS;
    // the stripes just ended at this read-back: the stats line shows that moment, not a time up to 250 ms old
    if ((this.on.stripes || 0) > 0 && this._stripesTick(r.chunk)) this._statT = 0;
    this.scope.push(tMs, r.counts, ms);
    if (this._listen) {                                 // the audio monitor: one click per spike of that lane
      const lane = this.scope.channels.find((c) => c.key === this._listen);
      if (lane && lane.idx.length) { let s = 0; for (const i of lane.idx) s += r.counts[i]; this.audio.clicks(s, ms / this.speed); }
    }
    if (this.jar) this.jar.pushLive(r.counts);
    let s = 0, act = 0;
    const c = r.counts;
    for (let i = 0; i < c.length; i++) if (c[i]) { s += c[i]; act++; }
    this.hist.push([tMs, s, act, ms]);
    while (this.hist.length && this.hist[0][0] < tMs - 1000) this.hist.shift();
    this.pace.push([performance.now(), tMs]);
    while (this.pace.length > 2 && this.pace[0][0] < performance.now() - 1500) this.pace.shift();
    if (!this._statT || performance.now() - this._statT > 250) { this._statT = performance.now(); this._stats(tMs); }
  }

  /** The stripes' progress at the chunk just read back: what the read-outs show, not the chunks queued up to 72 ms
   * ahead (judged by those, "the 1 s of stripes is over" appeared at 0.87 s on the clock). True when they just ended. */
  _stripesTick(chunk) {
    const p = this.brain.stripesProgress(chunk), bar = $('stripesBar');
    if (p === null) {                                  // the second of recorded input is over
      this.on.stripes = 0;
      if (bar) bar.style.width = '0%';
      if (this.jar) this.jar.setLiveElectrodes(this.on);
      this._syncUI();
      $('stripesAgain').hidden = false;               // a one-second event is easy to miss: offer it again
      return true;
    }
    if (bar) bar.style.width = `${(p * 100).toFixed(1)}%`;
    return false;
  }

  _stats(tMs) {
    const h = this.hist, win = h.reduce((a, x) => a + x[3], 0) || 1;
    const sps = h.reduce((a, x) => a + x[1], 0) / (win / 1000);
    const act = h.length ? h[h.length - 1][2] : 0;
    const p = this.pace;
    const x = p.length > 1 ? (p[p.length - 1][1] - p[0][1]) / Math.max(1, p[p.length - 1][0] - p[0][0]) : 0;
    // a graphics card that cannot both draw the jar and run the brain at full speed (a large window on built-in
    // graphics): the jar drops to 30 frames a second for the rest of the visit, and the brain gets the time back
    if (this.jar && !this._jarCapped && this.running && tMs > 3000) {
      this._slowN = x > 0 && x < 0.9 * this.speed ? (this._slowN || 0) + 1 : 0;
      // a dense screen (a MacBook's pixel ratio 2) on built-in graphics: the jar also draws at pixel ratio 1, which gave the
      // bitter runaway back its real time there (0.74x with the jar's 1766x692 device pixels at ratio 2)
      if (this._slowN >= 15) {
        this._jarCapped = true; this.jar.setFrameCap(33);
        if ((window.devicePixelRatio || 1) > 1 && this.jar.renderer) { this.jar.renderer.setPixelRatio(1); this.jar._resize(); }
      }
    }
    // a slow graphics card: say once that the numbers still hold (every rate is per second of brain time)
    // timed on the wall clock, not by readings: a slow card also reads back rarely
    const wallNow = performance.now();
    this._statsT0 = this._statsT0 || wallNow;
    if (x > 0 && x < 0.85 * this.speed && this.running) this._slowSince = this._slowSince || wallNow;
    else this._slowSince = 0;
    if (!this._slowNote && this._slowSince && wallNow - this._statsT0 > 5000 && wallNow - this._slowSince > 4000) {
      this._slowNote = true;
      $('tstatus').textContent = `This device runs the brain at about ${x.toFixed(1)}× real time. Every rate here is per `
        + 'second of brain time, so the read-outs still match the experiment cards.';
    }
    const anyOn = Object.values(this.on).some((v) => v > 0);
    $('tableHint').hidden = anyOn || act > 0 || !$('stripesAgain').hidden;   // the stripes' replay prompt takes that spot
    // every input off, and it still fires 2.5 s on (sugar and looming die out within 2 s): say why, from what started it
    if ((this.on.stripes || 0) > 0) this._hadStripes = true;
    if ((this.on.bitter || 0) > 0) this._hadBitter = true;
    if (anyOn || act === 0) this._offSince = null;
    else if (this._offSince === null || this._offSince === undefined) this._offSince = tMs;
    const persists = this._offSince !== null && this._offSince !== undefined && tMs - this._offSince > 2500;
    const pn = $('persistNote');
    if (persists && pn.hidden) {
      pn.textContent = this._hadStripes ? PERSIST.stripes : this._hadBitter ? PERSIST.bitter : PERSIST.other;
      // the claim, one click from the data: the head-direction cells' own lane (only when no lane is being watched)
      if (this._hadStripes && this.types && !$('watchType').value.trim()) {
        const btn = document.createElement('button');
        btn.type = 'button'; btn.className = 'btn small persist-watch'; btn.textContent = 'Watch the EPG cells';
        btn.addEventListener('click', () => { $('watchType').value = 'EPG'; $('watchType').dispatchEvent(new Event('change')); btn.remove(); });
        pn.append(' ', btn);
      }
      pn.hidden = false;
      // it slides in to its own height, in step with the lanes making room (a script animation: a CSS one replayed each
      // time the view was shown again, and a fixed end height cut off a tall note on a small phone)
      if (!this.reduced && pn.animate) {
        pn.animate([{ maxHeight: '0px', opacity: 0, paddingTop: '0px', paddingBottom: '0px', marginBottom: '0px' },
          { maxHeight: `${pn.offsetHeight}px`, opacity: 1 }], { duration: 400, easing: 'ease-out' });
      }
    }
    else if (!persists && !pn.hidden) pn.hidden = true;
    pn.parentElement.classList.toggle('has-note', !pn.hidden);
    this._miniReadouts();
    this._sayReadouts(tMs);
    const fmt = (v) => v >= 1e6 ? `${(v / 1e6).toFixed(1)} M` : v >= 1e4 ? `${Math.round(v / 1e3)} k` : `${Math.round(v)}`;
    $('tstats').innerHTML = `<span><b>${(tMs / 1000).toFixed(2)} s</b> brain time</span>`
      + `<span><b>${x ? x.toFixed(2) : '0'}×</b> real time</span>`
      + `<span><b>${fmt(sps)}</b> spikes / s</span>`
      + `<span><b>${act.toLocaleString('en-US')}</b> neurons firing now</span>`;
  }
}
