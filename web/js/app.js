// Frankenfly: app state, views and the Lab's wiring (switchboard -> arena + brain jar + timeline + scoreboard).
import { loadSetups, runFor, loadNeuro, fetchJSON } from './data.js';
import { Arena } from './arena.js';
import { Timeline } from './timeline.js';
import { renderScoreboard, changedKeys, verdict } from './scoreboard.js';
import { bolts } from './fx.js';
import { formatKN, escapeHTML, ownerChip } from './format.js';
import { announce, keyboardClick, focusQuietly, focusLostIn } from './a11y.js';

const REPO_URL = 'https://github.com/tanishqbaweja/frankenfly';
const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const $ = (id) => document.getElementById(id);

const state = { brain: 'real', walk: 'plugged', senses: 'plugged', started: false, loading: false };
let setups = null, arena = null, jar = null, timeline = null, current = null, neuro = null, prevSetup = null;
// the Lab's jar exists before its packs have loaded: only a ready one takes wires, runs or a pixel ratio (a Reanimate
// pressed while it loaded threw and left the loading screen up)
const jarReady = () => !!(jar && jar.ready);

// ---------- views ----------
const VIEWS = ['lab', 'table', 'tour', 'evidence', 'how'];
let table = null;
function currentView() {
  const v = (location.hash.replace('#', '').split('/')[0]) || 'lab';
  return VIEWS.includes(v) ? v : 'lab';
}
async function openTable() {
  if (!table) {
    const { OperatingTable } = await import('./live/table.js');
    table = table || new OperatingTable({ reduced, hasGL2: HAS_GL2 });
  }
  if (currentView() === 'table') table.show();
}
function showView() {
  const view = currentView();
  for (const id of VIEWS) $(`view-${id}`).hidden = id !== view;
  document.querySelectorAll('.nav a').forEach((a) => a.setAttribute('aria-current', a.dataset.view === view ? 'page' : 'false'));
  document.title = { lab: 'Frankenfly: reanimate a real fly brain', table: 'Operating table: the whole fly brain, live · Frankenfly',
    tour: 'A five-minute tour · Frankenfly', evidence: 'Results · Frankenfly', how: 'How it works · Frankenfly' }[view] || document.title;
  if (view === 'evidence') renderEvidence();
  if (view === 'lab' && setups) initLabJar();   // first time on the Lab (after arriving elsewhere): build its jar now
  if (view === 'table') openTable(); else if (table) table.hide();
  if (jar) jar.setPaused(view !== 'lab');
  if (view !== 'lab' && arena) arena.pause();
  if (arena) arena.sleep(view !== 'lab');   // a hidden replay kept drawing and slowed the live brain's screen 50-fold
  if (view === 'lab' && state.started && arena && arena.ready && arena.now() && !arena.now().ended) { /* stay paused */ }
  window.scrollTo(0, 0);
  // keyboard and screen reader: a nav link or a link into a view leaves focus behind (in the nav, or on a link that is
  // now hidden); move it to the view, which a screen reader then names
  const sec = $(`view-${view}`);
  if (viewsBooted && !sec.contains(document.activeElement)) focusQuietly(sec);
}
let viewsBooted = false;

/** Reads #lab/brain-x/walk-y/senses-z into the state; returns true when the link ends in /go (reanimate at once). */
function readHash() {
  const parts = location.hash.replace('#', '').split('/');
  if (parts[0] !== 'lab') return false;
  for (const p of parts.slice(1)) {
    const [k, v] = p.split('-');
    if (k === 'brain' && ['real', 'scrambled'].includes(v)) state.brain = v;
    if (k === 'walk' && ['plugged', 'cut'].includes(v)) state.walk = v;
    if (k === 'senses' && ['plugged', 'cut'].includes(v)) state.senses = v;
  }
  return parts[parts.length - 1] === 'go';
}

/** A link into the Lab (from the tour, or typed): show its setup, and reanimate when it ends in /go. */
function applyLabLink(go) {
  if (!setups || currentView() !== 'lab') return;
  renderSwitchboard();
  const sel = selection();
  renderScoreboard($('scoreboard'), sel.setup);
  prevSetup = sel.setup;
  if (go) { writeHash(); reanimate(); }
}

function writeHash() {
  const h = `#lab/brain-${state.brain}/walk-${state.walk}/senses-${state.senses}`;
  if (location.hash !== h) history.replaceState(null, '', h);
}

// ---------- switchboard ----------
function renderSwitchboard() {
  document.querySelectorAll('#view-lab .knife button').forEach((b) => b.setAttribute('aria-pressed', String(state[b.dataset.key] === b.dataset.val)));
  $('desc-brain').textContent = setups.brains[state.brain].text;
  $('desc-walk').textContent = setups.wires.walk[state.walk];
  $('desc-senses').textContent = setups.wires.senses[state.senses];
  renderToLive();
}

/** The scoreboard's way into the live brain: the Operating table experiment closest to this setup. */
function renderToLive() {
  const [href, text] = state.walk === 'cut'
    ? (state.senses === 'cut' ? ['#table/both', 'Do it live: the stripes start its walking neurons, sugar holds them off']
      : ['#table/stripes', 'Do it live: the moving stripes switch on its walking neurons'])
    : (state.senses === 'cut' ? ['#table/screen-escape', 'Do it live: snip the direct line and find the backup route']
      : ['#table/loom', 'Do it live: looming on the left fires its escape neurons']);
  $('toLive').href = href;
  $('toLiveText').textContent = text;
}

function selection() { return runFor(setups, state); }

async function onSwitch(key, val) {
  if (state[key] === val) return;
  state[key] = val;
  $('endCard').hidden = true;
  writeHash();
  renderSwitchboard();
  const sel = selection();
  renderScoreboard($('scoreboard'), sel.setup, { flashKeys: reduced ? [] : changedKeys(prevSetup, sel.setup) });
  prevSetup = sel.setup;
  if (jarReady()) jar.setWires(state, null);
  if (state.started) reanimate();
  else $('reanimate').classList.add('pulse');
}

// ---------- reanimate ----------
const HAS_GL2 = (() => { try { return !!document.createElement('canvas').getContext('webgl2'); } catch (e) { return false; } })();

async function reanimate() {
  const sel = selection();
  if (!sel) return;
  if (!HAS_GL2) {
    toast('This browser has no WebGL2, so the 3D replay cannot run here. The scoreboard and the Results page still show every result.');
    return;
  }
  state.started = true;
  $('intro').hidden = true;
  $('endCard').hidden = true;
  // Reanimate from the switchboard below: bring the arena back into view for the replay (not for a keyboard press: the
  // pressed control keeps its place, and the run is announced instead)
  const at = $('arenaFrame').getBoundingClientRect().top;
  if (!keyboardClick() && (at < 0 || at > innerHeight * 0.6)) $('arenaFrame').scrollIntoView({ behavior: reduced ? 'auto' : 'smooth', block: 'start' });
  if (focusLostIn($('view-lab')) || document.activeElement === $('reanimateIntro')) focusQuietly($('playBtn'));
  const poster = $('poster'); if (poster) poster.hidden = true;
  $('reanimate').classList.remove('pulse');
  $('loading').hidden = false;
  $('loadingMsg').textContent = `Reanimating · ${sel.brain === 'real' ? 'real' : 'scrambled'} wiring`;
  bolts($('bolt'), { reduced });
  setPlayerEnabled(false);
  // nothing of the last run while this one loads (an end card's Next link left its wiring, glow and label up for seconds,
  // under the new setup's switches)
  if (jarReady()) { jar.setRun(null); jar.setWires(state, null); }   // a jar still loading gets the run when it is up
  timeline.setRun(null, false, 'Loading the run…');
  $('skipNote').hidden = true;                                       // the last run's "nothing else happens" no longer holds
  $('runLabel').textContent = ''; $('runLabel').removeAttribute('title');
  try {
    const [, n] = await Promise.all([arena.load(sel.run), loadNeuro(sel.run)]);
    current = sel; neuro = n;
    timeline.setRun(neuro, state.walk === 'plugged');
    if (jarReady()) { jar.setRun(neuro); jar.setWires(state, neuro); }   // (a run loaded before the jar: initLabJar sets it)
    // which recording this is, in words first: one fly of the setup's 16; the run and arm stay for anyone tracing it
    const src = sel.setup.source.replace(/ \(.*\)/, '');
    $('runLabel').textContent = `${sel.brain === 'real' ? 'Real' : 'Scrambled'} wiring · recorded fly #${sel.run.seed}, one of 16`;
    $('runLabel').title = `${src}: one of the 16 recorded flies of this setup; the scoreboard below covers all 16. The run is in engine/RESULTS.md.`;
    $('loading').hidden = true;
    setPlayerEnabled(true);
    arena.play();
    announce(`Playing a recorded run: ${sel.brain === 'real' ? 'real' : 'scrambled'} wiring, WALK ${state.walk}, SENSES ${state.senses}. Its result is read out when it ends.`);
    if (focusLostIn($('view-lab'))) focusQuietly($('playBtn'));
  } catch (e) {
    if (e.message === 'superseded') return;
    $('loading').hidden = true;
    timeline.setRun(null, false);
    toast(`Could not load this run: ${e.message}`, reanimate);
  }
}

function setPlayerEnabled(on) { for (const id of ['playBtn', 'restartBtn', 'nextBtn']) $(id).disabled = !on; }

function toast(msg, retry) {
  $('toastMsg').textContent = msg;
  $('toastRetry').textContent = retry ? 'Retry' : 'OK';   // a notice has nothing to retry
  $('toast').hidden = false;
  $('toastRetry').onclick = () => { $('toast').hidden = true; retry && retry(); };
  setTimeout(() => { $('toast').hidden = true; }, 12000);
}

// ---------- player ----------
function wirePlayer() {
  $('playBtn').addEventListener('click', () => arena.toggle());
  $('restartBtn').addEventListener('click', () => arena.restart());
  $('skipBtn').addEventListener('click', () => { const now = arena.now(); if (now) { arena.seekSim(Math.max(now.t0, now.t1 - 0.05)); arena.play(); } });
  $('nextBtn').addEventListener('click', () => {
    const now = arena.now(); if (!now) return;
    const t = timeline.nextEventAfter(now.t);
    if (t !== null) { arena.seekSim(Math.max(now.t0, t - 0.25)); arena.play(); }
    else { arena.seekSim(Math.max(now.t0, now.t1 - 0.05)); arena.play(); }   // no events left (the scrambled fly never moves): skip to the end card
  });
  document.querySelectorAll('#player .seg button').forEach((b) => b.addEventListener('click', () => {
    document.querySelectorAll('#player .seg button').forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
    arena.setRate(+b.dataset.rate);
  }));
  window.addEventListener('keydown', (ev) => {
    if ($('view-lab').hidden || ev.target.closest('input, textarea')) return;
    if (ev.code === 'Space' && state.started && !ev.target.closest('button')) { arena.toggle(); ev.preventDefault(); }
  });
  window.addEventListener('message', (ev) => {
    if (ev.origin !== location.origin || !ev.data) return;
    if (ev.data.type === 'frankenfly:end') { $('reanimate').classList.add('pulse'); showEndCard(); }
  });
  $('endAgain').addEventListener('click', () => { $('endCard').hidden = true; arena.play(); });
  // a link to this setup that plays it at once (the tour's /go links), for a class or a colleague
  $('labShare').addEventListener('click', async () => {
    const url = `${location.origin}${location.pathname}#lab/brain-${state.brain}/walk-${state.walk}/senses-${state.senses}/go`;
    try { await navigator.clipboard.writeText(url); toast(`Link copied. It opens this setup and plays it: ${url}`); }
    catch (e) { toast(`Copy this link. It opens this setup and plays it: ${url}`); }
  });
}

// The end of a replay: the run's result in one sentence (the scoreboard's own), and the next cut along the tour's path.
function nextStep(s) {
  if (s.brain === 'real' && s.walk === 'plugged' && s.senses === 'plugged') {
    return ['Next: cut our shortcut (SENSES)', '#lab/brain-real/walk-plugged/senses-cut/go'];
  }
  if (s.brain === 'real' && s.walk === 'plugged') return ['Next: cut our walking trigger (WALK)', '#lab/brain-real/walk-cut/senses-plugged/go'];
  if (s.brain === 'real') return ['Next: the same cuts on a scrambled brain', `#lab/brain-scrambled/walk-cut/senses-${s.senses}/go`];
  return ['Next: the whole brain, live on your graphics card', '#table/stripes'];
}
function showEndCard() {
  if (!current || $('view-lab').hidden) return;
  $('endVerdict').innerHTML = verdict(current.setup, current.brain);   // the brain that just played, real or scrambled
  const [label, hash] = nextStep({ brain: current.brain, walk: current.setup.walk, senses: current.setup.senses });   // the run that played
  $('endNext').textContent = label;
  $('endNext').href = hash;
  warmNext(hash);
  // on a phone the 16:9 replay is too small to hold the card: it sits under the replay; elsewhere it floats over it
  const card = $('endCard'), frame = $('arenaFrame');
  if (matchMedia('(max-width: 640px)').matches) { if (card.parentElement === frame) frame.after(card); }
  else if (card.parentElement !== frame) frame.append(card);
  card.hidden = false;
  // the result, said once (a status filled while hidden is announced unreliably), and the next step in reach: focus
  // moves to Next when it was on the replay's controls or lost (it took 7 Shift+Tab from "Next event")
  announce(`Run ended. ${$('endVerdict').textContent} ${label}.`);
  if (focusLostIn($('view-lab')) || $('player').contains(document.activeElement)) focusQuietly($('endNext'));
}

// slow-GPU guard: if playback runs under ~30 fps for two seconds, switch once to the light look (no post passes)
const frameTimes = [];
let lastFrame = performance.now(), lightened = false;
async function lighten() {
  lightened = true;
  const now = arena.now();
  arena.look = 'v1';
  if (jarReady()) jar.renderer.setPixelRatio(1);                    // a jar still loading takes it in initLabJar
  try {
    await arena.load(current.run);
    if (now) arena.seekSim(now.t);
    arena.play();
    toast('Switched to a lighter look for smoother playback on this device.');
  } catch (e) { /* superseded by a newer load */ }
}

// the per-frame bridge: arena clock -> timeline, brain jar, player label
function tick() {
  if ($('view-lab').hidden) {          // the Lab is not on screen: no timeline or jar work (the table may need the machine)
    lastFrame = performance.now(); frameTimes.length = 0;
    requestAnimationFrame(tick);
    return;
  }
  const tNow = performance.now();
  const dtMs = tNow - lastFrame; lastFrame = tNow;
  const now = arena && arena.ready ? arena.now() : null;
  if (now && !now.paused && !lightened && !document.hidden && current) {
    // a 2-second window, not a frame count: at 3 fps, 120 frames would take 40 s to judge
    frameTimes.push(dtMs);
    let span = 0;
    for (const d of frameTimes) span += d;
    while (frameTimes.length > 8 && span - frameTimes[0] >= 2000) span -= frameTimes.shift();
    if (span >= 2000 && frameTimes.length >= 8) {
      const med = [...frameTimes].sort((x, y) => x - y)[frameTimes.length >> 1];
      if (med > 34) lighten();
    }
  } else frameTimes.length = 0;
  if (now && !now.ended && !$('endCard').hidden) $('endCard').hidden = true;   // played again, sought, or Space
  // a run with nothing left to happen (the scrambled fly with WALK cut stands still for 40 s): offer to skip to the end
  if (now && neuro) {
    const left = now.t1 - now.t;
    // only with the timeline holding a run: while the next run loads it is empty, and the old replay still ticks
    const idle = !!timeline.neuro && !now.ended && now.t > 4 && left > 8 && timeline.nextEventAfter(now.t) === null;
    if (idle) {
      const still = current && current.brain === 'scrambled' && current.setup.walk === 'cut';
      $('skipText').textContent = `${still ? 'It never takes a step: n' : 'N'}othing else happens in the last ${Math.round(left)} s.`;
    }
    $('skipNote').hidden = !idle;
  }
  mirrorCaptions(now);
  if (now && neuro) {
    timeline.draw(now.t);
    if (jar) jar.update(now.t);
    $('timeLabel').textContent = `t = ${now.t.toFixed(3)} s / ${now.t1.toFixed(1)} s`;
    const playing = !now.paused;
    $('playIcon').setAttribute('d', playing ? 'M7 5h4v14H7zM13 5h4v14h-4z' : 'M7 5v14l12-7z');
    $('playBtn').setAttribute('aria-label', playing ? 'Pause' : 'Play');
  } else if (jar) jar.update(null);
  requestAnimationFrame(tick);
}

// ---------- evidence ----------
let evidenceDone = false;
async function renderEvidence() {
  if (evidenceDone || !setups) return;
  evidenceDone = true;
  const keys = ['walk_started', 'flag', 'coin_stop', 'tongue', 'escape', 'cleared', 'luck'];
  const head = `<tr><th>Setup</th>${keys.map((k) => `<th>${escapeHTML(labelFor(k))}</th>`).join('')}</tr>`;
  const body = setups.setups.map((s) => {
    const rows = Object.fromEntries(s.rows.map((r) => [r.key, r]));
    const cells = keys.map((k) => {
      const r = rows[k];
      const lab = ` data-label="${escapeHTML(labelFor(k))}"`;   // phones show each row as a card
      if (!r) return `<td class="num na"${lab} style="color:var(--text-3)">n/a</td>`;
      const real = formatKN(r.real), scr = formatKN(r.scrambled);
      if (!real && !scr) return `<td${lab}>${escapeHTML(r.why_real || 'n/a')}</td>`;
      return `<td class="num"${lab}><span class="real" style="color:var(--go)">${real || '–'}</span><span class="sr-only"> real wiring,</span> · <span style="color:var(--stop)">${scr || '–'}</span><span class="sr-only"> scrambled wiring</span></td>`;
    }).join('');
    return `<tr><th scope="row"><b>WALK ${s.walk}<br>SENSES ${s.senses}</b><br><small style="color:var(--text-3)">${escapeHTML(s.source)}</small></th>${cells}</tr>`;
  }).join('');
  // the colour key first: on a phone the table becomes 1,500 px of cards, and the key used to come after them
  $('evidenceTable').innerHTML = `<p style="font-size:12.5px;margin:0 0 8px"><span style="color:var(--go)">real wiring</span> · <span style="color:var(--stop)">scrambled wiring</span>, k/n over 16 flies each</p>
    <div style="overflow-x:auto"><table class="stack"><thead>${head}</thead><tbody>${body}</tbody></table></div>
    <p style="font-size:12.5px">A dash: never measured, because the scrambled fly never walked to a coin or an enemy. n/a: not a result of that setup (with SENSES plugged, our code warns it of every enemy, so none is missed by luck). The escape column counts, with SENSES plugged, a spike before contact; with SENSES cut, a spike inside the pre-registered warning window, in time to warn it.</p>`;
  const groups = await fetchJSON('data/brain/groups.json');
  const { renderScramble } = await import('./scramble.js');
  renderScramble($('scramble'), $('scrambleCap'), groups);
  renderLiveCheck();
}

const INPUT_LABEL = { sugar_mouth: 'Sugar cells, mouthparts', danger_L: 'Danger cells, left eye', bitter: 'Bitter cells, mouthparts' };
const RO_LABEL = { MN9_L: 'tongue', GF_L: 'escape L', GF_R: 'escape R', Foxglove_R: 'Foxglove', Bluebell_R: 'Bluebell R', Bluebell_L: 'Bluebell L' };
async function renderLiveCheck() {
  try {
    const v = await fetchJSON('data/live/validation.json');
    const rows = Object.values(v.protocols).map((p) => {
      const ro = Object.entries(p.readouts).filter(([k]) => RO_LABEL[k])
        .map(([k, r]) => `${RO_LABEL[k]} ${r.ref_hz} / ${r.live_hz}`).join(', ');
      return `<tr><td><b>${escapeHTML(INPUT_LABEL[p.electrode] || p.electrode)}</b>, ${p.hz} Hz<br><small style="color:var(--text-3)">${p.ms} ms</small></td>`
        + `<td class="num" data-label="Spikes, simulator / live">${p.spikes_ref.toLocaleString('en-US')} / ${p.spikes_live.toLocaleString('en-US')}</td>`
        + `<td class="num" data-label="Every neuron identical for">${p.identical_ms} ms${p.identical_ms >= p.ms ? ' (all of it)' : ''}</td>`
        + `<td class="num" data-label="Spikes in the same window">${(100 * p.matched_spike_fraction).toFixed(2)}%</td>`
        + `<td data-label="Read-outs, simulator / live">${ro ? escapeHTML(ro) + ' Hz' : '<span style="color:var(--text-3)">none of them fire</span>'}</td></tr>`;
    }).join('');
    $('liveCheck').innerHTML = `<div style="overflow-x:auto"><table class="stack"><thead><tr><th>Input</th><th>Spikes, simulator / live</th>`
      + `<th>Every neuron identical for</th><th>Spikes in the same window</th><th>Read-outs, simulator / live</th></tr></thead>`
      + `<tbody>${rows}</tbody></table></div><p style="font-size:12.5px">Graph hash ${escapeHTML(v.graph_hash.slice(0, 16))}…, `
      + `the same as the recorded runs. Live side run on ${escapeHTML(v.adapter)} graphics.</p>`;
  } catch (e) {
    $('liveCheck').innerHTML = `<p>Could not load the check (${escapeHTML(e.message)}).</p>`;
  }
}

function labelFor(k) {
  return { walk_started: 'Started walking on its own', flag: 'Reached the flag', coin_stop: 'Stopped at coins',
    tongue: 'Tongue neuron at coins', escape: 'Escape neuron fired (before contact / in time)', cleared: 'Enemies cleared',
    luck: 'Missed it by luck' }[k];
}

// While the visitor reads the intro, the first replay's big files (the fly body, the sky, the recording: about 7 MB)
// download at low priority into the HTTP cache, where the arena finds them. Only on the Lab, before any Reanimate,
// and not on a data-saver or 2G connection.
let warmed = false;
function warmFirstRun() {
  const c = navigator.connection;
  if (warmed || state.started || currentView() !== 'lab' || (c && (c.saveData || /2g/.test(c.effectiveType || '')))) return;
  const sel = selection();
  if (!sel || !sel.run) return;
  warmed = true;
  const fly = 'arena/models/neuromechfly/';
  const urls = [`data/${sel.run.dir}rec.json`, `${fly}fly_manifest.json`, `${fly}fly_meshes.bin`, `${fly}fly_manifest_v2.json`,
    `${fly}fly_meshes_v2_mopt.json`, `${fly}fly_meshes_v2_mopt.bin`,
    'assets/polyhaven_kloofendal-48d-partly-cloudy-puresky/kloofendal_48d_partly_cloudy_puresky_1k.hdr'];
  for (const u of urls) fetch(u, { priority: 'low' }).then((r) => r.arrayBuffer()).catch(() => { /* the arena fetches it itself */ });
}

// Phones: the replay's labels ("Touching a coin switches on its sugar-sensing cells (our game rule)", ...) cannot fit
// in a frame under 560 px wide (they ran off its edge and over the score), so the replay hides them (replay.css) and
// they are shown here, under it, read from the replay's own elements: the same words, at a readable size.
let capsKey = null;
function mirrorCaptions(now) {
  const box = $('phoneCaps');
  const narrow = $('arenaFrame').clientWidth < 560 && !!now && !!current;
  let lines = [];
  const doc = narrow ? arena.doc : null;
  if (doc) {
    for (const id of ['lab-chip', 'lab-s3', 'lab-s4', 'lab-s5']) {
      const el = doc.getElementById(id);
      if (!el) continue;
      if (id === 'lab-chip' ? el.hidden : (el.style.visibility !== 'visible' || parseFloat(el.style.opacity || '1') < 0.25)) continue;
      const dot = el.querySelector('.dot, .run-dot');
      const c = el.cloneNode(true);
      c.querySelectorAll('.sep').forEach((s) => { s.textContent = ' · '; });
      c.querySelectorAll('.dot, .run-dot').forEach((d) => d.remove());
      const text = c.textContent.replace(/\s+/g, ' ').trim();
      if (text) lines.push({ colour: dot ? doc.defaultView.getComputedStyle(dot).backgroundColor : 'transparent', text });
    }
  }
  const key = narrow ? lines.map((l) => l.text).join('|') : null;
  if (key === capsKey) return;
  capsKey = key;
  box.hidden = !narrow;
  box.innerHTML = lines.map((l) => `<div class="pc-line"><i style="background:${escapeHTML(l.colour)}"></i><span>${escapeHTML(l.text)}</span></div>`).join('');
  // grow-only within a run: the player and the jar below do not jump each time a label comes or goes
  if (capsRun !== current) { capsRun = current; capsMinH = 0; box.style.minHeight = ''; }
  if (narrow && box.offsetHeight > capsMinH) { capsMinH = box.offsetHeight; box.style.minHeight = `${capsMinH}px`; }
}
let capsRun = null, capsMinH = 0;

// While the end card is read, the next step's recording (3 to 13 MB) downloads at low priority into the HTTP cache, so
// "Next" starts sooner. Only for a Lab step, and not on a data-saver or 2G connection.
const warmedRuns = new Set();
function warmNext(hash) {
  const c = navigator.connection;
  const m = /^#lab\/brain-(real|scrambled)\/walk-(plugged|cut)\/senses-(plugged|cut)/.exec(hash || '');
  if (!m || (c && (c.saveData || /2g/.test(c.effectiveType || '')))) return;
  const sel = runFor(setups, { brain: m[1], walk: m[2], senses: m[3] });
  if (!sel || !sel.run || warmedRuns.has(sel.run.dir)) return;
  warmedRuns.add(sel.run.dir);
  for (const f of ['rec.json', 'level.json', 'neuro.json']) {
    fetch(`data/${sel.run.dir}${f}`, { priority: 'low' }).then((r) => r.arrayBuffer()).catch(() => { /* fetched again on Next */ });
  }
}

// ---------- boot ----------
async function boot() {
  document.querySelectorAll('[data-repo]').forEach((a) => { a.href = a.dataset.repo ? `${REPO_URL}/blob/main/${a.dataset.repo}` : REPO_URL; a.target = '_blank'; a.rel = 'noopener'; });
  const goAtBoot = readHash();
  window.addEventListener('hashchange', () => { const go = readHash(); showView(); applyLabLink(go); });
  try {
    setups = await loadSetups();
  } catch (e) {
    toast(`Could not load the run data: ${e.message}`, () => location.reload());
    return;
  }
  renderSwitchboard();
  const sel = selection();
  prevSetup = sel.setup;
  renderScoreboard($('scoreboard'), sel.setup);
  document.querySelectorAll('#view-lab .knife button').forEach((b) => b.addEventListener('click', () => onSwitch(b.dataset.key, b.dataset.val)));
  arena = new Arena($('arena'));
  timeline = new Timeline($('timeline'), (t) => { arena.seekSim(t); });
  wirePlayer();
  $('reanimate').addEventListener('click', reanimate);
  $('reanimateIntro').addEventListener('click', reanimate);
  // keyboard: the skip link goes to the current view's first heading
  $('skipLink').addEventListener('click', (ev) => {
    ev.preventDefault();
    const sec = $(`view-${currentView()}`);
    const h = [...sec.querySelectorAll('h1, [role="heading"]')].find((x) => x.offsetParent);
    focusQuietly(h || sec);
    (h || sec).scrollIntoView({ block: 'start' });
  });
  // the long pages get an "On this page" row (Results runs 7 to 10 phone screens; How's development timeline disclosure is last):
  // buttons, not #links, because the hash is the app's route
  for (const id of ['view-evidence', 'view-how']) {
    const sec = $(id), hs = [...sec.querySelectorAll('h2')];
    if (hs.length < 3) continue;
    const toc = document.createElement('nav');
    toc.className = 'doc-toc'; toc.setAttribute('aria-label', 'On this page');
    for (const h of hs) {
      const b = document.createElement('button');
      b.type = 'button'; b.textContent = h.textContent.split(/[:,]/)[0].trim();
      b.addEventListener('click', () => { h.scrollIntoView({ behavior: reduced ? 'auto' : 'smooth', block: 'start' }); focusQuietly(h); });
      toc.append(b);
    }
    const lede = sec.querySelector('.callout.answer') || sec.querySelector('.lede');   // after the short answer, where there is one
    (lede || sec.querySelector('h1')).after(toc);
  }
  // the tour's buttons say which step they open (four "Open it" links read alike)
  document.querySelectorAll('#view-tour li').forEach((li) => {
    const h = li.querySelector('h2');
    if (h) li.querySelectorAll('a.btn').forEach((a) => a.setAttribute('aria-label', `${a.textContent.trim()}: ${h.textContent.trim()}`));
  });
  showView();
  viewsBooted = true;
  requestAnimationFrame(tick);
  if (goAtBoot) applyLabLink(true);
  // the Lab's brain jar loads when the Lab is first on screen: a visitor who arrives on the Operating table should not
  // download and build it while the table assembles (the table's own jar then takes the early downloads)
  if (currentView() === 'lab') initLabJar();
}

let jarStarted = false;
async function initLabJar() {
  if (jarStarted) return;
  jarStarted = true;
  if (!HAS_GL2) {
    $('jarSub').textContent = 'needs WebGL2, which this browser does not offer';
    return;
  }
  try {
    const { BrainJar } = await import('./brainjar.js');
    jar = new BrainJar($('jar'), $('jarTags'), { reducedMotion: reduced });
    await jar.init();
    jar.setWires(state, neuro);
    if (neuro) jar.setRun(neuro);
    if (lightened) jar.renderer.setPixelRatio(1);
    jar.setPaused(currentView() !== 'lab');
    warmFirstRun();
  } catch (e) {
    console.error(e);
    jar = null;                                             // a half-built jar must not be called again
    $('jarSub').textContent = 'could not start the 3D view';
  }
}

boot();
