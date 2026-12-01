// Frankenfly: the embed bridge for the prior-work replay engine (the only new file in web/arena/).
// The engine's interactive loop asks this clock for the video time u each frame. The parent page (the Lab) drives it
// through window.REPLAY.control and reads window.REPLAY.now. Same-origin iframe, so no postMessage is needed for
// control; the bridge still posts 'frankenfly:ready' / 'frankenfly:end' so the parent can await them.

import { TXT } from './game.js';

// Embedded: a dark page background, and the canvas always fills the frame (a few px of layout change after load
// would otherwise show a strip of page background; big changes make the parent reload the run).
if (new URLSearchParams(location.search).get('embed') === '1') {
  const st = document.createElement('style');
  st.id = 'frankenfly-embed-style';
  st.textContent = 'html,body{background:#0a1016;overflow:hidden}canvas#gl{width:100%!important;height:100%!important}';
  document.head.appendChild(st);

  // The Lab replays only arm A of level run 2 (16 real + 16 scrambled flies; arm B is not in this repo). The engine's
  // run-2 lines pooled arms A and B (32 runs, 96 coins, all of them), so arm A's counts are 16 of 16, 48 of 48 and
  // 0 of 16: the same numbers the scoreboard shows. Arm A's median walk start was 230 ms after the stripes began
  // (engine/RESULTS.md), closer to a quarter of a second than to the pooled line's fifth.
  TXT.r2WalkStart = 'About a quarter of a second after the stripes start moving, its forward-walking neuron, DNg100, '
    + 'switches on, and our code moves the legs: 16 of 16 flies.';
  TXT.r2Restart = 'Our sugar input ends. Its walking neuron comes back on with no new moving stripes, and it walks on: '
    + '48 of 48 coins.';
  TXT.r2ScrSame = 'Same moving stripes: its walking neurons never fired. It never took a step: 0 of 16 flies, 40 seconds each.';
}

export function createEmbedClock({ simOfVideo, videoOfSim, t0, t1, durVideo, embed }) {
  let u = 0;                 // video seconds since the clip start (the engine's own warp maps u to sim time)
  let paused = embed;        // embedded: wait for the parent's play(); standalone: play at once (old behaviour)
  let rate = 1;              // playback rate on top of the engine's base speed
  let last = null;
  let ended = false;
  const uEnd = Number.isFinite(durVideo) ? durVideo : Infinity;

  const post = (type, extra = {}) => {
    if (embed && window.parent && window.parent !== window) {
      try { window.parent.postMessage({ type, ...extra }, location.origin); } catch (e) { /* cross-origin preview */ }
    }
  };

  const control = {
    play() { if (ended) { u = 0; ended = false; } paused = false; },
    pause() { paused = true; },
    toggle() { if (paused) control.play(); else control.pause(); },
    restart() { u = 0; ended = false; },
    setRate(r) { rate = Math.max(0.05, Math.min(4, +r || 1)); },
    seekVideo(v) { u = Math.max(0, Math.min(uEnd, v)); ended = false; },
    seekSim(t) {
      const tt = Math.max(t0, Math.min(t1, t));
      const v = videoOfSim(tt);
      control.seekVideo(Number.isFinite(v) ? v : 0);
    },
  };

  addEventListener('keydown', (ev) => {
    if (ev.code === 'Space') { control.toggle(); ev.preventDefault(); }
    if (ev.code === 'ArrowRight') u += 1 / 60;
    if (ev.code === 'ArrowLeft') u = Math.max(0, u - 1 / 60);
    if (ev.code === 'Home') control.restart();
  });

  return {
    control,
    tick(now) {
      if (last === null) last = now;
      const dt = Math.min(0.1, (now - last) / 1000);
      last = now;
      if (!paused) u += dt * rate;
      let t = simOfVideo(u);
      if (t > t1 || u > uEnd) {
        if (embed) {
          u = Math.min(u, uEnd);
          t = Math.min(simOfVideo(u), t1);
          if (!ended) { ended = true; paused = true; post('frankenfly:end', { t }); }
        } else {
          u = 0; t = simOfVideo(0);
        }
      }
      window.REPLAY.now = { t, u, paused, rate, t0, t1, durVideo: uEnd, ended };
      return { t, u };
    },
    ready(info) { post('frankenfly:ready', info); },
  };
}
