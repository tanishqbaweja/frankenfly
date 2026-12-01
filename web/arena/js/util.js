// Small helpers shared by the replay modules.
import * as THREE from 'three';

// Sim world (MuJoCo, z up; x along the level, +y = the fly's left = away from the camera) -> three.js (y up).
// (x, y, z)_sim -> (x, z, -y)_three, i.e. a -90 deg rotation about x.
export const SIM_TO_THREE = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), -Math.PI / 2);

export function s2t(x, y, z, out = new THREE.Vector3()) {
  return out.set(x, z, -y);
}

// Sim heading (yaw about +z, 0 = facing +x) -> rotation about three's +Y for a y-up model whose front is +Z.
export function simYawToModelRotY(yaw) {
  return Math.atan2(Math.cos(yaw), -Math.sin(yaw));
}

export const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
export const lerp = (a, b, t) => a + (b - a) * t;
export function smoothstep(a, b, x) {
  const t = clamp((x - a) / (b - a), 0, 1);
  return t * t * (3 - 2 * t);
}

// Deterministic RNG (mulberry32) so procedural decor is identical on every machine and frame.
export function rng(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
export const range = (r, lo, hi) => lo + (hi - lo) * r();

// Integer hash -> [0, 1) for per-vertex variation.
export function hash3(x, y, z) {
  let h = Math.imul(Math.floor(x * 7919) ^ Math.imul(Math.floor(y * 104729), 31) ^ Math.imul(Math.floor(z * 1299709), 17), 2654435761);
  h ^= h >>> 15;
  h = Math.imul(h, 2246822519);
  h ^= h >>> 13;
  return (h >>> 0) / 4294967296;
}

// Looks: v2 (default) makes the fly the subject (tighter follow camera with event push-ins, depth of field and haze
// on the far layers, a vignette centred on the fly, a contact shadow, a warmer rim, an opening cue).
// v1 = the first look (2026-11-01 clip), kept for comparison. Any single URL parameter overrides its look's value.
// null = take the value from the level file's "camera" block.
// The coin moment (v2, 2026-11-02 "tongue" pass): at each coin touch the camera eases into a close-up on the head,
// time slows further, the proboscis extends to the coin from the smoothed MN9 rate and laps it, the coin dissolves
// into sparkles, the proboscis retracts as MN9 stops and the camera eases back out. v1 keeps the old coin pop and the
// old tongue rule. Keys below are the URL parameters (see index.html).
const MOMENT_OFF = { closeup: 0, slowmo: 0, tongue: 'v1', coineat: 0, coinlabels: 0, mn9hl: 0, touchring: 0,
  tonguetint: 0, tongueskin: 0, closedof: 1, closeshadow: 1 };
const MOMENT_ON = { closeup: 1, slowmo: 10, tongue: 'mn9', coineat: 1, coinlabels: 1, mn9hl: 1, touchring: 1,
  tonguetint: 0.55, tongueskin: 1, closedof: 3, closeshadow: 2.8 };
export const LOOKS = {
  v1: { blocks: null, flyx: null, ground: null, camtau: 0.12, push: 0, pushjump: 0, pushcoin: 0,
        dof: 0, dofnear: 3, dofscale: 40, doffg: 0.5, haze: 0, vig: 0, cshadow: 0, rim: 0.55, rimtop: 0,
        glow: 0, outline: 0, cue: 0, insetpos: 'tr', enemyface: 'rec', enemyturn: 0, ...MOMENT_OFF },
  // v2 since the run-1 pass (2026-11-02): blocks 'auto' (the block row is never cut by the top edge: fully shown, or
  // fully above the frame), push-ins 8% (CHECK_focus T1), doffg/cshadow 'auto' (follow the pitch)
  v2: { blocks: 'auto', flyx: 0.37, ground: null, camtau: 0.15, push: 1, pushjump: 0.08, pushcoin: 0.08,
        dof: 10, dofnear: 1.5, dofscale: 18, doffg: 'auto', haze: 1, vig: 0.14, cshadow: 'auto', rim: 0.7, rimtop: 0.5,
        glow: 0, outline: 0, cue: 'auto', insetpos: 'br', enemyface: 'screen', enemyturn: 15, ...MOMENT_ON },
};

export function params() {
  const q = new URLSearchParams(location.search);
  const num = (k, d) => (q.has(k) && q.get(k) !== '' && !isNaN(+q.get(k)) ? +q.get(k) : d);
  const flag = (k, d) => (q.has(k) ? q.get(k) !== '0' && q.get(k) !== 'false' : d);
  const str = (k, d) => (q.has(k) && q.get(k) !== '' ? q.get(k) : d);
  const render = flag('render', false);
  const look = LOOKS[q.get('look')] ? q.get('look') : 'v2';
  const L = LOOKS[look];
  return {
    rec: q.get('rec') || 'recording.json',
    level: q.get('level') || 'level_test.json',
    speed: num('speed', 0.25),
    render,
    fps: num('fps', 30),
    w: num('w', 0),
    h: num('h', 0),
    start: num('start', 0),
    dur: num('dur', 0),
    hud: flag('hud', true),
    // eye-view panel: auto = shown only when the recording's eye columns are the brain's input (run 1: they are not;
    // our code drives the danger cells directly); 1 = shown, titled honestly; 0 = hidden
    inset: q.has('inset') && q.get('inset') !== 'auto' ? flag('inset', false) : 'auto',
    label: flag('label', true),          // hides the provenance labels of a real run; a synthetic recording keeps its chip
    callouts: flag('callouts', true),
    // camera pitch (deg, down): default = the level's pitch_deg, except a real recording whose fly or enemies leave the
    // walking line by more than 5 mm (run 1: up to 30 mm and 71 mm) -> 0, a strict side view (the level's own note)
    pitch: q.has('pitch') && q.get('pitch') !== 'auto' ? num('pitch', 0) : null,
    blocks: q.has('blocks') && q.get('blocks') !== 'auto' ? num('blocks', 14) : L.blocks,
    shadow: num('shadow', 2048),
    msaa: flag('msaa', true),
    fly: q.get('fly') || 'nmf',
    // fix round 1 (2026-11-04): the fly's look. flymesh v2 = the remeshed body (tools/fly_remesh.py: smooth, no shards),
    // flycol v2 = real Drosophila colours (tan body, dark tergite bands, pale belly); v1 = the body as before
    flymesh: str('flymesh', 'v2'),
    flycol: str('flycol', 'v2'),
    sync: flag('sync', render),   // render mode: finish the GPU work inside renderFrame (faster, exact capture)
    shadowType: q.get('shadowtype') || 'pcfsoft',
    debug: flag('debug', false),
    // look (v2 values unless ?look=v1)
    look,
    flyx: q.has('flyx') ? num('flyx', 0.37) : L.flyx,
    ground: q.has('ground') ? num('ground', 0.2) : L.ground,
    camtau: num('camtau', L.camtau),
    push: num('push', L.push),
    pushjump: num('pushjump', L.pushjump),
    pushcoin: num('pushcoin', L.pushcoin),
    dof: num('dof', L.dof),
    dofnear: num('dofnear', L.dofnear),
    dofscale: num('dofscale', L.dofscale),
    doffg: num('doffg', L.doffg),                // auto: 0.5, or 0.15 at pitch 0 (the ground's front edge is the ground line)
    focus: str('focus', 'fly'),                  // depth-of-field focus plane: fly = the fly's depth (smoothed), line = the
                                                 // level's walking line (before 2026-11-02 run-1 pass)
    haze: num('haze', L.haze),
    vig: num('vig', L.vig),
    cshadow: num('cshadow', L.cshadow),          // auto: 0.4, or 0 at pitch 0 (the shadow plane is edge-on)
    rim: num('rim', L.rim),
    rimtop: num('rimtop', L.rimtop),
    glow: num('glow', L.glow),
    outline: num('outline', L.outline),
    cue: q.has('cue') ? (q.get('cue') === 'auto' ? 'auto' : flag('cue', false)) : L.cue,
    insetpos: str('insetpos', L.insetpos),
    enemyface: str('enemyface', L.enemyface),
    enemyturn: num('enemyturn', L.enemyturn),
    // coin moment (v2 defaults; look=v1 turns it off)
    closeup: num('closeup', L.closeup),         // 1: close-up on the head at each coin touch (0: the old 12% push-in)
    closecoins: str('closecoins', 'auto'),       // which coin touches get the close-up: all | none | a list of coin ids (c1,c3);
                                                 // auto (run-3 pass) = all, except level run 3's arm F (none: it walks
                                                 // straight through its coins)
    closehead: num('closehead', 0.27),           // the head's height as a fraction of the frame height in the close-up
    closex: num('closex', 0.36),                 // head centre in the close-up, from the left (fraction of the width)
    closey: num('closey', 0.50),                 // ... and from the top (fraction of the height)
    closein: num('closein', 0.09),               // ease into the close-up (sim s, from the touch)
    closeout: num('closeout', 0.22),             // ease back out (sim s, from just after the last MN9 spike)
    slowmo: num('slowmo', L.slowmo),             // slow-motion factor in the close-up (10 = 10x slow); 0 = off
    slowin: num('slowin', -0.025),               // slow motion starts ramping this long before the touch (s, sim; it was
                                                 // -0.005, which squeezed the start of the zoom: CHECK_tongue T7)
    tongue: str('tongue', L.tongue),             // mn9: proboscis reaches the coin, extension = smoothed MN9 rate; v1: old rule; 0: off
    mn9tau: num('mn9tau', 0.04),                 // MN9 rate smoothing (alpha kernel time constant, s; muscle-like lag)
    mn9sat: num('mn9sat', 55),                   // MN9 rate (Hz) at which the proboscis is fully out
    reach: num('reach', 0.96),                   // contact reach as a fraction of the proboscis' full length (straighter
                                                 // when higher; 0.93 before 2026-11-02 04:00)
    laps: num('laps', 6),                        // lapping rate (Hz, sim time) while the tip is on the coin; 0 = none
    lapamp: num('lapamp', 0.12),                 // lap stroke (mm) off the rim and back (0.05 before the run-1 pass)
    lapknee: num('lapknee', 40),                 // the knee never opens past this (deg): a lift that would is taken
                                                 // from the rostrum pitch instead (CHECK_tongue T1)
    labroll: num('labroll', 25),                 // labellar pads rolled about the proboscis axis (deg) so the side view
                                                 // shows both (0 = anatomical left/right, one hidden behind the other)
    labopen: num('labopen', 10),                 // how far the pads splay apart on the coin (deg); 0 = they stay closed
    labasym: num('labasym', 0),                  // the coin-side pad splays by only (1 - labasym) of that (0 = both alike)
    labpress: num('labpress', 1),                // the pads flatten and spread on the coin with each lap: up to 30%
                                                 // shorter and 25% wider at 1 (16% / 14% before the run-1 pass); 0 = off
    labhair: num('labhair', 0),                  // 1: short dark taste bristles on the pads
    tonguelook: str('tonguelook', 'v5'),         // v5 (run-2 pass T2): the rostrum in the head's tan (matte membrane),
                                                 // a broad two-lobed matte tan / amber labellum with dark grooves that
                                                 // splays on each press; v4 (fix pass F4): slim rostrum, gently bent tapering haustellum,
                                                 // colours blended at the knee, one flattened oval labellum (two lobes
                                                 // merged, faint grooves) that spreads flat on each press; v3: the run-1
                                                 // pass (two pink pads, round knee); v2: the tongue pass
    coineat: num('coineat', L.coineat),          // 1: the coin stops, dissolves into sparkles where the tongue laps it
    eatarea: num('eatarea', 1),                  // 1: the coin's visible area falls evenly to the last bite at the end
                                                 // of the touch; 0: the first version (gone well before the end)
    eatedge: num('eatedge', 1),                  // 1: one clean crumbling front, no holes inside it (the dissolve field
                                                 // only falls with the distance from the tongue); 0: the old noisy field
    suck: num('suck', 0.9),                      // share of the edge sparkles that stream across the coin into the
                                                 // labellum (0.62 before); the rest drift up
    bites: num('bites', 0.25),                   // share of the sparkles taken in a burst at the contact on each press
                                                 // of the labellum (0 = none; the tongue pass licked 30% off evenly)
    sparkles: num('sparkles', 180),              // sparkle particles per coin
    coinlock: num('coinlock', 1),                // 1: a licked coin stays with the head while the tongue is on it (the
                                                 // fly keeps walking in a real run)
    coinz: num('coinz', 0.45),                   // a touched coin is drawn this far behind the head's midline (mm), from
                                                 // its first appearance, so both labellar pads show in front of its face
                                                 // (CHECK_tongue T2; a depth shift is invisible in the side view)
    coinback: num('coinback', 3),                // a coin touched but not licked moves this far back (mm) right after
                                                 // the touch, so the fly walks on past it, never through it
    wobble: num('wobble', 1),                    // touch reaction: the coin rocks briefly (degrees x 12; 0 = off)
    coinspawn: num('coinspawn', 1),              // 1: each coin pops in when our level code places it (coin_placed
                                                 // events); 0: the old behaviour (drawn from t = 0 at its later spot)
    hitfx: num('hitfx', 1),                      // 1: at a recorded hit, a red flash on the fly, a small pop, and the
                                                 // enemy pops and vanishes (the fly's body is never moved)
    pushhit: num('pushhit', 0.06),               // push-in (zoom) around each recorded hit
    pulljump: num('pulljump', 0.28),             // real runs: the camera pulls out (zoom 1 / 1.28) around each jump
                                                 // instead of pushing in, so the leap (about 20-25 mm back) and the
                                                 // enemy crossing the spot the fly left both stay in view; 0 = push-in
    blockrow: str('blockrow', 'auto'),           // floating block row (fix pass F10): frame = drawn where it fits the
                                                 // normal framing (lowered and set back in depth; never cut by a push-in
                                                 // or a pull-out); auto = frame when the eye is NOT the brain's input,
                                                 // else drawn where the level puts it (never moved); 1 = the level's
                                                 // place; 0 = not drawn; hide = the run-1 pass rule (not drawn when the
                                                 // auto framing keeps it above the frame and the camera pulls out)
    rowy: num('rowy', 10),                       // blockrow=frame: mm behind the walking line (behind a jumping fly and
                                                 // an enemy coming from the camera side)
    rowmargin: num('rowmargin', 0.6),            // blockrow=frame: mm between the row's top and the frame top at the
                                                 // tightest push-in
    // fix pass (2026-11-02, game/RUN1_FIX_NOTES.txt)
    coinride: str('coinride', 'auto'),           // run-3 pass: auto = fixed for level run 3 (a coin stays where our level
                                                 // code put it: the sensor volume never moves), head otherwise.
                                                 // F1: head = a licked coin rides with the head centre's translation (it
                                                 // holds still in the locked close-up; the pads aim at its touch-time
                                                 // contact point, the bite notch); pose = the run-1 pass (the head's full
                                                 // pose: its walking wobble swung the coin ~100 px in each hold)
    closelock: str('closelock', 'eye'),          // F1: the close-up locks on the centre of the eye facing the camera
                                                 // (eye) or on the head's centre (head; the head rocks while walking, so
                                                 // the eye, 0.31 mm off that centre, still moved 44-47 px per hold)
    closetau: num('closetau', 0),                // F1: zero-phase smoothing (sim s) of the head track the close-up
                                                 // camera locks on; 0 = locked (the gait's 24 Hz bob would survive any
                                                 // 30-50 ms smoothing almost whole)
    jumpcam: str('jumpcam', 'causal'),           // F9: causal = nothing about a leap moves the camera before its GF spike
                                                 // (real runs with jumps); zerophase = the run-1 pass follow
    pullfit: num('pullfit', 1),                  // F9: raise a jump's pull-out (from pulljump, up to pullmax) just enough
                                                 // that the fly's leap and the incoming enemy both stay in frame
    pullmax: num('pullmax', 0.6),
    jumpmargin: num('jumpmargin', 0.025),        // F9: frame-width share kept free at the left (fly) and right (enemy)
    catchup: num('catchup', 0.5),                // F9: sim s the camera takes to catch up with the fly after the enemy pops
    leapsettle: num('leapsettle', 0.35),         // F9: sim s after a jump start at which the leap counts as settled
    dodgepop: num('dodgepop', 1),                // F2: a dodged enemy pops (shrink + small tinted puff) once its dodge is
                                                 // counted, so it never walks back across the fly; 0 = walks on as recorded
    poplen: num('poplen', 0.3),                  // F2/F8: length of the pops and puffs, video s at the base speed
    labmax: num('labmax', 4),                    // F6: label rows on screen at once, run tag included
    scrline: num('scrline', 4),                  // F6: video s the scrambled-wiring line shows at the start
    enemylabels: str('enemylabels', 'frame'),    // F7: frame = an enemy's labels start when it enters the frame;
                                                 // trigger = at its off-screen trigger (the run-1 pass)
    eatfrom: str('eatfrom', 'contact'),          // F3: contact = bite notches at the pads, the front moves away from the
                                                 // tongue and the coin is drawn into the pads; far = the run-1 pass
    intro: num('intro', 0),                      // establishing shot: 1 = wide on the whole level, then ease in
    introhold: num('introhold', 2.6),            // video s held wide (the run waits at its start)
    introease: num('introease', 1.6),            // video s of the ease into the normal framing (the run starts; 2.6 in
                                                 // the fix pass, T3: slow)
    introring: num('introring', 1),              // ring marker and "the fly" on the fly during the intro
    score: str('score', 'auto'),                 // score panel (coins licked, enemies dodged, hits): auto = real runs
    wiring: str('wiring', 'auto'),               // run tag: auto (from the recording), real, scrambled
    speedpos: str('speedpos', 'auto'),           // speed chip: tr (top right, under the score), bc (bottom centre);
                                                 // auto = tr when the score panel shows (keeps the bottom free)
    touchring: num('touchring', L.touchring),    // 1: a thin ring flash where the fly touches the coin
    coinlabels: num('coinlabels', L.coinlabels), // 1: the touch and tongue labels
    mn9hl: num('mn9hl', L.mn9hl),                // 1: highlight the MN9 row of the raster during the moment
    closeinset: num('closeinset', 0),            // eye-view panel opacity in the close-up (0 hides it)
    closedof: num('closedof', L.closedof),       // depth-of-field multiplier in the close-up (macro look); 1 = off
    closenear: num('closenear', 0.45),           // sharp half-width around the walking plane in the close-up (mm)
    closescale: num('closescale', 3.5),          // blur distance scale in the close-up (mm)
    closeshadow: num('closeshadow', L.closeshadow), // shadow map tightens with the zoom up to this factor; 1 = off
    tonguetint: num('tonguetint', L.tonguetint), // 0..1 paler labellum/rostrum (as in real flies); 0 = body colour
    tongueskin: num('tongueskin', L.tongueskin), // 1: the unfolding proboscis inflates into a smooth skin (ours) on its joints
    // ---- run-2 pass (2026-11-02, game/RUN2_BUILD_NOTES.txt; README.txt "RUN 2 PASS") --------------------------------
    // T1 coin close-up framing
    coinfit: num('coinfit', 1),                  // 1: each close-up is fitted so the coin's top stays coinmargin px inside
                                                 // the frame top (the eye lock is kept; first the eye moves down, up to
                                                 // closeymax, then the zoom eases); 0 = the fix pass (closey, closehead)
    coinmargin: num('coinmargin', 30),           // px at 1080p between the coin's top and the frame top in the hold
    closeymax: num('closeymax', 0.585),          // lowest place of the locked eye (fraction of the height from the top)
    // T3 / B7 establishing shot
    intropush: str('intropush', 'centre'),       // the hold's slow push-in: centre = about the frame centre (the castle
                                                 // stays in frame); fly = toward the fly (the fix pass)
    introwide: num('introwide', 4),              // mm added to the right of the wide shot (fix pass: 0)
    intropushamt: num('intropushamt', 0.035),    // the hold's push-in (share of the width)
    introrun: num('introrun', 0),                // 1: the run plays at the base speed through the hold and the ease (run 2:
                                                 // the fly stands until its walking neuron fires anyway); 0 = it waits at
                                                 // its start and the speed ramps up in the ease (run 1)
    // T4-T6 labels and camera
    hitlabel: num('hitlabel', 1),                // T4: "Hit flash and enemy pop: our animation." at each hit (slot 5)
    dangerend: str('dangerend', 'pop'),          // T6: pop = the danger label ends when its enemy has popped; land = it ends
                                                 // 0.35 s of sim time after the landing or the hit (the fix pass)
    rowclear: str('rowclear', 'labels'),         // T6 (blockrow=frame): labels = the block row's top sits rowgap px under
                                                 // the label stack (4 rows) at the tightest push-in; top = the fix pass
    rowgap: num('rowgap', 14),
    pullstart: str('pullstart', 'entry'),        // T5: entry = a pull-out starts when its enemy enters the frame (or at
                                                 // the escape spike if that is earlier), the same rule for every enemy
                                                 // in a real or scrambled run, never keyed to a future spike; spike = it
                                                 // starts at the spike; pre = the fix pass (0.30 s before the spike, jumps
                                                 // of a real run only)
    pullin: num('pullin', 0.3),                  // T5: sim s the entry pull-out takes to ease out
    causal: num('causal', 1),                    // 1: every camera move and effect starts at or after its event (the coin
                                                 // close-up and its slow motion at the touch, push-ins at the hit or the
                                                 // touch, the pads opening from the tongue's own extension); 0 = the fix
                                                 // pass offsets (10-180 ms before the event)
    // B1 sky stripes (sky_drift), B2 walking chip (walk_command), B3-B5 run-2 raster, eye view and labels
    sky: str('sky', 'auto'),                     // auto = drawn when the recording has sky_drift; 1 = always (still); 0 = off
    skyperiod: num('skyperiod', 240),            // screen period of one dark + one light stripe (px at 1080p): 30 deg of
                                                 // the stimulus; the shift is sky_deg / 30 x this, front to back = right to
                                                 // left on screen (the fly faces right)
    skyband: num('skyband', 0.42),               // band height above the ground line (share of the frame height)
    skydark: num('skydark', 0.78),               // opacity of the dark stripes
    skychip: num('skychip', 1),                  // "Sky stripes moving: our input" while the stripes move
    walkchip: str('walkchip', 'auto'),           // auto = when the recording has walk_command; 1 / 0
    walkconfirm: num('walkconfirm', 0.03),       // sim s a new command must hold before the chip shows it (stand 2x)
    walkhold: num('walkhold', 0.12),             // sim s the chip keeps a state at least (readable at 4x)
    raster: str('raster', 'auto'),               // auto = run-2 rows when the recording has DNg100; run1 | run2
    labelset: str('labelset', 'auto'),           // auto = run-2 labels (report section 6) when the recording has
                                                 // walk_command; run1 | run2
    earlyjumps: str('earlyjumps', 'auto'),       // enemies whose jump the report classes as early (auto: REPORT.md section
                                                 // 5 by seed, e.g. 88201 e1); a list (e1,e2) or none
    nmecallout: num('nmecallout', 1),            // the raster callout at an escape-neuron spike with no enemy
    unplaced: str('unplaced', 'hide'),           // a recorded run's coins that our level code never placed: hide | show
    // B8 split screen (one half of it; tools/render_job.py stacks two pages)
    compact: num('compact', 0),                  // 1: compact HUD (run tag, chips, a small raster; no eye view, no slots)
    uiscale: num('uiscale', 0),                  // root font scale (0 = height / 1080)
    timechip: num('timechip', 1),                // 0 hides the speed / time chip (the split's lower half)
    tagline: str('tagline', 'auto'),             // auto | short (compact: "Real wiring" / "Scrambled wiring: every
                                                 // connection rewired at random")
    // ---- fix1 pass (2026-11-02, game/RUN2_FIX_NOTES.txt; README.txt "RUN 2 PASS" / "FIX1") -------------------------
    rowjumpgap: num('rowjumpgap', 1),            // look M1: 1 = the "?" / brick blocks whose screen box meets a recorded
                                                 // leap (the fly's body box + rowjumppad, from its escape spike to the
                                                 // landing) are left out, decided once per run (static scenery); 0 = the
                                                 // whole row (the run-2 pass)
    rowjumppad: num('rowjumppad', 0.6),          // mm added around the fly's body box for that test (wings, legs)
    gfrepeat: str('gfrepeat', 'line'),           // look M2: line = an escape-neuron spike that starts no jump (not a jump's
                                                 // spike, not in its leap, not a no-enemy spike) gets no pill over the fly
                                                 // but a line above the raster; pill = the run-2 pass
    coincode: str('coincode', 'free'),           // labels M3 (run 2): free = the first coin's level-code line takes slot 4
                                                 // or 5, whichever lets it show longest without delaying any line there
                                                 // (dropped under 1.2 s); s5 = the run-2 pass (slot 5; it could push the
                                                 // tongue line back)
    popname: str('popname', 'auto'),             // labels M4 (run 2): auto = an enemy pop whose own line cannot start
                                                 // within 2 frames of the pop is named by its jump label instead (run 1's
                                                 // jumpPop form) and the late line is dropped; jump = always that form;
                                                 // line = the run-2 pass (the pop line, late if need be)
    walkclock: str('walkclock', 'video'),        // labels M5: video = the walking chip's walkconfirm / walkhold count in
                                                 // video time (walkconfirm / speed ...: the same at the base speed, 2.5x
                                                 // quicker in sim time in a 10x close-up); sim = the run-2 pass
    compactlabels: num('compactlabels', 1),      // labels M1 (compact=1): 1 = label rows under the chips (top: two rows,
                                                 // bottom: one) with the line of the moment, the full raster row texts and
                                                 // the full scrambled line in the tag; 0 = the run-2 pass (no label rows)
    introtag: num('introtag', 1),                // labels M2 (intro=1, introrun=1): 1 = the run tag and the walking chip
                                                 // at full opacity from frame 0, the rest of the HUD faded in by
                                                 // introlabels video s; 0 = the run-2 pass (all of it in the ease)
    introlabels: num('introlabels', 2.0),        // video s by which the intro's labels are in (2.0 = the first drift)
    // ---- run-3 pass (2026-11-02, game/RUN3_BUILD_NOTES.txt; README.txt "RUN 3 PASS") -----------------------------------
    // Level run 3: no danger-cell shortcut, honest coins (only its mouthparts or a foot switch on its sugar-sensing cells,
    // only while touching; a coin runs out after half a second of such input). 'auto' = the run-3 behaviour for a run-3
    // recording (its frames carry "contact"), the old one otherwise (js/run3.js resolveRun3), so runs 1 and 2 draw as before.
    run3: str('run3', 'auto'),                   // auto | 1 (run-3 behaviour) | 0 (never: the run-2 page)
    coinmoment: str('coinmoment', 'auto'),       // states (run 3): a coin moment from the frames' coin states (the first
                                                 // state-1 frame; state-1 gaps up to coingap bridged; it ends at the first
                                                 // state-2 frame, or at the last state-1 frame when the coin is never used
                                                 // up); events = runs 1-2 (coin_touch / coin_sugar_off events)
    coingap: num('coingap', 0.05),               // sim s of state-1 gap a coin moment rides over
    coinlook: str('coinlook', 'auto'),           // drain (run 3): the coin's gold drains with our sugar-input clock (gone
                                                 // when used up; a coin never used up stays where it is, partly drained,
                                                 // never eaten or collected); eat = runs 1-2 (a licked coin is eaten)
    drainlen: num('drainlen', 0.5),              // sim s of our sugar input that uses a coin up (our rule)
    tongueaim: str('tongueaim', 'auto'),         // down (run 3): the proboscis extends down and forward from the head (its
                                                 // mouthparts are already in the coin); it presses and laps only where that
                                                 // point lies on a coin's gold face; coin = runs 1-2 (aimed at the rim)
    holdmode: str('holdmode', 'auto'),           // activity (run 3): a close-up whose tongue never reaches the coin stays in
                                                 // slow motion while mouthpart input or tongue-neuron spikes keep coming
                                                 // (each one extends it by holdgap); fixed = runs 1-2 (to T + 0.12 s)
    holdgap: num('holdgap', 0.06),
    closequiet: num('closequiet', 0.06),         // holdmode=activity: the close-up eases out this many sim s after the last
                                                 // sugar input from its coin or tongue-neuron spike (causal; runs 1-2:
                                                 // 20 ms after the moment's last MN9 spike, a look-ahead)
    contacts: str('contacts', 'auto'),           // 1 (run 3): the touching part's callout near the fly, from the frames'
                                                 // "contact" (mouthparts > foot > antenna, one at a time); 0 = none
    cohold: num('cohold', 0.05),                 // sim s a part's callout rides over gaps in its contact (causal)
    coconfirm: num('coconfirm', 0.15),           // video s an antenna alone must touch before "Antenna: no input" shows
                                                 // (mouthparts and a foot show at once: they switch our input on)
    coincount: str('coincount', 'auto'),         // usedup (run 3): the score's coin counter counts coins used up (our
                                                 // rule); licked = runs 1-2 (the MN9-driven tongue reached it)
    spikeclip: str('spikeclip', 'auto'),         // 1 (run 3): spike_times after the recording's last frame are dropped
    grazems: num('grazems', 50),                 // mouthpart input under this many ms (with tongue-neuron spikes) = a graze
    closefit: str('closefit', 'auto'),           // whole (run 3): each close-up is framed to hold the whole coin (its top
                                                 // cointop px under the frame top, the ground under it groundmargin px
                                                 // above the frame bottom, so a touching foot and the drain both show),
                                                 // the eye lock kept; top = runs 1-2 (coinfit: the coin's top only)
    cointop: num('cointop', 190),                // px at 1080p: closefit=whole, the coin's top under the frame top (clear
                                                 // of the 4-row label stack)
    groundmargin: num('groundmargin', 70),       // px at 1080p: closefit=whole, the ground line above the frame bottom
    fitslack: num('fitslack', 0.25),             // mm: closefit=whole is fitted from the lock point at the touch only (causal),
                                                 // with this much room for the head's bob and drift in the close-up
    coinpass: num('coinpass', 3),                // run 3 (coinride=fixed): every coin is drawn this far (mm) behind the
                                                 // head's midline, so the fly is in front of it while its head or feet are
                                                 // in the coin's sensor volume (depth only decides what is in front)
    coinkeep: num('coinkeep', 1),                // run 3: the coin of a close-up stays sharp (a depth-of-field keep
                                                 // sphere: it sits coinpass mm behind the focus plane); 0 = blurred by depth
    // ---- run-3 fix pass (2026-11-02, game/RUN3_FIX_NOTES.txt; README.txt "RUN 3 PASS", fix pass) ------------------------
    // 'auto' = the fix for a run-3 recording (js/run3.js resolveRun3); the run-3 pass's behaviour is the second value
    coinglass: str('coinglass', 'auto'),         // look M1 (coinlook=drain): frost (run 3) = the drained part of a coin is
                                                 // opaque pale frost (nothing behind it shows through, so the depth of
                                                 // field never draws the scenery behind it sharp) and a used-up coin
                                                 // shrinks away, opaque, over the same 0.15 s of sim time; see = the run-3
                                                 // pass (see-through glass at alpha 0.5, a used-up coin fades by alpha)
    frostcol: str('frostcol', '#cddaee'),        // coinglass=frost: colour of the drained part (cool pale; look bench A)
    frostrough: num('frostrough', 0.62),         // ... its roughness (matte, so it reads as frosted, not as a silver coin)
    frostglow: num('frostglow', 0.15),           // ... share of the coin's warm glow (emissive) kept in the drained part
    coinlineend: str('coinlineend', 'auto'),     // labels M1: input (run 3) = a coin's sugar line ("Mouthparts in the coin:
                                                 // ..." / "A foot touches first: ...") ends when the input it names has
                                                 // been off for coingap s of sim time (the moment's bridging gap), at the
                                                 // latest on the coin's used-up frame, with the 0.15 s cut fade (shown
                                                 // whatever its length: causal);
                                                 // arm F drops both lines (the callout names the part while its input is
                                                 // on, the coin's result line carries the coin), as the split screen does;
                                                 // moment = the run-3 pass (to the restart or the close-out, at least 2 s)
    coclock: str('coclock', 'auto'),             // labels M2: video (run 3) = the callout's cohold counts in video time,
                                                 // cohold / speed video s (0.2 s: 0.05 s of sim at 4x, 0.02 s at 10x), as
                                                 // walkclock=video does for the chip; sim = the run-3 pass (sim time)
    coantenna: str('coantenna', 'auto'),         // labels M2 follow-up: first (run 3) = "Antenna: no input" only while no
                                                 // mouthpart or foot input has come from that coin yet (an antenna touching
                                                 // first), so a 10x foot gap ends the callout instead of flashing the
                                                 // antenna for 5 frames; any = the run-3 pass
    scrhits: str('scrhits', 'auto'),             // labels M3 (the scrambled arm-F clip, 89301): all (run 3) = "Its escape
                                                 // neuron never fired; all 48 enemies hit it."; every = the run-3 pass
                                                 // ("...; every enemy hit it (48 of 48).", the task's binding line)
    // ---- run-2 fix2 pass (2026-11-03, game/RUN2_FIX2_NOTES.txt; README.txt "RUN 2 PASS" / "Fix2 pass") ----------------
    // ---- GR pass (2026-11-04, game/level_gr only: the new close game renders) ----------------------------------------
    gr: str('gr', ''),                           // take spec (e.g. takes/gr1_hook.json): time map, keyframed camera,
                                                 // set dressing, brain glow; mode 'studio' = the dark studio (GR-3)
    clean: flag('clean', false),                 // 1 = the HUD fully off (labels, chips, score, raster, eye view, callouts)
    ss: num('ss', 1),                            // render mode: supersampling factor (the canvas is drawn at ss x and shown at 1x)
    exposure: num('exposure', 1.0),              // tone-mapping exposure
    pcss: num('pcss', 0),                        // > 0: soft contact-hardening sun shadows, the sun's apparent radius in degrees
    grshadowmax: num('grshadowmax', 4),          // GR camera: most the shadow frustum shrinks with the zoom (finer texels)
    walkback: num('walkback', 0),                // look S5: sim s a backward command (-1) must hold before the walking chip
                                                 // shows "Brief backward command" (at least walkconfirm), counted in the
                                                 // walkclock as walkconfirm is (walkback / speed video s with
                                                 // walkclock=video); 0.2 = the run-2 counts' bout rule (a run of the same
                                                 // command lasting >= 200 ms): shorter backward flickers (88001: 10-90 ms)
                                                 // never flash and the chip keeps its state; 0 = the fix1 pass (a backward
                                                 // command shows after walkconfirm, as any other)
  };
}

// Smooth 0..1 ramps (deterministic helpers for camera moves and overlays).
export function smoother(x) {
  const t = clamp(x, 0, 1);
  return t * t * t * (t * (t * 6 - 15) + 10);
}

export async function fetchJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`fetch ${url}: HTTP ${r.status}`);
  return r.json();
}
