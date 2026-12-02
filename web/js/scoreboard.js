// The scoreboard: the selected setup's results over all 16 + 16 flies (k/n), real wiring against scrambled.
import { formatKN, shareKN, ownerChip, escapeHTML } from './format.js';

function cell(v, why, cls, name) {
  const kn = formatKN(v);
  if (!kn) {
    return `<div class="v ${cls}"><small>${name}</small><span class="na">${escapeHTML(why || 'not measured')}</span></div>`;
  }
  return `<div class="v ${cls}"><small>${name}</small><b>${kn}</b><div class="meter"><i style="width:${(shareKN(v) * 100).toFixed(1)}%"></i></div></div>`;
}

/** One sentence per setup, built from its rows (so it can never disagree with them). `brain`: the replay that played;
 * the end card of a scrambled replay speaks of the scrambled brain (it used to quote the real wiring's numbers). */
export function verdict(setup, brain = 'real') {
  const r = Object.fromEntries(setup.rows.map((x) => [x.key, x]));
  const k = (row, side = 'real') => formatKN(row && row[side]);
  if (brain === 'scrambled') {
    if (setup.walk === 'cut') {
      return `A scrambled brain, with WALK cut: its walking neurons never started it walking (<em>${k(r.walk_started, 'scrambled')}</em>), so it never reached a coin or an enemy. The real wiring started walking in ${k(r.walk_started)} flies.`;
    }
    const esc = setup.senses === 'plugged' ? 'fired before contact' : 'warned it in time';
    return `A scrambled brain, walked to the flagpole by our program (<em>${k(r.flag, 'scrambled')}</em>): its escape neuron ${esc} for <em>${k(r.escape, 'scrambled')}</em> enemies and its tongue neuron fired at <em>${k(r.tongue, 'scrambled')}</em> coins. The real wiring: ${k(r.escape)} and ${k(r.tongue)}.`;
  }
  if (setup.walk === 'plugged' && setup.senses === 'plugged') {
    return `With every wire plugged it looks like a player: its escape neuron fired before contact for <em>${k(r.escape)}</em> enemies and its tongue neuron at <em>${k(r.tongue)}</em> coins. The scrambled brain: ${k(r.escape, 'scrambled')} and ${k(r.tongue, 'scrambled')}.`;
  }
  if (setup.walk === 'cut' && setup.senses === 'plugged') {
    return `Cut WALK and its own walking neurons take over: it started walking in <em>${k(r.walk_started)}</em> flies and stopped at <em>${k(r.coin_stop)}</em> coins. The scrambled brain never took a step (${k(r.walk_started, 'scrambled')}).`;
  }
  if (setup.walk === 'plugged' && setup.senses === 'cut') {
    // the replay's coin counter (run 3) counts coins used up, and our walking program carries this fly straight through
    // its coins before any is: say so, or "0 coins used up" reads as if the tongue neuron never fired (it did, 34 times)
    return `Cut SENSES and the escape neuron no longer warns it in time: <em>${k(r.escape)}</em> enemies. Its tongue neuron still fired at <em>${k(r.tongue)}</em> coins its mouthparts reached. (The replay's coin counter counts only coins used up: our walking program carries it straight through them before the half second of sugar input our rule gives each one runs out.)`;
  }
  return `Every wire cut: it still started walking (<em>${k(r.walk_started)}</em>), stopped at its coins (<em>${k(r.coin_stop)}</em>) and fired its tongue neuron (<em>${k(r.tongue)}</em>), but its escape neuron warned it in time for only <em>${k(r.escape)}</em> enemies.`;
}

export function renderScoreboard(root, setup, { flashKeys = [] } = {}) {
  const grid = root.querySelector('#scoreGrid');
  grid.innerHTML = setup.rows.map((row) => `
    <div class="card${flashKeys.includes(row.key) ? ' flash' : ''}" data-key="${row.key}">
      ${ownerChip(row.owner)}
      <div class="lbl">${escapeHTML(row.label)}</div>
      <div class="vals">
        ${cell(row.real, row.why_real, 'real', 'real wiring')}
        ${cell(row.scrambled, row.why_scrambled, 'scr', 'scrambled')}
      </div>
      <p class="note">${escapeHTML(row.note)}</p>
    </div>`).join('');
  root.querySelector('#verdict').innerHTML = verdict(setup);
  root.querySelector('#scoreSub').textContent = `WALK ${setup.walk} · SENSES ${setup.senses} · 16 flies per brain`;
  root.querySelector('#scoreSource').textContent = `Source: ${setup.source}, recomputed from the per-fly records.`;
}

/** Keys whose values differ between two setups (to flash what changed). */
export function changedKeys(a, b) {
  if (!a || !b) return [];
  const m = Object.fromEntries(a.rows.map((x) => [x.key, x]));
  return b.rows.filter((x) => {
    const y = m[x.key];
    return !y || formatKN(y.real) !== formatKN(x.real) || formatKN(y.scrambled) !== formatKN(x.scrambled);
  }).map((x) => x.key);
}
