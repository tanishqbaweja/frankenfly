// P11: an end card's verdict speaks of the brain that played. Every number it emphasises is one of that setup's numbers
// for that brain, and every other number is one of the setup's numbers for either brain. (A scrambled replay's card
// once quoted the real wiring's "it still started walking (16/16)" after a fly that never moved.)
import test from 'node:test';
import assert from 'node:assert/strict';
import { verdict } from '../web/js/scoreboard.js';
import { loadSetups } from '../tools/validate_data.mjs';

const kn = (v) => (v ? `${v.k}/${v.n}` : null);

test('P11: a verdict quotes the brain that played, and only numbers of its setup', async () => {
  const setups = await loadSetups();
  let checked = 0;
  for (const s of setups.setups) {
    for (const brain of ['real', 'scrambled']) {
      const other = brain === 'real' ? 'scrambled' : 'real';
      const own = new Set(s.rows.map((r) => kn(r[brain])).filter(Boolean));
      const any = new Set([...own, ...s.rows.map((r) => kn(r[other])).filter(Boolean)]);
      const html = verdict(s, brain);
      const em = [...html.matchAll(/<em>(\d+\/\d+)<\/em>/g)].map((m) => m[1]);
      const all = [...html.replace(/<[^>]+>/g, '').matchAll(/\b\d+\/\d+\b/g)].map((m) => m[0]);
      const tag = `${s.walk}/${s.senses}, ${brain}`;
      assert.ok(em.length > 0, `${tag}: emphasises no number`);
      for (const n of em) assert.ok(own.has(n), `${tag}: ${n} is not a ${brain}-wiring number of this setup`);
      for (const n of all) assert.ok(any.has(n), `${tag}: ${n} is not a number of this setup`);
      if (brain === 'scrambled') assert.match(html, /scrambled brain/i, `${tag}: does not say it is the scrambled brain`);
      checked++;
    }
  }
  assert.equal(checked, 8);
});
