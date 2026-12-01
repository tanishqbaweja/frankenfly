// P4: every scoreboard number in web/data/setups.json equals an independent recomputation from the per-fly records
// in engine/runs/*/summary.json.gz (the JavaScript twin of tools/export_data.py's recomputation).
import test from 'node:test';
import assert from 'node:assert/strict';
import { recomputeAll, loadSetups } from '../tools/validate_data.mjs';

test('P4: setups.json matches the per-fly records for all 8 runs', async () => {
  const setups = await loadSetups();
  const recomputed = await recomputeAll();
  let n = 0;
  for (const s of setups.setups) {
    for (const row of s.rows) {
      for (const brain of ['real', 'scrambled']) {
        const want = recomputed[s.id][brain][row.key];
        const got = row[brain];
        if (want === undefined) continue;
        assert.deepEqual(got, want, `${s.id} ${brain} ${row.key}`);
        n++;
      }
    }
  }
  assert.ok(n >= 40, `checked ${n} numbers`);
});
