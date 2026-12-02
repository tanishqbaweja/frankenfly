// Parse every module (node --check): the browser's, the tools' and the tests'. A syntax error can never reach the live site: the tests import only
// some modules, and a broken module worker fails silently in the page. Run: node tools/check_syntax.mjs
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const files = [];
const walk = (dir) => {
  for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
    const p = path.join(dir, e.name);
    if (e.isDirectory()) walk(p);
    else if (/\.(m?js)$/.test(e.name)) files.push(p);
  }
};
walk(path.join(ROOT, 'web', 'js'));
walk(path.join(ROOT, 'web', 'arena', 'js'));
walk(path.join(ROOT, 'tools'));                    // the checks and passes themselves
walk(path.join(ROOT, 'tests'));
let bad = 0;
for (const f of files) {
  try {
    execFileSync(process.execPath, ['--check', f], { stdio: 'pipe' });
  } catch (e) {
    bad++;
    console.error(`${path.relative(ROOT, f)}:\n${String(e.stderr || e.message).trim()}\n`);
  }
}
if (bad) { console.error(`check_syntax: ${bad} file(s) do not parse`); process.exit(1); }
console.log(`check_syntax: OK (${files.length} modules parse)`);
