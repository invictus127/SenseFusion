// Runs the browser copy of the diagnosis on JSON read from stdin: [{status,facts,tele}] -> results. Used by test_diagnosis.py
const S = require('../frontend/diagnosis.js');
let d = ''; process.stdin.on('data', c => d += c).on('end', () => {
  const inp = JSON.parse(d);
  console.log(JSON.stringify({tables: {LABEL: S.LABEL, SCOPE: S.SCOPE, ACTIONS: S.ACTIONS, CATS: S.CATS},
    diag: inp.diag.map(c => S.diagnose(c.status, c.facts, c.tele)), scn: inp.scn.map(([cat, t, cov]) => S.step(cat, t, cov))}));
});
