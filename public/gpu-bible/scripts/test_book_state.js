// Run with node scripts/test_book_state.js; no browser dependencies.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const root = path.resolve(__dirname, '..');
const stored = {};
const handlers = {};
const option = { getAttribute: () => 'true', addEventListener: (_, fn) => { option.click = fn; }, classList: { remove() {}, add() {} } };
const box = { querySelectorAll: () => [option], querySelector: () => null };
const context = {
  window: {}, location: { pathname: '/chapters/ch01.html' },
  localStorage: { getItem: k => stored[k], setItem: (k, v) => { stored[k] = v; } },
  document: { addEventListener: (k, fn) => { handlers[k] = fn; },
    body: { getAttribute: () => 'ch01' }, querySelectorAll: () => [box], dispatchEvent() {} },
};
let src = fs.readFileSync(path.join(root, 'scripts/book.js'), 'utf8');
src = src.replace('window.GPUBible = {', 'window.GPUBible = { initQuizzes,');
vm.runInNewContext(src, context);
const g = context.window.GPUBible;
assert.equal(g.CHAPTERS.filter(c => /^ch/.test(c.id)).reduce((s,c) => s+c.hours,0),186);
for (const malformed of [[], { ch01: { total: 3 } }, { ch01: true }, { ch01: { first: [] } }]) {
  stored.gpu_bible_quiz_v1 = JSON.stringify(malformed);
  g.initQuizzes(); option.click(); option.click();
  assert.equal(g.getQuizScore().answered, 1);
  assert.equal(g.getQuizScore().correct, 1);
}
stored.gpu_bible_completed_v1 = '[]';
g.setCompleted(Object.assign(g.getCompleted(), {ch01:true}));
assert.equal(g.getCompleted().ch01,true);
console.log('Book state regression checks PASSED');
