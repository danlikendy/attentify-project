import {readFileSync} from 'node:fs';
import {runInNewContext} from 'node:vm';
import {strict as assert} from 'node:assert';

const html = readFileSync(new URL('../docs/index.html',import.meta.url),'utf8');
const source = html.split('<script>')[1].split('const form =')[0];
const attention = runInNewContext(source+'\nattention');
const cases = JSON.parse(readFileSync(0,'utf8'));
assert.ok(cases.length);
for (const {dots,values,d,mask,expected} of cases) {
  const {weights,result} = attention(dots,values,d,mask);
  const actual = [...weights,result];
  assert.equal(actual.length,expected.length);
  actual.forEach((v,i)=>assert.ok(Math.abs(v-expected[i]) < 1e-10));
}
console.log(cases.length+' comparisons passed');
