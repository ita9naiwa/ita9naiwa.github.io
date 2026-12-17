GPUFigures.add({
  id: 'c11-split-kv',
  title: 'Split-KV에서 로그의 밑을 섞어 쓰면 어떤 문제가 생길까?',
  printCaption: '밑이 2인 로그 합에 exp를 적용하면 partition A의 가중치가 12.77%여야 하는데 5.88%밖에 되지 않는다. 병합 결과는 0.49894에서 0.58901로 커진다.',
  controls: [
    {label: 'B의 마지막 score', min: 0, max: 8, initial: 5},
    {label: 'LSE와 병합', options: ['ln → exp', 'log₂ → exp₂', 'log₂ → exp', '동일 가중치'], initial: 2}
  ],
  height: 308,
  render([last, mode], {rect, line, text, C}) {
    const base2 = mode === 1 || mode === 2;
    function partition(scores, values) {
      const m = Math.max(...scores);
      const w = scores.map(s => Math.exp(s - m));
      const sum = w.reduce((a, b) => a + b);
      const lse = m + Math.log(sum);
      const out = w.reduce((acc, wi, i) => acc + wi * values[i], 0) / sum;
      return {out, lse: base2 ? lse / Math.LN2 : lse, mass: Math.exp(lse)};
    }
    const a = partition([1, 3], [2, -1]), b = partition([2, last], [4, 0.5]);
    const exact = a.mass / (a.mass + b.mass);
    const exp = mode === 1 ? x => 2 ** x : Math.exp;
    const max = Math.max(a.lse, b.lse);
    const wa = exp(a.lse - max), wb = exp(b.lse - max);
    const chosen = mode === 3 ? 0.5 : wa / (wa + wb);
    const merge = p => p * a.out + (1 - p) * b.out;
    const fmt = n => n.toFixed(5).replace('-', '−');
    let svg = '';
    for (const [x, title, p, color, fill] of [
      [15, 'A  ·  s=[1, 3]  ·  v=[2, −1]', a, C.blue, C.sky],
      [327, 'B  ·  s=[2, ' + last + ']  ·  v=[4, 0.5]', b, C.teal, C.mint]
    ]) {
      svg += rect(x, 9, 298, 95, fill, 'none', 6);
      svg += text(x + 149, 30, title, 18, color, 'middle', 650);
      svg += text(x + 149, 58, '출력 ' + fmt(p.out), 18, C.ink, 'middle', 600);
      svg += text(x + 149, 83, 'LSE (' + (base2 ? 'log₂' : 'ln') + ') ' + fmt(p.lse), 17, C.ink);
    }
    svg += text(19, 133, '가중치', 16, C.muted, 'start', 600);
    svg += text(278, 133, 'A 비중', 16, C.blue, 'middle', 600);
    svg += text(406, 133, 'B 비중', 16, C.teal, 'middle', 600);
    svg += text(560, 133, '출력', 16, C.muted, 'middle', 600);
    const rule = ['ln → exp', 'log₂ → exp₂', 'log₂ → exp', '균등'][mode];
    for (const [y, label, p] of [[158, rule, chosen], [226, '단일 softmax', exact]]) {
      svg += text(19, y + 17, label, 18, C.ink, 'start', 600);
      svg += text(278, y, (p * 100).toFixed(2) + '%', 17, C.blue, 'middle', 650);
      svg += text(406, y, ((1 - p) * 100).toFixed(2) + '%', 17, C.teal, 'middle', 650);
      svg += rect(148, y + 15, 330 * p, 17, C.blue, 'none', 0);
      svg += rect(148 + 330 * p, y + 15, 330 * (1 - p), 17, C.teal, 'none', 0);
      svg += text(560, y + 17, fmt(merge(p)), 20, mode >= 2 && y === 158 ? C.red : C.ink, 'middle', 700, true);
    }
    svg += line(17, 273, 623, 273, C.rule);
    svg += text(320, 291, '절대 오차 = ' + Math.abs(merge(chosen) - merge(exact)).toFixed(6), 18, mode < 2 ? C.teal : C.red, 'middle', 650);
    const note = [
      '자연로그로 구한 LSE의 차이에 exp를 적용하면 전체 softmax 분모에서 각 partition이 차지하는 비율이 복원된다.',
      'LSE의 단위가 비트다. 각각의 LSE에서 기준값을 뺀 뒤 2의 거듭제곱을 구하면 자연로그 계산과 같은 가중치가 나온다.',
      '밑이 2인 LSE에 exp를 쓰면 확률 질량이 큰 partition에 과도한 가중치를 준다. log₂ → exp₂로 바꿔 올바른 출력을 복원하자.',
      '두 partition은 key를 두 개씩 갖지만 softmax 질량이 다르다. 전체 질량에서 각 partition이 차지하는 비율을 해당 로컬 출력에 곱한다.'
    ][mode];
    return {svg, note};
  }
});
