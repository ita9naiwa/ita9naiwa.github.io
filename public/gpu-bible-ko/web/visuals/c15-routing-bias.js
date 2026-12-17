GPUFigures.add({
  id: 'c15-routing-bias',
  title: '선택된 expert의 가중치가 0일 수 있을까?',
  printCaption: '상위 두 점수의 합이 1.0586인 group 0이 선택된다. Expert 2와 3이 보정 전 affinity에 따라 가중치 2.5를 1.6486과 0.8514로 나눈다.',
  controls: [
    {label: 'E2 bias', options: ['−0.40', '−0.20', '0', '+0.20'], initial: 1},
    {label: 'E4 / E5 bias', options: ['0 / 0', '0.30 / 0.25', '0.55 / 0.50', '0.60 / 0.55', '0.90 / 0.85'], initial: 0}
  ],
  height: 338,
  render([level, boost], {rect, dot, line, text, C}) {
    const logits = [-1.5, 0, 1, -0.5, -105, -108, -2, -3];
    const affinity = logits.map(x => Math.fround(1 / (1 + Math.exp(-x))));
    const [b4, b5] = [[0, 0], [.3, .25], [.55, .5], [.6, .55], [.9, .85]][boost];
    const bias = [.05, -.1, [-.4, -.2, 0, .2][level], .15, b4, b5, 0, 0];
    const score = affinity.map((s, i) => s + bias[i]);
    const top = [[0, 1, 2, 3], [4, 5, 6, 7]].map(group =>
      group.sort((a, b) => score[b] - score[a]).slice(0, 2));
    const sums = top.map(([a,b]) => score[a] + score[b]);
    const winner = sums[0] >= sums[1] ? 0 : 1;
    const chosen = top[winner];
    const denom = affinity[chosen[0]] + affinity[chosen[1]];
    let svg = dot(24, 19, 5, C.orange);
    svg += text(39, 19, '보정 전 affinity', 17, C.ink, 'start', 600);
    svg += rect(197, 13, 22, 12, C.blue, 'none', 2);
    svg += text(229, 19, '선택 점수', 17, C.ink, 'start', 600);
    svg += text(616, 19, 'Group별 상위 둘', 17, C.muted, 'end');
    for (let g = 0; g < 2; g++) {
      const x = 15 + g * 316;
      const active = g === winner;
      svg += rect(x, 45, 294, 37, active ? C.blue : C.faint);
      svg += text(x + 11, 64, 'Group ' + g + (active ? ' wins' : ''), 17, active ? C.paper : C.muted, 'start', 700);
      svg += text(x + 281, 64, 'Σ ' + sums[g].toFixed(4), 18, active ? C.paper : C.ink, 'end', 600);
      for (let j = 0; j < 4; j++) {
        const e = g * 4 + j;
        const y = 105 + 35 * j;
        const lead = top[g].includes(e);
        const ink = lead ? C.blue : C.muted;
        svg += text(x + 6, y, 'E' + e, 17, ink, 'start', lead ? 700 : 500);
        svg += rect(x + 48, y - 6, 161, 12, C.faint, 'none', 1);
        if (score[e] > 0) svg += rect(x + 48, y - 6, 161 * score[e], 12, lead ? C.blue : C.rule, 'none', 1);
        svg += dot(x + 48 + 161 * affinity[e], y, 5, C.orange, C.paper, 1);
        svg += text(x + 281, y, score[e].toFixed(4), 16, ink, 'end', lead ? 700 : 500);
      }
    }
    svg += line(15, 237, 625, 237, C.rule);
    svg += text(18, 263, 'Winners', 17, C.ink, 'start', 700);
    svg += text(18, 304, 'Weights', 17, C.ink, 'start', 700);
    chosen.forEach((e, j) => {
      const x = 232 + j * 259;
      svg += text(x, 263, 'E' + e + '   ·   raw ' + affinity[e].toFixed(4), 17, C.orange, 'middle', 600);
      svg += text(x, 304, (2.5 * affinity[e] / (denom + 1e-20)).toFixed(4), 23, C.teal, 'middle', 700);
    });
    const note = denom === 0
      ? '보정 전 affinity 둘 다 FP32로 반올림하면 0이다. 분모에 10⁻²⁰을 더하면 두 가중치가 0이 된다. 더하지 않으면 0/0이다.'
      : 'Bias는 어떤 expert가 선택될지를 바꾼다. 가중치 2.5를 나누는 비율은 보정 전 affinity가 정한다. E4와 E5의 bias를 높여 group 1이 선택되게 해 보자.';
    return {svg, note};
  }
});
