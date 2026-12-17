GPUFigures.add({
  id: 'c14-draft-prefix',
  title: 'Speculative decoding 한 번에 몇 token을 출력할까?',
  printCaption: 'Draft token 네 개의 조건부 수락률이 각각 80%라면 평균 출력은 3.36 token이다. 첫 제안을 거절해도 target이 token 하나를 제공한다.',
  controls: [
    {label: 'Draft token 수', min: 1, max: 8, initial: 4},
    {label: 'Token별 수락률', min: 0, max: 100, initial: 80, suffix: '%'}
  ],
  height: 280,
  render([k, percent], {rect, line, text, C}) {
    const alpha = percent / 100;
    const pitch = 594 / (k + 1);
    const width = Math.min(96, pitch - 12);
    let expected = 0;
    let svg = text(23, 19, '이 개수 이상의 token을 출력할 확률', 19, C.ink, 'start', 600);
    for (let j = 0; j <= k; j++) {
      // Emitting token j + 1 only requires accepting the first j proposals.
      const p = alpha ** j;
      expected += p;
      const x = 23 + (j + 0.5) * pitch;
      const color = j === 0 ? C.teal : C.blue;
      const chance = p === 0 ? '0%' : p < 0.01 ? '<1%' : Math.round(p * 100) + '%';
      svg += rect(x - width / 2, 78, width, 106, C.faint, C.rule, 2);
      if (p > 0) svg += rect(x - width / 2, 184 - p * 106, width, p * 106, color, 'none', 1);
      svg += text(x, 58, chance, 18, color, 'middle', 700);
      svg += text(x, 204, j + 1, 18, C.ink, 'middle', 600);
    }
    svg += line(23, 229, 617, 229, C.rule);
    svg += text(23, 253, '확률의 합', 18, C.muted, 'start', 600);
    svg += text(617, 253, expected.toFixed(2) + (percent ? ' tokens per pass' : ' token per pass'), 21, C.blue, 'end', 700);
    const note = percent === 100
      ? '모든 draft token이 수락된다. Target이 하나를 더 제공하므로 전체 token 수는 ' + (k + 1) + '.'
      : percent === 0
        ? 'Target이 처음 거절한 제안을 대체한다. 나머지 draft는 버리므로 이번에는 token 하나만 출력한다.'
        : 'Target은 제안을 거절할 때나 모든 제안을 수락한 뒤 token 하나를 제공한다. 한 자리 더 출력하려면 draft token 하나를 더 수락해야 한다.';
    return {svg, note};
  }
});
