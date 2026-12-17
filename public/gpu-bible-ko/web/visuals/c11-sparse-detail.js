GPUFigures.add({
  id: 'c11-sparse-detail',
  title: '어떤 sparse tile에 token 단위 mask가 여전히 필요할까?',
  printCaption: 'Sink와 길이가 두 tile인 causal window를 쓰면 tile 21개가 남는다. 대각선 tile 여덟 개에는 각각 두 번째 mask가 필요하다. 여기서는 tile마다 token 네 개를 표시했다.',
  controls: [
    {label: 'Query tile', min: 0, max: 7, initial: 5},
    {label: 'Key tile', min: 0, max: 7, initial: 5}
  ],
  height: 340,
  render([q, k], {rect, text, line, arrow, path, C}) {
    // The coarse mask keeps the sink, previous tile and current tile.
    const kind = (i, j) => i === j ? 'Partial' : j < i && (j === 0 || j === i - 1) ? 'Full' : 'Skip';
    const selected = kind(q, k);
    const color = {Full: C.teal, Partial: C.orange, Skip: C.muted};
    const counts = {Full: 0, Partial: 0, Skip: 0};
    let svg = text(158, 18, 'Sink + tile 두 개짜리 window', 19, C.ink, 'middle', 650);
    svg += text(484, 18, 'Q' + q + ' × K' + k + '  ·  ' + selected, 19, color[selected], 'middle', 650);
    for (let i = 0; i < 8; i++) {
      const y = 70 + i * 28;
      svg += text(26, y + 12, 'Q' + i, 15, q === i ? C.ink : C.muted, 'middle', q === i ? 700 : 500);
      svg += text(64 + i * 28, 51, 'K' + i, 15, k === i ? C.ink : C.muted, 'middle', k === i ? 700 : 500);
      for (let j = 0; j < 8; j++) {
        const state = kind(i, j), x = 52 + j * 28;
        counts[state]++;
        svg += rect(x, y, 24, 24, state === 'Full' ? C.teal : C.faint, 'none', 2);
        if (state === 'Partial') svg += path('M' + x + ' ' + y + ' v24 h24 Z', 'none', 0, C.orange);
      }
    }
    svg += rect(50 + k * 28, 68 + q * 28, 28, 28, 'none', C.ink, 3, 3);
    svg += arrow(287, 180, 336, 180, C.ink, 2.5);
    let live = 0;
    for (let i = 0; i < 4; i++) {
      svg += text(362, 96 + 55 * i, q * 4 + i, 16, C.muted, 'middle', 600);
      svg += text(412 + 55 * i, 51, k * 4 + i, 16, C.muted, 'middle', 600);
      for (let j = 0; j < 4; j++) {
        const allowed = selected !== 'Skip' && (4 * k + j <= 4 * q + i);
        if (allowed) live++;
        const x = 387 + j * 55, y = 71 + i * 55;
        svg += rect(x, y, 50, 50, allowed ? color[selected] : C.faint);
        if (allowed) svg += path('M' + (x + 15) + ' ' + (y + 25) + ' l7 7 l14 -15', C.paper, 3);
        else svg += line(x + 17, y + 25, x + 33, y + 25, C.muted, 2);
      }
    }
    for (const [i, state] of ['Full', 'Partial', 'Skip'].entries()) {
      svg += text(61 + 97 * i, 316, state + ' ' + counts[state], 16, color[state], 'middle', 650);
    }
    svg += text(490, 316, live + ' / 16개 score 유효', 18, color[selected], 'middle', 650);
    const note = {
      Full: '이 tile에서는 모든 key를 볼 수 있다. K와 V를 읽고 tile 내부 causal mask 없이 두 행렬 곱셈을 수행한다.',
      Partial: '대각선 tile을 계산한다. Softmax 전에 대각선 위쪽의 score를 −∞로 바꾼다. 보기 쉽게 tile당 token 네 개만 표시했다.',
      Skip: (k > q ? '이 key는 미래 위치에 있다.' : '이 key는 window와 sink 양쪽 모두에 속하지 않는다.') +
        ' K와 V의 load, 행렬 곱셈 두 번을 포함해 tile 전체를 건너뛴다.'
    }[selected];
    return {svg, note};
  }
});
