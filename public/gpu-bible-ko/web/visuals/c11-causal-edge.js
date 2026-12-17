GPUFigures.add({
  id: 'c11-causal-edge',
  title: '오른쪽 아래를 기준으로 causal mask를 적용하면 어느 행이 빌까?',
  printCaption: 'Query가 다섯 개, key가 두 개일 때 오른쪽 아래를 기준으로 맞추면 처음 세 행이 완전히 가려진다. 예외 처리를 넣은 softmax는 이 행에서 0을 반환한다.',
  controls: [
    {label: 'Query 행 수', min: 2, max: 8, initial: 5},
    {label: 'Key 열 수', min: 2, max: 8, initial: 2}
  ],
  height: 334,
  render([queries, keys], {rect, line, text, dot, C}) {
    const delta = keys - queries, empty = Math.max(0, -delta);
    const bound = delta === 0 ? 'i' : 'i ' + (delta > 0 ? '+ ' : '− ') + Math.abs(delta);
    let svg = text(320, 19, 'Key j의 유지 조건 · j ≤ ' + bound + '   ·   ' + empty + (empty === 1 ? '개 빈 행' : '개 빈 행'), 20, C.ink, 'middle', 650);
    const dx = 252 / keys, dy = 220 / queries;
    for (let j = 0; j < keys; j++) {
      svg += text(55 + dx * (j + 0.5), 57, 'K' + j, 16, C.muted, 'middle', 600);
    }
    for (const [x, label] of [[360, '유효'], [459, '기본 O'], [564, '보정 O']]) {
      svg += text(x, 57, label, 17, C.muted, 'middle', 600);
    }
    for (let i = 0; i < queries; i++) {
      const y = 74 + i * dy, cy = y + dy / 2;
      const live = Math.max(0, i + delta + 1);
      // With zero logits, softmax averages the visible prefix of V = [1, 2, ...].
      const mean = (live + 1) / 2;
      svg += text(30, cy, 'Q' + i, 17, live ? C.ink : C.red, 'middle', 600);
      for (let j = 0; j < keys; j++) {
        const x = 55 + j * dx, cx = x + dx / 2, visible = j < live;
        svg += rect(x + 1.5, y + 1.5, dx - 3, dy - 3, visible ? C.mint : live ? C.faint : C.rose, 'none', 3);
        if (visible) svg += dot(cx, cy, 5, C.teal);
        else svg += line(cx - 5, cy, cx + 5, cy, live ? C.muted : C.red, 1.5);
      }
      svg += text(360, cy, live, 18, live ? C.ink : C.red, 'middle', 600);
      svg += text(459, cy, live ? mean : '0 / 0', 18, live ? C.ink : C.red, 'middle', 600);
      svg += text(564, cy, live ? mean : 0, 18, C.teal, 'middle', 700);
      if (i + 1 < queries) svg += line(320, y + dy, 614, y + dy, C.rule);
    }
    svg += text(320, 316, '유효 score = 0   ·   V[j] = j + 1   ·   O = 유효 값의 평균', 17, C.muted);
    const note = empty
      ? '빈 행에는 확률 질량이 없다. 누적 최댓값과 마지막 나눗셈에서 이 경우를 처리하고 해당 행은 0을 반환하자.'
      : '모든 query가 key를 하나 이상 볼 수 있다. Query 수를 key 수보다 크게 늘리면 맨 위에 빈 행이 생긴다.';
    return {svg, note};
  }
});
