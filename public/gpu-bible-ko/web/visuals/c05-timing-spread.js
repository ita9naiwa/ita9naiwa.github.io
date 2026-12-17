GPUFigures.add({
  id: 'c05-timing-spread',
  title: '측정 시간의 변화가 기준값의 변동 폭보다 큰가?',
  printCaption: '각각 20회씩 세 묶음으로 측정했다. B의 중앙값은 A보다 2% 낮다. 이 차이는 기준값의 변화와 같고 측정 시간의 변동 폭 4% 안에 있다.',
  controls: [
    {label: 'B의 중앙값 변화', min: -10, max: 5, initial: -2, suffix: '%'},
    {label: 'A 재측정 편차', min: -8, max: 8, initial: 2, suffix: '%'}
  ],
  height: 323,
  render([change, drift], {rect, text, dot, line, C}) {
    // A's twenty measurements in hundredths of a millisecond. Shift this
    // distribution uniformly so location and within-run spread stay separate.
    const samples = [100,101,99,102,100,104,100,99,101,100,103,100,101,99,100,105,100,102,100,101];
    samples.sort((a, b) => a - b);
    const median = samples[10], p90 = samples[18];
    const noise = Math.max(Math.abs(drift), p90 - median);
    const threshold = median - noise;
    const improved = change < -noise;
    const x = t => 70 + (t - 86) * 13;
    const ms = t => (t / 100).toFixed(2);

    let svg = text(16, 17, '시간(ms)  ·  실행당 표본 20개', 18, C.ink, 'start', 600);
    svg += text(518, 17, '중앙값', 17, C.blue, 'middle', 600);
    svg += text(600, 17, 'p90', 17, C.orange, 'middle', 600);
    for (let t = 88; t <= 112; t += 4) {
      svg += line(x(t), 36, x(t), 254, t === 100 ? C.muted : C.rule, 1, '4 4');
      svg += text(x(t), 267, ms(t), 15, C.muted);
    }
    [0, change, drift].forEach((delta, row) => {
      const bottom = 98 + 75 * row;
      const label = ['A', 'B', 'A′'][row];
      svg += text(29, bottom - 25, label, 21, C.ink, 'middle', 600);
      svg += line(70, bottom, 461, bottom);
      if (row === 1) {
        svg += rect(70, bottom - 65, x(threshold) - 70, 65, C.mint, 'none', 0);
        svg += line(x(threshold), bottom - 65, x(threshold), bottom, C.teal, 2);
      }
      const counts = new Map();
      for (const t of samples) {
        const count = counts.get(t) || 0;
        const ink = t === median ? C.blue : t === p90 ? C.orange : C.muted;
        svg += dot(x(t + delta), bottom - 5 - count * 7.8, 3.5, ink);
        counts.set(t, count + 1);
      }
      svg += text(518, bottom - 25, ms(median + delta), 19, C.blue, 'middle', 600);
      svg += text(600, bottom - 25, ms(p90 + delta), 19, C.orange, 'middle', 600);
    });
    svg += line(16, 284, 624, 284);
    svg += text(16, 305, '목표 B 중앙값 < ' + ms(threshold) + ' ms', 18, C.teal, 'start', 600);
    const decision = improved ? '기준 통과' : change > noise ? '이 기준에서 느려짐' : '오차 범위';
    svg += text(624, 305, decision, 18, improved ? C.teal : C.orange, 'end', 600);
    const note = 'A의 변동 폭 4%와 재측정 편차 ' + Math.abs(drift) +
      '%로 정한 판정 기준은 ' + noise + '%다. 색칠한 영역은 이 기준을 통과하는 B 중앙값의 범위다.';
    return {svg, note};
  }
});
