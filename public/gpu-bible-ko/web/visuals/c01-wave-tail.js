GPUFigures.add({
  id: 'c01-wave-tail',
  title: '언제 CTA 하나가 늘어나면 wave도 하나 늘어날까?',
  printCaption: '주황색 점은 CTA 296개에서 꺾이는 계단 바로 위에 있다. 아래 막대는 두 번째 wave만 보여 준다. 첫 wave에서는 모든 slot이 찼지만 두 번째는 296개 중 하나만 사용한다.',
  controls: [
    {label: 'Grid 크기', min: 1, max: 592, initial: 297, suffix: ' CTAs'},
    {label: 'SM당 상주 CTA 수', options: ['1', '2', '4'], initial: 1}
  ],
  height: 290,
  render([count, resident], {rect, line, text, dot, C}) {
    const perSM = [1, 2, 4][resident];
    const capacity = 148 * perSM;
    const waves = Math.ceil(count / capacity);
    const last = count - (waves - 1) * capacity;
    const x = n => 70 + 530 * n / 592;
    const y = w => 182 - 34 * w;

    let svg = text(14, 16, 'Wave 수', 17, C.muted, 'start', 600);
    svg += text(612, 16, '148 SMs × ' + perSM + ' = ' + capacity + ' slots/wave', 18, C.ink, 'end', 600);
    for (let w = 1; w <= 4; w++) {
      svg += text(44, y(w), w, 17, C.muted);
      svg += line(x(0), y(w), x(592), y(w), C.rule);
    }
    for (let n = 0; n <= 592; n += 148) {
      svg += line(x(n), y(4), x(n), y(0), C.rule, 1, '5 4');
      svg += text(x(n), 198, n, 16, C.muted);
    }
    svg += line(x(0), y(0), x(592), y(0), C.muted);
    svg += text(335, 219, 'Grid의 CTA 수', 16, C.muted);
    for (let n = 0; n < 592; n += capacity) {
      const wave = n / capacity + 1;
      svg += line(x(n), y(wave), x(n + capacity), y(wave), C.blue, 3);
      if (n) svg += line(x(n), y(wave - 1), x(n), y(wave), C.blue, 2, '3 3');
    }
    svg += line(x(count), y(waves), x(count), y(0), C.orange, 2);
    svg += dot(x(count), y(waves), 7, C.orange, C.paper, 2);

    svg += text(16, 244, 'Wave ' + waves + '  ·  ' + last + ' / ' + capacity + '개 사용 중', 19, C.ink, 'start', 600);
    svg += text(624, 244, (capacity - last) + '개 유휴', 19, last === capacity ? C.teal : C.orange, 'end', 600);
    svg += rect(16, 263, 608, 17, C.sand, C.rule, 1);
    svg += rect(16, 263, 608 * last / capacity, 17, C.teal, 'none', 0);
    const use = (100 * count / (waves * capacity)).toFixed(1);
    const next = waves * capacity + 1;
    const note = '각 CTA의 실행 시간이 같다면 CTA가 ' + count + (count === 1 ? '개일 때 전체 wave의 slot 중 ' : '개일 때 전체 wave의 slot 중 ') + use + '%를 사용한다. CTA ' + next + '부터 시작하는 wave의 번호는 ' + (waves + 1) + '.';
    return {svg, note};
  }
});
