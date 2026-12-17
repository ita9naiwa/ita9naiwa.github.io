GPUFigures.add({
  id: 'c12-static-length',
  title: '새 tensor의 길이가 다르면 어떻게 될까?',
  printCaption: '원소 세 개에 맞춰 컴파일한 executor는 원소가 다섯 개인 행의 마지막 두 원소를 건너뛴다. 경계를 동적으로 정하면 다섯 개를 모두 처리한다.',
  controls: [
    {label: '컴파일 시점의 길이', min: 1, max: 8, initial: 3},
    {label: '호출 시점의 길이', min: 1, max: 8, initial: 5}
  ],
  height: 252,
  render([compiled, actual], {rect, text, line, C}) {
    const count = Math.max(compiled, actual);
    const colors = [C.ink, C.blue, C.teal];
    const rows = ['Input', 'Static +10', 'Dynamic +10'];
    let svg = '';
    for (let r = 0; r < 3; r++) {
      const y = 31 + 61 * r;
      svg += text(130, y + 22, rows[r], 18, colors[r], 'end', 600);
      for (let i = 0; i < count; i++) {
        const x = 147 + i * 60;
        const valid = i < actual;
        const skipped = r === 1 && i >= compiled;
        const pastEnd = r === 1 && !valid;
        if (!valid && !pastEnd) continue;
        const fill = skipped ? C.sand : pastEnd ? C.rose : [C.faint, C.sky, C.mint][r];
        const ink = skipped ? C.orange : pastEnd ? C.red : colors[r];
        const value = skipped ? '—' : pastEnd ? '!' : i + 1 + (r ? 10 : 0);
        svg += rect(x, y, 54, 43, fill, r === 1 ? ink : C.rule);
        svg += text(x + 27, y + 22, value, 21, ink, 'middle', 700);
        if (!r) svg += text(x + 27, 15, 'i=' + i, 15, C.muted);
      }
    }
    const mismatch = compiled - actual;
    const countLabel = Math.abs(mismatch);
    const status = mismatch < 0 ? countLabel + '개 누락'
      : mismatch > 0 ? countLabel + '개 초과' : '둘 다 전체 처리';
    const ink = mismatch < 0 ? C.orange : mismatch > 0 ? C.red : C.teal;
    svg += line(16, 211, 624, 211, C.rule);
    svg += text(19, 233, 'Static bound    i < ' + compiled, 18, C.blue, 'start', 600);
    svg += text(621, 233, status, 18, ink, 'end', 700);
    const note = mismatch > 0
      ? 'Static loop가 새 tensor의 범위를 벗어난다(!). 이 호출을 거부하거나 재컴파일해야 한다. Dynamic loop는 현재 길이를 읽는다.'
      : mismatch < 0
        ? '기존 경계로는 마지막 부분을 쓰지 않는다(—). 이 길이에 맞춰 재컴파일하거나 컴파일 전에 크기를 dynamic으로 표시한다.'
        : '두 경계가 일치한다. 호출 시점의 길이를 바꿔 컴파일한 loop가 어떤 길이를 가정했는지 확인해 보자.';
    return {svg, note};
  }
});
