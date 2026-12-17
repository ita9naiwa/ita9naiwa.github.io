GPUFigures.add({
  id: 'c17-loop-alias',
  title: '언제 컴파일러가 load를 loop 밖으로 옮길 수 있을까?',
  printCaption: 'Shared memory의 scale에 값을 다시 쓰면 이후에 읽는 값이 매번 바뀐다. Load를 loop 밖으로 옮기면 첫 결과인 3만 반복하는 오류가 생긴다.',
  controls: [
    {label: 'Store pointer', options: ['Global', 'Generic → global', 'Generic → scale'], initial: 2},
    {label: '반복 횟수', min: 1, max: 8, initial: 5}
  ],
  height: 299,
  render([mode, n], {rect, line, text, arrow, C}) {
    const aliases = mode === 2;
    const generic = mode !== 0;
    const x = i => 158 + (i + 0.5) * 460 / n;
    const w = Math.min(70, 460 / n - 8);
    let svg = text(18, 21, 'Shared scale의 초기값은 2', 18, C.ink, 'start', 600);
    svg += text(622, 21, aliases ? 'scale ← scale + 1' : 'out ← scale + 1', 18, aliases ? C.orange : C.teal, 'end', 700, true);
    for (const [y, label] of [[61, 'Iteration'], [96, 'Scale read'], [170, 'Value stored'], [225, 'If hoisted']]) {
      svg += text(15, y, label, 18, C.ink, 'start', 600);
    }
    for (let i = 0; i < n; i++) {
      const mid = x(i);
      const value = aliases ? i + 2 : 2;
      const stale = value !== 2;
      svg += text(mid, 61, i + 1, 16, C.muted);
      svg += rect(mid - w / 2, 79, w, 34, C.sky, C.blue);
      svg += text(mid, 96, value, 18, C.blue, 'middle', 700);
      svg += arrow(mid, 116, mid, 148, C.muted);
      svg += rect(mid - w / 2, 152, w, 36, aliases ? C.sand : C.mint);
      svg += text(mid, 170, value + 1, 19, aliases ? C.orange : C.teal, 'middle', 700);
      if (aliases && i + 1 < n) {
        svg += arrow(mid + 8, 149, x(i + 1) - 8, 116, C.orange, 2);
      }
      svg += rect(mid - w / 2, 208, w, 34, stale ? C.rose : C.faint, stale ? C.red : C.rule);
      svg += text(mid, 225, 3, 18, stale ? C.red : C.muted, 'middle', 700);
    }
    svg += line(16, 258, 623, 258, C.rule);
    svg += text(16, 278, generic ? 'Store가 shared memory와 겹칠 수 있음' : '주소 공간이 겹치지 않음', 18, generic ? C.orange : C.teal, 'start', 600);
    const loads = generic ? n : 1;
    svg += text(624, 278, loads + ' shared load' + (loads === 1 ? '' : 's'), 18, C.ink, 'end', 700);
    const note = aliases
      ? n > 1 ? 'Store가 다음에 읽을 scale을 바꾼다. Load를 밖으로 옮기면 2를 재사용해 계속 3을 저장한다. 두 번째 반복에서 처음 잘못된 값을 쓴다.'
              : '한 번만 반복하면 의존성이 드러나지 않는다. 반복 횟수를 늘려 store가 다음 load에 영향을 주는지 확인해 보자.'
      : generic ? '이번 실행에서는 global memory에 쓴다. 그래도 컴파일러는 다른 실행에서 generic pointer가 shared memory의 scale을 가리킬 가능성을 고려해야 한다.'
                : 'Global store는 shared memory의 scale을 덮어쓸 수 없다. 이 예에서는 loop 전에 한 번 읽으면 모든 반복에서 쓸 수 있다.';
    return {svg, note};
  }
});
