GPUFigures.add({
  id: 'c17-ttir-values',
  title: 'TTIR에서 SSA 값은 원소 네 개짜리 tile을 어떻게 전달할까?',
  printCaption: 'Load가 1, 2, 3, 4를 읽는다. 곱셈은 원소가 두 배인 새 값을 만든다. 이어 덧셈을 수행하면 3, 5, 7, 9가 된다.',
  controls: [
    {label: '결과를 추적할 연산', options: ['Range', 'Pointers', 'Load', '곱셈', '덧셈'], initial: 3},
    {label: '첫 입력값', min: 0, max: 9, initial: 1}
  ],
  height: 332,
  render([step, first], {rect, line, text, arrow, C}) {
    // Compact TTIR notation: the pointer and arithmetic constants are splats.
    const rows = [
      ['%i', 'tt.make_range', i => i],
      ['%p', 'tt.addptr %base, %i', i => 'A+' + i],
      ['%x', 'tt.load %p', i => first + i],
      ['%a', 'arith.mulf %x, %two', i => 2 * (first + i)],
      ['%y', 'arith.addf %a, %one', i => 2 * (first + i) + 1]
    ];
    let svg = text(14, 19, 'TTIR 연산 (타입 생략)', 17, C.muted, 'start', 600);
    svg += text(488, 19, '논리 원소 네 개', 17, C.muted, 'middle', 600);
    rows.forEach(([name, op, value], r) => {
      const y = 58 + 53 * r;
      const active = r === step;
      const consumer = r === step + 1;
      const ink = active ? C.blue : consumer ? C.teal : C.ink;
      const fill = active ? C.sky : consumer ? C.mint : C.faint;
      svg += text(15, y, name + ' = ' + op, 17, ink, 'start', active || consumer ? 700 : 500, true);
      for (let i = 0; i < 4; i++) {
        const x = 351 + 69 * i;
        svg += rect(x, y - 17, 63, 34, fill, active ? C.blue : 'none');
        svg += text(x + 31.5, y, value(i), 18, ink, 'middle', 600, true);
        if (active && r < 4) svg += arrow(x + 31.5, y + 18, x + 31.5, y + 34, C.teal);
      }
    });
    svg += line(15, 296, 624, 296, C.rule);
    const flow = step < 4 ? rows[step][0] + ' feeds ' + rows[step + 1][0] : '%y holds the result';
    svg += text(15, 313, flow, 18, C.blue, 'start', 700);
    svg += text(624, 313, 'y = 2x + 1', 18, C.ink, 'end', 700);
    const note = [
      'Range는 원소 offset 네 개를 제공한다. 이 단계에서는 lane이나 warp를 배정할 필요가 없다.',
      '같은 입력 pointer에 offset 네 개를 각각 결합한다. A+1은 A의 다음 원소다. Load는 이 pointer tile을 입력으로 받는다.',
      'Load가 원소 네 개로 된 새 값을 만든다. 곱셈은 이 값과 2로 채운 tile을 읽는다.',
      '곱셈은 %x를 바꾸지 않고 %a를 정의한다. 덧셈은 %a와 1로 채운 tile을 사용해 %y를 만든다.',
      '각 이름은 한 번만 정의된다. 마지막 덧셈이 끝난 뒤에도 %x에서 원래 입력을 볼 수 있다.'
    ][step];
    return {svg, note};
  }
});
