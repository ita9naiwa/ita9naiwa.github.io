GPUFigures.add({
  id: 'c12-k7-address',
  title: 'K7 주소의 어느 부분을 컴파일할 때 알 수 있을까?',
  printCaption: '2행, lane 13에서 unroll한 행의 offset은 256 byte로 고정된다. 실행 중 lane이 52 byte를 더해 입력 시작점에서 308 byte 떨어진 위치를 얻는다.',
  controls: [
    {label: 'Unroll한 행', min: 0, max: 31, initial: 2},
    {label: 'Lane', min: 0, max: 31, initial: 13}
  ],
  height: 300,
  render([row, lane], {rect, arrow, line, text, C}) {
    const base = 128 * row;
    const variable = 4 * lane;
    const sector = Math.floor(lane / 8);
    let svg = '';
    for (const [x, color, fill, title, expr] of [
      [18, C.blue, C.sky, 'PTX displacement', row + ' × 128 B = ' + base + ' B'],
      [334, C.teal, C.mint, 'Lane at runtime', lane + ' × 4 B = ' + variable + ' B']
    ]) {
      svg += rect(x, 8, 288, 78, fill);
      svg += text(x + 144, 29, title, 17, color, 'middle', 600);
      svg += text(x + 144, 60, expr, 21, color, 'middle', 700);
    }
    svg += arrow(161, 92, 224, 122, C.blue);
    svg += arrow(478, 92, 416, 122, C.teal);
    svg += text(320, 140, 'Input base + ' + (base + variable) + ' B', 21, C.ink, 'middle', 700);
    svg += line(18, 168, 622, 168, C.rule);
    svg += text(18, 191, 'Row ' + row + '   ·   32 FP32 words', 17, C.ink, 'start', 600);
    svg += text(622, 191, '32 B per sector', 17, C.muted, 'end');
    for (let s = 0; s < 4; s++) {
      const x = 18 + s * 153;
      const active = s === sector;
      for (let i = 0; i < 8; i++) {
        const selected = 8 * s + i === lane;
        svg += rect(x + i * 18, 215, 16, 35, selected ? C.teal : active ? C.mint : C.faint, active ? C.teal : C.rule, 1);
      }
      const first = base + 32 * s;
      svg += text(x + 71, 274, first + '–' + (first + 31) + ' B', 17, active ? C.teal : C.muted, 'middle', active ? 700 : 500);
    }
    return {svg, note: 'Loop를 반복할 때마다 행의 변위가 달라진다. Lane 32개가 연속된 word offset을 더해 정렬된 행의 sector 네 개를 채운다.'};
  }
});
