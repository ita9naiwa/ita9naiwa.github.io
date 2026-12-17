GPUFigures.add({
  id: 'c02-coalesce',
  title: '중간에 빈칸이 있는 layout도 두 mode를 합칠 수 있을까?',
  printCaption: 'Layout (4,2):(2,8)은 0부터 14까지의 짝수 offset을 방문한다. Mode 경계에서도 간격은 2이며 일정하므로 coalesce 결과는 8:2다.',
  controls: [
    {label: '첫 번째 stride', options: ['1', '2'], initial: 1},
    {label: '두 번째 stride', min: 0, max: 12, initial: 8}
  ],
  height: 308,
  render([first, d1], {rect, line, text, dot, C}) {
    const d0 = first + 1;
    const merge = 4 * d0 === d1;
    const layout = '(4,2):(' + d0 + ',' + d1 + ')';
    const x = i => 75 + i * 75;
    const y = off => 221 - 9 * off;
    const offset = i => (i % 4) * d0 + Math.floor(i / 4) * d1;
    let svg = text(16, 18, 'Offset', 16, C.muted, 'start', 600);
    svg += dot(113, 18, 6, C.blue);
    svg += text(129, 18, 'Layout ' + layout, 18, C.blue, 'start', 600);
    svg += dot(443, 18, 8, C.paper, C.purple, 2);
    svg += text(461, 18, '후보 8:' + d0, 18, C.purple, 'start', 600);

    svg += rect(x(3) + 37.5, 42, 272.5, 179, C.faint, 'none', 0);
    for (let off = 0; off <= 18; off += 3) {
      svg += line(65, y(off), 610, y(off));
      svg += text(47, y(off), off, 15, C.muted, 'end');
    }
    svg += line(x(3) + 37.5, 42, x(3) + 37.5, 221, C.muted, 1, '4 4');
    svg += line(x(0), y(0), x(7), y(7 * d0), C.purple, 2, '5 4');
    for (let i = 0; i < 8; i++) {
      svg += text(x(i), 242, i, 16, C.muted);
      if (i) {
        const boundary = i === 4 && !merge;
        svg += line(x(i - 1), y(offset(i - 1)), x(i), y(offset(i)), boundary ? C.orange : C.blue, 3);
      }
    }
    for (let i = 0; i < 8; i++) {
      svg += dot(x(i), y(i * d0), 9, 'none', C.purple, 2);
      svg += dot(x(i), y(offset(i)), 5.5, C.blue, C.paper);
    }
    svg += text(46, 242, 'i', 17, C.muted, 'end', 600, true);
    svg += line(16, 262, 624, 262);
    svg += text(16, 286, 'i = 4의 offset  ·  ' + d1 + (merge ? ' = ' : ' ≠ ') + '4 × ' + d0,
      18, merge ? C.teal : C.orange, 'start', 600);
    svg += text(624, 286, merge ? '병합 8:' + d0 : '유지 ' + layout, 19, merge ? C.teal : C.orange, 'end', 600);
    const note = merge ? '모든 offset이 후보 layout과 일치한다. 간격은 ' + d0 +
      (d0 === 2 ? '이며 일정하므로 홀수 offset을 모두 건너뛰어도 두 mode를 합칠 수 있다.' : '이며 여덟 원소에 걸쳐 일정하다.')
      : 'i = 3에서 i = 4로 갈 때 offset의 변화량은 ' + (d1 - 3 * d0) + '. 반면 stride가 하나뿐이고 그 값이 ' + d0 +
        '일 때 i = 4의 예상 offset은 ' + (4 * d0) + '.';
    return {svg, note};
  }
});
