GPUFigures.add({
  id: 'c04-tma-fill',
  title: '가장자리 tile은 barrier에 몇 바이트를 전달할까?',
  printCaption: 'M = 1000이면 TMA는 A의 마지막 box에서 24개 행을 0으로 채운다. 유효한 데이터만 세면 barrier에 실제로 전달된 32,768 B보다 3,072 B 적게 계산한다.',
  controls: [
    {label: '행렬 행 수 M', min: 897, max: 1024, initial: 1000},
    {label: 'expect_tx 집계', options: ['유효 데이터만', 'Box 전체'], initial: 0}
  ],
  height: 304,
  render([m, full], {rect, line, text, C}) {
    const rows = m - 7 * 128;
    const box = 128 * 64 * 2;
    const valid = rows * 64 * 2;
    const fill = box - valid;
    const expected = full ? box * 2 : valid + box;
    const deficit = 2 * box - expected;
    const bytes = n => n.toLocaleString('en-US') + ' B';
    let svg = text(16, 18, 'A  ·  마지막 128 × 64 BF16 box', 18, C.ink, 'start', 600);
    svg += text(355, 18, 'B  ·  전체 128 × 64 BF16 box', 18, C.ink, 'start', 600);

    // Each two-pixel column represents one 128-byte row of the box.
    svg += rect(16, 49, 256, 56, C.sand, C.orange, 0);
    svg += rect(16, 49, 2 * rows, 56, C.blue, C.blue, 0);
    svg += rect(355, 49, 256, 56, C.blue, C.blue, 0);
    svg += text(313, 77, '+', 28, C.muted);
    svg += text(16, 128, rows + (rows === 1 ? '개 데이터 행' : '개 데이터 행'), 17, C.blue, 'start', 600);
    svg += text(272, 128, (128 - rows) + (rows === 127 ? '개 0 채움 행' : '개 0 채움 행'), 17, C.orange, 'end', 600);
    svg += text(483, 128, '데이터 128행', 17, C.blue, 'middle', 600);

    svg += line(16, 155, 624, 155);
    const span = 314;
    const bar = (y, label, count, ink) => {
      svg += text(16, y, label, 17, C.ink, 'start', 600);
      svg += rect(151, y - 12, span, 24, deficit ? C.rose : C.faint, 'none', 2);
      svg += rect(151, y - 12, span * count / (2 * box), 24, ink, 'none', 2);
      svg += text(624, y, bytes(count), 19, ink, 'end', 600, true);
    };
    bar(186, '등록량', expected, deficit ? C.red : C.teal);
    bar(226, '전달량', 2 * box, C.teal);
    svg += text(320, 278, deficit ? '부족분 ' + bytes(deficit) + '  ·  잘못된 바이트 수'
      : '일치  ·  ' + bytes(fill) + '의 0 채움 포함', 19, deficit ? C.red : C.teal, 'middle', 600);
    const note = 'TMA는 A 데이터 ' + bytes(valid) + '와 0으로 채운 ' + bytes(fill) + '를 쓴다. ' +
      (deficit ? 'Phase가 끝나지 않을 수 있다. 두 box 모두 전체 크기로 등록하자.' : 'A와 B가 각각 barrier에 16,384 B를 전달한다.');
    return {svg, note};
  }
});
