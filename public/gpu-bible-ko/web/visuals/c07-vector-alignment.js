GPUFigures.add({
  id: 'c07-vector-alignment',
  title: '어느 행에서 128비트 FP32 load를 시작할 수 있을까?',
  printCaption: '행 stride가 FP32 원소 1001개면 행마다 시작 주소를 16으로 나눈 나머지가 4 B씩 이동한다. 여기서는 행 0과 4만 첫 vector가 정렬된다.',
  controls: [
    {label: '행 stride K', min: 1000, max: 1004, initial: 1001},
    {label: 'Slice의 시작 열', min: 0, max: 3, initial: 0}
  ],
  height: 292,
  render([stride, column], {rect, text, line, C}) {
    const offset = r => 4 * (r * stride + column);
    let svg = text(320, 18, '정렬된 기준 주소로부터의 바이트 offset = 4 × (행 × ' + stride + ' + ' + column + ')', 19, C.ink, 'middle', 600);
    svg += text(30, 59, '행', 16, C.muted) + text(103, 59, '시작 (B)', 16, C.muted);
    svg += text(570, 59, '시작 mod 16', 16, C.muted);
    // The left edge is the 16-byte boundary at or below this row's start.
    for (let half = 0; half < 2; half++) {
      const x = 167 + 168 * half;
      svg += text(x + 84, 47, '16 B', 16, C.ink, 'middle', 600);
      for (let i = 0; i < 4; i++) svg += text(x + 21 + 42 * i, 67, '+' + (4 * i), 14, C.muted);
    }
    let aligned = 0;
    for (let r = 0; r < 5; r++) {
      const start = offset(r), residue = start % 16;
      const color = residue ? C.red : C.teal;
      if (!residue && r < 4) aligned++;
      const y = 97 + 35 * r;
      svg += text(30, y, r, 18) + text(103, y, start, 18, C.ink, 'middle', 500, true);
      for (let i = 0; i < 8; i++) {
        const j = i - residue / 4;
        const active = j >= 0 && j < 4;
        const x = 167 + 42 * i;
        svg += rect(x + 2, y - 14, 38, 28, active ? color : C.faint, 'none', 3);
        if (active) svg += text(x + 21, y, 'v' + j, 16, C.paper, 'middle', 600);
      }
      svg += text(570, y, residue + ' B', 18, color, 'middle', 700);
    }
    svg += line(335, 38, 335, 254, C.ink, 1.5);
    svg += text(320, 274, '16 B 정렬 행   ·   ' + aligned + ' / 4', 18, aligned === 4 ? C.teal : C.red, 'middle', 600);
    const fix = column ? 'Slice offset과 행 stride를 모두 float 단위로 확인하자.' : '물리적 stride를 float 네 개의 배수가 되도록 padding하자.';
    const note = aligned === 4
      ? 'Float 네 개짜리 vector가 각각 정렬된 16 B 구간 하나에 들어간다. View를 한 열만 옮겨도 모든 행의 정렬이 바뀐다.'
      : '빨간 vector는 정렬된 두 구간에 걸쳐 있다. ' + fix + ' 행 4부터 같은 정렬 패턴이 반복된다.';
    return {svg, note};
  }
});
