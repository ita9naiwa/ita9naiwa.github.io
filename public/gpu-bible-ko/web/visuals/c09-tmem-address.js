GPUFigures.add({
  id: 'c09-tmem-address',
  title: '이 TMEM 원소는 어느 warp의 어느 lane이 받을까?',
  printCaption: 'TMEM의 행 70, 열 5에 해당하는 offset은 0x00460005다. Warp 2가 여덟 열씩 읽을 때 첫 load의 lane 6, slot 5에서 이 값을 받는다.',
  controls: [
    {label: 'TMEM 행', min: 0, max: 127, initial: 70},
    {label: '열', min: 0, max: 255, initial: 5}
  ],
  height: 303,
  render([row, col], {rect, text, line, dot, C}) {
    const warp = Math.floor(row / 32), lane = row % 32;
    const load = Math.floor(col / 8), slot = col % 8;
    const hex = n => n.toString(16).toUpperCase().padStart(4, '0');
    let svg = text(232, 35, 'Address = base + 0x', 19, C.ink, 'end', 600);
    for (const [x, n, label, color, fill] of [
      [240, row, '행 · 비트 31~16', C.blue, C.sky],
      [427, col, '열 · 비트 15~0', C.purple, C.lilac]
    ]) {
      svg += rect(x, 8, 184, 54, fill);
      svg += text(x + 92, 24, label, 15, color, 'middle', 600);
      svg += text(x + 92, 46, hex(n), 21, color, 'middle', 700, true);
    }
    // Map the 128 × 256 tile to four 32-row quadrants.
    const x0 = 77, y0 = 103;
    svg += text(x0, 84, '0', 15, C.muted, 'start');
    svg += text(x0 + 128, 84, '열', 16, C.purple, 'middle', 600);
    svg += text(x0 + 256, 84, '255', 15, C.muted, 'end');
    for (let q = 0; q < 4; q++) {
      const y = y0 + 44 * q;
      svg += rect(x0, y, 256, 43, q === warp ? C.sky : C.faint, 'none', 2);
      svg += text(68, y + 22, (q * 32) + '–' + (q * 32 + 31), 15, q === warp ? C.blue : C.muted, 'end', q === warp ? 700 : 500);
    }
    const x = x0 + col + 0.5, y = y0 + (row + 0.5) * 44 / 32;
    svg += line(x0, y, x0 + 256, y, C.blue, 2);
    svg += line(x, y0, x, y0 + 176, C.purple, 2);
    svg += dot(x, y, 5, C.ink, C.paper, 1.5);
    svg += text(491, 106, row + ' = 32 × ' + warp + ' + ' + lane, 19, C.muted);
    svg += text(491, 137, 'Warp ' + warp + '  ·  lane ' + lane, 23, C.blue, 'middle', 700);
    svg += line(363, 167, 618, 167, C.rule);
    svg += text(491, 193, col + ' = 8 × ' + load + ' + ' + slot, 19, C.muted);
    svg += text(491, 222, 'Load ' + load + '  ·  slot ' + slot, 23, C.purple, 'middle', 700);
    for (let i = 0; i < 8; i++) {
      const left = 364 + 32 * i;
      svg += rect(left, 244, 29, 34, i === slot ? C.purple : C.lilac);
      svg += text(left + 14.5, 261, i, 17, i === slot ? C.paper : C.purple, 'middle', 600);
    }
    const note = 'Warp 0~3이 열을 순서대로 읽는다. Load 번호 ' + load + '에서(0부터 시작) 읽는 범위는 열 ' +
      (8 * load) + '–' + (8 * load + 7) + '이며 .32x32b.x8을 사용한다. 주소 offset은 0x' + hex(row) + hex(col) + '이다.';
    return {svg, note};
  }
});
