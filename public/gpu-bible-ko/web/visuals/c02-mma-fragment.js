GPUFigures.add({
  id: 'c02-mma-fragment',
  full: 'ch05-fig06',
  title: 'SM80 MMA에서 한 lane이 맡는 칸은 어디일까?',
  printCaption: 'SM80의 16×8 accumulator tile에서 lane 21은 행 5와 13의 열 2와 3을 맡는다. 두 번째 값 V1의 offset은 53이다.',
  controls: [
    {label: 'Fragment', options: ['A', 'B', 'C'], initial: 2},
    {label: 'Lane', min: 0, max: 31, initial: 21}
  ],
  height: 350,
  render([fragment, lane], {rect, line, text, C}) {
    const [name, axes, rows, cols, strides] = [
      ['A', 'mk', 16, 16, [16, 8, 128]],
      ['B', 'nk', 8, 16, [8, 64]],
      ['C', 'mn', 16, 8, [16, 8]]
    ][fragment];
    // The thread strides are (2 × rows, 1). Value modes are binary.
    const base = (lane % 4) * 2 * rows + Math.floor(lane / 4);
    const offsets = Array.from({length: 2 ** strides.length}, (_, v) =>
      strides.reduce((off, stride, j) => off + ((v >> j) & 1) * stride, base));

    let svg = text(16, 18, name + '  ·  ' + rows + ' × ' + cols + ' tile', 19, C.ink, 'start', 600);
    svg += text(621, 18, 'Lane ' + lane + '  ·  ' + offsets.length + ' values', 19, C.blue, 'end', 600);
    const dx = 288 / cols, dy = 288 / rows;
    for (let j = 0; j < cols; j++) {
      if (j % 2 === 0 || cols === 8) svg += text(43 + (j + 0.5) * dx, 43, j, 14, C.muted);
    }
    for (let r = 0; r < rows; r++) {
      const y = 55 + r * dy;
      if (r % 2 === 0 || rows === 8) svg += text(28, y + dy / 2, r, 14, C.muted);
      for (let c = 0; c < cols; c++) {
        const x = 43 + c * dx;
        const v = offsets.indexOf(r + rows * c);
        const color = v < 0 ? C.faint : v < 4 ? C.blue : C.teal;
        svg += rect(x, y, dx - 1, dy - 1, color, 'none', 1);
        if (v >= 0) svg += text(x + dx / 2, y + dy / 2, v, 15, C.paper, 'middle', 600);
      }
    }

    const spacing = offsets.length === 8 ? 30 : 49;
    svg += text(391, 56, 'Value', 16, C.muted, 'middle', 600);
    svg += text(491, 56, '(' + axes[0] + ', ' + axes[1] + ')', 16, C.muted, 'middle', 600);
    svg += text(592, 56, 'Offset', 16, C.muted, 'middle', 600);
    svg += line(361, 71, 624, 71);
    offsets.forEach((off, v) => {
      const y = 75 + spacing * (v + 0.5);
      const coord = '(' + (off % rows) + ', ' + Math.floor(off / rows) + ')';
      svg += rect(371, y - 12, 40, 24, v < 4 ? C.blue : C.teal, 'none', 3);
      svg += text(391, y, 'V' + v, 16, C.paper, 'middle', 600);
      svg += text(491, y, coord, 18, C.ink, 'middle', 500, true);
      svg += text(592, y, off, 18, C.ink, 'middle', 500, true);
    });
    svg += text(493, 333, 'offset = ' + axes[0] + ' + ' + rows + ' × ' + axes[1], 17, C.muted);
    const note = 'Lane ' + lane + '의 시작 offset은 ' + base + '. Value의 최하위 비트부터 차례로 각 비트가 1일 때 대응하는 stride (' + strides.join(', ') + ')를 더한다.';
    return {svg, note};
  }
});
