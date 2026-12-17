GPUFigures.add({
  id: 'c12-k1-fragment',
  title: 'K1의 thread 하나가 맡는 값 16개는 무엇일까?',
  printCaption: 'CTA 0의 thread 32는 4~7행과 0~3열을 맡는다. 그중 index 4의 값은 5행 0열에 있으며 FP32 행렬의 시작 주소에서 81,920 byte 떨어져 있다.',
  controls: [
    {label: 'CTA 0의 thread', min: 0, max: 127, initial: 32},
    {label: '값의 index', min: 0, max: 15, initial: 4}
  ],
  height: 308,
  render([thread, value], {rect, line, text, arrow, C}) {
    const warp = Math.floor(thread / 32);
    const lane = thread % 32;
    const row = 4 * warp + Math.floor(value / 4);
    const col = 4 * lane + value % 4;
    const bytes = 4 * (4096 * row + col);
    let svg = text(18, 20, 'CTA 0   ·   16 × 128', 19, C.ink, 'start', 700);
    svg += text(537, 20, 'Thread ' + thread + '   ·   4 × 4', 18, C.blue, 'middle', 700);
    svg += text(18, 54, 'Lane', 16, C.muted, 'start', 600);
    for (const i of [0, 8, 16, 24, 31]) {
      svg += text(79 + 10 * i, 54, i, 16, C.muted);
    }
    for (let w = 0; w < 4; w++) {
      const top = 73 + w * 38;
      svg += text(66, top + 17, 'W' + w, 17, w === warp ? C.blue : C.muted, 'end', 600);
      svg += rect(74, top, 320, 34, w === warp ? C.sky : C.faint, C.rule, 0);
      for (let i = 1; i < 32; i++) {
        svg += line(74 + 10 * i, top, 74 + 10 * i, top + 34, C.rule);
      }
    }
    svg += rect(74 + 10 * lane, 73 + 38 * warp, 10, 34, C.blue, C.ink, 1);
    svg += arrow(403, 147, 437, 147, C.blue);
    for (let v = 0; v < 16; v++) {
      const x = 448 + v % 4 * 44;
      const y = 61 + Math.floor(v / 4) * 44;
      svg += rect(x, y, 40, 40, v === value ? C.orange : C.sky);
      svg += text(x + 20, y + 20, v, 18, v === value ? C.paper : C.blue, 'middle', 700);
    }
    svg += text(18, 250, 'Warp ' + warp + ', lane ' + lane, 18, C.blue, 'start', 700);
    svg += text(622, 250, 'Row ' + row + ', column ' + col, 18, C.orange, 'end', 700);
    svg += text(320, 286, '4 × (' + row + ' × 4096 + ' + col + ') = ' + bytes.toLocaleString('en-US') + ' B', 21, C.ink, 'middle', 700);
    return {svg, note: '각 띠는 네 행을 담당하는 warp다. Lane 하나가 4 × 4 fragment를 맡는다. 값 네 개마다 fragment의 한 행이 끝난다.'};
  }
});
