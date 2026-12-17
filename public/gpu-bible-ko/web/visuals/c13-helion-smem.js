GPUFigures.add({
  id: 'c13-helion-smem',
  title: 'Shared memory에 Helion stage가 몇 개 들어갈까?',
  printCaption: 'BF16 출력 tile이 256 × 256이고 K를 32씩 나누면 A와 B 한 쌍에 32 KiB가 든다. Barrier와 정렬을 고려하기 전에도 stage 다섯 개가 160 KiB를 차지한다.',
  controls: [
    {label: 'Stage당 K', options: ['16', '32', '64'], initial: 1},
    {label: '버퍼링할 stage 수', min: 1, max: 8, initial: 5}
  ],
  height: 284,
  render([index, stages], {rect, line, text, C}) {
    const k = [16, 32, 64][index];
    const operand = 256 * k * 2 / 1024;
    const stage = 2 * operand;
    const total = stages * stage;
    const cap = 228;
    const spare = cap - total;
    let svg = text(19, 18, 'A   256 × ' + k + '   ·   ' + operand + ' KiB', 18, C.blue, 'start', 700);
    svg += text(621, 18, 'B   ' + k + ' × 256   ·   ' + operand + ' KiB', 18, C.teal, 'end', 700);
    // One pair of operand buffers per stage. Width is proportional to bytes.
    const scale = 600 / Math.max(total, cap);
    const w = stage * scale;
    const limit = 20 + cap * scale;
    svg += rect(20, 78, cap * scale, 85, C.faint, C.rule, 0);
    for (let i = 0; i < stages; i++) {
      const x = 20 + i * w;
      svg += text(x + w / 2, 57, 'S' + i, 17, C.ink, 'middle', 600);
      svg += rect(x + 1, 78, w - 2, 42, C.sky, C.blue, 0);
      svg += rect(x + 1, 122, w - 2, 41, C.mint, C.teal, 0);
      svg += text(x + w / 2, 99, 'A', 17, C.blue, 'middle', 700);
      svg += text(x + w / 2, 142, 'B', 17, C.teal, 'middle', 700);
    }
    const ink = spare < 0 ? C.red : C.ink;
    // The capacity marker sits below the buffers, even when a stage straddles it.
    svg += line(20, 172, limit, 172, C.muted, 2);
    if (spare < 0) svg += line(limit, 172, 620, 172, C.red, 5);
    svg += line(limit, 166, limit, 183, ink, 2);
    svg += text(limit, 198, '228 KiB per SM', 17, ink, 'end', 600);
    svg += line(20, 220, 620, 220, C.rule);
    svg += text(20, 251, stages + ' × ' + stage + ' KiB = ' + total + ' KiB', 20, C.ink, 'start', 700);
    svg += text(620, 251, Math.abs(spare) + ' KiB ' + (spare < 0 ? '초과' : '남음'), 20, spare < 0 ? C.red : C.teal, 'end', 700);
    const maximum = Math.floor(cap / stage);
    return {svg, note: 'K = ' + k + '이면 부가 비용을 제외하고 stage 쌍이 최대 ' + maximum + '개 들어간다. 튜닝한 kernel은 K = 32에서 다섯 쌍을 쓴다. 다른 설정은 추정치다.'};
  }
});
