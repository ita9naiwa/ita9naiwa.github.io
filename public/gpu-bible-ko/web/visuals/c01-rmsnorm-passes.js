GPUFigures.add({
  id: 'c01-rmsnorm-passes',
  title: 'Fusion으로 RMSNorm의 어떤 메모리 접근을 줄일 수 있을까?',
  printCaption: '4096×8192 BF16 tensor에 eager RMSNorm을 적용하면 전체 읽기 네 번과 전체 쓰기 세 번이 필요하다. 8 TB/s에서 이 448 MiB를 전송하는 데 약 58.7 µs가 걸린다.',
  controls: [
    {label: '실행 방식', options: ['Eager', 'Kernel 두 개', 'Fused'], initial: 0},
    {label: 'Hidden size', options: ['4096', '8192', '16384'], initial: 1}
  ],
  height: 244,
  render([mode, width], {rect, line, text, arrow, C}) {
    // Each pair records one full read, plus a full write when present.
    const steps = [
      [['제곱', 'x', 't'], ['행별 scale', 't'], ['x에 scale 적용', 'x', 'u'], ['Weight', 'u', 'y']],
      [['행별 scale 계산', 'x'], ['Scale과 가중치', 'x', 'y']],
      [['Reduction과 scaling이 끝날 때까지 x를 칩에 보관', 'x', 'y']]
    ][mode];
    const cols = [4096, 8192, 16384][width];
    const bytes = 4096 * cols * 2;
    const reads = steps.length;
    const writes = steps.filter(s => s[2]).length;
    const passes = reads + writes;
    const stepWidth = 616 / steps.length;
    let svg = text(16, 19, 'HBM  ·  4096 × ' + cols + ' BF16', 18, C.ink, 'start', 600);
    svg += arrow(409, 9, 409, 29, C.blue, 2.5);
    svg += text(423, 19, '읽기', 17, C.blue, 'start', 600);
    svg += arrow(523, 29, 523, 9, C.teal, 2.5);
    svg += text(537, 19, '쓰기', 17, C.teal, 'start', 600);

    steps.forEach(([name, input, output], j) => {
      const center = 12 + (j + 0.5) * stepWidth;
      const spacing = output ? Math.min(stepWidth * 0.235, 110) : 0;
      for (const [tensor, x, write] of [[input, center - spacing, false], [output, center + spacing, true]]) {
        if (!tensor) continue;
        const ink = write ? C.teal : C.blue;
        svg += rect(x - 30, 47, 60, 36, write ? C.mint : C.sky, ink);
        svg += text(x, 65, tensor, 21, ink, 'middle', 600, true);
        svg += arrow(x, write ? 132 : 86, x, write ? 86 : 132, ink, 3);
      }
      svg += rect(16 + j * stepWidth, 137, stepWidth - 8, 45, C.faint, C.rule);
      svg += text(center, 159, name, 18, C.ink, 'middle', 600);
    });

    const mib = bytes / 2 ** 20;
    svg += line(16, 199, 624, 199);
    svg += text(16, 222, passes + ' × ' + mib + ' MiB = ' + passes * mib + ' MiB', 20, C.ink, 'start', 600);
    svg += text(624, 222, (passes * bytes / 8e6).toFixed(1) + ' µs at 8 TB/s', 20, C.blue, 'end', 600);
    const note = reads + '회 전체 읽기' + ', ' + writes + '회 전체 쓰기' +
      '. 이 전송량 추정에서는 행별 통계, 가중치, 캐시 효과와 kernel launch 비용을 제외했다.';
    return {svg, note};
  }
});
