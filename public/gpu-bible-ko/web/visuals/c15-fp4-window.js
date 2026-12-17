GPUFigures.add({
  id: 'c15-fp4-window',
  title: '어떤 FP4 MMA 단계가 buffer 경계를 넘을까?',
  printCaption: 'MMA2가 byte 96~143에서 FP4 값 96개를 읽는다. 처음 32 byte는 buffer 0에, 나머지 16 byte는 buffer 1에 있다.',
  controls: [
    {label: 'MMA index', min: 0, max: 7, initial: 2}
  ],
  height: 290,
  render([step], {rect, line, text, C}) {
    // The same 384 bytes viewed as 8 instructions and as 3 buffers.
    const start = 48 * step;
    const buf = Math.floor(start / 128);
    const offset = start % 128;
    const first = Math.min(48, 128 - offset);
    const rest = 48 - first;
    const x = byte => 32 + 1.5 * byte;
    let svg = text(32, 18, '8 × 48 B', 18, C.ink, 'start', 700);
    svg += text(608, 18, 'MMA' + step + '    K [' + 2 * start + ', ' + (2 * start + 96) + ')', 18, C.blue, 'end', 700);
    for (let i = 0; i < 8; i++) {
      const on = i === step;
      svg += rect(x(48 * i) + 1, 41, 70, 38, on ? C.blue : C.faint, on ? C.blue : C.rule, 2);
      svg += text(x(48 * i + 24), 60, i, 18, on ? C.paper : C.muted, 'middle', 600);
    }
    svg += rect(x(start), 80, 72, 43, C.sky, 'none', 0);
    for (let b = 0; b <= 3; b++) {
      const left = x(b * 128);
      svg += line(left, 85, left, 162, C.muted, 1.5, '4 3');
      svg += text(left + (b === 3 ? -5 : 5), 101, 128 * b, 16, C.ink, b === 3 ? 'end' : 'start', 600);
      if (b < 3) svg += text(left + 96, 181, 'Buffer ' + b, 17, C.ink, 'middle', 600);
    }
    for (let i = 0; i < 24; i++) {
      const byte = 16 * i;
      const on = byte >= start && byte < start + 48;
      const ink = byte < start + first ? C.blue : C.orange;
      svg += rect(x(byte) + 1, 123, 22, 35, on ? ink : C.faint, on ? ink : C.rule, 1);
    }
    svg += text(32, 217, '3 × 128 B', 18, C.ink, 'start', 700);
    svg += text(608, 217, 'Block당 16 B', 17, C.muted, 'end');
    svg += line(32, 239, 608, 239, C.rule);
    svg += text(32, 263, 'Buffer ' + buf + ' [' + offset + ', ' + (offset + first) + ')   ' + first + ' B', 18, C.blue, 'start', 700);
    svg += text(608, 263, rest ? '+   Buffer ' + (buf + 1) + ' [0, ' + rest + ')   ' + rest + ' B' : 'No wrap', 18, rest ? C.orange : C.teal, 'end', 700);
    const note = rest
      ? '마지막 ' + rest + ' byte는 다음 buffer에서 온다. Descriptor에서 wrapping을 허용하면 MMA 하나가 두 slice를 모두 읽을 수 있다.'
      : 'FP4 원소 96개가 모두 들어가는 곳은 buffer ' + buf + '이다. MMA2와 MMA5를 비교해 48 byte 읽기가 128 byte 경계를 넘는 두 경우를 확인해 보자.';
    return {svg, note};
  }
});
