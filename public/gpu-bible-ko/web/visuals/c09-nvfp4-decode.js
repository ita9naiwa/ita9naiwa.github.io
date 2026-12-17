GPUFigures.add({
  id: 'c09-nvfp4-decode',
  title: 'NVFP4 코드 하나를 어떻게 실수로 복원할까?',
  printCaption: 'FP4 코드 0111은 6을 나타낸다. 저장된 scale 80과 tensor encoding scale 64를 적용하면 FP4의 한 단위가 1.25배가 되어 7.5가 복원된다.',
  controls: [
    {label: '4비트 코드 (십진수)', min: 0, max: 15, initial: 7},
    {label: '저장된 block scale', options: ['32', '64', '80', '96', '128', '448'], initial: 2}
  ],
  height: 335,
  render([code, option], {rect, text, dot, line, C}) {
    const sign = code >> 3, exponent = (code >> 1) & 3, fraction = code & 1;
    const magnitude = exponent === 0 ? fraction / 2 : (1 + fraction / 2) * 2 ** (exponent - 1);
    const q = sign ? -magnitude : magnitude;
    const stored = [32, 64, 80, 96, 128, 448][option];
    const encoder = 6 * 448 / 42, scale = stored / encoder;
    const fmt = x => Object.is(x, -0) ? '−0' : String(x).replace('-', '−');
    let svg = text(155, 18, 'E2M1 원소', 19, C.ink, 'middle', 650);
    svg += text(470, 18, '값 16개가 공유하는 scale', 19, C.ink, 'middle', 650);
    for (let i = 0; i < 4; i++) {
      const left = 38 + i * 60;
      const color = i === 0 ? C.purple : i < 3 ? C.blue : C.teal;
      svg += rect(left, 40, 54, 45, color);
      svg += text(left + 27, 62, (code >> (3 - i)) & 1, 24, C.paper, 'middle', 650, true);
    }
    svg += text(65, 104, 'Sign', 16, C.purple, 'middle', 600);
    svg += text(155, 104, 'Exponent', 16, C.blue, 'middle', 600);
    svg += text(245, 104, 'Mantissa', 16, C.teal, 'middle', 600);
    svg += text(155, 143, 'q = ' + fmt(q), 23, C.ink, 'middle', 650);
    svg += line(308, 7, 308, 162, C.rule);
    svg += text(470, 56, 'Tensor max = 42', 18, C.muted);
    svg += text(470, 89, 'Encoding scale = 2688 / 42 = 64', 18, C.ink);
    svg += text(470, 143, stored + ' / 64 = ' + scale, 23, C.teal, 'middle', 650);
    svg += rect(16, 174, 608, 49, C.mint);
    svg += text(320, 199, 'Decoded = ' + fmt(q) + ' × ' + scale + ' = ' + fmt(q * scale), 22, C.teal, 'middle', 700);
    svg += text(320, 249, '이 block에서 표현할 수 있는 값', 17, C.muted, 'middle', 600);
    svg += line(44, 280, 596, 280, C.rule, 2);
    for (const level of [-6, -4, -3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4, 6]) {
      const x = 320 + 46 * level, selected = level === q;
      svg += dot(x, 280, selected ? 9 : 5, selected ? C.teal : C.paper, selected ? C.teal : C.muted, 2);
      if (level % 2 === 0) svg += text(x, 310, fmt(level * scale), 17, C.muted);
    }
    const note = exponent === 0
      ? '지수가 00이면 숨은 선행 1이 없다. Block scale과 tensor scale을 적용하기 전 크기는 가수 비트와 0.5의 곱이다.'
      : '지수 ' + exponent + '의 bias는 1이다. 크기는 (1 + ' + fraction + '/2) × 2^(' + (exponent - 1) + ') = ' + magnitude + '이다. Block scale을 바꾸면 전체 격자가 함께 이동한다.';
    return {svg, note};
  }
});
