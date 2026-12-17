GPUFigures.add({
  id: 'c06-tma-base',
  title: 'Buffer를 옮기면 TMA는 chunk 0을 어디에 쓸까?',
  printCaption: 'Buffer가 바이트 128에서 시작하면 TMA는 행 9의 chunk 0을 바이트 1,312에 쓴다. 상대 offset에 swizzle을 적용하는 reader는 바이트 1,296의 chunk 3을 읽는다.',
  controls: [
    {label: 'SMEM base', options: ['0 B', '128 B', '256 B', '512 B', '1024 B', '2048 B'], initial: 1},
    {label: 'Row', min: 0, max: 15, initial: 9}
  ],
  height: 300,
  render([baseIndex, row], {rect, text, arrow, line, C}) {
    const base = [0, 128, 256, 512, 1024, 2048][baseIndex];
    const start = base + 128 * row;
    const absoluteKey = (start / 128) % 8;
    const relativeKey = row % 8;
    const match = absoluteKey === relativeKey;
    const actualRead = relativeKey ^ absoluteKey;
    const x = p => 187 + p * 58;
    let svg = text(16, 18, 'SWIZZLE_128B  ·  행 시작 주소 ' + start + ' B', 18, C.ink, 'start', 600);
    svg += text(16, 58, '물리적 slot', 16, C.muted, 'start');
    svg += text(16, 102, 'TMA 쓰기', 17, C.blue, 'start', 600);
    svg += text(16, 186, 'Reader 예상', 17, C.purple, 'start', 600);
    for (let p = 0; p < 8; p++) {
      svg += text(x(p), 58, p, 17, C.muted);
      const selected = p === relativeKey;
      const target = p === absoluteKey;
      // XOR is its own inverse. Label a physical slot with its logical chunk.
      svg += rect(x(p) - 27, 82, 54, 40, target ? C.blue : selected ? C.rose : C.faint, selected && !match ? C.red : 'none');
      svg += text(x(p), 102, 'k' + (p ^ absoluteKey), 18, target ? C.paper : selected ? C.red : C.ink, 'middle', 600);
      svg += rect(x(p) - 27, 166, 54, 40, selected ? C.purple : C.faint);
      svg += text(x(p), 186, 'k' + (p ^ relativeKey), 18, selected ? C.paper : C.ink, 'middle', 600);
    }
    svg += arrow(x(relativeKey), 162, x(relativeKey), 126, match ? C.teal : C.red, 3);
    svg += line(16, 227, 624, 227);
    svg += text(16, 252, '절대 주소 key ' + absoluteKey + '  ·  k0 위치 ' + (start + absoluteKey * 16) + ' B', 17, C.blue, 'start', 600);
    svg += text(624, 252, '상대 주소 key ' + relativeKey + '  ·  읽기 위치 ' + (start + relativeKey * 16) + ' B', 17, C.purple, 'end', 600);
    svg += text(320, 282, match ? '두 key가 같은 slot을 선택한다' : 'Reader가 읽는 값은 k' + actualRead + ' (목표는 k0)',
      18, match ? C.teal : C.red, 'middle', 600);
    const note = 'TMA는 절대 바이트 주소에서 행의 key를 구한다. ' + (match
      ? '시작 주소가 1,024 B의 배수이면 여덟 slot 모두에서 key가 유지된다.'
      : '시작 주소를 1,024 B로 바꿔 offset만 쓰는 reader와 TMA의 결과를 맞춰 보자.');
    return {svg, note};
  }
});
