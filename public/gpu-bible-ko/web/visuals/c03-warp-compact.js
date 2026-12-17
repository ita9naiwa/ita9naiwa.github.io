GPUFigures.add({
  id: 'c03-warp-compact',
  title: 'Atomic 한 번으로 warp 전체의 자리를 예약하는 방법',
  printCaption: 'Lane 1, 4, 5, 9가 조건을 통과했다. Lane 1이 atomic 한 번으로 slot 100~103을 예약하고 네 lane이 rank 순으로 채운다.',
  controls: [
    {label: '조건을 통과한 lane', options: ['1, 4, 5, 9', '2–5', '0, 7, 15, 31', '31', '없음', '네 칸 간격'], initial: 0},
    {label: '초기 counter', min: 0, max: 200, initial: 100}
  ],
  height: 284,
  render([preset, base], {rect, line, text, arrow, C}) {
    const lanes = [[1, 4, 5, 9], [2, 3, 4, 5], [0, 7, 15, 31], [31], [], [0, 4, 8, 12, 16, 20, 24, 28]][preset];
    // Addition keeps the mask unsigned even when bit 31 is set.
    const mask = lanes.reduce((sum, l) => sum + 2 ** l, 0);
    const n = lanes.length;
    const x = l => 25.5 + 19 * l;
    const dst = rank => 320 + (rank - (n - 1) / 2) * Math.min(116, 608 / Math.max(1, n));
    let svg = text(16, 18, 'Ballot  ·  0x' + mask.toString(16).padStart(8, '0'), 18, C.ink, 'start', 600, true);
    svg += text(624, 18, 'popc = ' + n, 18, C.ink, 'end', 600, true);
    for (let l = 0; l < 32; l++) {
      const pass = lanes.includes(l);
      const color = l === lanes[0] ? C.purple : C.blue;
      if (l % 4 === 0 || l === 31) svg += text(x(l), 52, l, 15, C.muted);
      svg += rect(x(l) - 8.5, 68, 17, 26, pass ? color : C.faint, pass ? color : C.rule, 2);
      svg += text(x(l), 81, pass ? 1 : 0, 15, pass ? C.paper : C.muted);
    }
    lanes.forEach((l, rank) => {
      const center = dst(rank);
      const color = rank === 0 ? C.purple : C.blue;
      svg += arrow(x(l), 98, center, 161, color, 2.3);
      svg += rect(center - 35, 166, 70, 34, color);
      svg += text(center, 183, 'L' + l, 17, C.paper, 'middle', 600);
      svg += text(center, 217, '[' + (base + rank) + ']', 17, C.ink, 'middle', 600, true);
    });
    if (!n) svg += text(320, 160, '빈 mask  ·  atomic 생략', 21, C.muted);
    svg += line(16, 238, 624, 238);
    svg += text(16, 262, n ? 'Leader  ·  lane ' + lanes[0] : 'Leader 없음', 18, C.purple, 'start', 600);
    svg += text(624, 262, 'Counter  ' + base + ' → ' + (base + n), 19, C.ink, 'end', 600);
    const rank = Math.min(n - 1, 2);
    const note = n ? 'Lane ' + lanes[rank] + ' 앞에서 조건을 통과한 lane은 ' + rank + '개다. 이 lane은 output[' + (base + rank) +
      ']에 쓴다. 위치는 base + rank로 정한다. 다른 warp는 어떤 순서로든 예약할 수 있다.' : '모든 lane이 조건을 통과하지 못했다. 예약한 출력 slot이 없으므로 counter는 그대로 ' + base + '.';
    return {svg, note};
  }
});
