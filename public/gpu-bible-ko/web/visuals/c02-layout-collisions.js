GPUFigures.add({
  id: 'c02-layout-collisions',
  title: '두 좌표의 offset이 같아도 size와 cosize가 같을 수 있을까?',
  printCaption: '화살표를 두 개씩 따라가 보자. 행을 바꿔도 0이 더해져 열 0의 두 행은 모두 offset 0에, 열 1의 두 행은 모두 offset 3에 놓인다. 1번과 2번 칸이 비어 있으므로 네 좌표가 네 칸 중 두 칸만 차지한다.',
  controls: [
    {label: '행 stride', min: 0, max: 3, initial: 0},
    {label: '열 stride', min: 0, max: 3, initial: 3}
  ],
  height: 264,
  render([dm, dn], {rect, line, text, arrow, C}) {
    const offsets = [0, dm, dn, dm + dn];
    const cosize = 1 + dm + dn;
    const hits = Array(cosize).fill(0);
    for (const k of offsets) hits[k]++;
    const unique = hits.filter(n => n > 0).length;
    const pitch = Math.min(145, 616 / cosize);
    const slotX = k => 320 + (k - (cosize - 1) / 2) * pitch;
    let svg = text(16, 18, 'Shape (2, 2)  ·  size = 4', 18, C.ink, 'start', 600);
    svg += text(624, 18, 'offset = ' + dm + ' × m + ' + dn + ' × n', 18, C.blue, 'end', 600);

    const taken = Array(cosize).fill(0);
    offsets.forEach((k, i) => {
      const x = 89 + i * 154;
      const coord = '(' + (i % 2) + ', ' + Math.floor(i / 2) + ')';
      const color = hits[k] > 1 ? C.orange : C.teal;
      svg += rect(x - 61, 45, 122, 36, C.sky, C.blue);
      svg += text(x, 63, coord, 18, C.blue, 'middle', 600, true);
      // Separate incoming arrowheads so aliases remain visible at stride zero.
      const spread = (taken[k]++ - (hits[k] - 1) / 2) * 22;
      svg += arrow(x, 84, slotX(k) + spread, 154, color, 2.5);
    });
    hits.forEach((count, k) => {
      const x = slotX(k);
      const color = count === 0 ? C.muted : count === 1 ? C.teal : C.orange;
      const fill = count === 0 ? C.faint : count === 1 ? C.mint : C.sand;
      svg += rect(x - pitch / 2 + 4, 158, pitch - 8, 35, fill, count ? color : C.rule);
      svg += text(x, 175, k, 19, color, 'middle', 600);
      svg += text(x, 209, count ? count + (count === 1 ? ' hit' : ' hits') : '빈칸', 16, color);
    });
    svg += line(16, 228, 624, 228);
    const compact = unique === 4 && cosize === 4;
    svg += text(16, 247, 'cosize = ' + cosize, 18, C.ink, 'start', 600);
    svg += text(624, 247, compact ? 'Compact' : unique + ' distinct offset' + (unique === 1 ? '' : 's') + ' for 4 cells',
      18, compact ? C.teal : C.orange, 'end', 600);
    const note = compact ? 'Offset 0~3을 한 번씩 쓴다. 두 stride를 맞바꾸면 compact layout을 유지하면서 저장 순서를 바꿀 수 있다.'
      : '마지막 offset은 ' + (cosize - 1) + ', 따라서 cosize는 ' + cosize + '. ' +
        (unique < 4 ? '여러 좌표가 같은 offset을 가리킨다. Stride를 (1, 2)로 바꿔 보자.' : '모든 칸의 위치는 서로 다르지만 쓰지 않는 offset이 있어 빈칸이 남는다.');
    return {svg, note};
  }
});
