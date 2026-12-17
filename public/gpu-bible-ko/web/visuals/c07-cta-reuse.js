GPUFigures.add({
  id: 'c07-cta-reuse',
  title: 'CTA 순서에 따라 필요한 입력 tile 수가 어떻게 달라질까?',
  printCaption: 'K 방향 tile이 9개일 때 row-major 순서의 첫 9개 CTA는 서로 다른 입력 tile 90개를 사용한다. 출력 행을 3개씩 묶으면 54개로 줄어든다.',
  controls: [
    {label: '한 묶음의 행 수', options: ['1', '2', '3', '4', '8', '9'], initial: 2},
    {label: '첫 CTA 수', min: 1, max: 18, initial: 9}
  ],
  height: 350,
  render([choice, count], {rect, text, line, C}) {
    const group = [1, 2, 3, 4, 8, 9][choice];
    const side = 9, kTiles = 9, pitch = 24;
    let svg = line(320, 10, 320, 308, C.rule);
    function drawOrder(cx, rows, label) {
      const origin = cx - 94;
      const order = new Map(), a = new Set(), b = new Set();
      for (let bid = 0; bid < count; bid++) {
        const firstRow = Math.floor(bid / (side * rows)) * rows;
        const h = Math.min(side - firstRow, rows);
        const local = bid % (side * rows);
        const m = firstRow + local % h, n = Math.floor(local / h);
        order.set(m * side + n, bid + 1);
        a.add(m);
        b.add(n);
      }
      svg += text(cx, 17, label, 20, C.ink, 'middle', 650);
      svg += text(origin - 18, 48, 'B', 17, C.purple, 'middle', 700);
      svg += text(origin - 43, 80, 'A', 17, C.teal, 'middle', 700);
      for (let i = 0; i < side; i++) {
        svg += rect(origin + i * pitch, 40, 22, 16, b.has(i) ? C.purple : C.faint, 'none', 2);
        svg += rect(origin - 26, 68 + i * pitch, 16, 22, a.has(i) ? C.teal : C.faint, 'none', 2);
        for (let j = 0; j < side; j++) {
          const x = origin + j * pitch, y = 68 + i * pitch;
          const rank = order.get(i * side + j);
          const last = rank === count;
          svg += rect(x, y, 22, 22, last ? C.blue : rank ? C.sky : C.faint, 'none', 2);
          if (rank) svg += text(x + 11, y + 11, rank, 15, last ? C.paper : C.blue, 'middle', 650);
        }
      }
      const unique = (a.size + b.size) * kTiles;
      svg += text(cx, 304, '(' + a.size + ' A + ' + b.size + ' B) × 9 = ' + unique, 19, C.ink, 'middle', 600);
      return unique;
    }
    const base = drawOrder(160, 1, 'Row-major');
    const grouped = drawOrder(480, group, '한 묶음에 ' + group + (group === 1 ? '행' : '행'));
    svg += text(320, 335, '처음 ' + count + (count === 1 ? '개 출력 tile에 필요한 서로 다른 입력 tile 수' : '개 출력 tile에 필요한 서로 다른 입력 tile 수'), 18, C.blue, 'middle', 600);
    const note = '사용하는 행마다 A tile 9개, 열마다 B tile 9개가 필요하다. ' +
      base + ' → ' + grouped + '는 이 묶음 안에서 입력을 완전히 재사용할 때 중복을 제외한 입력 tile 수의 변화다.';
    return {svg, note};
  }
});
