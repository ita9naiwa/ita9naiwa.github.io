GPUFigures.add({
  id: 'c07-cta-broadcast',
  title: '미리 가져온 GEMM 입력 하나를 몇 개의 출력이 재사용할까?',
  printCaption: '32 × 32 출력 tile에서 A의 값 하나는 한 행 전체에, B의 값 하나는 한 열 전체에 쓰인다. K = 4096일 때 출력당 입력 load는 평균 256회다.',
  controls: [
    {label: 'CTA 행 수', options: ['4', '8', '16', '32'], initial: 3},
    {label: 'CTA 열 수', options: ['4', '8', '16', '32'], initial: 3}
  ],
  height: 327,
  render([r, c], {rect, line, arrow, text, C}) {
    const m = 4 * 2 ** r, n = 4 * 2 ** c;
    const k = 4096, readsA = k / n, readsB = k / m;
    const size = 224, x = 68, y = 75, w = size / n, h = size / m;
    const row = m / 2 - 1, col = n / 2;
    const sx = x + (col + 0.5) * w, sy = y + (row + 0.5) * h;
    let svg = text(180, 18, 'K 방향의 한 단계', 19, C.ink, 'middle', 600);
    svg += text(sx, 43, 'B[k, n]', 17, C.purple, 'middle', 650);
    svg += arrow(sx, 56, sx, y - 2, C.purple, 2);
    svg += text(34, sy - 21, 'A[m, k]', 16, C.blue, 'middle', 650);
    svg += arrow(15, sy, x - 2, sy, C.blue, 2);
    svg += rect(x, y, size, size, C.faint, 'none', 0);
    svg += rect(x, y + row * h, size, h, C.blue, 'none', 0);
    svg += rect(x + col * w, y, w, size, C.purple, 'none', 0);
    svg += rect(x + col * w, y + row * h, w, h, C.ink, 'none', 0);
    for (let i = 1; i < m; i++) svg += line(x, y + i * h, x + size, y + i * h, C.paper);
    for (let j = 1; j < n; j++) svg += line(x + j * w, y, x + j * w, y + size, C.paper);
    svg += text(180, 315, m + ' × ' + n + '개 출력', 16, C.muted);
    svg += line(313, 9, 313, 313, C.rule);
    svg += text(474, 19, '출력당 GMEM load', 20, C.ink, 'middle', 650);
    svg += text(474, 46, 'K = 4096 전체', 17, C.muted);
    for (const [top, name, uses, reads, color, fill] of [
      [72, 'A', n, readsA, C.blue, C.sky], [161, 'B', m, readsB, C.purple, C.lilac]
    ]) {
      svg += rect(332, top, 285, 75, fill);
      svg += text(474, top + 22, '입력 ' + name + ' 하나 → 출력 ' + uses + '개', 18, color, 'middle', 600);
      svg += text(474, top + 51, '4096 / ' + uses + ' = ' + reads, 20, color, 'middle', 650);
    }
    svg += text(474, 264, 'Shared memory 사용 시', 17, C.muted);
    svg += text(474, 295, '8192 → ' + (readsA + readsB) + ' loads', 23, C.teal, 'middle', 700);
    const note = '이 K 위치에서 각 출력은 두 축의 입력을 하나씩 쓴다. Tile이 넓으면 A를, 높으면 B를 더 많이 재사용한다.';
    return {svg, note};
  }
});
