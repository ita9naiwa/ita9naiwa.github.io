GPUFigures.add({
  id: 'c10-residual-gradient',
  title: 'Backward에서 residual gradient를 빠뜨리면?',
  printCaption: '정규화 경로는 [1, -1]을, residual 경로는 [-1, 0]을 더한다. x와 r 모두 두 경로의 gradient를 합친 [0, -1]을 받는다.',
  controls: [
    {label: 'Upstream gy[0]', options: ['−2', '−1', '0', '1', '2'], initial: 4},
    {label: 'Upstream gh[0]', options: ['−2', '−1', '0', '1', '2'], initial: 1}
  ],
  height: 326,
  render([i, j], {rect, line, arrow, dot, text, C}) {
    const gy = i - 2, gh = j - 2;
    // At h = w = [1,1] and epsilon = 0, the RMSNorm Jacobian subtracts the row mean.
    const viaY = gy / 2, combined = viaY + gh;
    const fmt = n => String(n).replace('-', '−');
    const vec = (x, y) => '[' + fmt(x) + ', ' + fmt(y) + ']';
    let svg = text(320, 19, '한 행  ·  h = x + r = [1, 1]  ·  w = [1, 1]  ·  ε = 0', 19, C.ink, 'middle', 600);
    for (const [x, label, value, op, result, color, fill] of [
      [146, 'gy', gy, 'RMSNorm backward', vec(viaY, -viaY), C.blue, C.sky],
      [494, 'gh', gh, 'Residual 경로', vec(gh, 0), C.teal, C.mint]
    ]) {
      svg += rect(x - 113, 48, 226, 42, fill);
      svg += text(x, 69, label + ' = ' + vec(value, 0), 20, color, 'middle', 650, true);
      svg += line(x, 90, x, 104, color, 2);
      svg += text(x, 119, op, 18, color, 'middle', 600);
      svg += arrow(x, 134, x, 154, color, 2);
      svg += rect(x - 113, 157, 226, 42, fill, color, 6);
      svg += text(x, 178, result, 22, color, 'middle', 650, true);
    }
    svg += arrow(260, 178, 296, 178, C.blue, 2.5) + arrow(380, 178, 344, 178, C.teal, 2.5);
    svg += dot(320, 178, 21, C.ink) + text(320, 178, '+', 26, C.paper, 'middle', 650);
    svg += arrow(320, 199, 320, 231, C.ink, 2.5);
    svg += text(320, 253, 'dx = dr = ' + vec(combined, -viaY), 23, C.ink, 'middle', 700, true);
    svg += text(320, 300, 'gh를 빼면 두 값 모두 ' + vec(viaY, -viaY), 19, gh ? C.red : C.muted, 'middle', 600);
    const note = gh === 0
      ? 'Residual 경로의 기여분은 0이다. gy[0]을 바꾸면 정규화 계수를 통해 두 좌표가 모두 어떻게 변하는지 살펴보자.'
      : (combined === 0 ? '좌표 0에서는 두 경로의 값이 서로 상쇄된다. ' : '') + 'gh를 빼면 dx[0]과 dr[0]의 변화량은 ' + fmt(-gh) + '이다. h = x + r이므로 두 입력 모두 두 경로의 합을 받는다.';
    return {svg, note};
  }
});
