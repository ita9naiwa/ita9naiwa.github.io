GPUFigures.add({
  id: 'c05-tolerance',
  title: '절대 오차가 같을 때 assert_close가 통과하는 조건',
  printCaption: 'atol = 0.002, rtol = 0.02이면 절대 오차가 0.012일 때 기준값의 크기가 0.5 이상이어야 통과한다. 기준값이 0이면 atol만 적용된다.',
  controls: [
    {label: 'atol', options: ['0', '0.002', '0.005', '0.01', '0.012'], initial: 1},
    {label: 'rtol', options: ['0', '0.005', '0.01', '0.02', '0.04'], initial: 3}
  ],
  height: 325,
  render([absolute, relative], {line, path, text, dot, C}) {
    // Thousandths make the equality case exact at each quarter-step.
    const a = [0, 2, 5, 10, 12][absolute];
    const r = [0, 5, 10, 20, 40][relative];
    const error = 12;
    const x = v => 88 + v * 504;
    const y = e => 233 - e * 3.45;
    const limit = v => a + r * v;
    const cross = (cx, cy) => line(cx - 5, cy - 5, cx + 5, cy + 5, C.red, 3) +
      line(cx - 5, cy + 5, cx + 5, cy - 5, C.red, 3);
    let svg = text(16, 18, '절대 오차  ·  0.012', 18, C.ink, 'start', 600);
    svg += dot(433, 18, 6, C.teal);
    svg += text(446, 18, '통과', 17, C.teal, 'start', 600);
    svg += cross(543, 18);
    svg += text(557, 18, '실패', 17, C.red, 'start', 600);

    const area = 'M' + x(0) + ' ' + y(0) + 'V' + y(limit(0)) + 'L' + x(1) + ' ' + y(limit(1)) + 'V' + y(0) + 'Z';
    svg += path(area, 'none', 0, C.mint);
    for (let e = 0; e <= 50; e += 10) {
      svg += line(x(0), y(e), x(1), y(e));
      svg += text(65, y(e), (e / 1000).toFixed(2), 15, C.muted, 'end');
    }
    svg += line(x(0), y(limit(0)), x(1), y(limit(1)), C.teal, 3);
    svg += line(x(0), y(error), x(1), y(error), C.ink, 1.5, '4 4');
    let passes = 0;
    for (let j = 0; j <= 4; j++) {
      const v = j / 4;
      const pass = error <= limit(v);
      if (pass) passes++;
      svg += pass ? dot(x(v), y(error), 7, C.teal, C.paper, 2) : cross(x(v), y(error));
      svg += text(x(v), 252, v, 16, C.muted);
    }
    svg += text(340, 275, '기준값의 크기', 16, C.muted);
    svg += line(16, 289, 624, 289);
    svg += text(16, 307, '허용치 = ' + a / 1000 + ' + ' + r / 1000 + ' × |ref|', 18, C.teal, 'start', 600);
    svg += text(624, 307, '통과  ' + passes + ' / 5', 18, C.ink, 'end', 600);
    const note = a >= error ? '기준값이 0이어도 절대 허용 오차만으로 이 오차를 허용한다. 경계 위의 점도 통과한다.'
      : r === 0 ? '상대 허용 오차가 0이면 모든 기준값에서 허용치가 같다. 이 오차는 그 한계를 넘는다.'
      : '오차가 색칠한 영역에 들어가는 경계는 |ref| = ' + (error - a) / r + '. 기준값이 0일 때는 오차가 atol 이하여야 한다.';
    return {svg, note};
  }
});
