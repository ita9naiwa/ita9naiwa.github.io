GPUFigures.add({
  id: 'c13-hint-gap',
  title: 'K2P의 실행 시간 차이는 얼마나 남았을까?',
  printCaption: 'B300 occupancy 실험에서 cuTile과 비교 대상인 Triton의 호출 시간 차이가 46.923 µs에서 5.307 µs로 줄었다. 각 쌍의 행 너비는 모두 4,096열이다.',
  controls: [{label: '표시할 값', options: ['호출당 시간', 'cuTile 추가 시간'], initial: 0}],
  height: 317,
  render([gap], {text, line, rect, dot, C}) {
    const rows = [[70.981,24.058], [43.709,23.923], [29.472,24.165]];
    const x = us => 130+us*5.85;
    let svg = text(14, 19, 'cuTile hint', 18, C.muted, 'start', 650);
    if (gap) {
      svg += text(363, 19, 'cuTile minus Triton (µs)', 19, C.orange, 'middle', 650);
    } else {
      svg += dot(222, 19, 6, C.blue) + text(237, 19, 'Triton', 19, C.blue, 'start', 600)
        + dot(406, 19, 6, C.teal) + text(421, 19, 'cuTile', 19, C.teal, 'start', 600);
    }
    for (let us=0; us<=80; us+=20) {
      svg += line(x(us), 46, x(us), 265, C.rule, 1, '3 3')
        + text(x(us), 289, us+' µs', 16, C.muted);
    }
    rows.forEach(([cutile,triton],i) => {
      const y = 80+i*75;
      svg += text(14, y, ['기본값','2 CTAs','4 CTAs'][i], 19, C.ink, 'start', 650);
      if (gap) {
        svg += rect(x(0), y-13, x(cutile-triton)-x(0), 26, C.orange)
          + text(x(cutile-triton)+11, y, (cutile-triton).toFixed(3), 19, C.orange, 'start', 650);
      } else {
        svg += line(x(triton), y, x(cutile), y, C.muted, 2)
          + dot(x(triton), y, 7, C.blue) + dot(x(cutile), y, 7, C.teal)
          + text(x(triton)-13, y, triton.toFixed(3), 19, C.blue, 'end', 650)
          + text(x(cutile)+13, y, cutile.toFixed(3), 19, C.teal, 'start', 650);
      }
    });
    return {svg, note: gap
      ? 'CTA 네 개를 지정한 hint로 처음 차이의 약 89%를 좁혔다. 이 로그만으로는 register 수의 효과를 따로 알 수 없다.'
      : '선은 같은 실행에서 얻은 측정값을 잇는다. Hint는 SM당 목표 상주 CTA 수를 나타낸다. 컴파일러의 실제 할당은 다를 수 있다.'};
  }
});
