GPUFigures.add({
  id: 'c13-matmul-step',
  title: 'C[2,257]에 기여하는 입력 tile은?',
  printCaption: '각 띠는 tile 64개로 이루어진다. 흰 선은 B의 띠를 여덟 개씩 나눈다. 1단계에서 주황색 쌍이 출력 tile의 각 원소에 64~127번 곱을 더한다.',
  controls: [{label: 'K step', min: 0, max: 63, initial: 1}],
  height: 361,
  render([k], {rect, text, arrow, line, C}) {
    // Keep one row of A tiles and one column of B tiles in view.
    const start = k*64, end = start+63;
    let svg = text(15, 21, 'A tile row 0', 20, C.blue, 'start', 650)
      + text(620, 21, 'Step '+k+'    ·    K indices '+start+'–'+end, 20, C.ink, 'end', 650)
      + text(15, 117, 'B tile column 1', 20, C.teal, 'start', 650);
    for (let j=0; j<64; j++) {
      svg += rect(16+9.5*j, 41, 8.5, 41, j===k ? C.orange : j<k ? C.blue : C.sky, 'none', 0);
    }
    svg += rect(36, 132, 88, 208, C.mint, 'none', 0)
      + rect(36, 132, 88, 3.25*k, C.teal, 'none', 0)
      + rect(36, 132+3.25*k, 88, 3.25, C.orange, 'none', 0);
    for (let j=8; j<64; j+=8) {
      const y = 132+3.25*j;
      svg += line(36, y, 124, y, C.paper, 1);
    }
    svg += arrow(20.25+9.5*k, 101, 20.25+9.5*k, 82, C.orange, 3)
      + arrow(146, 133.625+3.25*k, 125, 133.625+3.25*k, C.orange, 3);
    const x = 393;
    svg += text(x, 138, 'A (0,'+k+')   ×   B ('+k+',1)', 22, C.orange, 'middle', 650)
      + arrow(x, 160, x, 185, C.orange)
      + rect(175, 191, 436, 84, C.faint, C.rule)
      + text(x, 214, 'C tile (0,1)   ·   128 × 256', 20, C.ink, 'middle', 650)
      + text(x, 249, 'C[2,257]의 tile 내 위치는 (2,1)', 19, C.ink)
      + text(x, 314, (end+1)+' of 4,096 products accumulated', 20, C.blue, 'middle', 600);
    return {svg, note: '각 띠에 tile이 64개 있다. 흰 선은 B의 tile을 여덟 개씩 묶는다. 주황색은 현재 쌍이고 짙은 파란색과 초록색은 완료된 단계다. '+(k===63
      ? '저장하기 전에 마지막 쌍이 K index 4032~4095의 곱을 더한다.'
      : '다음 단계에서는 K index만 바뀐다.')};
  }
});
