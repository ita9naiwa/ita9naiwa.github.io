GPUFigures.add({
  id: 'c13-warp-slots',
  title: 'Thread 1은 언제 warp 부분합 여덟 개를 모두 읽을 수 있을까?',
  printCaption: '각 warp의 lane 0이 shared memory의 slot에 쓴다. Block barrier 뒤에는 warp 0에서 온 9와 warp 1에서 온 16을 포함해 모든 thread가 여덟 값을 더할 수 있다.',
  controls: [{label: '읽는 시점', options: ['Barrier 전', 'Barrier 후'], initial: 1}],
  height: 353,
  render([ready], {rect, text, arrow, line, path, C}) {
    let svg = text(320, 20, 'Writer thread   ·   lane 0 in each warp', 20, C.ink, 'middle', 650);
    for (let i=0; i<8; i++) {
      const x = 54+76*i, color = [C.blue, C.teal][i] || C.muted;
      svg += text(x, 53, i*32, 20, color, 'middle', 650)
        + arrow(x, 70, x, 96, color)
        + rect(x-35, 101, 70, 69, [C.sky,C.mint][i] || C.faint, C.rule)
        + text(x, 118, 'slot '+i, 16, color)
        + text(x, 148, [9,16][i] || 0, 23, color, 'middle', 700);
      if (ready) svg += line(x, 179, x, 243, color, 2);
    }
    svg += rect(18, 191, 604, 37, ready ? C.teal : C.orange)
      + text(320, 209, ready ? '__syncthreads() complete' : '__syncthreads() pending', 19, C.paper, 'middle', 650);
    if (ready) {
      svg += path('M54 243 H586', C.muted)
        + arrow(320, 243, 320, 267, C.muted)
        + text(320, 288, 'Thread 1이 여덟 slot을 모두 읽는다', 20, C.ink, 'middle', 600)
        + text(320, 326, '9 + 16 + 0 + 0 + 0 + 0 + 0 + 0 = 25', 22, C.teal, 'middle', 650);
    } else {
      svg += text(320, 269, 'Thread 1은 아직 기다려야 한다', 21, C.orange, 'middle', 650)
        + text(320, 305, '위에서 표시한 쓰기가 아직 진행 중일 수 있다.', 19, C.ink);
    }
    return {svg, note: ready
      ? '모든 thread가 같은 덧셈 일곱 번을 반복한다. 덕분에 행 합계 전달을 위한 추가 barrier를 피한다.'
      : '쓰는 thread의 index를 32로 나누면 slot 번호가 된다. Shuffle로 한 warp의 합은 구할 수 있지만 다른 warp가 합을 저장했는지는 보장할 수 없다.'};
  }
});
