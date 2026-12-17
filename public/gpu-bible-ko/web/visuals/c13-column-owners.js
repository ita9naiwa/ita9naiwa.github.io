GPUFigures.add({
  id: 'c13-column-owners',
  title: '32열과 257열을 읽는 warp는?',
  printCaption: 'Thread 256개가 한 행을 읽을 때 pass 0에서는 thread 32가 32열을, pass 1에서는 thread 1이 257열을 읽는다. 두 값은 서로 다른 warp에 속한다.',
  controls: [{label: '배정 방식', options: ['Thread별 stride 256', '연속된 16열'], initial: 0}],
  height: 309,
  render([consecutive], {rect, text, line, C}) {
    const threads = [0, 1, 2, 16, 32, 255];
    const x = j => 151 + 85*j;
    let svg = text(320, 21, consecutive ? 'Column = 16 × thread + pass' : 'Column = 256 × pass + thread', 22, C.ink, 'middle', 650);
    for (const [j, n, warp] of [[0,4,0], [4,1,1], [5,1,7]]) {
      const col = warp === 0 ? C.blue : warp === 1 ? C.teal : C.muted;
      svg += line(x(j)-37, 74, x(j+n-1)+37, 74, col, 3)
        + text(x(j)+(n-1)*42.5, 56, 'Warp '+warp, 18, col, 'middle', 650);
    }
    svg += text(18, 95, 'Thread', 18, C.muted, 'start', 600);
    threads.forEach((t,j) => { svg += text(x(j), 95, t, 19, C.ink, 'middle', 600); });
    for (let pass=0; pass<3; pass++) {
      const y = 133+43*pass;
      svg += text(18, y, 'Pass '+pass, 19, C.muted, 'start', 600);
      threads.forEach((t,j) => {
        const c = consecutive ? 16*t+pass : 256*pass+t;
        const hit = c===32 || c===257;
        svg += rect(x(j)-39, y-19, 78, 38, hit ? C.orange : j<4 ? C.sky : j===4 ? C.mint : C.faint)
          + text(x(j), y, c, 20, hit ? C.paper : C.ink, 'middle', hit ? 700 : 500);
      });
    }
    svg += text(320, 263, '선택한 thread와 각 셀의 열 번호', 18, C.muted)
      + text(320, 290, consecutive ? '0이 아닌 두 값 모두 warp 0에 있다' : 'Warp 0에 3이, warp 1에 4가 있다', 20, C.orange, 'middle', 650);
    return {svg, note: consecutive
      ? 'Thread 2와 16은 모두 warp 0에 있다. 이제 이웃한 lane의 시작점은 16열씩 떨어져 있다.'
      : '이웃한 lane이 이웃한 열을 읽는다. Reduction에서 warp 0과 warp 1의 결과를 합쳐야 한다.'};
  }
});
