GPUFigures.add({
  id: 'c05-launch-gaps',
  title: 'Kernel이 빨라졌는데도 GPU가 기다리는 경우',
  printCaption: '3.2 µs 걸리는 kernel을 5 µs마다 발행하면 1.8 µs가 빈다. Kernel 300개를 실행하는 이 모델의 유휴 시간 비율은 35.9%다.',
  controls: [
    {label: 'Kernel 실행 시간', options: ['1 µs', '2 µs', '3.2 µs', '4.5 µs', '5 µs', '7.5 µs'], initial: 2},
    {label: 'Dispatch', options: ['Eager', 'CUDA Graph'], initial: 0}
  ],
  height: 273,
  render([duration, graph], {rect, line, text, dot, arrow, C}) {
    const kernel = [1, 2, 3.2, 4.5, 5, 7.5][duration];
    const dispatch = graph ? 1.5 : 5;
    const overhead = graph ? 10 : 0;
    const period = Math.max(dispatch, kernel);
    const gap = period - kernel;
    const total = 299 * period + kernel + overhead;
    const idle = 100 * (1 - 300 * kernel / total);
    const span = 4 * period + kernel;
    const scale = 494 / span;
    const x = t => 114 + t * scale;
    let svg = text(16, 18, '첫 kernel 5개  ·  단일 stream', 18, C.ink, 'start', 600);
    svg += text(624, 18, gap.toFixed(1) + ' µs 유휴 구간', 18, gap ? C.orange : C.teal, 'end', 600);
    svg += text(16, 69, 'Dispatch', 17, C.blue, 'start', 600);
    svg += text(16, 148, 'GPU', 17, C.teal, 'start', 600);
    svg += line(114, 69, 608, 69);
    for (let i = 0; i < 5; i++) {
      const issued = x(dispatch * i);
      const start = x(period * i);
      svg += dot(issued, 69, 5, C.blue);
      svg += arrow(issued, 77, start, 124, C.blue, 1.8);
      svg += rect(start, 131, scale * kernel - 1, 35, C.teal, 'none', 2);
      svg += text(start + scale * kernel / 2, 148, i + 1, 16, C.paper, 'middle', 600);
      if (gap > 0 && i < 4) svg += rect(start + scale * kernel, 131, scale * gap, 35, C.sand, 'none', 1);
    }
    svg += line(114, 181, 608, 181, C.muted);
    for (let i = 0; i <= 4; i++) {
      const t = span * i / 4;
      svg += line(x(t), 178, x(t), 186, C.muted);
      svg += text(x(t), 201, +t.toFixed(2), 16, C.muted);
    }
    svg += text(16, 201, '시간(µs)', 16, C.muted, 'start');
    svg += line(16, 224, 624, 224);
    svg += text(16, 249, 'Kernel 300개  ·  ' + total.toFixed(1) + ' µs', 20, C.ink, 'start', 600);
    svg += text(624, 249, Math.max(0, idle).toFixed(1) + '% 유휴', 20, C.orange, 'end', 600);
    const note = 'Kernel의 시작 간격은 max(' + kernel + ', ' + dispatch + ') = ' + period + ' µs다. ' +
      (graph ? '전체 step 시간에는 그림의 시작점 이전에 든 graph 시작 시간 10 µs도 포함된다.' :
        '첫 dispatch부터 시간을 재고, 마지막 kernel 뒤에는 유휴 구간을 추가하지 않는다.');
    return {svg, note};
  }
});
