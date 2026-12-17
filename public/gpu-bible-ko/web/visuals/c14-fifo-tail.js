GPUFigures.add({
  id: 'c14-fifo-tail',
  title: 'Backward 계산이 끝난 뒤 얼마나 더 통신할까?',
  printCaption: 'Gradient가 준비되는 대로 각각 12 ms가 걸리는 전송 네 번을 시작한다. 이 중 30 ms는 backward 계산과 겹친다. 남은 tail은 18 ms이고 전체 시간은 58 ms다.',
  controls: [
    {label: 'Gradient bucket 수', options: ['1', '2', '4', '8'], initial: 2},
    {label: '총 전송 시간', min: 8, max: 64, step: 8, initial: 48, suffix: ' ms'}
  ],
  height: 292,
  render([index, comm], {rect, line, text, C}) {
    const n = 2 ** index;
    const compute = 40;
    const serial = compute + comm;
    const x = t => 109 + t * 505 / serial;
    let finish = 0;
    let svg = text(14, 18, n + (n === 1 ? ' bucket' : ' buckets') + ' × ' + (comm / n) + ' ms per transfer', 17, C.muted, 'start', 600);
    svg += text(621, 18, 'Serial   ' + serial + ' ms', 18, C.ink, 'end', 700);
    svg += text(94, 77, 'Backward', 17, C.blue, 'end', 600);
    svg += text(94, 151, 'AllReduce', 17, C.ink, 'end', 600);
    svg += rect(x(0), 134, x(serial) - x(0), 34, C.faint, 'none', 0);
    for (let i = 1; i <= n; i++) {
      const ready = i * compute / n;
      const start = Math.max(ready, finish);
      finish = start + comm / n;
      const left = x(ready - compute / n);
      const right = x(ready);
      svg += rect(left, 58, right - left, 38, C.sky, C.blue, 0);
      svg += text((left + right) / 2, 77, i, 16, C.blue, 'middle', 700);
      svg += line(right, 96, x(start), 133, C.muted, 1.4);
      // Split a transfer at the compute deadline before painting its two parts.
      if (start < compute) {
        svg += rect(x(start), 134, x(Math.min(compute, finish)) - x(start), 34, C.teal, C.paper, 0);
      }
      if (finish > compute) {
        const cut = Math.max(compute, start);
        svg += rect(x(cut), 134, x(finish) - x(cut), 34, C.orange, C.paper, 0);
      }
    }
    const tail = finish - compute;
    svg += line(x(compute), 50, x(compute), 179, C.ink, 1.5, '4 3');
    svg += text(x(0), 192, '0', 16, C.muted, 'middle', 600);
    svg += text(x(compute) - 5, 192, '40 ms', 17, C.ink, 'end', 600);
    svg += text(Math.min(x(finish) + 4, 560), 192, finish + ' ms', 17, C.orange, 'start', 700);
    svg += line(14, 217, 624, 217, C.rule);
    for (const [left, color, caption] of [[16, C.teal, (comm - tail) + ' ms hidden'], [228, C.orange, tail + ' ms exposed']]) {
      svg += rect(left, 243, 16, 16, color, 'none', 2);
      svg += text(left + 26, 251, caption, 18, color, 'start', 700);
    }
    svg += text(623, 251, finish + ' ms total', 20, C.ink, 'end', 700);
    const note = n === 1
      ? '한 번에 전송하려면 모든 gradient를 기다려야 한다. 같은 데이터를 나눠 보내면 앞쪽 전송은 backward 계산과 겹칠 수 있다.'
      : '선은 각 gradient와 해당 전송을 잇는다. 비스듬한 선은 이전 전송이 아직 진행 중이라는 뜻이다. 이 모델은 bucket별 시작 비용을 무시한다.';
    return {svg, note};
  }
});
