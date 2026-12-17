GPUFigures.add({
  id: 'c13-cutile-k-tail',
  title: 'K가 tile 중간에서 끝나면 cuTile은 무엇을 읽을까?',
  printCaption: 'K = 4000이면 마지막 단계에서 A의 32열과 B의 32행을 쓴다. 양쪽에서 남은 32개 위치는 zero padding으로 채운다.',
  controls: [
    {label: 'Reduction 길이 K', min: 3969, max: 4096, initial: 4000},
    {label: 'K step', options: ['이전', '마지막'], initial: 1}
  ],
  height: 289,
  render([k, last], {rect, line, arrow, text, C}) {
    const steps = Math.ceil(k / 64);
    const step = steps - 2 + last;
    const start = step * 64;
    const valid = Math.min(k - start, 64);
    const zeros = 64 - valid;
    // Scale the 128 x 64, 64 x 256 and 128 x 256 shapes equally.
    const unit = 0.875;
    let svg = text(19, 20, 'K tile ' + (step + 1) + ' of ' + steps + '   (k = ' + step + ')', 19, C.ink, 'start', 700);
    svg += text(620, 20, 'K window [' + start + ', ' + (start + 64) + ')', 18, C.muted, 'end', 600);
    svg += rect(26, 64, 56, 112, C.sand, C.orange, 0);
    svg += rect(26, 64, valid * unit, 112, C.sky, C.blue, 0);
    svg += text(101, 120, '×', 24, C.ink, 'middle', 600);
    svg += rect(122, 92, 224, 56, C.sand, C.orange, 0);
    svg += rect(122, 92, 224, valid * unit, C.sky, C.blue, 0);
    svg += arrow(359, 120, 381, 120, C.ink);
    svg += rect(394, 64, 224, 112, C.mint, C.teal, 0);
    svg += text(506, 119, 'Accumulate', 18, C.teal, 'middle', 700);
    for (const [cx, name, dims] of [[54, 'A', '128 × 64'], [234, 'B', '64 × 256'], [506, 'C', '128 × 256']]) {
      svg += text(cx, 193, name, 19, C.ink, 'middle', 700);
      svg += text(cx, 216, dims, 17, C.muted);
    }
    svg += line(19, 238, 620, 238, C.rule);
    svg += rect(20, 254, 18, 18, C.sky, C.blue, 2);
    svg += text(49, 263, valid + ' valid K positions', 18, C.blue, 'start', 600);
    svg += rect(358, 254, 18, 18, C.sand, C.orange, 2);
    svg += text(387, 263, zeros + ' zero-filled', 18, C.orange, 'start', 600);
    const note = zeros
      ? 'A의 파란 열과 B의 파란 행이 짝을 이룬다. Padding한 항의 곱은 0이며 128 × 256 accumulator의 모양은 그대로다.'
      : last ? 'K가 64의 배수다. 마지막 두 tile이 가득 차서 출력 원소마다 64개 곱이 모두 기여한다.'
             : '끝에서 두 번째 단계는 실제 K 위치 64개를 사용한다. Padding이 필요할 수 있는 경우는 마지막 단계뿐이다.';
    return {svg, note};
  }
});
