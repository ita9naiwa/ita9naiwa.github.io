GPUFigures.add({
  id: 'c04-sass-tail',
  title: '@P0 EXIT 후 어느 lane이 load까지 도달할까?',
  printCaption: 'n = 1000이면 CTA 3의 마지막 warp는 인덱스 992부터 시작한다. Lane 7은 바이트 offset 3996에서 원소 999를 읽고 lane 8~31은 종료한다.',
  steps: ['Index', 'Predicate', 'Exit', 'Load'],
  printStep: 3,
  controls: [
    {label: '길이 n', min: 992, max: 1024, initial: 1000},
    {label: 'Lane', min: 0, max: 31, initial: 7}
  ],
  height: 322,
  render([n, lane], {rect, text, line, arrow, C}, step = 0) {
    // Follow the vec_add.cu companion listing for CTA 3, warp 7.
    const tid = 224 + lane;
    const index = 3 * 256 + tid;
    const exit = index >= n;
    const count = n - 992;
    const x = l => 25.5 + l * 19;
    let svg = text(16, 17, 'CTA 3  ·  warp 7  ·  i = 992 + lane', 18, C.ink, 'start', 600);
    svg += text(624, 17, 'Load ' + count + '  ·  Exit ' + (32 - count), 18, C.ink, 'end', 600);
    for (let l = 0; l < 32; l++) {
      const color = l < count ? C.blue : C.orange;
      if (l % 4 === 0 || l === 31) svg += text(x(l), 50, l, 15, C.muted);
      svg += rect(x(l) - 8.5, 66, 17, 22, color, 'none', 2);
    }
    svg += arrow(x(lane), 109, x(lane), 91, C.ink, 2.5);
    const instructions = [
      ['IMAD', 'R9 = 256 × 3 + ' + tid + ' = ' + index],
      ['ISETP.GE.AND', 'P0 = (' + index + ' ≥ ' + n + ') = ' + (exit ? 'true' : 'false')],
      ['@P0 EXIT', exit ? 'Lane ' + lane + ' 종료' : 'Lane ' + lane + ' 계속'],
      ['IMAD.WIDE', exit ? '생략' : 'R2.64 = base + ' + (4 * index) + ' B'],
      ['LDG.E', exit ? '생략' : 'Read 4 B from A[' + index + ']']
    ];
    instructions.forEach(([op, result], j) => {
      const y = 134 + j * 39;
      const active = Math.min(j, 3) === step;
      const skipped = j >= 3 && exit;
      const ink = skipped ? C.muted : exit && j >= 1 ? C.orange : C.blue;
      if (active) svg += rect(16, y - 18, 608, 36, exit && j >= 1 ? C.sand : C.sky);
      svg += text(30, y, op, 17, ink, 'start', 600, true);
      svg += text(222, y, result, 17, skipped ? C.muted : C.ink, 'start', active ? 600 : 500, true);
    });
    svg += line(203, 116, 203, 308);
    const notes = [
      'Thread ' + tid + '의 CTA 3 내 전역 인덱스는 ' + index + '. CTA의 마지막 warp는 인덱스 992~1023을 담당한다.',
      '비교 명령어는 인덱스가 n 이상이면 P0를 설정한다. 주황색 lane은 P0가 설정된 상태다.',
      exit ? 'Lane ' + lane + '의 경우 주소 계산과 메모리 접근을 모두 실행하기 전에 종료한다.' :
        'Predicate가 false인 lane은 ' + lane + '. 종료 명령어 뒤에도 활성 상태가 유지된다.',
      exit ? '선택한 lane은 load를 실행하지 않는다. 인덱스가 ' + n + ' 미만이어야 LDG.E까지 도달한다.' :
        'IMAD.WIDE는 인덱스에 float당 4 B를 곱하고 64비트 기준 주소를 더한다. 이어서 LDG.E가 float 하나를 읽는다.'
    ];
    return {svg, note: notes[step]};
  }
});
