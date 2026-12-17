GPUFigures.add({
  id: 'c06-stage-budget',
  title: 'Padding을 추가하면 ldmatrix stage가 몇 개 들어갈까?',
  printCaption: 'FP16 행마다 값 여덟 개만큼 padding을 넣으면 여덟 번의 읽기가 서로 다른 bank group에 분산된다. 227 KiB에는 36 KiB stage 여섯 개가 들어간다.',
  controls: [
    {label: 'FP16 행당 padding', options: ['0', '1', '2', '8', '16', '24'], initial: 3},
    {label: '요청한 stage 수', min: 1, max: 8, initial: 7}
  ],
  height: 353,
  render([padding, stages], {rect, text, line, C}) {
    const pad = [0, 1, 2, 8, 16, 24][padding];
    const pitch = 2 * (64 + pad);
    const aligned = pitch % 16 === 0;
    const stageKiB = 2 * 128 * pitch / 1024;
    const limit = 227;
    const maxStages = Math.floor(limit / stageKiB);
    const used = stages * stageKiB;
    const banks = Array(8).fill(0);
    let svg = text(16, 18, 'Pitch ' + pitch + ' B  ·  행마다 16 B chunk 하나', 18, C.ink, 'start', 600);
    svg += text(18, 51, 'Row', 16, C.muted, 'start');
    svg += text(132, 51, 'Byte', 16, C.muted, 'end');
    const cell = 57;
    for (let b = 0; b < 8; b++) {
      svg += text(195 + b * cell, 51, 4 * b + '–' + (4 * b + 3), 15, C.muted);
    }
    for (let r = 0; r < 8; r++) {
      const y = 77 + 21 * r;
      const addr = r * pitch;
      const offset = addr % 16;
      svg += text(34, y, r, 16, C.muted);
      svg += text(132, y, addr, 16, offset ? C.red : C.ink, 'end', 500, true);
      if (offset) {
        svg += rect(168, y - 9, 453, 18, C.rose, 'none', 2);
        svg += text(394, y, offset + ' B만큼 16 B 경계에서 벗어남', 15, C.red, 'middle', 600);
        continue;
      }
      const group = (addr / 16) % 8;
      banks[group]++;
      for (let b = 0; b < 8; b++) {
        svg += rect(168 + b * cell, y - 9, cell - 3, 18, b === group ? C.blue : C.faint, 'none', 2);
      }
    }
    const degree = Math.max(...banks);
    const state = aligned ? degree + (degree === 1 ? ' wavefront' : ' wavefronts') : '정렬 오류';
    svg += text(624, 18, state, 18, !aligned ? C.red : degree === 1 ? C.teal : C.orange, 'end', 600);

    const scale = 608 / Math.max(limit, used);
    svg += line(16, 246, 624, 246);
    svg += text(16, 266, '128 × 64 tile 두 개  ·  ' + stageKiB + ' KiB/stage', 17, C.ink, 'start', 600);
    svg += text(624, 266, '한도 227 KiB', 17, C.muted, 'end');
    svg += rect(16, 287, 608, 24, C.faint, C.rule, 1);
    for (let k = 0; k < stages; k++) {
      const width = stageKiB * scale;
      const color = k < maxStages ? C.teal : C.red;
      svg += rect(16 + k * width, 287, width - 2, 24, color, 'none', 2);
      svg += text(16 + (k + 0.5) * width, 299, k + 1, 16, C.paper, 'middle', 600);
    }
    const boundary = 16 + limit * scale;
    svg += line(boundary, 280, boundary, 317, C.ink, 2);
    svg += text(16, 334, used + ' KiB 요청', 17, used > limit ? C.red : C.teal, 'start', 600);
    svg += text(624, 334, '최대 ' + maxStages + ' stage', 17, C.ink, 'end', 600);
    const note = aligned ? '파란 칸은 bank 네 개로 묶인 group이다. 가장 바쁜 group은 ' + degree +
      (degree === 1 ? '개 행을 처리한다.' : '개 행을 처리한다.') + ' 용량 계산에는 A와 B 저장 공간만 포함했다.'
      : '행 1의 첫 바이트 주소가 ' + pitch + '이므로 16 B 정렬 조건을 어긴다. 메모리가 충분해도 이 layout은 쓸 수 없다.';
    return {svg, note};
  }
});
