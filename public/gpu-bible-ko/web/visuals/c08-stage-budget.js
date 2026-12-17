GPUFigures.add({
  id: 'c08-stage-budget',
  title: 'SMEM 용량을 지키면서 pipeline으로 latency를 숨길 수 있을까?',
  printCaption: '48 KiB stage 네 개, 32 KiB epilogue, barrier 64 B를 넣으면 3008 B가 남는다. 시간 모델에서는 latency를 숨기려면 다섯 번째 stage가 필요하다.',
  controls: [
    {label: 'BF16 tile 깊이', options: ['K = 32', 'K = 64'], initial: 1},
    {label: 'Stage 수', min: 1, max: 8, initial: 4}
  ],
  height: 343,
  render([depth, stages], {rect, line, dot, text, C}) {
    const bk = depth ? 64 : 32;
    const cap = 227 * 1024, epilogue = 32 * 1024, barriers = 2 * 8;
    const perStage = (128 + 256) * bk * 2;
    const usage = s => epilogue + s * (perStage + barriers);
    const slack = cap - usage(stages);
    const required = Math.ceil((8 + 2) / 2);
    const limit = Math.floor((cap - epilogue) / (perStage + barriers));
    const baseline = 224, py = bytes => baseline - bytes / 1024 * 0.39;
    let svg = text(320, 17, '128 × 256 BF16  ·  ' + (perStage / 1024) + ' KiB/stage  ·  최대 ' + limit + ' stages', 19, C.ink, 'middle', 650);
    for (const [x, color, label] of [[76, C.blue, '용량 충족, stall'], [246, C.teal, '용량 충족, 지연 은닉'], [482, C.red, '용량 초과']]) {
      svg += dot(x, 47, 6, color) + text(x + 13, 47, label, 16, color, 'start', 600);
    }
    // A bar includes both 8-byte barriers, in addition to the A/B tile payload.
    const x = s => 115 + 65 * (s - 1);
    for (let s = 1; s <= 8; s++) {
      const y = py(usage(s)), center = x(s);
      const color = s > limit ? C.red : s >= required ? C.teal : C.blue;
      const pale = s > limit ? C.rose : s >= required ? C.mint : C.sky;
      svg += rect(center - 22, y, 44, baseline - y, s === stages ? color : pale, color, 2, 1.5);
      if (s === stages) svg += rect(center - 20, 230, 40, 25, color);
      svg += text(center, 242, s, 17, s === stages ? C.paper : C.muted, 'middle', 650);
    }
    svg += line(78, baseline, 612, baseline, C.muted);
    svg += line(78, py(cap), 612, py(cap), C.ink, 1.7, '5 4');
    svg += text(67, py(cap) - 10, '227', 17, C.ink, 'end', 650);
    svg += text(67, py(cap) + 10, 'KiB', 16, C.muted, 'end');
    svg += text(67, 242, 'Stages', 16, C.muted, 'end');
    svg += text(320, 278, (perStage * stages / 1024) + ' KiB tiles + 32 KiB epilogue + ' + (stages * barriers) + ' B barriers', 18, C.ink, 'middle', 600);
    const status = slack < 0 ? ' B 초과' : ' B 남음';
    svg += text(320, 316, Math.abs(slack) + status + '  ·  목표 ≥ ' + required + ' stages', 20, slack < 0 ? C.red : stages < required ? C.blue : C.teal, 'middle', 650);
    const note = 'Load와 MMA 시간이 각각 8과 2로 고정되면 목표는 stage 5개다. ' +
      (limit < required ? '이 tile은 4개만 들어간다. K 방향 tile 크기를 줄이면 공간이 생긴다.' : '1~8단계가 모두 들어간다. 모델상 5~8단계에서 latency가 가려진다.');
    return {svg, note};
  }
});
