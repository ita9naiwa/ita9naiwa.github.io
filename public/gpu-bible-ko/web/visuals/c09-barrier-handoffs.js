GPUFigures.add({
  id: 'c09-barrier-handoffs',
  title: 'Buffer를 넘겨주는 신호는 어느 barrier가 담당할까?',
  printCaption: 'K tile 네 개의 입력 stage를 재사용하려면 tile마다 mma2tma 반환 신호가 한 번씩 필요하다. TMEM accumulator는 네 tile을 처리하는 동안 계속 유지된다.',
  controls: [
    {label: '신호', options: ['tma2mma', 'mma2tma', 'mma2ld', 'ld2mma'], initial: 1},
    {label: '출력당 K tile 수', min: 1, max: 6, initial: 4}
  ],
  height: 301,
  render([signal, count], {rect, line, arrow, text, C}) {
    const names = ['tma2mma', 'mma2tma', 'mma2ld', 'ld2mma'];
    const smem = signal < 2;
    const color = smem ? C.blue : C.teal;
    const fill = smem ? C.sky : C.mint;
    const boxes = [[16, 'TMA'], [265, 'MMA'], [514, 'Epilogue']];
    let svg = '';
    boxes.forEach(([x, label], i) => {
      const involved = smem ? i < 2 : i > 0;
      svg += rect(x, 34, 110, 81, involved ? fill : C.faint, involved ? color : C.rule, 8, 1.5);
      svg += text(x + 55, 74, label, 20, involved ? color : C.muted, 'middle', 650);
    });
    for (let i = 0; i < 4; i++) {
      const from = i < 2 ? 130 : 379, to = from + 131;
      const forward = i % 2 === 0, y = forward ? 48 : 101;
      const stroke = i === signal ? color : C.muted;
      if (i === signal) svg += rect(from + 4, forward ? 6 : 111, 123, 31, fill);
      svg += arrow(forward ? from : to, y, forward ? to : from, y, stroke, i === signal ? 4 : 1.5);
      svg += text(from + 65, forward ? 22 : 127, names[i], 17, stroke, 'middle', i === signal ? 700 : 500, true);
    }
    svg += line(18, 153, 622, 153, C.rule);
    const states = ['A/B 준비', 'A/B 재사용 가능', '출력 준비', 'TMEM 재사용 가능'];
    svg += text(18, 179, states[signal], 20, color, 'start', 700);
    svg += text(621, 179, smem ? 'K tile마다 한 번' : '출력 tile마다 한 번', 18, color, 'end', 600);
    const left = 131, width = 490;
    svg += text(16, 219, 'SMEM', 17, smem ? color : C.muted, 'start', 650);
    svg += text(16, 268, 'TMEM', 17, smem ? C.muted : color, 'start', 650);
    for (let i = 0; i < count; i++) {
      const w = width / count;
      svg += rect(left + i * w, 199, w - 4, 40, smem ? fill : C.faint, smem ? color : C.rule, 5);
      svg += text(left + (i + 0.5) * w - 2, 219, 'K' + i, 18, smem ? color : C.muted, 'middle', 600);
    }
    svg += rect(left, 248, width - 4, 40, smem ? C.faint : fill, smem ? C.rule : color, 5);
    svg += text(left + width / 2 - 2, 268, 'Accumulator 하나로 처리하는 ' + count + (count === 1 ? '개 K tile' : '개 K tile'), 18, smem ? C.muted : color, 'middle', 600);
    const note = [
      'MMA를 발행하는 thread가 이 stage에 예정된 TMA 바이트 전부를 기다린다. K tile마다 A와 B가 함께 full phase 하나를 완료한다.',
      'MMA가 입력을 다 쓰면 commit으로 해당 SMEM stage를 반환한다. 출력 완료는 별도 신호로 알린다.',
      '마지막 K tile 뒤에 commit이 epilogue에 TMEM의 누적 결과를 읽어도 된다고 알린다.',
      '이 예시에서는 epilogue thread 128개가 모두 TMEM을 읽고 신호를 보낸다. 한 phase가 끝나면 다음 출력에서 accumulator를 재사용할 수 있다.'
    ][signal];
    return {svg, note};
  }
});
