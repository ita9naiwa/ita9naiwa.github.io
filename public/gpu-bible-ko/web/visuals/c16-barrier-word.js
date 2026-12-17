GPUFigures.add({
  id: 'c16-barrier-word',
  title: '32 bit barrier의 phase는 언제 뒤집힐까?',
  printCaption: 'CTA 0과 follower 146개가 도착해도 bit 31은 초기 phase를 유지한다. 마지막 follower가 1을 더하면 phase가 뒤집히고 하위 31 bit가 0으로 초기화된다.',
  controls: [
    {label: 'CTA 0 도착', options: ['처음', '마지막'], initial: 0},
    {label: '도착 수 (총 148개)', min: 0, max: 148, initial: 147}
  ],
  height: 285,
  render([order, arrivals], {rect, text, line, C}) {
    const tag = 2 ** 31;
    const leader = order === 0 ? arrivals > 0 : arrivals === 148;
    const followers = arrivals - Number(leader);
    const added = (leader ? tag - 147 : 0) + followers;
    const done = arrivals === 148;
    const accent = done ? C.teal : C.orange;
    let svg = text(16, 18, 'CTA 0   ' + (leader ? '+ 0x7FFFFF6D' : 'pending'), 18, C.ink, 'start', 600);
    svg += text(624, 18, 'Followers   ' + followers + ' × (+1)', 18, C.ink, 'end', 600);
    for (const epoch of [0, 1]) {
      const value = (epoch * tag + added) >>> 0;
      const hex = '0x' + value.toString(16).toUpperCase().padStart(8, '0');
      const top = 57 + epoch * 91;
      svg += text(16, top, 'Epoch ' + epoch, 17, C.muted, 'start', 600);
      svg += text(321, top, hex, 20, C.ink, 'middle', 700, true);
      svg += text(624, top, 'Phase ' + epoch + ' → ' + (value >>> 31), 18, accent, 'end', 700);
      for (let i = 0; i < 32; i++) {
        const bit = (value >>> (31 - i)) & 1;
        const x = 16 + i * 18 + 5 * Math.floor(i / 4);
        const ink = i === 0 ? C.paper : bit ? C.blue : C.muted;
        svg += rect(x, top + 21, 17, 34, i === 0 ? accent : bit ? C.sky : C.faint, 'none', 2);
        svg += text(x + 8.5, top + 38, bit, 16, ink, 'middle', 700, true);
      }
    }
    svg += line(16, 226, 624, 226, C.rule);
    svg += rect(16, 243, 16, 22, accent, 'none', 2);
    svg += text(42, 254, 'Bit 31', 17, accent, 'start', 700);
    svg += text(624, 254, done ? 'Phase 전환 · 하위 bit 초기화' : '추가 대기 ' + (148 - arrivals) + '개', 19, accent, 'end', 700);
    const note = done
      ? '어느 순서든 기여분의 합은 2^31이다. Epoch 1이 끝나면 unsigned 덧셈에서 overflow가 발생해 word가 0이 된다.'
      : leader
        ? 'CTA 0이 2^31 − 147을 더했다. 마지막 follower가 bit 31로 올림을 만든다. 슬라이더를 148로 옮겨 두 epoch의 올림을 확인해 보자.'
        : 'CTA 0이 없으면 follower가 더할 수 있는 합은 최대 147이다. CTA 148개가 모두 도착할 때까지 최상위 bit는 초기값을 유지한다.';
    return {svg, note};
  }
});
