GPUFigures.add({
  id: 'c04-fence-order',
  title: 'Copy engine이 여전히 6을 읽을 수 있을까?',
  printCaption: 'Proxy fence보다 먼저 barrier를 두면 thread 77이 쓰기에 fence를 적용하기 전에 thread 0이 bulk store를 발행할 수 있다. 이때 copy engine은 여전히 6을 읽을 수 있다.',
  controls: [{label: '순서', options: ['Barrier 먼저', 'Fence 먼저'], initial: 0}],
  height: 347,
  render([safe], {text, arrow, block, line, C}) {
    const x = [133, 342, 541];
    let svg = arrow(18, 44, 18, 296, C.muted, 2);
    ['Thread 77', 'Thread 0', 'Copy engine'].forEach((name, i) => {
      svg += text(x[i], 20, name, 21, C.ink, 'middle', 650)
        + line(x[i], 42, x[i], 295, C.rule, 2, '5 4');
    });
    const store = 63, fence0 = safe ? 109 : 164;
    const fence77 = safe ? 144 : 274, barrier = safe ? 196 : 116;
    const issue = safe ? 256 : 218;
    svg += block(39, store-18, 188, 36, 'tile[77] = 7', C.sky, C.blue, 20)
      + block(x[1]-86, fence0-18, 172, 36, 'Proxy fence', C.mint, C.teal, 19)
      + block(x[0]-86, fence77-18, 172, 36, 'Proxy fence', safe ? C.mint : C.rose, safe ? C.teal : C.red, 19)
      + block(39, barrier-17, 389, 34, 'CTA barrier', C.lilac, C.purple, 20)
      + block(x[1]-86, issue-18, 172, 36, 'Store 발행', C.sky, C.blue, 19)
      + arrow(429, issue, 454, issue, C.ink, 2.5)
      + block(456, issue-18, 170, 36, safe ? '7 읽기' : '6 가능',
        safe ? C.mint : C.rose, safe ? C.teal : C.red, 20);
    svg += text(320, 323, safe ? '두 fence 모두 끝난 뒤 store가 시작된다.'
      : 'Thread 77의 fence 실행이 늦을 수 있다.', 20, safe ? C.teal : C.red, 'middle', 650);
    return {svg, note: safe ? 'CTA barrier 덕분에 모든 쓰기 thread가 자기 쓰기에 fence를 적용한 뒤에야 thread 0이 store를 발행할 수 있다.'
      : '시간은 아래로 흐른다. 이 스케줄에서 thread 0의 fence는 자신의 쓰기 순서만 보장한다. Thread 77은 아직 fence를 발행하지 않았다.'};
  }
});
