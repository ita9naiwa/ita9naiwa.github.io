GPUFigures.add({
  id: 'c06-distinct-words',
  title: 'Wavefront 세 개로 요청 여덟 개 처리하기',
  printCaption: 'Word 0을 한 번 읽어 lane 0~3에 전달한다. 같은 wavefront에서 bank 1은 word 1을 제공한다. 서로 다른 word 다섯 개 중 세 번째 차례까지 가는 것은 word 64뿐이다.',
  controls: [{label: 'Wavefront', options: ['전체','1','2','3'], initial: 0}],
  height: 352,
  render([pass], {text, rect, line, C}) {
    const words = [0,0,0,0,32,64,1,33];
    const banks = [0,1].map(b => [...new Set(words.filter(w => w%32===b))]);
    const cycle = w => 1 + banks[w%32].indexOf(w);
    const active = w => !pass || pass===cycle(w);
    let svg = text(85, 25, 'Lane', 19, C.ink, 'end', 600)
      + text(85, 65, 'Word', 19, C.ink, 'end', 600);
    words.forEach((w,i) => {
      const x=104+i*65, show=active(w);
      svg += text(x+30, 25, i, 19, show ? C.ink : C.muted, 'middle', 600)
        + rect(x, 46, 60, 38, show ? (w%2 ? C.mint : C.sky) : C.faint, C.rule)
        + text(x+30, 65, w, 20, show ? (w%2 ? C.teal : C.blue) : C.muted, 'middle', 650);
    });
    svg += line(107, 94, 355, 94, C.blue, 2) + line(107, 89, 107, 99, C.blue, 2)
      + line(355, 89, 355, 99, C.blue, 2) + text(231, 115, 'Broadcast 한 번', 18, C.blue, 'middle', 600)
      + text(10, 157, 'Wavefront', 18, C.ink, 'start', 650);
    for (let b=0; b<2; ++b) {
      const x=126+253*b, ink=b ? C.teal : C.blue;
      svg += text(x+120, 157, 'Bank ' + b, 21, ink, 'middle', 700);
      for(let t=1; t<=3; ++t) {
        const w = banks[b][t-1], y=176+56*(t-1), hit = !pass || pass===t;
        if(b===0) svg += text(53,y+23,t,21,hit ? C.ink : C.muted,'middle',650);
        if(w===undefined) {
          svg += text(x+120,y+23,'Idle',19,C.muted);
          continue;
        }
        const receivers = w===0 ? 'lanes 0–3' : 'lane ' + words.indexOf(w);
        svg += rect(x,y,240,46,hit ? (b ? C.mint : C.sky) : C.faint, hit ? ink : C.rule,6)
          + text(x+120, y+23, 'Word '+w+'  →  '+receivers,19,hit ? ink : C.muted,'middle',600);
      }
    }
    return {svg,note:[
      'Bank 0은 서로 다른 word 세 개를, bank 1은 두 개를 처리한다. 두 bank가 병렬로 동작하므로 wavefront는 세 개면 충분하다.',
      '네 lane이 word 0을 함께 받는 동안 lane 6이 bank 1에서 word 1을 받는다.',
      'Lane 4와 7이 서로 다른 bank에서 각각 word 32와 33을 받는다.',
      'Lane 5에 아직 word 64가 필요하다. Bank 1은 이미 두 word를 모두 전달했다.'
    ][pass]};
  }
});
