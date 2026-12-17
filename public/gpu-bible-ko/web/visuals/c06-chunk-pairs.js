GPUFigures.add({
  id: 'c06-chunk-pairs',
  title: '16 B chunk를 통째로 옮기기',
  printCaption: '5와 XOR하면 chunk 0과 5, 1과 4, 2와 7, 3과 6이 맞바뀐다. Chunk 2가 slot 7로 가도 그 안의 세 번째 FP16 값은 여전히 세 번째다.',
  controls: [
    {label: 'Row', min:0, max:7, initial:5},
    {label: 'Chunk', min:0, max:7, initial:2}
  ],
  height: 336,
  render([r,k], {rect, text, line, path, C}) {
    const slot = r^k, cx=i=>49+77*i;
    let svg = text(13,19,'논리적 chunk 배치 · 행 '+r,20,C.ink,'start',650)
      +text(624,19,'Chunk마다 FP16 값 8개',18,C.muted,'end');
    // Nonselected connections first, so the selected path is never obscured.
    for(const i of [...Array(8).keys()].filter(i=>i!==k).concat(k)) {
      const x=cx(i), y=cx(i^r), selected=i===k;
      const d='M'+x+' 92 C'+x+' 145 '+y+' 145 '+y+' 200';
      if(selected) svg+=path(d,C.paper,8);
      svg+=path(d,selected?C.orange:'#91a6be',selected?4:1.8)
        +text(x,54,'k'+i,20,selected?C.orange:C.blue,'middle',650)
        +text(y,239,'k'+i,20,selected?C.orange:C.teal,'middle',650)
        +text(y,270,i^r,20,selected?C.orange:C.muted,'middle',650);
      for (const [left,top,tint] of [[x-35,68,C.sky],[y-35,196,C.mint]]) {
        svg+=rect(left,top,70,24,selected?C.sand:tint,selected?C.orange:C.muted,3,selected?2:1);
        for (let j=1;j<8;++j) svg+=line(left+j*8.75,top,left+j*8.75,top+24,selected?C.orange:C.rule);
        if(selected) svg+=rect(left+17.5,top,8.75,24,C.orange,'none',0);
      }
    }
    const src=r*64+8*k+2, dst=r*64+8*slot+2;
    svg+=text(12,311,'물리적 slot   '+k+' ⊕ '+r+' = '+slot,20,C.ink,'start',620)
      +text(627,311,'Element offset   '+src+' → '+dst,20,C.orange,'end',650);
    return {svg,note:'Chunk '+k+'의 위치는 slot '+slot+'이다. 그 안에서 index가 2인 원소는 열 '+(8*k+2)+
      '에서 열 '+(8*slot+2)+'로 옮겨진다. 같은 XOR을 다시 적용하면 slot '+slot+'에 대응하는 원래 위치는 chunk '+k+'이다.'};
  }
});
