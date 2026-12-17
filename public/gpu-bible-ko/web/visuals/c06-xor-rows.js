GPUFigures.add({
  id: 'c06-xor-rows',
  title: 'XOR을 적용하면 각 열은 어디로 갈까?',
  printCaption: '각 칸은 논리적 열이 놓이는 물리적 slot을 나타낸다. 행 2에서는 값이 2인 비트를 반전하므로 slot 0과 2, 1과 3, 4와 6, 5와 7이 맞바뀐다.',
  controls: [
    {label:'Row', min:0, max:7, initial:2},
    {label:'Column', min:0, max:7, initial:0}
  ],
  height: 402,
  render([row, col], {rect, text, C}) {
    let svg=text(358,18,'논리적 열',20,C.ink,'middle',600)
      +text(44,51,'Row',18,C.muted,'middle',600);
    for(let c=0;c<8;++c) {
      const x=84+c*69;
      svg+=text(x+32,51,c,20,c===col ? C.orange : C.muted,'middle',650);
      for(let r=0;r<8;++r) {
        const y=71+r*35;
        const hit=r===row && c===col;
        if(!c) svg+=text(45,y+15,r,19,r===row?C.orange:C.muted,'middle',600);
        svg+=rect(x,y,65,31,hit?C.orange:r===row?C.mint:c===col?C.sky:C.faint,'none',4)
          +text(x+32,y+15,c^r,19,hit?C.paper:r===row?C.teal:c===col?C.blue:C.ink,'middle',hit?700:500);
      }
    }
    const bits=x=>x.toString(2).padStart(3,'0');
    svg+=text(14,379,'Row '+row+'  ⊕  col '+col+'  =  slot '+(row^col),21,C.ink,'start',650)
      +text(620,379,bits(row)+' ⊕ '+bits(col)+' = '+bits(row^col),20,C.orange,'end',600,true);
    return {svg,note:'선택한 행은 처음 여덟 slot을 한 번씩 사용한다. 열 '+col+
      '에서 여덟 행이 사용하는 bank 번호는 순서대로 '+Array.from({length:8},(_,i)=>i^col).join(', ')+'이다.'};
  }
});
