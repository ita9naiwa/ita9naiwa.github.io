GPUFigures.add({
  id:'c09-slot-phase',
  title:'입력 slot의 phase는 언제 바뀔까?',
  printCaption:'Tile 0이 slot 0을 반환하면 tile 4가 이를 재사용한다. Slot 네 개를 두 번째 순환할 때 phase가 0에서 1로 바뀐다. Tile 여덟 개가 모두 같은 합에 기여한다.',
  controls:[{label:'K tile',min:0,max:7,initial:4}],
  height:303,
  render([tile],{text,rect,line,arrow,C}){
    const slot=tile%4,phase=tile>>2;
    let svg=text(14,24,'SMEM',20,C.ink,'start',650);
    for(let p=0;p<2;p++)svg+=text(14,75+91*p,'Phase '+p,19,p?C.teal:C.blue,'start',650);
    for(let i=0;i<4;i++){
      const x=170+i*129;
      svg+=text(x,24,'Slot '+i,19,i===slot?C.ink:C.muted,'middle',650)
        +arrow(x,101,x,138,i===slot?C.orange:C.rule,i===slot?3:2);
      for(let p=0;p<2;p++){
        const t=i+4*p,y=75+p*91,ink=p?C.teal:C.blue;
        svg+=rect(x-59,y-23,118,46,t===tile?ink:p?C.mint:C.sky,t===tile?C.orange:'none',5,3)
          +text(x,y,'Tile '+t,20,t===tile?C.paper:ink,'middle',650);
      }
    }
    svg+=line(13,209,626,209,C.rule)+text(14,242,'TMEM',20,C.ink,'start',650)
      +rect(111,219,505,46,C.lilac)+text(364,242,'Accumulator 하나   ·   MMA 32회',20,C.purple,'middle',650)
      +text(320,287,'Tile '+tile+'   ·   K '+64*tile+'–'+(64*tile+63)+'   ·   slot '+slot+'   ·   phase '+phase,19,C.ink,'middle',600);
    return {svg,note:'Tile '+tile+'의 MMA 네 번이 끝난 뒤 commit으로 반환하는 위치는 slot '+slot+'이다. '+(phase?'이 slot이 phase 0에서 담았던 데이터는 tile '+slot+'이다.':'Tile '+(tile+4)+'에서 phase 1에 이 slot을 사용한다.')+' 최종 합은 별도 commit으로 알린다.'};
  }
});
