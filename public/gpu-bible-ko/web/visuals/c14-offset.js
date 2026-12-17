GPUFigures.add({
  id:'c14-offset',
  title:'Cache에 저장한 token의 실제 slot은 어디일까?',
  printCaption:'Token 37은 논리 block 2의 offset 5에 있다. 해당 표 항목은 물리 block 91을 가리키며 offset은 여전히 5다.',
  controls:[{label:'Token index',min:0,max:39,initial:37}],
  height:318,
  render([t],{text,rect,block,arrow,C}){
    const pages=[8,52,91],l=Math.floor(t/16),o=t%16;
    let svg=text(320,20,'Token '+t+' = '+l+' × 16 + '+o,23,C.ink,'middle',650)
      +text(63,57,'Block · tokens',18,C.muted)+text(205,57,'Physical',18,C.muted)
      +text(453,57,'Offset in block',18,C.muted);
    for(let j=0;j<16;j++)svg+=text(288+21*j,83,j,16,j===o?C.orange:C.muted,'middle',j===o?700:500);
    for(let i=0;i<3;i++){
      const y=117+52*i,sel=i===l;
      svg+=block(12,y-20,102,40,'L'+i+'  ·  '+(16*i)+'–'+Math.min(16*i+15,39),sel?C.blue:C.sky,sel?C.paper:C.blue,17)
        +arrow(118,y,148,y,sel?C.blue:C.rule,2)
        +block(154,y-20,102,40,'P'+pages[i],sel?C.teal:C.mint,sel?C.paper:C.teal,20);
      for(let j=0;j<16;j++){
        const k=16*i+j;
        svg+=rect(278+21*j,y-16,19,32,k===t?C.orange:k>=40?C.paper:sel?C.mint:C.faint,k>=40?C.rule:C.teal,2);
      }
    }
    svg+=text(320,266,'P'+pages[l]+'   •   offset '+o+'   •   token '+t,21,C.orange,'middle',650)
      +text(320,298,'P91의 빈칸 여덟 개에는 token 40~47이 들어간다.',19,C.muted);
    return {svg,note:'Token 번호 '+t+'에 대해 16으로 나눈 몫은 '+l+', 나머지는 '+o+'이다. 몫만 block table을 거친다.'};
  }
});
