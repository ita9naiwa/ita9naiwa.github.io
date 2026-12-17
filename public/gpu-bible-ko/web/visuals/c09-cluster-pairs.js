GPUFigures.add({
  id:'c09-cluster-pairs',
  title:'해당 cluster rank의 곱셈은 어느 CTA가 발행할까?',
  printCaption:'각 상자는 4 × 4 cluster에서 CTA 한 쌍을 감싼다. Rank 5는 같은 행의 짝수 rank인 leader 4와 곱셈을 공유한다.',
  controls:[{label:'Cluster rank',min:0,max:15,initial:5}],
  height:303,
  render([r],{rect,text,C}){
    const x=r%4,y=r>>2, leader=r&~1;
    let svg='';
    for(let i=0;i<4;i++){
      svg+=text(106+75*i,24,'x='+i,18,i===x?C.blue:C.muted,'middle',600)
        +text(34,78+55*i,'y='+i,18,i===y?C.blue:C.muted,'middle',600);
      for(let j=0;j<2;j++){
        const rank=4*i+2*j,focus=rank===leader;
        const left=74+150*j,top=55+55*i;
        svg+=rect(left,top,140,46,focus?C.sky:C.faint,focus?C.blue:C.rule,7,focus?2:1);
        for(let k=0;k<2;k++){
          const cx=left+32+75*k;
          if(rank+k===r)svg+=rect(cx-25,top+5,50,36,C.blue);
          svg+=text(cx,top+23,rank+k,21,rank+k===r?C.paper:C.ink,'middle',650);
        }
      }
    }
    svg+=text(505,51,'선택한 rank',19,C.muted)
      +text(505,87,r+' = '+x+' + 4 × '+y,22,C.blue,'middle',700)
      +text(505,136,'짝',19,C.muted)
      +text(505,171,r+' ⊕ 1 = '+(r^1),22,C.ink,'middle',650)
      +rect(393,207,224,58,C.mint)
      +text(505,236,'CTA '+leader+'에서 MMA 발행',19,C.teal,'middle',650)
      +text(320,286,'왼쪽의 짝수 rank가 두 CTA를 위해 MMA 하나를 발행한다.',18,C.muted);
    return {svg,note:'Rank '+leader+', rank '+(leader+1)+'의 공통 좌표는 y = '+y+'이다. 최하위 비트를 뒤집으면 x만 1만큼 바뀌고 y는 그대로다.'};
  }
});
