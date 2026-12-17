GPUFigures.add({
  id:'c08-wrap',full:'ch07-fig03',
  title:'Tile 8이 tile 4의 slot을 어떻게 재사용할까?',
  printCaption:'Tile 0, 4, 8은 stage 0을 재사용한다. Consumer는 full barrier의 parity를 번갈아 바꾸며 기다리고 producer는 반대인 empty barrier parity를 쓴다.',
  controls:[{label:'Tile',min:0,max:11,initial:8}],
  height:267,
  render([k],{grid,block,text,arrow,line,C}){
    const stage=k%4,lap=Math.floor(k/4),phase=lap%2;
    let svg=grid(93,48,4,3,78,61,(r,c,x,y)=>{
      const n=4*r+c;
      return block(x,y,72,53,'t'+n,n===k?C.blue:c===stage?C.sky:C.faint,n===k?C.paper:c===stage?C.blue:C.muted,19);
    });
    for(let i=0;i<3;i++)svg+=text(74,74+i*61,'순환 '+i,17,i===lap?C.blue:C.muted,'end',600);
    for(let j=0;j<4;j++)svg+=text(129+78*j,22,'Slot '+j,16,stage===j?C.blue:C.muted,'middle',600);
    svg+=line(420,20,420,232);
    svg+=text(528,31,'Tile '+k+' → slot '+stage,18,C.ink,'middle',600);
    svg+=text(528,86,'Producer · empty',17,C.muted)+block(457,103,142,39,'Parity '+(1-phase),C.sand,C.orange);
    svg+=text(528,178,'Consumer · full',17,C.muted)+block(457,195,142,39,'Parity '+phase,C.mint,C.teal);
    return {svg,note:k<4?'처음 네 tile은 서로 다른 slot을 쓴다. Producer가 처음부터 빈 stage를 확보할 수 있도록 parity 1로 시작한다.':
      'Tile '+k+'에서 반환을 기다려야 하는 이전 tile은 '+(k-4)+'이다. 같은 slot을 재사용할 때마다 각 wait의 parity가 뒤집힌다. 여기 표시된 값은 소프트웨어가 대기에 쓰는 값이다.'};
  }
});
