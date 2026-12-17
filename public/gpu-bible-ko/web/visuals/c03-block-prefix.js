GPUFigures.add({
  id:'c03-block-prefix',
  title:'Prefix는 어떻게 다음 block에 전달될까?',
  printCaption:'두 local scan은 모두 0에서 시작한다. 저장한 합계에 exclusive scan을 적용하면 block 1의 prefix는 11이다. 이 값을 해당 block의 각 결과에 더하면 위치 4의 합은 0에서 11로 바뀐다.',
  controls:[{label:'첫 입력',min:0,max:9,initial:3}],
  height:375,
  render([first],{text,block,arrow,line,C}){
    const inputs=[[first,1,7,0],[4,1,6,3]];
    const totals=inputs.map(a=>a.reduce((s,v)=>s+v,0));
    let svg='';
    const labels=['입력','Local scan','저장한 합','Prefix','Global scan'];
    [64,116,177,255,340].forEach((y,i)=>{svg+=text(12,y,labels[i],19,C.ink,'start',600);});
    inputs.forEach((a,b)=>{
      const left=151+b*247,mid=left+110,offset=b?totals[0]:0;
      const color=b?C.teal:C.blue,light=b?C.mint:C.sky;
      svg+=text(mid,20,'Block '+b,22,color,'middle',700)
        +block(mid-50,157,100,40,totals[b],color,C.paper,22)
        +block(mid-50,235,100,40,'+ '+offset,b?C.blue:C.faint,b?C.paper:C.ink,21);
      let local=0;
      a.forEach((v,i)=>{
        const x=left+55*i;
        svg+=block(x,44,52,40,v,C.faint,C.ink,21)
          +block(x,96,52,40,local,light,color,21)
          +block(x,320,52,40,local+offset,b&&i===0?C.blue:light,b&&i===0?C.paper:color,21)
          +arrow(mid,279,x+26,316,b?C.blue:C.muted,2);
        local+=v;
      });
    });
    svg+=line(383,6,383,202,C.rule,1,'5 4')
      +arrow(261,200,508,232,C.blue,3)
      +text(239,216,'이전 block 없음',17,C.muted,'end');
    return {svg,note:'Block 0의 합은 '+totals[0]+'. Block 1은 이 값을 [0, 4, 5, 11]의 각 원소에 더한다. Block 1 자체의 합계 14는 다음 block의 prefix에 반영된다.'};
  }
});
