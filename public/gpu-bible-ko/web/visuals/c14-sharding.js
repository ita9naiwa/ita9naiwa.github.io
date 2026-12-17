GPUFigures.add({
  id:'c14-sharding',
  title:'여전히 모든 rank가 전체 사본을 보유하는 항목은?',
  printCaption:'Rank 여덟 개에서 ZeRO-2는 gradient와 optimizer 상태를 분할하고 가중치는 전부 유지한다. 상주하는 모델 상태의 rank당 크기는 parameter 하나에 평균 3.75 byte다.',
  controls:[{label:'Rank 수',options:['2','4','8','16'],initial:2}],steps:['DDP','ZeRO-1','ZeRO-2','ZeRO-3'],printStep:2,height:246,
  render([k],{text,rect,block,C},s){
    const n=2**(1+k);
    let total=0,svg='';
    [2,2,12].forEach((bytes,i)=>{
      let part=s>=3-i, b=part?bytes/n:bytes,y=20+54*i;
      total+=b;
      svg+=text(20,y+18,['Weights','Gradients','Optimizer'][i],18,C.ink,'start')+rect(131,y,336,36,C.faint)
        +rect(131,y,28*b,36,part?C.teal:C.blue,'none',1)+text(615,y+18,(part?bytes+' / '+n+' = ':'')+b+' B',17,C.ink,'end');
    });
    svg+=block(19,191,600,42,'Per rank  ·  '+total+' B per parameter  ·  '+(7*total)+' GB for 7B',C.sky,C.blue);
    return {svg,note:'파란색은 복제한 상태, 초록색은 shard다. Optimizer의 12 byte에는 FP32 master weight가 포함된다. Activation과 임시 buffer는 별도다.'};
  }
});
