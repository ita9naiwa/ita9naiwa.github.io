GPUFigures.add({
  id:'c14-ring',full:'ch12-fig01',
  title:'Hop마다 chunk 0은 어디에 있을까?',
  printCaption:'Chunk 0은 세 번의 hop으로 GPU 3에 1 + 10 + 100 + 1000을 누적한다. 다음 세 번은 더하지 않고 완성된 합을 복사한다.',
  controls:[{label:'Hop',min:0,max:6,initial:3}],height:241,
  render([s],{text,block,arrow,path,C}){
    const sums=[1,11,111,1111],current=s%4;
    let svg=text(320,21,s>3?'All-gather · 합 복사':'Reduce-scatter · 한 항 더하기',20);
    for(let i=0;i<4;i++){
      const x=20+i*154,active=i===current,done=s>=3&&(i===3||i<s-3);
      let value=done?1111:active?sums[s]:i>s?10**i:'–';
      svg+=text(x+65,66,'GPU '+i,18,C.muted)
        +block(x,90,129,51,value,done?C.mint:active?C.sky:C.faint,done?C.teal:active?C.blue:C.muted,23);
      if(s&&current===i){
        if(i)svg+=arrow(x-22,116,x-3,116,s>3?C.teal:C.blue,3);
        else svg+=path('M547 143 V164 H85',C.teal,3)+arrow(85,164,85,143,C.teal,3);
      }
    }
    svg+=block(20,183,591,44,!s?'GPU 0에서 시작':s<=3?sums[s-1]+' + '+10**s+' = '+sums[s]:s-2+' GPUs hold 1111',s>3?C.mint:C.sky);
    return {svg,note:s<4?'Chunk 0만 표시했다. 대시는 해당 GPU가 자신의 기여분을 다음 GPU에 넘겼다는 뜻이다. 나머지 chunk 세 개도 병렬로 이동한다.':'완성된 chunk가 GPU 3에서 출발해 ring을 돈다. 여섯 번째 hop이 끝나면 GPU 네 개 모두 이 chunk를 갖는다.'};
  }
});
