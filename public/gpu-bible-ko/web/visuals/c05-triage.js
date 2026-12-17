GPUFigures.add({
  id:'c05-triage',full:'ch11-fig02',
  title:'두 memory-bound kernel에서 무엇부터 바꿔야 할까?',
  controls:[{label:'예제',options:['A · copy','D · strided'],initial:1}],
  steps:['SM vs DRAM','Sectors','첫 실험'],printStep:1,
  printCaption:'A와 D 모두 DRAM throughput이 높다. Lane 32개가 각각 4 B를 읽을 때 A는 sector 네 개를 요청한다. D는 같은 양의 유효 데이터를 위해 sector 16개를 요청한다.',
  height:226,
  render([k],{rect,text,block,grid,line,C},step) {
    const sm=k?20:8,dram=k?78:91,n=k?16:4;
    let svg=text(12,18,'Kernel '+(k?'D':'A')+'  ·  '+(k?600:420)+' μs',18,C.ink,'start',600);
    ['SM','DRAM'].forEach((label,i)=>{
      const value=i?dram:sm,y=65+50*i;
      svg+=text(12,y,label,17,C.muted,'start')+rect(81,y-12,191,24,C.faint);
      svg+=rect(81,y-12,1.91*value,24,i?C.blue:C.muted);
      svg+=text(321,y,value+'%',17,C.ink,'end',600);
    });
    svg+=text(170,166,'Throughput / peak',16,C.muted);
    svg+=line(337,15,337,202);
    if(!step)svg+=block(356,65,267,82,'메모리 병목 후보',C.sky,C.blue,20);
    else {
      svg+=text(492,25,n+' sectors/request',18,C.ink,'middle',600);
      svg+=grid(370,58,8,2,31,39,(r,c,x,y)=>rect(x,y,27,34,r*8+c<n?(k?C.orange:C.teal):C.faint));
      svg+=text(492,159,step===1?n+' × 32 B = '+32*n+' B':k?'Lane 주소 수정':'전송 바이트 수 줄이기',18,k?C.orange:C.teal,'middle',600);
    }
    return {svg,note:step===0?'두 kernel 모두 DRAM을 많이 쓴다. 대역폭 사용률만으로는 전송한 바이트가 실제로 쓰이는지 알 수 없다.':
      step===1?'유효 데이터 128바이트를 얻기 위해 '+(k?'D는 필요한 양의 네 배에 해당하는 sector를 요청한다.':'A는 이미 sector 네 개의 모든 바이트를 활용한다.'):
      k?'인접한 lane이 인접한 주소를 읽게 하자. Kernel 시간을 재기 전에 요청당 sector 수부터 다시 확인하자.':'중간 tensor 하나를 없애 보자. 바이트 수를 확인하고 profiler 없이 다시 측정하자.'};
  }
});
