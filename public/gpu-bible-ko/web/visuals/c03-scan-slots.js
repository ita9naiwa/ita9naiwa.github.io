GPUFigures.add({
  id:'c03-scan-slots',
  title:'각 입력은 출력의 어느 위치를 차지할까?',
  printCaption:'Lane 4 앞에서 두 lane이 조건을 통과했다. Exclusive sum은 기록할 slot 2를, inclusive sum은 다음 빈 slot 3을 준다. Lane 5와 6이 이 자리를 비워 두므로 lane 7이 쓴다.',
  controls:[{label:'입력',options:['통과 여부','출력 길이'],initial:0}],
  height:312,
  render([mode],{text,block,arrow,C}){
    const a=mode?[2,5,1,4]:[0,1,1,0,1,0,0,1];
    const n=a.length,total=a.reduce((s,v)=>s+v,0);
    const color=[C.blue,C.teal,C.orange,C.purple];
    const span=480/n,cell=480/total;
    let svg='';
    ['Lane','입력','Inclusive','Exclusive','Slot'].forEach((v,r)=>{
      svg+=text(14,[22,64,108,152,252][r],v,20,C.ink,'start',600);
    });
    let prefix=0,rank=0;
    a.forEach((len,i)=>{
      const x=144+i*span,ink=len?color[rank]:C.muted;
      svg+=text(x+span/2,22,i,19,ink,'middle',650)
        +block(x+2,44,span-4,40,len,len?ink:C.faint,len?C.paper:C.muted,21)
        +block(x+2,134,span-4,36,prefix,C.faint,ink,20)
        +text(x+span/2,108,prefix+len,20,ink);
      if(len){
        const left=144+prefix*cell;
        svg+=arrow(x+span/2,171,left+cell*len/2,227,ink,2.5);
        for(let j=0;j<len;j++)
          svg+=block(left+j*cell+1,232,cell-2,40,prefix+j,ink,C.paper,20);
        svg+=text(left+cell*len/2,294,'L'+i,18,ink,'middle',650);
        prefix+=len;
        rank++;
      }
    });
    return {svg,note:mode?'Lane 1은 slot 2부터 값 다섯 개를 쓴다. Inclusive sum인 7이 lane 2가 쓸 수 있는 첫 slot이다.':'입력이 0이면 prefix는 그대로다. 값이 1인 lane만 출력을 쓴다.'};
  }
});
