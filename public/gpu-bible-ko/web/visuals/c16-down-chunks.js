GPUFigures.add({
  id:'c16-down-chunks',
  title:'출력 한 행을 계산하면서 준비된 chunk를 어떻게 활용할까?',
  printCaption:'Chunk 0을 만드는 producer 37개가 모두 완료를 알리면 CTA는 담당 출력 행에 대응하는 가중치의 첫 3,584열을 해당 chunk와 곱할 수 있다. 네 기여분을 다 더한 뒤 결과를 쓴다.',
  controls:[{label:'순서대로 준비된 chunk 수',min:0,max:4,initial:1}],
  height:325,
  render([ready],{text,rect,block,line,arrow,C}){
    let svg=text(16,21,'148 producer CTAs',20,C.ink,'start',700)
      +text(621,21,'14,336 SwiGLU values',20,C.ink,'end',700);
    for(let j=0;j<4;j++){
      const x=14+154*j, active=j<ready;
      const ink=active?C.teal:C.muted;
      svg+=text(x+75,60,'CTAs '+j*37+'–'+(j*37+36),18,ink,'middle',600)
        +block(x,80,149,37,active?'37 of 37':'< 37',active?C.teal:C.faint,active?C.paper:C.muted,19)
        +text(x+75,139,'Chunk '+j,18,ink,'middle',600);
      if(active)svg+=arrow(x+75,156,x+75,182,C.teal,2.5);
       svg+=rect(x,191,149,50,active?C.sky:C.faint);
      svg+=text(x+75,216,(j*3584).toLocaleString('en-US')+'–'+(j*3584+3583).toLocaleString('en-US'),17,active?C.blue:C.muted,'middle',600);
    }
    svg+=text(320,264,'W₂ 한 행의 열 범위',19,C.ink,'middle',600)
      +text(320,301,ready===4?'네 부분이 모두 준비됐다. 행을 쓴다.':ready===0?'이 행에 쓸 chunk가 아직 없다.':ready+'/4개 부분 결과를 계산할 수 있다',20,ready===4?C.teal:C.blue,'middle',700);
    return {svg,note:'Counter 하나가 producer 37개를 담당한다. CTA 148개 모두 준비된 chunk로 각자 맡은 행을 계산한다. 예에서는 chunk가 index 순으로 준비된다.'};
  }
});
