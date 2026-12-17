GPUFigures.add({
  id:'c13-dumps',
  title:'두 kernel이 같은 복사 경로를 사용했을까?',
  printCaption:'이 장의 dump에서 Triton K3는 cp.async를, Triton K4는 TMA를 쓴다. 정적 opcode 개수는 컴파일 결과의 특성이며 실행 시간 측정값은 아니다.',
  controls:[{label:'비교 대상',options:['Triton','Helion','cuTile'],initial:0}],height:225,
  render([p],{text,rect,block,C}){
    const pairs=[[[0,'cp.async'],[12,'TMA']],[[16,'TMA'],[2,'Both']],[[16,'TMA'],[10,'TMA']]];
    let svg=text(22,23,'SASS의 정적 UTMA 명령어 수',19,C.ink,'start');
    pairs[p].forEach(([count,route],i)=>{
      const y=51+70*i;
      svg+=text(20,y+20,i?'Attention':'GEMM',18,C.muted,'start')+rect(126,y,290,40,C.faint)
        +(count?rect(126,y,290*count/16,40,i?C.teal:C.blue):'')+text(450,y+20,count,21)
        +block(485,y,132,40,route,i?C.mint:C.sky,i?C.teal:C.blue);
    });
    svg+=text(320,197,['같은 도구에서 나온 서로 다른 전송 명령어','Both는 TMA와 cp.async를 모두 사용','두 dump 모두 TMA 사용'][p],18,C.muted);
    return {svg,note:'막대 하나는 컴파일한 dump 하나에서 명령어가 나타난 횟수다. 길이만 보고 loop 반복 횟수나 실제 전송량, 경과 시간을 알 수 없다.'};
  }
});
