GPUFigures.add({
  id:'c12-epilogue',
  title:'왜 fence와 barrier가 모두 필요할까?',
  printCaption:'K2a epilogue에서 데이터를 쓰는 thread는 generic proxy로 값을 저장하고 proxy fence를 발행한다. 이들이 모두 동기화되면 warp 0이 TMA store를 발행한다.',
  steps:['채우기','Fence','동기화','발행'],printStep:3,controls:[],height:238,
  render([],{block,text,line,arrow,C},s){
    let svg='';
    ['SMEM writes','Proxy fence','Barrier','TMA store'].forEach((v,i)=>svg+=text(89+154*i,22,v,17,i<=s?C.ink:C.muted));
    for(let i=0;i<3;i++){
      let y=48+47*i;
      svg+=block(22,y,133,37,'Writer '+i,C.sky,C.blue);
      if(s>0)svg+=arrow(161,y+19,189,y+19,C.blue)+block(194,y,98,37,'Fence',C.mint,C.teal);
      if(s>1)svg+=arrow(300,y+19,388,y+19,C.teal);
    }
    if(s>1)svg+=line(396,44,396,184,C.purple,6);
    if(s>2)svg+=arrow(406,114,480,114,C.purple)+block(488,92,126,43,'Warp 0',C.lilac,C.purple);
    svg+=text(320,210,['Line 1031','Line 1033','Line 1037','Lines 1040–1041'][s],18,C.muted);
    return {svg,note:['대표로 표시한 writer 셋이 같은 shared tile의 서로 다른 부분을 채운다.','각 writer는 async proxy가 자신의 generic 쓰기 이후에 접근하도록 순서를 정한다. Fence만으로는 다른 writer를 기다리지 않는다.','각 writer가 fence를 발행하고 나면 CTA barrier가 epilogue의 모든 writer를 동기화한다.','이제 warp 0이 비동기 전송을 시작할 수 있다. 전송 완료는 별개의 사건이다.'][s]};
  }
});
