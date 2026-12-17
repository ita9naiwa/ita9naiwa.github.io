GPUFigures.add({
  id:'c12-warp-roles',full:'ch13-fig04',
  title:'K4에서 다음 작업을 넘겨받는 warp는 무엇일까?',
  printCaption:'Warp 5가 SMEM에 입력을 채우고, warp 4가 MMA를 발행해 TMEM에 결과를 쌓으면 warp 0~3이 accumulator를 읽어 낸다. Accumulator stage가 두 개라 서로 다른 tile을 겹쳐 처리할 수 있다.',
  steps:['불러오기','곱하기','읽어 내기','겹치기'],printStep:3,controls:[],height:232,
  render([],{text,block,arrow,C},s){
    const jobs=['Load','MMA','Store'],warps=['Warp 5','Warp 4','Warps 0–3'];
    let svg='';
    jobs.forEach((job,i)=>{
      let x=16+222*i, live=s===i||s===3&&i>0;
      svg+=text(x+81,31,warps[i],19,live?C.blue:C.muted)
        +block(x,56,162,55,job,live?C.blue:C.faint,live?C.paper:C.muted,22)
        +text(x+81,143,live?s===3&&i===1?'Tile i + 1':'Tile i':'',18,C.blue);
      if(i<2)svg+=arrow(x+170,84,x+214,84,s>i?C.teal:C.rule,3);
    });
    svg+=block(16,172,606,44,['TMA → SMEM stage','SMEM operands → TMEM accumulator','TMEM → registers → output','MMA가 stage 1에 쓰는 동안 epilogue는 stage 0을 읽는다'][s],C.mint,C.teal);
    return {svg,note:['Producer가 비동기 전송을 시작하고 stage barrier와 연결한다.','MMA warp는 입력이 준비될 때까지 기다렸다가 작업을 발행한다.','MMA가 끝나면 epilogue warp들이 완성된 결과에서 각자 맡은 부분을 읽을 수 있다.','강조된 두 역할은 서로 다른 accumulator slot을 쓰므로 동시에 실행할 수 있다.'][s]};
  }
});
