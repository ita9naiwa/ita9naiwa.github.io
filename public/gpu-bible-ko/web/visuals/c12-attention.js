GPUFigures.add({
  id:'c12-attention',
  title:'K6의 두 GEMM을 연결하는 연산은 무엇일까?',
  printCaption:'K6의 attention tile에서 softmax warp는 score를 가중치로 바꾼다. 두 번째 GEMM은 그 가중치를 TMEM에서 직접 읽어 V와 곱한다.',
  steps:['점수','가중치','출력'],printStep:2,controls:[],height:210,
  render([],{text,block,arrow,C},s){
    let svg='';
    ['Q × Kᵀ','Softmax','P × V'].forEach((name,i)=>{
      let x=17+i*214;
      svg+=text(x+88,25,['GEMM 1','Warp 연산','GEMM 2'][i],18,C.muted)
        +block(x,49,176,57,name,i===s?C.blue:C.faint,i===s?C.paper:C.ink,23)
        +block(x,136,176,49,['S · scores','P · weights','O · partial sum'][i],i<=s?C.mint:C.faint,i<=s?C.teal:C.muted);
      if(i<s)svg+=arrow(x+180,159,x+210,159,C.teal);
    });
    return {svg,note:['첫 GEMM은 query의 각 행과 현재 tile의 key를 비교해 score tile을 만든다.','Softmax warp는 행의 최댓값을 갱신하고, 그 값을 뺀 score에 지수 함수를 적용한 뒤 정규화에 쓸 합을 누적한다.','두 번째 GEMM은 TMEM에서 P를 직접 읽는다. 기존 누적 출력을 rescale하고 이번 GEMM의 결과를 더한 뒤 최종 정규화를 수행한다.'][s]};
  }
});
