GPUFigures.add({
  id:'c15-gate',
  title:'중간 결과의 너비가 절반이 되는 이유는?',
  printCaption:'FC1은 행마다 길이 I인 vector 두 개를 만든다. SwiGLU는 gate에 SiLU를 적용한 뒤 나머지 절반의 대응 원소와 곱한다. FC2에 전달할 값은 I개가 남는다.',
  controls:[{label:'원소 쌍',min:0,max:3,initial:1}],steps:['분할','Gate','묶기'],printStep:1,height:245,
  render([k],{text,block,arrow,C},s){
    let svg=text(21,23,'FC1 한 행 · I = 4 · up 다음 gate',18,C.muted,'start');
    for(let j=0;j<4;j++){
      const active=j===k;
      svg+=block(324+j*74,50,70,45,'g'+j,active?C.blue:C.sky,active?C.paper:C.blue,20)
        +block(22+j*74,50,70,45,'u'+j,active?C.teal:C.mint,active?C.paper:C.teal,20);
      if(s)svg+=block(171+j*74,150,70,45,'h'+j,active?C.purple:C.lilac,active?C.paper:C.purple,20);
    }
    if(s)svg+=arrow(57+74*k,99,200+74*k,146,C.teal)+arrow(359+74*k,99,212+74*k,146,C.blue);
    else svg+=text(168,125,'Up',19,C.teal)+text(469,125,'Gate',19,C.blue);
    svg+=text(320,222,['두 절반에서 만든 네 쌍','h'+k+' = SiLU(g'+k+') × u'+k,'출력 16개당 데이터 8 byte와 scale 1 byte'][s],19,C.ink);
    return {svg,note:['강조된 두 위치의 feature index는 같다.','각 쌍이 출력 하나가 된다. 행 수는 그대로다.','실제 kernel에서는 FC2를 위해 출력 16개씩 묶어 양자화한다. 위의 작은 예는 한 행에서 네 위치만 보여 준다.'][s]};
  }
});
