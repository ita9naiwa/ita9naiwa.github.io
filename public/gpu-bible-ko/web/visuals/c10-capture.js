GPUFigures.add({
  id:'c10-capture',full:'ch10-fig03',
  title:'컴파일이 어느 지점에서 fast path를 벗어났을까?',
  printCaption:'AOTAutograd와 Inductor가 실행되기 전에 Dynamo가 graph를 포착한다. 지원하지 않는 Python 구문은 capture를 분리할 수 있다. 이후 호출이 guard를 만족하지 않으면 다시 컴파일할 수 있다.',
  controls:[{label:'경로',options:['Capture','Graph break','Guard miss'],initial:0}],height:195,
  render([v],{block,text,arrow,C}){
    const labels=[['Dynamo','AOTAutograd','Inductor'],['Graph A','Eager Python','Graph B'],['새 입력','Cache 불일치','재컴파일']];
    let svg=text(320,29,['첫 trace','한 trace가 두 부분으로 분리됨','다른 조건으로 다시 호출'][v],21,C.ink);
    labels[v].forEach((label,i)=>{
      const x=18+i*215;
      svg+=block(x,68,174,58,label,i===1&&v?C.sand:C.sky,i===1&&v?C.orange:C.blue);
      if(i) svg+=arrow(x-34,97,x-7,97,C.muted);
    });
    svg+=text(320,162,['Capture → 학습용 미분 → lowering','지원하지 않는 연산 뒤에서 capture를 재개할 수 있다','기존 입력에는 이미 컴파일한 graph를 계속 쓸 수 있다'][v],18,C.muted);
    return {svg,note:['학습 graph 하나가 Python 코드에서 kernel로 바뀌는 과정을 따라가 보자.','Graph break를 허용하면 지원하지 않는 연산은 capture한 두 구간 사이에서 eager 모드로 실행된다.','Cache에 guard를 만족하는 버전이 없으면 Dynamo가 새 버전을 컴파일할 수 있다. Graph 자체가 나뉠 필요는 없다.'][v]};
  }
});
