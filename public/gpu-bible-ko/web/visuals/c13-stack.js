GPUFigures.add({
  id:'c13-stack',full:'ch14-fig02',
  title:'어떤 중간 파일을 확인해야 할까?',
  printCaption:'cuTile 예제에서는 Tile IR이 tileiras를 거쳐 cubin이 된다. 다른 경로에서는 중간에 PTX를 볼 수 있다. 도구마다 유용한 dump가 다르다.',
  controls:[{label:'도구',options:['CuTe','Triton','Helion','cuTile','TileLang','cuda.core'],initial:3}],height:186,
  render([i],{block,arrow,text,C}){
    const paths=[['CuTe DSL','MLIR','PTX'],['Triton','TTIR → TTGIR','PTX'],['Helion','Triton','TTIR → PTX'],['cuTile','Tile IR','tileiras'],['TileLang','CUDA C++','nvcc'],['CUDA C++','NVRTC','cubin']];
    let svg=text(23,22,'Source',17,C.muted,'start')+text(617,22,'GPU code',17,C.muted,'end');
    [...paths[i],'SASS'].forEach((label,n)=>{
      const x=13+159*n;
      if(n)svg+=arrow(x-24,92,x-3,92,C.muted);
      svg+=block(x,60,132,64,label,n===3?C.mint:n?C.sky:C.faint,n===3?C.teal:C.ink,17);
    });
    const notes=['CuTe 연산이 MLIR을 거쳐 어떤 PTX 명령어가 되는지 추적한다.','TTIR과 TTGIR을 비교해 layout이 언제 등장하는지 확인한다.','생성된 Triton 프로그램을 먼저 읽고 lowering 과정을 추적한다.','Tile IR과 cubin을 찾는다. 이 경로에는 PTX dump가 없다.','생성된 CUDA C++ 소스부터 확인한다.','소스 문자열 안에 kernel이 있다. NVRTC가 실행 시점에 이를 컴파일한다.'];
    svg+=text(320,154,i===3?'Tile IR → cubin':'기계어 생성 경로의 주요 단계',18,C.muted);
    return {svg,note:notes[i]};
  }
});
