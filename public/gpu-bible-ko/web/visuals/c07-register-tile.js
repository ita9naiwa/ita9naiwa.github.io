GPUFigures.add({
  id:'c07-register-tile',full:'ch04-fig03',
  title:'읽기 16회로 FMA 64회를 어떻게 처리할까?',
  steps:['A의 열','B의 행','Outer product'],printStep:2,
  controls:[{label:'행',min:0,max:7,initial:3},{label:'열',min:0,max:7,initial:2}],
  printCaption:'하나의 K 위치에서 A와 B의 값 8개씩으로 곱셈과 덧셈을 64회 수행한다. Accumulator (3, 2)는 A[3]과 B[2]를 쓴다.',
  height:314,
  render([r,c],{text,rect,block,grid,C},step){
    let svg=text(16,25,'A',18,C.blue,'start',700)+text(203,13,'B',18,C.teal,'middle',700);
    for(let i=0;i<8;i++){
      svg+=block(12,60+31*i,43,28,i,i===r?C.blue:C.sky,i===r?C.paper:C.blue,16);
      if(step>0)svg+=block(69+i*34,24,31,28,i,i===c?C.teal:C.mint,i===c?C.paper:C.teal,16);
    }
    svg+=grid(69,60,8,8,34,31,(i,j,x,y)=>{
      let color=i===r?C.sky:step>0&&j===c?C.mint:step===2?C.lilac:C.faint;
      if(i===r&&j===c&&step>0)color=C.orange;
      return rect(x,y,31,28,color,'none',3);
    });
    svg+=text(371,81,'K 위치 하나',20,C.ink,'start',600);
    svg+=text(371,126,'A['+r+'] → 8개 열',18,C.blue,'start',600);
    if(step>0)svg+=text(371,160,'B['+c+'] → 8개 행',18,C.teal,'start',600);
    if(step===2) {
      svg+=text(371,211,'C['+r+', '+c+'] += A['+r+'] × B['+c+']',18,C.orange,'start',700);
      svg+=text(371,264,'8 × 8 = 64 FMAs',19,C.purple,'start',600);
    }
    return {svg,note:['A의 원소 하나를 선택해 보자. 강조된 행의 모든 accumulator가 같은 값을 사용한다.',
      '선택한 B 원소는 한 열에 쓰인다. 주황색 칸에서 두 피연산자가 만난다.',
      '모든 교차점에서 반복한다. 다음 K 위치를 읽기 전에 입력 하나가 여덟 번의 갱신에 쓰인다.'][step]};
  }
});
