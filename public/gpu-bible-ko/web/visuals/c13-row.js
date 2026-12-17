GPUFigures.add({
  id:'c13-row',
  title:'세 프로그램은 같은 행을 어떻게 표현할까?',
  printCaption:'CuTe thread는 2행에서 개별 열을 선택한다. 이 예에서 Triton은 열 index의 vector를 지정하고 cuTile은 행 전체를 하나의 tile로 읽는다.',
  controls:[{label:'행',min:0,max:3,initial:2},{label:'보기',options:['CuTe','Triton','cuTile'],initial:0}],height:218,
  render([r,i],{text,rect,grid,block,C}){
    let svg=grid(25,19,12,4,49,32,(row,col,x,y)=>rect(x,y,i===2?49:46,28,row===r?i===0&&col!==3?C.sky:C.blue:C.faint,'none',i===2?0:3))
      +block(25,165,587,40,['row = '+r+'     ·     column = k × 256 + t','row = '+r+'     ·     cols = tl.arange(0, BLOCK)','index = ('+r+', 0)     ·     shape = (1, TILE_N)'][i],C.mint,C.teal);
    return {svg,note:['첫 열 묶음에서 thread 3은 3열을 맡는다. 그림에는 각 행의 시작 부분만 보인다.','한 프로그램이 열 vector를 지정한다. 실제 thread 배정은 컴파일러에 맡긴다.','여기서는 열 방향의 tile 하나가 행 전체를 덮는다. 파란 띠 하나는 논리적 load 한 번이다.'][i]};
  }
});
