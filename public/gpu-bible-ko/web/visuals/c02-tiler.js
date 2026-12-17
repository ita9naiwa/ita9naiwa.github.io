GPUFigures.add({
  id:'c02-tiler',
  title:'Stride가 있는 tiler는 어떤 좌표를 골라낼까?',
  printCaption:'세 행을 stride 4로 고르는 tiler는 행 0, 4, 8을 방문한다. 예제 layout의 mode 0에서 실제 stride는 4 × 59 = 236개 원소다.',
  controls:[{label:'행 간격',options:['1','4'],initial:1},{label:'열 간격',options:['1','2'],initial:1}],height:266,
  render([r,c],{text,grid,rect,block,C}){
    const a=r?4:1,b=c?2:1;
    let svg=grid(23,32,16,12,19,17,(i,j,x,y)=>rect(x,y,17,15,i%a===0&&i<3*a&&j%b===0&&j<8*b?C.blue:C.faint))
      +text(173,15,'처음 16열',16,C.muted)
      +text(173,249,'원본의 12행',16,C.muted)
      +text(477,44,'3 × 8 view',22)
      +block(343,80,272,48,'행 0, '+a+', '+2*a,C.sky,C.blue)
      +block(343,140,272,48,'열 0, '+b+', …, '+7*b,C.mint,C.teal)
      +text(479,220,'행 stride = '+59*a,19,C.ink);
    return {svg,note:'격자에는 논리 좌표만 표시했다. View에서 한 행 이동하면 원본에서는 '+a+'행 이동한다'+'. 한 행의 간격은 원소 59개다. 데이터 자체는 움직이지 않는다.'};
  }
});
