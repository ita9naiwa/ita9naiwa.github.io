GPUFigures.add({
  id:'c02-tile-address', full:'ch05-fig05',
  title:'Tile 좌표를 메모리 offset으로 바꾸는 방법',
  steps:['Tile 선택','원소 찾기','Offset 읽기'],
  controls:[{label:'Tile',options:['0,0','1,0','0,1','1,1','0,2','1,2'],initial:5}],
  printStep:2,
  printCaption:'8×24 column-major 행렬에서 tile (1, 2)는 (4, 16)에서 시작한다. 내부 좌표 (3, 7)을 더하면 (7, 23)이 되고 offset은 191이다.',
  height:243,
  render([tile],{block,grid,text,rect,C},step) {
    const tr=tile%2,tc=Math.floor(tile/2),r=4*tr+3,c=8*tc+7;
    let svg=text(193,22,'8 × 24 행렬',18,C.muted)+text(503,22,'Tile ('+tr+', '+tc+')',18,C.blue,'middle',600);
    svg+=grid(14,46,3,2,119,68,(i,j,x,y)=>{
      if(i!==tr||j!==tc) return block(x,y,114,63,i+', '+j,C.faint,C.muted,16);
      let sub=rect(x,y,114,63,C.sky,C.blue,4,2);
      if(step===0) return sub+text(x+57,y+31,'4 × 8',18,C.blue,'middle',700);
      return sub+grid(x+2,y+2,8,4,14,15,(a,b,X,Y)=>rect(X,Y,12,13,a===3&&b===7?C.orange:C.sky,C.paper,1));
    });
    if(!step) {
      svg+=block(392,56,228,103,'4행 × 8열',C.sky,C.blue);
    } else {
      svg+=grid(389,52,8,4,30,29,(i,j,x,y)=>rect(x,y,27,26,i===3&&j===7?C.orange:C.sky,'none',3));
    }
    const line=[
      '시작점 = ('+4*tr+', '+8*tc+')',
      '('+4*tr+', '+8*tc+') + (3, 7) = ('+r+', '+c+')',
      'Offset = '+r+' + 8 × '+c+' = '+(r+8*c)
    ];
    svg+=text(320,213,line[step],22,step===0?C.blue:C.orange,'middle',700);
    return {svg,note:['첫 tile 인덱스는 네 행씩, 두 번째는 여덟 열씩 이동한다.',
      '이 tile의 마지막 칸을 선택하자. 어느 tile에서든 주황색 칸의 내부 좌표는 (3, 7)이다.',
      'Stride 1은 한 행 아래로, stride 8은 한 열 옆으로 이동한다. Tiling으로 좌표가 바뀌어도 원래 주소는 그대로다.'][step]};
  }
});
