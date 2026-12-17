GPUFigures.add({
  id: 'c07-tile-efficiency',
  title: '출력 tile 네 개 중 몇 개가 가득 찰까?',
  printCaption: '130 × 130 출력은 tile 하나, 좁은 띠 두 개, 확대된 모서리의 주황색 칸 네 개를 채운다. 회색 칸은 C 밖에 있다.',
  controls: [{label:'C의 한 변 길이',min:129,max:136,initial:130}],
  height: 355,
  render([n], {text,rect,line,grid,C}) {
    const edge=n-128, efficiency=100*n*n/(4*128*128);
    let svg=text(152,20,'128 × 128 tile 네 개',21,C.ink,'middle',650)
      +text(465,20,'오른쪽 아래 tile',21,C.ink,'middle',650)
      +text(465,50,'처음 8개 행과 열',17,C.muted);
    // The overview uses one drawing unit per output, the inset uses 21.
    svg+=rect(22,46,256,256,C.faint,C.rule,0)
      +rect(22,46,128,128,C.blue,'none',0)
      +rect(150,46,edge,128,C.teal,'none',0)
      +rect(22,174,128,edge,C.teal,'none',0)
      +rect(150,174,edge,edge,C.orange,'none',0)
      +text(86,112,'128 × 128',19,C.paper,'middle',650)
      +text(218,112,'128 × '+edge,19,C.teal,'middle',650)
      +text(86,240,edge+' × 128',19,C.teal,'middle',650)
      +text(218,240,edge+' × '+edge,19,C.orange,'middle',650)
      +line(150,182,150,302,C.rule,1.5)
      +line(158,174,278,174,C.rule,1.5)
      +rect(150,174,8,8,'none',C.orange,0,1.5)
      +line(158,174,387,73,C.orange,1.5,'4 4')
      +line(158,182,387,241,C.orange,1.5,'4 4');
    svg+=grid(387,73,8,8,21,21,(i,j,x,y)=>
      rect(x,y,19,19,i<edge&&j<edge?C.orange:C.faint,'none',2));
    svg+=text(470,267,edge+' × '+edge+' = '+(edge*edge)+'개 유효',20,C.orange,'middle',650)
      +text(470,293,'전체 16,384칸',18,C.muted)
      +text(320,332,n+' × '+n+'개 출력   /   256 × 256칸   =   '+efficiency.toFixed(1)+'%',20,C.ink,'middle',650);
    return {svg,note:'파란 tile은 가득 찼다. 초록 띠의 폭은 각각 '+edge+' '+(edge===1?'칸':'칸')+'이다. 오른쪽 아래 tile에서는 주황색 칸만 유효한 출력이다. 회색 칸은 C의 범위를 벗어난다.'};
  }
});
