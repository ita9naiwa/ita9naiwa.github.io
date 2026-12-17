GPUFigures.add({
  id:'c03-vector',
  title:'Vector load 한 번과 scalar load 네 번은 어떻게 다를까?',
  printCaption:'Lane 32개에서 각 lane이 FP32 scalar load 네 번을 하든 정렬된 128비트 vector load 한 번을 하든 총 512바이트를 요청한다. 명령어 수는 다르다.',
  controls:[{label:'Warp 명령어',options:['1','2','3','4'],initial:1}],
  height:260,
  render([k],{grid,text,block,line,rect,C}) {
    let svg=text(150,20,'Lane당 4 B',19,C.blue,'middle',700)+text(485,20,'Lane당 16 B',19,C.teal,'middle',700);
    svg+=line(320,8,320,246);
    for(let side=0;side<2;side++){
      const x0=side?349:14;
      svg+=grid(x0,51,4,4,70,35,(r,c,x,y)=>{
        const on=side||r<=k;
        return block(x,y,66,31,side?'w'+(4*r+c):'w'+(32*r+c),!on?C.faint:side?C.mint:r===k?C.blue:C.sky,!on?C.muted:side?C.teal:r===k?C.paper:C.blue,16);
      });
      svg+=text(x0+138,209,side?'Lane당 word 네 개':'행마다 lane 네 개 표시',16,C.muted);
      svg+=text(x0+138,241,side?'한 번에 512 B':128*(k+1)+' / 512 B',20,side?C.teal:C.blue,'middle',700);
    }
    return {svg,note:'각 scalar 명령어는 warp 전체에서 연속한 word 32개를 읽는다. 오른쪽에서는 한 행이 한 lane이며 인접한 word 네 개를 한 번에 읽는다.'};
  }
});
