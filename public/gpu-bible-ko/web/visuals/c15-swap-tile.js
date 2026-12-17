GPUFigures.add({
  id: 'c15-swap-tile',
  title: 'Token 축을 옮기면 무엇이 달라질까?',
  printCaption: 'Token이 두 개이면 일반 tile은 128행 중 두 행을 쓴다. Swap-AB는 똑같은 출력 channel 128개에 16열 중 두 열을 쓴다.',
  controls:[{label:'Token 수',min:1,max:16,initial:2}],
  height:362,
  render([n],{text,rect,line,C}){
    let svg=text(162,21,'Regular',22,C.blue,'middle',650)
      +text(474,21,'Swap-AB',22,C.teal,'middle',650)
      +text(162,53,'128 channels',18,C.muted)
      +text(474,53,'16 tokens',18,C.muted);
    for(const [x,w,fill] of [[46,230,C.sky],[460,28.75,C.mint]])
      svg+=rect(x,73,w,230,fill,C.rule,0);
    svg+=rect(46,73,230,230*n/128,C.blue,'none',0)
      +rect(460,73,230*n/128,230,C.teal,'none',0);
    for(let j=1;j<8;j++)
      svg+=line(46,73+j*28.75,276,73+j*28.75,C.paper,1)
        +line(460,73+j*28.75,488.75,73+j*28.75,C.paper,1);
    svg+=text(161,174,'128 token rows',19,C.blue,'middle',600)
      +text(161,203,(128-n)+' empty',19,C.blue)
      +text(442,179,'128',19,C.teal,'end',650)+text(442,205,'channels',18,C.teal,'end')
      +text(503,179,16-n+' empty',18,C.teal,'start',600)+text(503,205,'columns',18,C.teal,'start')
      +text(162,335,n+' / 128 rows',20,C.blue,'middle',650)
      +text(474,335,n+' / 16 columns',20,C.teal,'middle',650);
    return {svg,note:'두 tile 모두 유효한 출력을 '+(128*n)+'개 계산한다. 짙은 영역이 차지하는 비율은 일반 tile에서 '+(100*n/128).toFixed(1)+'%, 축을 바꾼 tile에서 '+(100*n/16).toFixed(1)+'%다.'};
  }
});
