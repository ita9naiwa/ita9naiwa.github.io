GPUFigures.add({
  id:'c12-tv-order',
  title:'한 thread가 맡은 행은 열 순서로 어디에 놓일까?',
  printCaption:'Thread 1은 두 번째 행을 맡는다. 각 열에 셀이 네 개씩 있으므로 이 thread의 네 값은 index 1, 5, 9, 13에 있다.',
  controls:[{label:'Thread T',min:0,max:3,initial:1}],
  height:288,
  render([t],{text,rect,grid,line,C}){
    let svg=text(17,24,'4 × 4 tile',21,C.ink,'start',700)
      +text(352,24,'Value number v',19,C.muted,'middle',600);
    for(let i=0;i<4;i++){
      svg+=text(257+63*i,54,i,18,C.muted)
        +text(207,87+35*i,'Thread '+i,19,i===t?C.blue:C.muted,'end',i===t?700:500);
    }
    const cell=(x,y,w,v)=>rect(x,y,w,31,v%4===t?C.blue:C.faint,C.rule)
      +text(x+w/2,y+15.5,v,19,v%4===t?C.paper:C.ink,'middle',600);
    svg+=grid(228,71,4,4,63,35,(r,c,x,y)=>cell(x,y,58,r+4*c))
      +text(320,227,'Column order     ·     index = '+t+' + 4v',19,C.ink,'middle',600);
    for(let v=0;v<16;v++){
      const x=15+37*v+6*Math.floor(v/4);
      if(v && v%4===0)svg+=line(x-5,243,x-5,282,C.muted,1.5);
      svg+=cell(x,247,33,v);
    }
    return {svg,note:'Thread '+t+'에서 각 열마다 가져오는 원소의 위치는 '+t+'이다. 그 사이에는 다른 thread 세 개가 가져갈 원소가 있다.'};
  }
});
