GPUFigures.add({
  id:'c12-slot-phase',
  title:'Consumer가 기다리는 tile은 무엇일까?',
  printCaption:'K2a에서 tile 6이 slot 0을 재사용한다. Consumer phase가 0에서 1로 바뀌므로 이전 tile 0의 완료 신호로는 대기를 끝낼 수 없다.',
  controls:[{label:'Pipeline',options:['K2a · 6 slots','K2b · 8 slots'],initial:0},{label:'K tile',min:0,max:63,initial:6}],
  height:300,
  render([mode,k],{text,rect,arrow,line,C}){
    const n=mode?8:6, slot=k%n, pass=Math.floor(k/n);
    const first=Math.max(0,pass-1), dx=496/n;
    let svg=text(14,22,'Consumer phase',19,C.ink,'start',700)
      +text(620,22,'Tile '+k+'    →    slot '+slot+'    ·    phase '+pass%2,21,C.ink,'end',700);
    for(let s=0;s<n;s++) {
      const x=134+dx*s;
      svg+=text(x+dx/2,63,'Slot '+s,18,s===slot?C.orange:C.muted,'middle',s===slot?700:500);
      for(let i=0;i<2;i++){
        const phase=(first+i)%2, tile=(first+i)*n+s;
        if(tile>=64)continue;
        const y=85+i*84, chosen=tile===k;
        const color=phase?C.teal:C.blue;
        if(!s)svg+=text(116,y+22,'Phase '+phase,20,color,'end',700);
        svg+=rect(x+3,y,dx-6,44,chosen?C.orange:phase?C.mint:C.sky,s===slot?C.orange:color,5,s===slot?2:1)
          +text(x+dx/2,y+22,tile,21,chosen?C.paper:color,'middle',700);
        if(!i && s===slot) svg+=arrow(x+dx/2,y+49,x+dx/2,y+79,C.orange,2.5);
      }
    }
    svg+=line(14,233,626,233,C.rule)
      +text(320,265,'Tile '+k+' = '+pass+' × '+n+' + '+slot+'     ·     '+pass+(pass===1?' wrap':' wraps'),21,C.ink,'middle',650);
    return {svg,note:'각 칸의 숫자는 tile 번호다. '+(pass?'Tile '+(k-n)+'에서 같은 slot을 사용한 phase는 '+(1-pass%2)+'.':'Tile '+(k+n)+'에서 phase 1에 같은 slot을 사용한다.')+' Slot index는 tile '+n+'개마다 처음으로 돌아오고 그때마다 phase가 바뀐다.'};
  }
});
