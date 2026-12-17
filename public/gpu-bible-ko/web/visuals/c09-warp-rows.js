GPUFigures.add({
  id:'c09-warp-rows',
  title:'지정한 행을 어느 epilogue warp가 읽을 수 있을까?',
  printCaption:'Warp 2와 6은 모두 TMEM의 행 70을 읽을 수 있다. Epilogue를 warp 2~5가 맡으면 warp 2의 lane 6이 이 행을 읽는다.',
  controls:[{label:'TMEM 행',min:0,max:127,initial:70},{label:'Epilogue warps',options:['0–3','2–5','4–7'],initial:1}],
  height:303,
  render([row,group],{rect,text,line,C}){
    const quadrant=Math.floor(row/32), first=group*2;
    let reader,svg=text(15,26,'Warp ID',18,C.muted,'start',600);
    for(let q=0;q<4;q++){
      svg+=text(15,80+q*42,q*32+'–'+(q*32+31),19,q===quadrant?C.teal:C.muted,'start',600);
    }
    for(let w=0;w<8;w++){
      const x=140+64*w,active=w>=first&&w<first+4;
      svg+=rect(x-28,7,56,38,active?C.sky:C.faint)
        +text(x,26,w,20,active?C.blue:C.muted,'middle',650);
      for(let q=0;q<4;q++){
        const y=80+q*42, owns=w%4===q,focus=q===quadrant;
        if(focus&&owns&&active)reader=w;
        svg+=rect(x-28,y-18,56,36,owns?(focus?C.teal:C.blue):focus?C.mint:C.faint);
        if(owns)svg+=text(x,y,'Q'+q,18,C.paper,'middle',650);
      }
    }
    svg+=rect(109+64*first,4,254,223,'none',C.blue,6,2)
      +text(320,248,'Epilogue warps '+first+'–'+(first+3)+' · 파란 테두리',17,C.blue)
      +text(320,280,'행 '+row+'    →    warp '+reader+'    ·    lane '+row%32,22,C.teal,'middle',700);
    return {svg,note:'각 warp는 tcgen05.ld.32x32b로 32행짜리 quadrant 하나를 읽는다. Warp '+quadrant+', warp '+(quadrant+4)+'의 번호를 4로 나눈 나머지는 같다. 이 epilogue에 속하는 것은 warp '+reader+'뿐이다.'};
  }
});
