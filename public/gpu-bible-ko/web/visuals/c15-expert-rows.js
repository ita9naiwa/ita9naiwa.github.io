GPUFigures.add({
  id: 'c15-expert-rows',
  title: '어느 두 행이 같은 token의 사본일까?',
  printCaption: 'Router가 token 3을 expert 1과 4로 보낸다. 입력을 expert별로 묶으면 padding 전에 두 사본은 2행과 7행에 놓인다.',
  controls:[{label:'Token',min:0,max:3,initial:3}],
  height:344,
  render([t],{text,rect,block,path,arrow,C}){
    const routes=[[1,4],[1,2],[4,2],[1,4]];
    let svg=text(20,19,'Router',20,C.ink,'start',650)+text(620,19,'묶은 입력',20,C.ink,'end',650);
    for(let i=0;i<4;i++)
      svg+=block(18,56+i*60,203,40,'Token '+i+'   →   '+routes[i].join(', '),i===t?C.blue:C.sky,i===t?C.paper:C.blue,20);
    let row=0;
    const found=[];
    for(let e=0;e<5;e++){
      const tokens=routes.map((r,i)=>r.includes(e)?i:-1).filter(i=>i>=0);
      if(!tokens.length)continue;
      svg+=rect(351,40+32*row,273,32*tokens.length-4,C.faint)
        +text(562,38+32*row+16*tokens.length,'Expert '+e,19,C.ink,'middle',600);
      for(const i of tokens){
        const y=54+32*row;
        if(i===t){
          found.push(row);
          svg+=arrow(222,76+t*60,348,y,C.blue,2.3);
        }
        svg+=text(374,y,row,18,C.muted)+block(395,y-14,100,28,'Token '+i,i===t?C.blue:C.sky,i===t?C.paper:C.blue,18);
        row++;
      }
    }
    svg+=text(320,321,'Expert 0과 3에는 입력 행이 없다',19,C.muted);
    return {svg,note:'Token '+t+'의 두 행 번호는 '+found.join(', ')+'이다. 두 사본은 입력값이 같지만 가중치는 서로 다르다.'};
  }
});
