GPUFigures.add({
  id:'c14-dispatch',
  title:'각 expert에는 어떤 token이 도착할까?',
  printCaption:'Rank 2는 각 발신자로부터 slice 하나씩을 받는다. 자신의 slice는 그대로 두고 나머지 세 개는 네트워크로 전송받는다.',
  controls:[{label:'수신 rank',min:0,max:3,initial:2}],
  height:323,
  render([r],{text,rect,arrow,C}){
    const ink=[C.blue,C.teal,C.purple,C.orange],fill=[C.sky,C.mint,C.lilac,C.sand];
    let svg=text(154,22,'Dispatch 전',22,C.ink,'middle',650)
      +text(486,22,'Dispatch 후',22,C.ink,'middle',650);
    for(let i=0;i<4;i++){
      const y=95+43*i;
      if(i===0)svg+=text(185,45,'수신 rank',17,C.muted);
      svg+=text(76,y,'Rank '+i,19,ink[i],'end',600)
        +text(564,y,'Rank '+i,19,i===r?C.ink:C.muted,'start',600);
      for(let j=0;j<4;j++){
        const x=88+50*j,z=358+50*j;
        if(i===0)svg+=text(x+22,66,j,17,C.muted)+text(z+22,66,j,17,ink[j]);
        const tile=(left,src,dst)=>rect(left,y-17,44,34,dst===r?ink[src]:fill[src],src===dst?ink[src]:'none',4,2)
          +text(left+22,y,src+'→'+dst,16,dst===r?C.paper:ink[src],'middle',600);
        svg+=tile(x,i,j)+tile(z,j,i);
      }
      svg+=arrow(288,y,352,80+43*r+10*i,ink[i],2.5);
    }
    svg+=text(455,45,'송신 rank',17,C.muted)
      +text(320,266,'각 표시는 송신 → 수신 순서다.',19,C.ink)
      +text(320,296,'Rank '+r+'에서 '+r+'→'+r+' 외에 세 slice를 받는다.',20,C.ink,'middle',600);
    return {svg,note:'왼쪽 각 행은 송신 buffer다. 열 번호 '+r+'에 해당하는 데이터가 수신 buffer로 들어가는 곳은 rank '+r+'이다. 테두리로 표시한 대각선 데이터는 제자리에 남는다.'};
  }
});
