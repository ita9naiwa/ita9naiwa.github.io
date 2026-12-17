GPUFigures.add({
  id:'c14-step-skew',
  title:'Batch를 건너뛰었는데 왜 나중에 timeout이 날까?',
  printCaption:'Rank 3이 step 2를 건너뛴다. 모든 rank가 같은 byte 수를 보내도 호출 9에서 서로 다른 batch가 짝을 이룬다. 호출 17은 rank 3에 상대가 없다.',
  controls:[{label:'Rank 3이 건너뛴 step',min:0,max:4,initial:2}],
  height:304,
  render([skip],{text,rect,arrow,line,C}){
    const inks=[C.blue,C.teal,C.purple,C.orange,C.red],fills=[C.sky,C.mint,C.lilac,C.sand,C.rose];
    let svg=text(14,24,'Calls',18,C.muted,'start')
      +text(14,78,'Ranks 0–2',18,C.ink,'start',650)+text(14,177,'Rank 3',18,C.ink,'start',650);
    for(let i=0;i<5;i++){
      const x=162+103*i;
      svg+=text(x,24,(1+4*i)+'–'+(4+4*i),19,C.muted);
      for(let r=0;r<2;r++){
        const s=r&&i>=skip?i+1:i,y=78+99*r;
        svg+=rect(x-48,y-27,96,54,s<5?fills[s]:C.paper,s<5?inks[s]:C.red,6)
          +text(x,y,s<5?'Step '+s:'Missing',18,s<5?inks[s]:C.red,'middle',650);
      }
      for(let j=0;j<4;j++){
        const a=x-30+20*j;
        if(i<4)svg+=arrow(a,110,a,146,i<skip?C.teal:C.orange,2);
        else svg+=line(a,110,a,146,C.red,2,'4 3');
      }
    }
    svg+=text(320,238,skip===4?'호출 16쌍의 batch가 모두 일치한다.':'Call '+(4*skip+1)+'에서 섞이는 두 step은 '+skip+'과 '+(skip+1)+'.',21,C.orange,'middle',650)
      +text(320,276,'Rank 3은 16번 호출하고 나머지는 호출 17에서 기다린다.',20,C.red,'middle',600);
    return {svg,note:'화살표 하나는 호출 순서에 따라 25 MB bucket을 짝짓는다. Step 하나를 건너뛰면 이후 rank 3의 모든 호출이 네 칸씩 앞당겨진다.'};
  }
});
