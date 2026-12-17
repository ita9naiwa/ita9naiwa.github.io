GPUFigures.add({
  id:'c09-accumulate',
  title:'누적합은 언제 새로 시작할까?',
  printCaption:'첫 MMA가 17을 쓴다. Tile 1이 시작하면 kblk는 0으로 돌아가지만 누적은 계속 켜져 있다. MMA가 앞선 17에 53을 더해 70을 얻는다.',
  controls:[{label:'ACCUMULATE 조건',options:['두 index 중 하나라도 0이 아님','kblk만 확인','k_tile만 확인'],initial:0}],
  height:316,
  render([mode],{text,rect,arrow,line,C}){
    const sums=[], flags=[];
    let total=0, svg='';
    for(let i=0;i<8;i++){
      const add=[i!==0,i%4!==0,i>=4][mode];
      total=(add?total:0)+(i===0?17:i===4?53:0);
      sums.push(total); flags.push(add);
    }
    for(const [label,y] of [['k_tile',23],['kblk',66],['곱의 합',108],['누적',151],['C[70, 5]',212]]){
      svg+=text(10,y,label,18,C.muted,'start',600);
    }
    for(let t=0;t<2;t++){
      const left=130+254*t;
      svg+=rect(left,5,242,36,t?C.mint:C.sky)
        +text(left+121,23,t+'   ·   K '+64*t+'–'+(64*t+63),19,t?C.teal:C.blue,'middle',650);
      for(let k=0;k<4;k++){
        const i=t*4+k,x=left+31+60*k,reset=!flags[i],bad=reset&&i>0;
        const ink=bad?C.red:reset?C.blue:C.teal;
        svg+=text(x,66,k,20,C.ink)+text(x,108,k?0:(t?53:17),20,k?C.muted:C.ink,'middle',600)
          +rect(x-25,133,50,36,bad?C.rose:reset?C.sky:C.mint)+text(x,151,reset?'F':'T',20,ink,'middle',700)
          +rect(x-20,192,40,40,bad?C.red:reset?C.blue:C.teal)
          +text(x,212,sums[i],20,C.paper,'middle',700);
        if(!reset)svg+=arrow(x-(k?39:53),212,x-22,212,C.teal,2);
      }
    }
    svg+=line(10,249,630,249,C.rule)
      +text(320,276,['Tile 1이 저장된 합에 더한다   ·   17 + 53 = 70','Tile 1이 17을 53으로 덮어쓴다','Tile 0이 17을 0으로 덮어쓴다'][mode],21,mode?C.red:C.teal,'middle',650)
      +text(320,301,'화살표는 이전 합이 다음 MMA로 전달되는 경로다.',17,C.muted);
    return {svg,note:['출력 tile의 첫 명령어만 새 합을 시작한다.','모든 K tile의 첫 명령어가 새 합을 시작한다.','Tile 0의 명령어 네 개가 모두 새 합을 시작한다. 마지막 slice 세 개의 기여분은 0이다.'][mode]};
  }
});
