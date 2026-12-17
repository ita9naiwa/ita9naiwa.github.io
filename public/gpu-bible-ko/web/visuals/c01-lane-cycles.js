GPUFigures.add({
  id:'c01-lane-cycles',
  title:'각 분기 경로에서 몇 개의 lane이 일할까?',
  printCaption:'Warp 2는 원소 64~95를 담당한다. 짝수 lane은 20 cycle 동안 exp를, 홀수 lane은 10 cycle 동안 sqrt를 실행한다. 색칠한 칸은 전체 lane-cycle의 절반이다.',
  controls:[{label:'분기',options:['짝수와 홀수','앞뒤 절반씩','모두 exp','느린 lane 하나'],initial:0}],
  height:294,
  render([mode],{rect,text,line,C}){
    const paths=mode===3?[['짧은 경로',10],['긴 경로',40]]:mode===2?[['exp',20]]:[['exp',20],['sqrt',10]];
    const total=paths.reduce((sum,p)=>sum+p[1],0);
    const choice=i=>[i%2,Number(i>=16),0,Number(i===31)][mode];
    let svg=text(14,16,'Lane',18,C.muted,'start')+text(14,45,'Index',18,C.muted,'start');
    for(const i of [0,3,6,9,12,15,18,21,24,27,31]){
      const x=123+16*i;
      svg+=text(x,16,i,17,C.muted)+text(x,45,64+i,17,C.ink);
      svg+=line(x,56,x,65,C.rule);
    }
    let y=67,useful=0;
    paths.forEach(([name,cycles],p)=>{
      const height=150*cycles/total, ink=p===0?C.blue:C.teal;
      svg+=text(14,y+height/2,name,19,ink,'start',700)+text(104,y+height/2,cycles,19,ink,'end',600);
      for(let i=0;i<32;i++){
        const active=choice(i)===p;
        svg+=rect(116+16*i,y,14,height-3,active?ink:C.faint,'none',2);
        if(active) useful+=cycles;
      }
      y+=height;
    });
    svg+=text(14,237,'Cycles',17,C.muted,'start')+text(620,237,'시간은 아래로 흐른다',17,C.muted,'end')
      +text(320,270,useful+' / '+32*total+' lane-cycle 사용   ·   '+Number((100*useful/(32*total)).toFixed(1))+'%',21,C.ink,'middle',700);
    return {svg,note:['Lane 12가 원소 76을 처리하는 동안 lane 13은 기다린다. 이어서 lane 13이 원소 77의 제곱근을 구한다.',
      'Lane을 앞뒤 절반으로 나누면 각 연산에 들어가는 입력이 달라진다. 각 경로가 쓰는 lane 수는 여전히 16개다.',
      '32개 lane이 같은 경로를 타므로 warp는 지수 함수 명령어만 발행한다.',
      'Lane 31만 40 cycle이 걸린다. 나머지 31개 lane은 10 cycle 만에 실행을 마친다.'][mode]};
  }
});
