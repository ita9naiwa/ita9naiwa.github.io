GPUFigures.add({
  id:'c01-issue-slots',
  title:'Warp A가 기다리는 동안 어느 warp가 명령어를 발행할까?',
  printCaption:'Warp A는 cycle 0과 1에 명령어를 발행하고 네 cycle 동안 기다렸다가 cycle 6에 다시 발행한다. Warp B와 C가 비는 네 slot을 채운다.',
  controls:[{label:'사용 가능한 warp',options:['A','A, B','A, B, C'],initial:2}],
  height:218,
  render([extra], {block,text,line,C}){
    const rows=['AA....AA',['AA....AA','AABB..AA','AABBCCAA'][extra]];
    let svg=text(16,20,'Cycle',19,C.muted,'start');
    for(let i=0;i<8;i++) svg+=text(158+62*i,20,i,20,C.muted);
    rows.forEach((schedule,j)=>{
      const y=43+59*j;
      svg+=text(16,y+23,j===0?'A만 실행':['A만 실행','A, B','A, B, C'][extra],20,C.ink,'start',600);
      [...schedule].forEach((warp,i)=>{
        const idle=warp==='.';
        svg+=block(129+i*62,y,58,46,idle?'–':warp,
          {A:C.blue,B:C.teal,C:C.purple,'.':C.faint}[warp],idle?C.muted:C.paper,22);
      });
    });
    svg+=line(253,157,253,170,C.orange,2)+line(253,170,497,170,C.orange,2)
      +line(497,170,497,157,C.orange,2)+text(375,194,'A의 load 대기',20,C.orange,'middle',600);
    const count=4+2*extra;
    return {svg,note:'두 번째 스케줄에서 사용한 issue slot은 '+count+'개다(전체 8개). Warp A는 cycle 6에 실행을 재개한다.'};
  }
});
