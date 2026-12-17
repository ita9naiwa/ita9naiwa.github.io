GPUFigures.add({
  id:'c02-row-sectors',
  title:"어느 행이 32바이트 경계를 넘을까?",
  printCaption:"Pitch가 FP16 원소 4,100개이면 행 3과 7은 각각 sector 시작점에서 24바이트 뒤에 시작한다. 따라서 이 두 행의 16바이트는 각각 두 sector에 걸친다.",
  controls:[{"label":"Pitch","options":["4096","4100"],"initial":1}],
  height:345,
  render([p],{text,rect,line,C}){
    let svg=text(16,20,'행',18,C.muted,'start')+text(102,20,'첫 바이트',18,C.muted)
      +text(269,20,'첫 sector',18,C.muted)+text(481,20,'다음 sector',18,C.muted)+text(606,20,'원소 수',16,C.muted);
    for(let r=0;r<8;r++){
      const start=p*8*r%32,y=44+31*r;
      svg+=text(34,y+13,r,18,C.ink)+text(103,y+13,start,18,C.ink);
      for(let i=0;i<8;i++){
        const used=i*8>=start&&i*8<start+16;
        svg+=rect(163+54*i,y,51,26,used?(i>=4?C.orange:C.blue):C.faint,'none',3);
      }
      svg+=text(615,y+13,start===24?2:1,18,start===24?C.orange:C.blue,'middle',650);
    }
    svg+=line(377.5,37,377.5,291,C.ink,2)
      +text(320,319,'칸당 8 B    ·    쓰기 128 B    ·    '+(p?'10 sectors    ·    40%':'8 sectors    ·    50%'),19,C.ink,'middle',600);
    return {svg,note:'각 줄은 해당 행의 첫 바이트가 속한 sector에서 시작한다. 오른쪽 숫자는 그 행이 접근한 모든 sector의 개수다.'};
  }
});
