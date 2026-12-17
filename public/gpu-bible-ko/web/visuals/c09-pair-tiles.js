GPUFigures.add({
  id:'c09-pair-tiles',
  title:'두 CTA가 함께 수행하는 MMA에서 각 피연산자는 누가 가져올까?',
  printCaption:'CTA 0은 두 출력 tile에 쓸 B의 열 5를 읽는다. A의 행 70은 CTA 0의 결과에, 행 198은 CTA 1의 로컬 행 70에 기여한다.',
  controls:[{label:'출력 열',min:0,max:255,initial:5}],
  height:354,
  render([col],{rect,text,line,dot,C}){
    const x=197+col+0.5;
    let svg=text(97,24,'A의 행',20,C.ink,'middle',650)
      +text(325,24,'B의 열',20,C.ink,'middle',650)
      +text(542,24,'TMEM의 C',20,C.ink,'middle',650);
    for(let i=0;i<2;i++){
      const top=98+96*i,left=197+128*i,ink=i?C.teal:C.blue,fill=i?C.mint:C.sky;
      const range=i?'128–255':'0–127',y=top+53;
      svg+=rect(left,45,128,36,fill,ink,2)+text(left+64,63,range,18,ink,'middle',650)
        +text(16,top+25,'CTA '+i,19,ink,'start',650)
        +text(16,top+52,range,18,ink,'start',600)
        +rect(115,top,62,95,fill,ink,2)+rect(197,top,256,95,fill,ink,2)
        +line(115,y,453,y,C.orange,2)
        +text(470,top+24,'CTA '+i,20,ink,'start',650)
        +text(470,top+49,'C['+(70+128*i)+', '+col+']',18,C.ink,'start',600)
        +text(470,top+74,'로컬 행 70',18,C.muted,'start');
    }
    svg+=line(x,81,x,289,C.orange,2);
    for(let i=0;i<2;i++)svg+=dot(x,151+96*i,6,C.orange,C.paper,1.5);
    svg+=text(320,319,'CTA '+(col>>7)+'에서 B의 열 '+col+'을 두 행에 함께 공급한다.',21,C.orange,'middle',650)
      +text(320,343,'파란색은 CTA 0, 초록색은 CTA 1의 몫이다.',16,C.muted);
    return {svg,note:'K 방향으로 16개 위치를 처리할 때마다 두 CTA는 각각 A의 128행과 B의 128열을 가져온다. 두 CTA는 결과 중 자신이 맡은 128 × 256 영역을 각각 보관한다.'};
  }
});
