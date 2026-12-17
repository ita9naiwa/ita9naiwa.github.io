GPUFigures.add({
  id:'c14-hybrid',
  title:'KV head 여덟 개로 GPU 열여섯 개를 어떻게 쓸까?',
  printCaption:'Sequence를 둘로 나눈 뒤 각 절반에서 all-to-all로 GPU마다 KV head 하나씩을 배정한다. GPU 0과 8은 ring을 통해 head 0의 앞뒤 절반을 교환한다.',
  controls:[{label:'KV head',min:0,max:7,initial:0}],
  height:308,
  render([h],{text,rect,arrow,line,C}){
    let svg=text(18,22,'KV head',19,C.muted,'start');
    for(let g=0;g<2;g++){
      const y=68+124*g,ink=g?C.teal:C.blue,fill=g?C.mint:C.sky;
      svg+=text(18,y-12,g?'뒤 절반':'앞 절반',18,ink,'start',650)
        +text(18,y+12,'65,536 tokens',17,ink,'start')
        +line(148,y+(g?35:-35),621,y+(g?35:-35),ink,2);
      for(let j=0;j<8;j++){
        const x=151+60*j,sel=j===h;
        if(!g)svg+=text(x+25,18,j,18,sel?C.ink:C.muted,'middle',sel?700:500);
        svg+=rect(x,y-24,50,48,sel?ink:fill,ink,5)
          +text(x+25,y,j+8*g,21,sel?C.paper:ink,'middle',650);
        if(!g){
          const c=sel?C.orange:C.rule,w=sel?3:1.5;
          svg+=arrow(x+16,99,x+16,161,c,w)+arrow(x+34,161,x+34,99,c,w);
        }
      }
    }
    svg+=text(320,250,'각 칸은 all-to-all 이후의 GPU 번호다.',19,C.muted)
      +text(320,284,'Head '+h+'    •    GPU '+h+'  ↔  GPU '+(h+8)+'    •    131,072 tokens',21,C.ink,'middle',650);
    return {svg,note:'각 행은 하나의 Ulysses group이다. 같은 열의 두 GPU가 같은 head의 K와 V를 교환한다. 여덟 쌍 모두 병렬로 실행할 수 있다.'};
  }
});
