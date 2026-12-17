GPUFigures.add({
  id:'c02-column-pairs',
  title:"열 번호를 두 좌표로 나누기",
  printCaption:"열 2와 3은 두 번째 쌍에 속한다. 각 쌍에서 위치는 0부터 센다.",
  controls:[{"label":"열","min":0,"max":3,"initial":2}],
  height:197,
  render([n],{rect,text,block,arrow,C}){
    let svg=text(15,27,'열',19,C.muted,'start');
    for(let k=0;k<2;k++){
      const x=119+254*k, color=k?C.teal:C.blue;
      svg+=rect(x,58,241,105,k?C.mint:C.sky,color,8)
        +text(x+120,80,'쌍 '+k+'  ·  Thread '+k,19,color,'middle',650);
      for(let i=0;i<2;i++){
        const j=2*k+i,X=x+10+113*i;
        svg+=block(X,8,107,36,j,j===n?color:C.faint,j===n?C.paper:C.ink,21)
          +block(X,102,107,48,'위치 '+i,j===n?color:C.paper,j===n?C.paper:color,19);
        if(j===n)svg+=arrow(X+53,45,X+53,66,color,2);
      }
    }
    svg+=text(320,182,'열 '+n+'     →     (place, pair) = ('+n%2+', '+Math.floor(n/2)+')',19,C.ink,'middle',600);
    return {svg,note:'열 번호를 2로 나누면 몫은 쌍 번호, 나머지는 그 쌍 안에서의 위치다.'};
  }
});
