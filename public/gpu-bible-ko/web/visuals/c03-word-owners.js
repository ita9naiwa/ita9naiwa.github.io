GPUFigures.add({
  id:'c03-word-owners',
  title:'한 warp가 같은 sector를 몇 번이나 요청할까?',
  printCaption:'Lane 0과 1은 sector 0에서 연속한 word 네 개씩을 맡는다. Scalar 명령어는 매번 lane마다 word 하나를 읽고 같은 sector를 다시 요청한다. Vector 명령어 하나는 word 여덟 개를 모두 읽는다.',
  controls:[{label:'행 내부의 sector',min:0,max:15,initial:0}],
  height:330,
  render([s],{text,block,rect,line,C}){
    const x=w=>148+60*w;
    let svg=text(14,22,'Sector '+s,21,C.ink,'start',650);
    for(let pair=0;pair<2;pair++)
      svg+=block(x(pair*4),4,236,36,'Lane '+(2*s+pair),pair?C.mint:C.sky,pair?C.teal:C.blue,21);
    svg+=text(14,65,'Word',19,C.muted,'start');
    for(let w=0;w<8;w++) svg+=text(x(w)+28,65,8*s+w,20,C.ink);
    for(let k=0;k<5;k++){
      const y=k===4?269:86+40*k;
      svg+=text(14,y+16,k===4?'Vector':'Scalar '+(k+1),20,C.ink,'start',600);
      for(let w=0;w<8;w++){
        const used=k===4||w%4===k;
        svg+=rect(x(w),y,56,32,used?(w<4?C.blue:C.teal):C.faint,used?'none':C.rule,3);
      }
    }
    svg+=line(14,253,624,253)+text(386,318,'색칠한 칸마다 4 B 읽기',17,C.muted);
    return {svg,note:'Sector '+s+'의 바이트 범위는 '+(32*s)+'~'+(32*s+31)+'. 전체 sector 16개에 대해 scalar load 네 번은 총 64개를 요청한다. Vector load는 16개를 요청한다.'};
  }
});
