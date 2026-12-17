GPUFigures.add({
  id:'c03-sector',full:'ch02-fig02',
  title:'한 lane이 실제로 쓰는 4바이트는 어디일까?',
  steps:['Word 하나','Sector 하나','Warp 전체'],
  printStep:1,
  printCaption:'주황색 word는 lane 11의 몫이다. Sector 1의 바이트 44~47에 놓인다. 같은 sector의 나머지 word 일곱 개를 lane 8~10, 12~15와 연결해 보자.',
  controls:[{label:'Lane',min:0,max:31,initial:11}],
  height:224,
  render([lane],{grid,text,block,rect,line,C},step){
    const sector=lane>>3,offset=lane*4;
    let svg=text(14,21,'정렬된 주소   +   '+offset+' B',19,C.ink,'start',600);
    svg+=text(626,21,'Lane '+lane,19,C.orange,'end',700);
    for(let s=0;s<4;s++){
      const x=12+s*155;
      svg+=rect(x,56,151,71,s===sector?C.sky:C.faint,'none',4);
      svg+=text(x+76,74,'Sector '+s,16,s===sector?C.blue:C.muted,'middle',600);
      for(let j=0;j<8;j++) {
        const i=8*s+j,selected=i===lane,used=step===2||step===1&&s===sector;
        svg+=rect(x+5+18*j,92,15,28,selected?C.orange:used?C.blue:C.paper,C.rule,2);
      }
      svg+=text(x+76,145,32*s+'–'+(32*s+31)+' B',16,C.muted);
    }
    const word='바이트 '+offset+'–'+(offset+3)+'   ·   FP32 값 하나';
    svg+=block(46,170,548,44,[word,'8 lanes × 4 B = 32 B','4 sectors × 32 B = 128 B'][step],C.faint,C.ink,20);
    return {svg,note:['주황색 word는 한 lane이 요청한 4바이트다. 이 word가 속한 sector가 여기서 transaction을 세는 단위다.',
      'Lane '+(8*sector)+'~'+(8*sector+7)+'까지가 같은 sector를 채운다. 32바이트를 모두 사용한다.',
      '여덟 lane씩 네 그룹이 cache line 하나를 정확히 채운다. Stride를 바꾸면 접근하는 sector가 달라진다.'][step]};
  }
});
