GPUFigures.add({
  id:'c15-padding',full:'ch15-fig02',
  title:'129번째 행을 추가하면 얼마가 더 들까?',
  printCaption:'한 expert가 129행을 맡고 tile 높이가 128이면 할당량은 256 slot으로 올림된다. 두 번째 tile에서 실제 배정은 한 행뿐이다.',
  controls:[{label:'배정한 행 수',min:0,max:256,initial:129},{label:'정렬 단위',options:['16','128'],initial:1}],height:219,
  render([n,k],{text,rect,block,line,C}){
    const a=k?128:16,slots=Math.ceil(n/a)*a;
    let svg=text(29,24,'Expert 하나에 배정한 행',19,C.ink,'start')
      +text(602,24,slots/a+' tiles',18,C.muted,'end')+rect(29,55,576,55,C.faint);
    if(slots>n) svg+=rect(29+2.25*n,55,2.25*(slots-n),55,C.sand,'none',0);
    if(n)svg+=rect(29,55,2.25*n,55,C.blue,'none',0);
    for(let i=a;i<256;i+=a)svg+=line(29+2.25*i,49,29+2.25*i,116,C.paper,1.5);
    svg+=text(27,136,'0',16)+text(317,136,128,16)+text(601,136,256,16)
      +block(29,162,182,42,n+' real',C.sky,C.blue)
      +block(219,162,189,42,slots-n+' padding',C.sand,C.orange)
      +block(416,162,189,42,slots+' slots',C.faint);
    return {svg,note:!n?'입력이 없는 expert는 tile이 필요 없다.':slots===n?'모든 slot이 채워져 있다. Sentinel 행이 필요 없다.':'마지막 tile의 유효 행은 '+(n%a)+'개, padding 행은 '+(slots-n)+'개다. 회색 영역은 할당 범위 밖이다.'};
  }
});
