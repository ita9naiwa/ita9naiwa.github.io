GPUFigures.add({
  id:'c01-saxpy-stride',
  title:'SAXPY의 thread 하나가 맡는 원소 네 개는 무엇일까?',
  printCaption:'Thread 77은 원소 77, 333, 589, 845를 각각 독립적으로 요청할 수 있다. 반복할 때마다 thread 78이 바로 다음 float를 읽는다.',
  controls:[{label:'첫 표시 thread',min:0,max:252,initial:77}],
  height:298,
  render([t],{text,block,arrow,C}){
    let svg=text(16,25,'Block 0',19,C.muted,'start',600);
    for(let k=0;k<4;k++){
      const x=157+126*k;
      svg+=text(x+41,25,'k = '+k,20,C.ink,'middle',600);
      for(let r=0;r<4;r++){
        const y=52+49*r;
        if(!k)svg+=text(16,y+20,'Thread '+(t+r),19,!r?C.blue:C.ink,'start',r?500:700);
        svg+=block(x,y,82,40,t+r+256*k,r===0?C.blue:r===1?C.mint:C.faint,r===0?C.paper:r===1?C.teal:C.ink,21);
      }
      if(k<3)svg+=arrow(x+86,72,x+122,72,C.blue,2.5);
    }
    svg+=arrow(139,75,139,118,C.teal,2.5)
      +text(17,273,'다음 thread   +1',20,C.teal,'start',600)
      +text(620,273,'다음 반복   +256',20,C.blue,'end',600);
    return {svg,note:'Offset은 원소 단위다. Thread '+t+'의 load 위치는 매번 한 block 크기인 float 256개만큼 전진한다. 이웃 thread의 시작 위치는 4바이트 뒤다.'};
  }
});
