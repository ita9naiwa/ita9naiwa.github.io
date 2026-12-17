GPUFigures.add({
  id:'c08-release-cursor',
  title:'WGMMA wait 이후 consumer는 어느 slot을 반환할 수 있을까?',
  printCaption:'Slot 0에서 tile 4를 발행하면 wait_group(2)는 tile 0~2의 완료를 보장한다. Tile 3과 4가 아직 진행 중이어도 consumer는 slot 2를 반환할 수 있다.',
  controls:[{label:'마지막으로 발행한 tile',min:0,max:11,initial:4},{label:'허용하는 미완료 batch 수',min:0,max:3,initial:2}],
  height:329,
  render([k,n],{text,block,rect,arrow,C}){
    const safe=k-n;
    let svg=text(320,21,'After wait_group('+n+')',22,C.ink,'middle',650);
    for(let i=0;i<4;i++){
      const x=16+i*153;
      const tile=k-((k-i+4)%4);
      const release=tile>=0&&tile===safe, held=tile>=0&&tile>safe;
      const fg=release?C.teal:held?C.orange:C.muted;
      svg+=text(x+74,94,'Slot '+i,19,C.ink,'middle',600);
      svg+=rect(x,117,147,87,release?C.mint:held?C.sand:C.faint,fg,5,release?2.5:1);
      svg+=text(x+74,142,tile<0?'—':'Tile '+tile,22,fg,'middle',650);
      svg+=text(x+74,181,tile<0?'미사용':held?'유지':release?'반환':'반환됨',18,fg,'middle',600);
      if(tile===k)svg+=text(x+74,53,'방금 발행',18,C.blue,'middle',650)+arrow(x+74,66,x+74,80,C.blue);
      if(release)svg+=arrow(x+74,232,x+74,207,C.teal)+text(x+74,252,'반환 가능',18,C.teal,'middle',650);
    }
    const summary=safe<0?'아직 완료가 보장된 batch가 없다.':
      'Tile '+safe+' 완료. 반환할 slot은 '+(safe%4)+', 순환 번호는 '+Math.floor(safe/4)+'이다.';
    svg+=block(12,279,616,40,summary,safe<0?C.sand:C.mint,safe<0?C.orange:C.teal,20);
    return {svg,note:'Tile마다 batch가 하나다. '+(safe<0?'발행한 batch가 하나도 끝나지 않은 상태에서 wait가 끝날 수 있다.':
      n===0?'한도가 0이면 발행한 batch가 모두 끝날 때까지 기다린다.':'누적된 모든 batch의 완료가 보장되는 마지막 tile은 '+safe+'이다. '+(n===1?'최신 batch가 아직 입력을 읽고 있을 수 있다.':'최근 batch '+n+'개가 아직 입력을 읽고 있을 수 있다.'))};
  }
});
