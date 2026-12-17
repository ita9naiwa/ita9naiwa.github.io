GPUFigures.add({
  id:'c16-page-lifetime',
  title:'Loader는 page 0과 1을 언제 재사용할 수 있을까?',
  printCaption:'KV store는 page 0과 1을 읽고 나서 해제한다. Store가 목적지에 쓰기를 마치는 동안 loader는 이 자리에 MLP를 미리 읽어 올 수 있다.',
  controls:[{label:'KV store',options:['원본 읽는 중','원본 해제','쓰기 완료'],initial:1}],
  height:311,
  render([stage],{text,rect,line,block,arrow,C}){
    let svg=text(16,21,'13 pages × 16 KiB',21,C.ink,'start',700)
      +text(624,21,'208 KiB + 19 KiB fixed',19,C.muted,'end',600);
    for(let j=0;j<13;j++){
      const x=16+47*j;
      const color=j<2?stage?C.teal:C.orange:j<7?C.blue:C.purple;
      svg+=block(x,51,43,39,j,color,C.paper,19);
    }
    svg+=text(61,112,stage?'MLP':'KV',19,stage?C.teal:C.orange,'middle',700)
      +text(225,112,'GQA softmax',19,C.blue,'middle',700)
      +text(484,112,'O-Proj weights',19,C.purple,'middle',700)
      +line(16,136,624,136,C.rule)
      +text(16,162,'Pages 0–1',18,C.ink,'start',600)
      +text(16,211,'KV store',18,C.ink,'start',600);
    const cells=[
      ['KV source','MLP prefetch','MLP prefetch'],
      ['Read source','Writes pending','Writes done']
    ];
    for(let j=0;j<3;j++) {
      const left=136+j*163;
      const color=j===0||j===1&&stage===1?C.orange:C.teal;
      for(let r=0;r<2;r++){
        const ink=r?color:j?C.teal:C.orange;
        svg+=block(left,144+r*49,159,36,cells[r][j],j===stage?ink:C.faint,j===stage?C.paper:C.muted,18);
      }
    }
    svg+=arrow(138,246,620,246,C.muted)
      +text(320,281,['MLP는 원본 page가 빌 때까지 기다린다.','MLP는 읽어도 되지만 KV 공개는 기다린다.','저장을 마친 KV 데이터를 공개할 수 있다.'][stage],20,C.ink,'middle',650);
    return {svg,note:['저장하는 쪽에서 아직 두 page를 모두 쓴다. 나머지는 softmax용 다섯 page와 가중치용 여섯 page가 차지한다.','읽기 완료를 기다리면 저장하는 쪽이 shared memory 원본을 더 이상 읽지 않아 그 자리를 재사용할 수 있다. KV 쓰기 완료까지 보장하지는 않는다.','쓰기까지 모두 기다리고 writer를 동기화한 뒤 GPU 범위의 release로 목적지 데이터를 consumer에 공개할 수 있다.'][stage]};
  }
});
