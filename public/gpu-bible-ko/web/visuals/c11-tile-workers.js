GPUFigures.add({
  id: 'c11-tile-workers',
  title: 'Query 997에 쓸 key를 어느 thread가 읽을까?',
  printCaption: '마지막 CuTe tile에서 thread 5가 key와 value 997을 읽는다. Thread 37이 둘을 사용해 query 997을 갱신한다. Thread 45에는 유효한 query가 없지만 두 barrier에 모두 도달해야 한다.',
  controls: [
    {label:'Key tile',options:['처음','끝에서 두 번째','마지막'],initial:2},
    {label:'읽는 thread',min:0,max:31,initial:5}
  ],
  height: 347,
  render([tile,t], {text,line,rect,block,arrow,C}) {
    const start=[0,960,992][tile], key=start+t, valid=key<1000;
    const first=valid?'K, V의 행 '+key:'0 채우기';
    let svg=text(320,20,'CTA 15   ·   N = 1,000   ·   K/V 시작점 '+start,21,C.ink,'middle',650);
    const x=[112,320,528];
    [t,37,45].forEach((id,i)=>{
      const color=[C.blue,C.teal,C.muted][i], cx=x[i];
      svg+=text(cx,61,'Thread '+id,20,color,'middle',650)
        +block(cx-93,83,186,39,i===0?first:'K/V 읽기 없음',i===0?C.sky:C.faint,color,19)
        +line(cx,122,cx,135,color,2)
        +line(cx,160,cx,179,color,2)
        +block(cx-93,180,186,40,i===2?'Query 없음':'Query '+(960+id),i===2?C.faint:C.mint,i===2?C.muted:C.teal,20)
        +line(cx,220,cx,234,color,2);
    });
    for (const [y,label] of [[135,'Barrier 1    ·    공유할 K와 V 준비 완료'],[234,'Barrier 2    ·    공유 공간 재사용 가능']])
      svg+=block(12,y,616,26,label,C.ink,C.paper,18);
    svg+=text(320,286,'Thread 37   ·   '+(valid?'rS['+t+'] ← sK['+t+', :]':'key '+key+' 범위 밖'),20,C.blue,'middle',600)
      +text(320,320,valid?'rO[2]에 더할 값은 가중치 × sV['+t+', 2]다.':'이 tile의 위치 '+t+'은 갱신에서 제외한다.',20,C.teal,'middle',600);
    return {svg,note:'Thread 0~31만 공유할 행을 읽는다. Query index가 999를 넘는 24개를 포함한 전체 thread 64개가 두 barrier 모두에 도달한다.'};
  }
});
