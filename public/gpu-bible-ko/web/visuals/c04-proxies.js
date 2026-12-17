GPUFigures.add({
  id:'c04-proxies',full:'ch03-fig03',
  title:'공유 tile에 마지막으로 쓴 쪽은 누구일까?',
  printCaption:'Generic store를 수행한 모든 thread가 proxy fence를 발행한다. CTA barrier에서 이 thread들이 모두 모인 뒤 선택된 thread가 TMA store를 발행한다.',
  controls:[{label:'방향',options:['TMA → Thread','Thread → TMA'],initial:1}],
  steps:['쓰기','순서','읽기'],printStep:2,height:220,
  render([dir],{block,text,arrow,line,C},step) {
    const a=dir?'Threads':'TMA', b=dir?'TMA':'Threads';
    let svg=block(12,67,140,59,a,C.sky,C.blue,21)+block(490,67,138,59,b,step===2?C.mint:C.faint,step===2?C.teal:C.muted,21);
    svg+=text(82,42,'Writer',17,C.muted)+text(559,42,'Reader',17,C.muted);
    svg+=arrow(154,97,220,97,C.blue,3);
    svg+=block(222,67,195,59,'Shared tile',C.sky,C.blue,20);
    if(step===2)svg+=arrow(420,97,488,97,C.teal,3);
    else svg+=line(454,76,454,118,C.orange,4);
    svg+=text(320,166,[
      dir?'st.shared':'TMA로 shared memory에 load',
      dir?'fence.proxy.async.shared::cta   →   bar.sync':'mbarrier 완료   →   wait 성공',
      dir?'한 thread가 TMA store 발행':'대기하던 thread가 데이터 읽기 가능'
    ][step],19,C.ink,'middle',600);
    return {svg,note:(dir?[
      '여러 thread가 generic proxy를 통해 tile에 쓸 수 있다. TMA store는 async proxy를 통해 이를 읽는다.',
      '각 쓰기 thread가 proxy fence로 자신의 쓰기 순서를 보장한다. 이어서 CTA barrier가 쓰기 thread와 발행 thread를 동기화한다.',
      '이제 비동기 읽기를 시작해도 된다. 엔진이 읽기를 마친 뒤에 이 공유 버퍼를 재사용하자.'
    ]:[
      'TMA 엔진은 tile을 비동기로 쓴다. Load를 발행했다고 해서 대상 데이터를 바로 사용할 수 있는 것은 아니다.',
      '도착 횟수와 transaction 바이트 수가 모두 충족되면 phase가 끝난다. Consumer는 이 phase를 기다린다.',
      'Acquire wait가 성공하면 대기하던 thread에서 완료된 쓰기를 볼 수 있다. 이제 shared memory에서 읽을 수 있다.'
    ])[step]};
  }
});
