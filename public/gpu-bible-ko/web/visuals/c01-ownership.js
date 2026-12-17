GPUFigures.add({
  id: 'c01-ownership',
  full: 'ch01-fig01',
  title: 'Thread 하나는 어디서 실행될까?',
  steps: ['Grid', 'CTA 하나', 'Warp 하나'],
  printStep: 1,
  printCaption: '예제의 CTA 여섯 개에는 각각 thread가 128개씩 있다. CTA 하나에 속한 warp 네 개는 모두 같은 SM에서 실행된다. Thread 77은 해당 CTA의 warp 2, lane 13이다.',
  controls: [{label:'CTA 내 thread',min:0,max:127,initial:77}],
  height: 238,
  render([t], {block,rect,text,grid,arrow,C}, step) {
    const w = t >> 5, lane = t % 32;
    let svg = text(16,22,'6 CTAs  ×  128 threads',19,C.ink,'start',600);
    svg += text(624,22,'Thread ' + t + ' · CTA 5',19,C.blue,'end',600);
    if (step === 0) {
      svg += grid(16,64,3,2,100,60,(r,c,x,y) => {
        const b = r*3+c;
        return block(x,y,94,54,'CTA '+b,b===5?C.blue:C.faint,b===5?C.paper:C.ink);
      });
      svg += arrow(312,153,390,153,C.blue,3);
      svg += block(395,64,224,54,'SM 0',C.faint,C.muted);
      svg += block(395,124,224,54,'SM 1',C.sky,C.blue);
      svg += text(165,208,'Grid',17,C.muted) + text(507,208,'배치 예시',17,C.muted);
      return {svg,note:'Grid는 여러 CTA를 실행한다. 각 CTA는 하나의 SM에 배정되며, 한 SM이 여러 CTA를 동시에 실행할 수 있다.'};
    }
    svg += grid(16,55,32,4,13,39,(r,c,x,y) =>
      rect(x,y,11,34,r !== w ? C.faint : c===lane ? C.orange : C.blue,'none',2));
    for (let i=0;i<4;i++) {
      svg += text(451,72+39*i,'Warp '+i+'   ·   '+32*i+'–'+(32*i+31),18,i===w?C.blue:C.muted,'start',i===w?700:500);
    }
    if (step===1) return {svg,note:'32개씩 네 줄의 thread가 이 CTA를 구성한다. Thread '+t+'의 소속은 warp '+w+'. Thread 번호를 32의 배수 전후로 바꿔 보자.'};
    svg += text(16,227,t+' = '+w+' × 32 + '+lane,18,C.orange,'start',700);
    svg += text(624,227,'Lane '+lane,18,C.orange,'end',700);
    return {svg,note:'Warp '+w+'의 시작 위치는 thread '+w*32+'. 행 안에서 0부터 세면 주황색 lane이 나온다.'};
  }
});
