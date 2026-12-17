GPUFigures.add({
  id: 'c00-loading-schedule',
  title: '다음 tile이 준비될 때까지 곱셈기는 얼마나 기다릴까?',
  printCaption: 'Slot 0과 1은 각각 곱셈이 끝날 때까지 tile을 보관한다. Slot이 두 개면 시점 12~18과 22~28에 곱셈기가 할 일이 없다.',
  controls: [{label:'Slot 수', min:2, max:8, initial:2}],
  height: 381,
  render([slots], {rect,text,line,block,C}) {
    const free = Array(slots).fill(0), rows = [];
    let finish = 0;
    for (let tile=0; tile<6; tile++) {
      const slot = tile % slots;
      const load = free[slot], ready = load + 8;
      const start = Math.max(ready,finish);
      finish = free[slot] = start + 2;
      rows.push({tile,slot,load,ready,start,finish});
    }
    const x = t=>141+15*t;
    let svg = '';
    for (const [left, width, label, bg, fg] of [
      [14,100,'Load',C.sky,C.blue], [127,168,'MMA 대기',C.faint,C.muted],
      [308,112,'MMA',C.teal,C.paper], [433,194,'Tile 미준비',C.sand,C.orange]
    ]) svg+=block(left,5,width,32,label,bg,fg,18);
    svg+=text(29,63,'Tile',17,C.muted)+text(90,63,'Slot',17,C.muted);
    for (let t=0;t<=32;t+=2) {
      svg+=text(x(t),63,t,17,C.ink)+line(x(t),80,x(t),337,C.rule,1,'3 3');
    }
    let previous = 8;
    for (const {tile,slot,load,ready,start,finish:end} of rows) {
      const y = 82+tile*35;
      svg+=text(29,y+14,tile,19,C.ink,'middle',650)
        +text(90,y+14,slot,19,C.ink)
        +block(x(load),y,120,28,load+'–'+ready,C.sky,C.blue,17);
      if (ready<start) svg+=rect(x(ready),y,x(start)-x(ready),28,C.faint,C.rule,2);
      svg+=rect(x(start),y,30,28,C.teal);
      if (previous<start) svg+=block(x(previous),302,x(start)-x(previous),32,previous+'–'+start,C.sand,C.orange,17);
      svg+=block(x(start)+1,302,28,32,tile,C.teal,C.paper,18);
      previous=end;
    }
    svg+=text(12,318,'MMA tile',19,C.ink,'start',650)
      +text(12,363,'시작 후 유휴 시간   '+(finish-20)+' 시간 단위',19,C.orange,'start',650)
      +text(626,363,'마지막 tile 종료 시점   '+finish,19,C.teal,'end',650);
    const first = rows[slots];
    const note = first ? 'Tile '+slots+'의 경우 시점 10에 slot 0을 쓰기 시작하고 18에 load를 마친다. '+
      (finish>20 ? '이 tile을 기다리는 시간은 '+(18-rows[slots-1].finish)+' 시간 단위다.' : '곱셈기가 두 시간 단위마다 새 tile을 처리할 수 있다.') :
      '여섯 번의 load가 동시에 시작된다. 곱셈기는 시점 8부터 20까지 쉬지 않고 동작한다.';
    return {svg,note};
  }
});
