GPUFigures.add({
  id: 'c01-data-path',
  full: 'ch01-fig02',
  title: 'Load 요청은 어디까지 갈까?',
  steps: ['L1 hit', 'L2 hit', '둘 다 miss'],
  controls: [],
  printStep: 2,
  printCaption: 'Cache를 사용할 수 있는 load는 L1이나 L2에서 hit가 날 수 있다. 둘 다 miss면 요청이 HBM까지 간다. 반환 경로를 따라 요청한 값이 thread에 전달된다.',
  height: 226,
  render(_, {block,rect,line,text,arrow,C}, step) {
    const source = step+1;
    let svg = rect(10,34,309,169,C.faint,'none',7);
    svg += text(164,18,'단일 SM',17,C.muted);
    svg += text(482,18,'SM 간 공유',17,C.muted);
    const nodes = ['Thread','L1','L2','HBM'];
    nodes.forEach((label,i)=>{
      const x = 24+i*160;
      svg += block(x,94,112,52,label,i===source?C.teal:i<source?C.sky:C.faint,i===source?C.paper:i<source?C.blue:C.muted,21);
      if (i < source) {
        svg += arrow(x+112,112,x+158,112,C.blue);
        svg += arrow(x+158,132,x+112,132,C.teal);
      }
      if (i<=source) {
        svg += text(x+56,70,i===0?'요청':i<source?'Miss':i===3?'읽기':'Hit',17,i===source?C.teal:C.blue,'middle',600);
        svg += text(x+56,170,i===source?'데이터 위치':i===0?'Register':'반환',16,C.teal);
      }
    });
    const note=['SM이 L1에서 cache line을 찾는다. L2에 요청하지 않고도 load를 마칠 수 있다.',
      'L1에서는 miss가 났지만 L2에 이미 데이터가 있다. GPU는 HBM을 읽을 필요가 없다.',
      '마지막 경우에만 HBM을 읽는다. 따라서 실제 kernel이 실행하는 load 명령어 수는 HBM 전송량으로 추정한 것보다 훨씬 많을 수 있다.'][step];
    return {svg,note};
  }
});
