GPUFigures.add({
  id: 'c16-register-split',
  title: 'Thread 640개짜리 CTA에 맞는 register 분할은?',
  printCaption: 'System thread 128개에 각각 64개, consumer thread 512개에 각각 104개를 주면 B300의 SM 하나에 있는 register 65,536개 중 61,440개를 쓴다.',
  controls: [
    {label: 'System thread당 register', min: 48, max: 96, step: 8, initial: 64},
    {label: 'Consumer thread당 register', options: ['104', '112', '120'], initial: 0}
  ],
  height: 330,
  render([system, index], {rect, text, line, C}) {
    const consumers = [104, 112, 120];
    const capacity = 65536;
    const systemRegs = 128 * system;
    const consumerRegs = 512 * consumers[index];
    const spare = capacity - systemRegs - consumerRegs;
    const fmt = n => n.toLocaleString('en-US');
    const scale = 525 / capacity;
    let svg = text(18, 18, '128 × ' + system + ' = ' + fmt(systemRegs) + ' system', 18, C.blue, 'start', 600);
    svg += text(622, 18, '512 × ' + consumers[index] + ' = ' + fmt(consumerRegs) + ' consumer', 18, C.purple, 'end', 600);
    svg += rect(18, 44, 525, 30, C.faint, C.rule, 0);
    svg += rect(18, 44, systemRegs * scale, 30, C.blue, 'none', 0);
    svg += rect(18 + systemRegs * scale, 44, Math.min(capacity - systemRegs, consumerRegs) * scale, 30, C.purple, 'none', 0);
    if (spare < 0) svg += rect(543, 44, -spare * scale, 30, C.red, 'none', 0);
    svg += line(543, 33, 543, 85, C.ink, 2);
    svg += text(543, 100, '65,536 limit', 16, C.ink, 'middle', 600);
    svg += text(18, 100, fmt(Math.abs(spare)) + (spare < 0 ? ' over budget' : ' spare'), 19, spare < 0 ? C.red : C.teal, 'start', 700);

    svg += text(18, 146, 'Consumer', 17, C.muted, 'start', 600);
    svg += text(369, 130, 'System registers per thread', 17, C.muted, 'middle', 600);
    for (let i = 0; i < 7; i++) {
      const sys = 48 + 8 * i;
      const x = 118 + i * 73;
      svg += text(x + 34, 160, sys, 17, sys === system ? C.ink : C.muted, 'middle', sys === system ? 700 : 500);
      consumers.forEach((cons, j) => {
        const y = 178 + 47 * j;
        const active = sys === system && j === index;
        const fits = 128 * sys + 512 * cons <= capacity;
        const color = fits ? C.teal : C.red;
        if (i === 0) svg += text(91, y + 20, cons, 18, j === index ? C.ink : C.muted, 'end', j === index ? 700 : 500);
        svg += rect(x, y, 67, 40, active ? color : fits ? C.mint : C.rose, active ? C.ink : 'none', 3, 2);
        svg += text(x + 33.5, y + 20, fits ? 'Fits' : 'Over', 16, active ? C.paper : color, 'middle', active ? 700 : 500);
      });
    }
    return {svg, note: 'Consumer 하나당 register 여덟 개를 추가하면 CTA당 4,096개가 더 든다. System thread 하나당 여덟 개씩 추가하면 1,024개만 더 든다.'};
  }
});
