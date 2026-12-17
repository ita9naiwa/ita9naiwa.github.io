GPUFigures.add({
  id: 'c07-cta-handoff',
  title: 'Thread (2, 17)의 두 피연산자는 어떤 thread가 복사할까?',
  printCaption: 'Thread (3, 17)이 6을, thread (2, 3)이 5를 복사한다. Block barrier를 지나면 thread (2, 17)이 k = 3에서 갱신에 쓸 두 값을 shared memory에서 읽는다.',
  controls: [{label:'첫 slice의 k', min:0, max:31, initial:3}],
  height: 243,
  render([k], {text,block,line,arrow,rect,C}) {
    let svg=text(97,22,'복사하는 thread',19,C.ink,'middle',650)
      +text(302,22,'Shared memory',19,C.ink,'middle',650)
      +text(528,22,'Thread (2, 17)',19,C.ink,'middle',650);
    for (const [y,thread,src,self,color,fill] of [
      [78,'('+k+', 17)','A[17, '+k+']', k===2,C.blue,C.sky],
      [174,'(2, '+k+')','B['+k+', 2]', k===17,C.teal,C.mint]
    ]) {
      const v = k===3 ? (y===78 ? ' = 6' : ' = 5') : '';
      svg+=rect(8,y-36,178,72,fill,self?C.orange:'none',5,2)
        +text(97,y-15,thread,20,color,'middle',700)
        +text(97,y+15,src+v,19,color)
        +arrow(190,y,221,y,color,2.5)
        +block(225,y-24,154,48,'s'+src,fill,color,20)
        +arrow(383,y,448,y+(y===78?24:-24),color,2.5);
    }
    svg+=line(408,43,408,209,C.muted,2,'5 4')
      +text(408,226,'Block barrier',17,C.muted,'middle',600)
      +rect(451,72,177,108,C.sand)
      +text(540,98,'C[17, 2]',22,C.orange,'middle',700)
      +text(540,128,'k = '+k,19,C.ink)
      +text(540,158,k===3?'6 × 5 더하기':'A × B 더하기',21,C.orange,'middle',600);
    const own=k===2?'A[17, 2]':k===17?'B[17, 2]':'';
    return {svg,note:own ? '테두리로 표시한 thread가 '+own+'을 직접 복사한다. 다른 피연산자는 여전히 이웃에게서 받는다.' :
      '두 피연산자를 모두 이웃에게서 받는다. k = 2일 때는 A를, k = 17일 때는 B를 직접 복사해 쓴다.'};
  }
});
