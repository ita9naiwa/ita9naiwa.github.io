GPUFigures.add({
  id:'c17-width',
  title:'가능한 load 하나에 BF16 값이 몇 개 들어갈까?',
  printCaption:'이 장의 연속 BF16 모델에서는 divisibility가 원소 여덟 개라면 16 byte vector를 쓸 수 있다. 정렬 조건만으로 최종 명령어가 정해지지는 않는다.',
  controls:[{label:'Divisibility',options:['1','2','4','8','16'],initial:3}],height:201,
  render([k],{text,block,C}){
    let n=Math.min(8,2**k);
    let svg=text(22,23,'연속된 BF16 값 여덟 개',19,C.ink,'start');
    for(let j=0;j<8;j++){
      const even=Math.floor(j/n)%2===0;
      svg+=block(22+j*74,56,j%n===n-1?64:73,55,j,even?C.sky:C.mint,even?C.blue:C.teal,21);
    }
    svg+=block(22,138,589,46,'min(16, '+2**k+' × 2) = '+n*2+' bytes  ·  '+n*16+' bits',C.faint,C.ink,21);
    return {svg,note:'이 너비 모델에서는 값 여덟 개를 '+8/n+'개 묶음으로 나눈다'+(n===8?'':'')+'. 컴파일러가 실제로 생성한 너비는 SASS에서 확인한다.'};
  }
});
