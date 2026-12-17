GPUFigures.add({
  id:'c12-launch',
  title:'CuTe kernel을 실행할 수 있는 호출자는 누구일까?',
  printCaption:'일반 Python 코드가 JIT host wrapper를 호출한다. Wrapper가 CUDA stream에 kernel 실행을 등록한다. Device에서 호출한 JIT helper는 컴파일할 때 호출부에 인라인된다.',
  controls:[{label:'호출자',options:['Python','@cute.jit','@cute.kernel'],initial:1},{label:'호출 대상',options:['@cute.jit','@cute.kernel'],initial:1}],
  height:190,
  render([i,j],{block,text,arrow,C}){
    const types=['Python','@cute.jit','@cute.kernel'], valid=!j||i===1;
    const name=j?(valid?'.launch(…)':'불가'):i?'Inline':'Host call';
    let svg=text(110,25,'호출자',17,C.muted)+text(530,25,'호출 대상',17,C.muted)
      +block(15,48,190,58,types[i],C.sky,C.blue,21)+block(435,48,190,58,types[j+1],C.lilac,C.purple,21)
      +text(320,57,name,20,valid?C.teal:C.red)+arrow(218,88,422,88,valid?C.teal:C.red,3);
    const note=j?['둘 사이에 host wrapper를 추가한다.','Wrapper가 grid, block, stream을 지정한다.','두 번째 kernel 실행을 host wrapper로 옮긴다.'][i]:
      ['일반 Python 코드에서는 JIT wrapper를 통해 진입한다.','컴파일할 때 helper가 호출부에 통합된다.','Device helper는 같은 kernel의 일부로 실행된다.'][i];
    svg+=block(15,128,610,46,j?(valid?'GPU 작업 등록':'실행 안 함'):i?'새 kernel 실행 없음':'JIT wrapper 실행',valid?C.mint:C.rose,valid?C.teal:C.red);
    return {svg,note};
  }
});
