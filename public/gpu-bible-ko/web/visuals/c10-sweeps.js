GPUFigures.add({
  id:'c10-sweeps',full:'ch10-fig01',
  title:'Tensor 전체를 훑는 작업 중 어느 네 번이 사라질까?',
  printCaption:'Add + RMSNorm에서 h를 다시 읽는 두 번과 n의 쓰기 및 읽기가 사라진다. Residual h를 반환하려면 여전히 쓰기 한 번이 필요하다. 행 통계량과 가중치 vector는 계산에서 뺐다.',
  steps:['개별 실행','h 재사용','n을 로컬에 유지'], printStep:2,controls:[], height:222,
  render([],{block,text,line,C},s){
    let svg=text(25,23,'읽기',18,C.blue,'start')+text(615,23,'쓰기',18,C.orange,'end');
    const passes=['x','r','h','h','n','h','n','y'];
    passes.forEach((v,i)=>{
      let x=24+i*74, gone=s>0&&(i===2||i===3)||s===2&&(i===4||i===6);
      svg+=block(x,48,70,72,v,gone?C.faint:i<5?C.sky:C.sand,gone?C.muted:i<5?C.blue:C.orange,26);
      if(gone) svg+=line(x+6,110,x+64,58,C.red,3);
    });
    svg+=line(391,26,391,133,C.ink,2)+block(24,153,588,52,(8-2*s)+'개 tensor × 128 MiB = '+(8-2*s)*128+' MiB',C.mint,C.teal,22);
    return {svg,note:['M × D 전체를 한 번 전송할 때마다 한 칸으로 센다. 여기서는 M = D = 8,192이고 각 원소의 크기는 2 B다.','같은 CTA가 h를 보관해 reduction과 정규화에 모두 쓸 수 있다. h의 출력용 복사는 남는다.','y를 쓰기 전에 scale을 적용한다. 다른 kernel이 n을 필요로 하지 않으므로 n의 메모리 왕복도 사라진다.'][s]};
  }
});
