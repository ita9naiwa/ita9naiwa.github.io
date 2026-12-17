GPUFigures.add({
  id:'c14-tp',
  title:'두 tensor parallel 경로는 어디서 만날까?',
  printCaption:'각 rank는 자신이 맡은 A의 열 block으로 곱하고 activation을 적용한 뒤 대응하는 B의 행 block으로 곱한다. 두 부분 출력을 더해야 한다.',
  steps:['A 분할','Activation','B 곱하기','합산'],printStep:3,controls:[],height:238,
  render([],{text,block,arrow,C},s){
    let svg=text(18,20,'양쪽 rank에 같은 입력',17,C.muted,'start');
    for(let i=0;i<2;i++){
      const y=41+i*72,fill=i?C.mint:C.sky,ink=i?C.teal:C.blue;
      svg+=block(16,y,122,48,'X × A'+i,fill,ink,20);
      if(s>0)svg+=arrow(144,y+24,178,y+24,ink)+block(185,y,108,48,'ReLU',fill,ink);
      if(s>1)svg+=arrow(300,y+24,334,y+24,ink)+block(340,y,95,48,'× B'+i,fill,ink,20);
      if(s>2)svg+=arrow(441,y+24,486,99,ink);
    }
    if(s===3)svg+=block(491,75,132,48,'All-reduce',C.lilac,C.purple);
    svg+=block(16,181,607,43,['Rank마다 다른 hidden feature를 만든다','ReLU는 각 feature에 독립적으로 작용한다','두 부분 결과 모두 전체 출력과 shape이 같다','Y = ReLU(XA0) B0 + ReLU(XA1) B1'][s],C.faint);
    return {svg,note:['A의 열 block마다 서로 다른 출력 feature를 선택한다.','이 elementwise 연산에는 통신이 필요 없다.','B의 각 행 block은 해당 rank가 가진 feature만 사용한다.','같은 출력 원소에 기여하는 값을 더한다. All-reduce를 사용하면 두 rank 모두 결과를 얻는다.'][s]};
  }
});
