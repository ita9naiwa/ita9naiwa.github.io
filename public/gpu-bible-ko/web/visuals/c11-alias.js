GPUFigures.add({
  id:'c11-alias',full:'ch09-fig04',
  title:'이미 꽉 찬 TMEM에 확률을 넣을 수 있을까?',
  printCaption:'d = 128이면 128열짜리 각 FP32 score tile에서 해당 score를 모두 사용한 뒤 오른쪽 64열을 BF16 확률 저장에 재사용한다.',
  steps:['TMEM 채우기','S0 재사용','S1 재사용'], printStep:2,controls:[],height:219,
  render([],{text,block,rect,C},s){
    let svg=text(24,24,'TMEM 열',18,C.muted,'start')+text(616,24,'512 / 512',19,C.ink,'end');
    for(let i=0;i<4;i++){
      const x=24+i*148;
      svg+=text(x,59,128*i,16,C.muted,'start');
      if(i<s){
        svg+=rect(x,78,70,68,C.faint)+block(x+73,78,72,68,'P'+i,C.mint,C.teal,21)
          +text(x+73,59,i*128+64,16,C.teal,'start');
      }else svg+=block(x,78,145,68,(i<2?'S':'O')+(i%2),i<2?C.sky:C.lilac,i<2?C.blue:C.purple,21);
    }
    svg+=block(24,163,589,44,s?'128 × 128 × 2 B   →   P tile당 64열':'4 × 128 FP32 열   →   남은 공간 없음',s?C.mint:C.faint);
    return {svg,note:['Score tile 두 개와 출력 tile 두 개가 이미 512열 전체를 차지한다.','기존 score가 더 이상 필요하지 않으면 32비트 칸마다 BF16 확률 두 개를 넣는다. P0은 열 64~127을 재사용한다.','P1은 열 192~255를 사용한다. 회색 영역도 할당된 상태로 남는다. 두 출력 tile의 위치는 그대로다.'][s]};
  }
});
