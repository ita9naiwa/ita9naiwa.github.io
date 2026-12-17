GPUFigures.add({
  id:'c11-rescale',full:'ch09-fig02',
  title:'더 큰 score가 들어오면 무엇이 바뀔까?',
  printCaption:'최댓값이 3에서 5로 올라가면 기존 합 두 개 모두에 exp(−2)를 곱한다. 최종 가중합을 가중치의 합으로 나누면 약 0.49894다.',
  controls:[{label:'마지막 score',min:1,max:7,initial:5}],
  steps:['첫 tile','Scale 조정','Tile 더하기','나누기'],printStep:3,height:270,
  render([last],{text,block,rect,line,C},step){
    const scores=[1,3,2,last], values=[2,-1,4,0.5];
    const m=step?Math.max(3,last):3, a=Math.exp(3-m);
    let sum=0, out=0;
    let svg=text(18,29,'Score',17,C.muted,'start')+text(18,88,'Weight',17,C.muted,'start')
      +text(18,170,'Value',17,C.muted,'start')+line(352,10,352,189,C.rule,2,'5 4');
    scores.forEach((score,i)=>{
      const x=147+136*i, active=i<2||step>1, old=i<2;
      let w=Math.exp(score-m);
      if(active){sum+=w;out+=w*values[i];}
      svg+=block(x-45,10,90,38,score,old?C.sky:!step?C.faint:C.mint,old?C.blue:C.teal,20)
        +rect(x-25,59,50,58,C.faint)
        +(active?rect(x-25,117-58*w,50,58*w,old?C.blue:C.teal,'none',0):'')
        +text(x,135,active?w.toFixed(4):'–',18,active?C.ink:C.muted)
        +text(x,170,values[i],19,active?C.ink:C.muted);
    });
    svg+=block(14,202,612,54,step===1?'기존 합 × '+a.toFixed(5)+'     ·     새 최댓값 = '+m:
      step===3?out.toFixed(5)+' ÷ '+sum.toFixed(5)+' = '+(out/sum).toFixed(5):
      '가중치 합 = '+sum.toFixed(5)+'     ·     가중합 = '+out.toFixed(5),C.lilac,C.purple,19);
    return {svg,note:['첫 최댓값 3을 빼고 지수 함수를 적용한다. 아직은 파란 score 두 개만 합에 들어간다.',m===3?'최댓값은 3 그대로다. 기존 가중치의 scale도 유지된다.':'새 최댓값은 '+m+'이다. 두 파란 가중치에 exp(3 − '+m+')을 곱해 줄인 뒤 새 tile을 더한다.','가중치 네 개에 모두 같은 최댓값을 쓴다. 초록색 가중치를 각각 분모에 더하고, 해당 값과 가중치의 곱을 분자에 더한다.','마지막에 한 번만 나눈다. 막대는 이해를 돕기 위해 개별 가중치를 복원한 것이다. Kernel에는 누적합과 최댓값만 필요하다.'][step]};
  }
});
