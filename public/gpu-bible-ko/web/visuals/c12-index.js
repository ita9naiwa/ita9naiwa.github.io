GPUFigures.add({
  id:'c12-index',
  title:'왜 index 37이 word 161에 대응할까?',
  printCaption:'Index 37을 colexicographic 순서로 풀면 (5, 1)이다. 여기에 stride (32, 1)을 적용하면 word 161, 즉 FP32 시작 주소에서 644 byte 떨어진 위치가 된다.',
  controls:[{label:'Index',min:0,max:1023,initial:37}],steps:['좌표로 변환','Stride 적용','Byte로 변환'],printStep:2,height:235,
  render([i],{text,block,rect,line,C},s){
    const r=i%32,c=Math.floor(i/32),offset=32*r+c;
    let svg=rect(25,22,192,192,C.faint,C.rule,0)
      +rect(25+6*c,22,6,192,C.sky,'none',0)
      +rect(25,22+r*6,192,6,C.mint,'none',0)
      +rect(25+6*c,22+r*6,6,6,C.ink,C.ink,0);
    svg+=text(432,37,'32 rows × 32 columns',21,C.ink)
      +block(244,67,374,45,'('+r+', '+c+')  ←  '+i+' = '+r+' + 32 × '+c,C.sky,C.blue)
      +(s?block(244,120,374,45,'32 × '+r+' + '+c+' = '+offset+' words',C.mint,C.teal):'')
      +(s>1?block(244,173,374,45,offset+' × 4 = '+4*offset+' bytes',C.lilac,C.purple):'');
    return {svg,note:['정수를 좌표로 풀 때 첫 좌표가 가장 빨리 변한다. 십자선이 가리키는 위치는 행 '+r+', 열 '+c+'.','이제 저장할 때의 stride를 적용한다. 행을 하나 옮기면 32 word, 열을 하나 옮기면 1 word 이동한다.','위치는 그대로다. 단위만 FP32 원소에서 byte로 바뀐다.'][s]};
  }
});
