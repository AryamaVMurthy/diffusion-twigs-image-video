// ---- Part C twig viewer ----
const TD=__TDATA__;
let ck='uncond',ci=0,cblind=false;
const CSETS=Object.keys(TD).map(k=>[k,TD[k].label]);
function cview(){
 tabs($('ctabs'),CSETS,ck,x=>{ck=x;ci=0;cview()});
 const S=TD[ck],id=S.ids[ci],src=`tstrip/${ck}_${id}.jpg`,N=S.strip.length;
 const spr=n=>{const j=S.strip.indexOf(n);return `<div role="img" aria-label="${esc(n)}" style="position:absolute;inset:0;background:url('${src}') ${N>1?j/(N-1)*100:0}% 0/${N*100}% 100% no-repeat"></div>`};
 $('cpos').textContent=`Image ${ci+1} of ${S.ids.length} · COCO test id ${id}`;
 const ord=cblind?shuffle(S.cols,ck+id):S.cols;
 const given=S.depth?`<div class="tile"><div class="hd">Depth input</div><div class="im">${spr("depth")}</div><div class="met">the only input · no caption</div></div>`:'';
 const outs=ord.map((c,i)=>{const nm=cblind?`Output ${i+1}`:c.label,l=c.lists[String(id)];
  return `<div class="tile"><div class="hd"><span>${esc(nm)}</span></div><div class="im">${spr(c.v)}</div><div class="txt"><p class="mute">${cblind?'&nbsp;':(l?'<b>fed back:</b> '+esc(l):'no list (plain sampling)')}</p></div></div>`}).join('');
 $('cgrid').innerHTML=given+outs;
}
$('cblind').onclick=()=>{cblind=!cblind;$('cblind').setAttribute('aria-pressed',cblind);$('cblind').textContent='Blind mode: '+(cblind?'on':'off');cview()};
$('cprev').onclick=()=>{const n=TD[ck].ids.length;ci=(ci+n-1)%n;cview()};
$('cnext').onclick=()=>{ci=(ci+1)%TD[ck].ids.length;cview()};
cview();
