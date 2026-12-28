import {useState} from 'react'
import {Activity, ChartNoAxesColumn, ScatterChart, Expand, X} from 'lucide-react'

type IQ = {i:number[],q:number[]}
export type Signals = {waveform:IQ, constellation:IQ, spectrum:{frequency:number[],power_db:number[]}}
const titles = ['I/Q waveform','Power spectrum','Constellation']
const axes = ['Sample index','Normalized frequency (cycles/sample)','In-phase (I)']
const icons = [Activity, ChartNoAxesColumn, ScatterChart]
const ticks = [0, .25, .5, .75, 1]
const teal = '#40e0c2', blue = '#8f95ff'
const fmt = (v:number) => String(+v.toFixed(2))

export function Plots({data}:{data:Signals}) {
  const [cursor,setCursor] = useState<number|null>(null)
  const [focus,setFocus] = useState<number|null>(null)
  function chart(index:number,large=false) {
    const Icon=icons[index], fft=index===1, dots=index===2
    const {i,q}=dots ? data.constellation : data.waveform
    const power=data.spectrum.power_db
    const n=fft?128:i.length
    const max=Math.ceil(Math.max(...i.map(Math.abs),...q.map(Math.abs))*2)/2 || 1
    const ymin=fft?Math.max(-120, Math.floor(Math.min(...power)/10)*10):-max
    const ymax=fft?0:max
    const W=large?800:400,H=large?390:210
    const left=40,right=W-15,top=14,bottom=H-27
    // Equal pixels per I/Q unit keep a constant-envelope signal circular.
    const extent = max * (right-left)/(bottom-top)
    const xmin=dots?-extent:fft?-.5:0, xmax=dots?extent:fft?.5:n-1
    const x=(v:number)=>left+(v-xmin)/(xmax-xmin)*(right-left)
    const y=(v:number)=>bottom-(v-ymin)/(ymax-ymin)*(bottom-top)
    const xy=(k:number) => x(fft?data.spectrum.frequency[k]:dots?i[k]:k)
    const line=(a:number[])=>a.map((v,k)=>(k?'L':'M')+xy(k).toFixed(2)+' '+y(v).toFixed(2)).join('')
    const id='fill'+index+Number(large)
    const sample=cursor!==null && cursor>=0?cursor:null
    const k=fft?(cursor!==null && cursor<0?-cursor-1:null):sample
    const tip=k===null?'':fft?fmt(data.spectrum.frequency[k])+'  ·  '+fmt(power[k])+' dB':
      '#'+k+'  I '+fmt(i[k])+'  Q '+fmt(q[k])
    return <section className="panel plot" key={index}>
      <div className="plotTitle"><Icon size={17}/><h3>{titles[index]}</h3>
      <button className="icon" aria-label={large?'Close':'Enlarge '+titles[index]} onClick={()=>{setFocus(large?null:index);setCursor(null)}}>{large?<X/>:<Expand/>}</button></div>
      <div className="legend">{tip || (fft?'Mean power · dB':dots?i.length+' I/Q points · normalized':<><b/> In-phase <b className="purple"/> Quadrature</>)}</div>
      <svg viewBox={'0 0 '+W+' '+H} role="img" aria-label={titles[index]} onPointerLeave={()=>setCursor(null)}
       onPointerMove={event=>{
        const rect=event.currentTarget.getBoundingClientRect()
        const px=(event.clientX-rect.left)*W/rect.width, py=(event.clientY-rect.top)*H/rect.height
        let nearest=0, distance=Infinity
        for(let j=0;j<n;j++){
          const d=(px-xy(j))**2+(dots?(py-y(q[j]))**2:0)
          if(d<distance){distance=d;nearest=j}
        }
        setCursor(fft?-nearest-1:nearest)
       }}>
       <defs><linearGradient id={id} x2="0" y2="1"><stop stopColor={teal} stopOpacity=".38"/><stop offset="1" stopColor={teal} stopOpacity=".02"/></linearGradient></defs>
       {ticks.map(t=>{
          const b=ymin+t*(ymax-ymin), a=dots?b:xmin+t*(xmax-xmin)
          return <g key={t}>
            <path d={'M'+x(a)+' '+top+' V'+bottom+' M'+left+' '+y(b)+' H'+right} stroke={t===.5?'#35495f':'#233244'} fill="none"/>
            <text x={left-7} y={y(b)+4} textAnchor="end">{fmt(b)}</text>
            <text x={x(a)} y={H-7} textAnchor="middle">{fmt(index===0?Math.round(a):a)}</text>
          </g>
       })}
       {dots ? i.map((v,j)=><circle key={j} cx={x(v)} cy={y(q[j])} r={large?2.9:2.1} fill={teal} opacity=".68"/>) :
       fft ? <><path d={line(power)+' V'+bottom+' H'+left+' Z'} fill={'url(#'+id+')'}/><path d={line(power)} stroke={teal} strokeWidth="1.8" fill="none"/></> :
         [q,i].map((a,j)=><path key={j} d={line(a)} stroke={j?teal:blue} fill="none" strokeWidth={large?1.6:1.25} opacity=".94"/>)}
       {k!==null && <g><path d={'M'+xy(k)+' '+top+' V'+bottom} stroke="#a4b7cc" strokeDasharray="4 4"/>
         <circle cx={xy(k)} cy={y(fft?power[k]:dots?q[k]:i[k])} r="4" fill="white"/></g>}
      </svg>
      <div className="axis">{axes[index]}</div>
    </section>
  }
  return <><div className="plots">{titles.map((_,i)=>chart(i))}</div>
    {focus!==null && <dialog ref={el=>{if(el && !el.open)el.showModal()}} onCancel={()=>setFocus(null)}>{chart(focus,true)}</dialog>}</>
}
