import {useEffect, useState, useRef} from 'react'
import {createRoot} from 'react-dom/client'
import {AudioLines, UploadCloud, Play, ChevronDown, Radio, Signal, ShieldCheck, Gauge, TriangleAlert, CircleCheck, LoaderCircle, Cpu, X, Timer} from 'lucide-react'
import {Plots, type Signals} from './plots'
import './style.css'

const base=import.meta.env.VITE_API_URL || '/api'
const demos:Record<string,string>={
 qpsk_good:'QPSK · Good SNR',qam16_fair:'16-QAM · Fair SNR',bpsk_low_snr:'BPSK · Low SNR',
 jamming_tone:'Jamming tone',clipping:'Clipping',impulsive_noise:'Impulsive noise',
 unknown_ofdm:'Unknown OFDM',unknown_chirp:'Unknown chirp'
}
type Info={training_epochs:number|null,seed:number|null,model_mode:string,device:string,calibrated:boolean,native_cfo:boolean,validation_target_met:boolean,checks_calibrated:boolean}
type Result=Signals & {
 modulation:string,top3_predictions:{modulation:string,probability:number}[],snr_db:number,snr_std_db:number,
 quality:string,is_anomaly:boolean,anomaly_type:string,anomaly_prob:number,confidence:number,status:string,
 reason:string,next_step:string,rule:number,num_windows:number,discarded_samples:number,inference_ms:number,
 signal_checks:{papr_f:number,kurtosis:number,clipping_ratio:number}, calibration_matches:boolean,cfo_compensated:boolean
}
const pct=(v:number)=>(100*v).toFixed(1)+'%'
const fault=(v:string)=>v.replaceAll('_',' ')
function App(){
 const [demo,setDemo]=useState('qpsk_good'), [file,setFile]=useState<File|null>(null)
 const [cfo,setCfo]=useState(false), [busy,setBusy]=useState(false), [drag,setDrag]=useState(false)
 const [result,setResult]=useState<Result|null>(null), [info,setInfo]=useState<Info|null>(null)
 const [error,setError]=useState(''),[source,setSource]=useState('')
 const picker=useRef<HTMLInputElement>(null)
 function choose(f:File|null){
   setFile(f);setError('');setResult(null)
   if(picker.current)picker.current.value=''
 }
 async function analyze(){
   setBusy(true);setError('')
   try {
     let meta=await fetch(base+'/info')
     // On first launch PyTorch can take longer to import than Vite takes to start.
     for(let attempt=0; !info && meta.status>=500 && attempt<8; attempt++){
       await new Promise(resolve=>setTimeout(resolve,1500))
       meta=await fetch(base+'/info')
     }
     if(!meta.ok)throw Error('Cannot reach the analyzer. Start the FastAPI service and retry.')
     const details:Info=await meta.json(); setInfo(details)
     const form=new FormData()
     if(file)form.append('file',file)
     const url=base+(file?'/analyze':'/demo/'+demo)+'?cfo_compensate='+String(cfo || details.native_cfo)
     const response=await fetch(url,file?{method:'POST',body:form}:{})
     const data=await response.json()
     if(!response.ok) throw Error(data.reason?data.reason+' '+data.next_step:typeof data.detail==='string'?data.detail:'Could not analyze the supplied signal.')
     setResult(data);setSource(file?.name || demos[demo])
   }catch(e){
     setError(e instanceof Error?e.message:'Analysis failed.');setResult(null)
   }finally{setBusy(false)}
 }
 useEffect(()=>{void analyze()},[])
 const r=result, d=r?.signal_checks
 const good=r?.status.startsWith('OK')
 return <>
 <header><div className="wrap mast"><div className="logo"><AudioLines size={23}/></div>
 <h1>Signal<span>Scope</span></h1><span className="subtitle">Wireless signal analyzer</span>
 <div className="connection">{info && <span className="chip"><Cpu size={14}/>{info.device.toUpperCase()}</span>}
 <i className={info?'on':''}/>{info?'API online':busy?'Connecting':'Offline'}</div></div></header>
 <main className="wrap">
 <div className="section"><h2>Signal input</h2>{info && <span className="meta">
 {info.model_mode==='smoke'?'Smoke model · experimental predictions':info.model_mode==='initialized'?'Untrained model · preview only':info.training_epochs ? `Trained model · ${info.training_epochs} epochs · seed ${info.seed}` : 'Trained model'}{!info.calibrated?' · uncalibrated':!info.validation_target_met?' · accuracy target unmet':''}</span>}</div>
 <fieldset className="controls panel" disabled={busy}>
 <div className={'drop'+(drag?' drag':'')} onDragOver={e=>{e.preventDefault();setDrag(true)}} onDragLeave={()=>setDrag(false)}
 onDrop={e=>{e.preventDefault();setDrag(false);if(!busy)choose(e.dataTransfer.files[0])}}>
 <input type="file" ref={picker} accept=".npy,.npz,.csv" hidden onChange={e=>choose(e.target.files?.[0]||null)}/>
 <button className="pick" onClick={()=>picker.current?.click()}><UploadCloud size={21}/><span>{file?.name||'Upload or drop a file'}</span>{!file && <small>NPY, NPZ, CSV</small>}</button>
 {file && <button className="icon" aria-label="Remove file" onClick={()=>choose(null)}><X/></button>}</div>
 <span className="or">or</span>
 <label className="select"><Radio size={18}/><select aria-label="Demo signal" value={file?'':demo} onChange={e=>{choose(null);setDemo(e.target.value)}}>
 <option value="" disabled>Choose a demo</option>{Object.entries(demos).map(([key,label])=><option key={key} value={key}>{label}</option>)}</select><ChevronDown size={15}/></label>
 <button className="switch" role="switch" aria-checked={cfo||!!info?.native_cfo} disabled={info?.native_cfo} onClick={()=>{setCfo(!cfo);setResult(null)}}><i/>Blind CFO correction</button>
 <button className="analyze" onClick={analyze}>{busy?<LoaderCircle className="spin" size={17}/>:<Play size={16} fill="currentColor"/>}{busy?'Analyzing':'Analyze'}</button>
 </fieldset>
 {error && <div role="alert" className="empty warn">{error}</div>}
 {!r && !error && <div className="empty panel">{busy?'Analyzing signal…':'Select Analyze to inspect this recording.'}</div>}
 {r && d && <>
 <div className="section"><h2>Analysis</h2><div className="meta"><span className="source">{source}</span> · {r.num_windows} × 128 samples {r.discarded_samples>0 && ' · '+r.discarded_samples+' tail samples skipped'} <Timer size={14}/>{r.inference_ms.toFixed(1)} ms</div></div>
 <div className="cards">
 <article className="panel"><h3><Radio/>Modulation</h3><strong className="prediction">{r.modulation}</strong>
 {r.top3_predictions.map(p=><div className="rank" key={p.modulation}><span>{p.modulation}</span><div><i style={{width:pct(p.probability)}}/></div>{pct(p.probability)}</div>)}</article>
 <article className="panel"><h3><Signal/>Estimated SNR</h3>
 <strong>{r.snr_db.toFixed(2)} <small>dB</small></strong>
 <div className="row"><span className={'pill '+r.quality}>{r.quality}</span> ± {r.snr_std_db.toFixed(2)} dB</div>
 <div className="scale"><i style={{left:Math.max(0,Math.min(100,(r.snr_db+20)*2.5))+'%'}}/></div>
 <div className="ticks"><span>−20</span><span>0</span><span>+20 dB</span></div></article>
 <article className="panel"><h3><ShieldCheck/>Anomaly detection</h3>
 <strong className={'detected '+(r.is_anomaly?'red':'green')}>{r.is_anomaly?'Flagged':'No flag'}</strong>
 <div className="row capitalize">{r.is_anomaly?fault(r.anomaly_type):'No fault identified'}</div>
 <div className="binary">Model probability <b>{pct(r.anomaly_prob)}</b></div></article>
 <article className="panel"><h3><Gauge/>Joint confidence</h3>
 <div className="confidence"><div className="gauge" style={{background:'conic-gradient(var(--mint) '+pct(r.confidence)+',#283546 0)'}}><b>{pct(r.confidence)}</b></div>
 <div><span className={'pill '+(good?'Good':'Fair')}>{r.status}</span><p>{r.calibration_matches?'Frame calibration':'Frame threshold · estimated'}</p></div></div></article>
 </div>
 <div className={'banner '+(good?'ok':r.is_anomaly?'bad':'')} aria-live="polite">
 {good?<CircleCheck/>:<TriangleAlert/>}<div className="message"><h3>{r.status}<span>Rule {r.rule}</span></h3><p>{r.reason} {r.next_step}</p></div>
 <div className="checks">
 <div>PAPR<sub>f</sub><b>{d.papr_f.toFixed(2)}×</b></div>
 <div>Kurtosis<b>{d.kurtosis.toFixed(2)}</b></div>
 <div>Clipping<b>{pct(d.clipping_ratio)}</b></div></div>
 </div>
 <div className="section"><h2>Signal views</h2><span className="meta">Normalized input · {r.cfo_compensated?'CFO correction on':'CFO correction off'}</span></div>
 <Plots data={r}/><footer>{r.waveform.i.length} samples displayed · Spectrum averaged over {r.num_windows} windows · Hover to inspect</footer>
 </>}
 </main></>
}
createRoot(document.getElementById('root')!).render(<App/>)
