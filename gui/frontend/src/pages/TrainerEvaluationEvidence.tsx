import { useEffect, useRef, useState, type ReactNode } from 'react'
import type { TrainerEvaluationCharts, TrainerPixelClass, TrainerPixelMacro, TrainerShapeMetric, TrainerShapeProfile } from '../api/client'

function label(value: string) {
  return value.replace(/_/g, ' ')
}

function metric(value: number | null) {
  return value === null ? 'Unavailable' : value.toLocaleString(undefined, { maximumSignificantDigits: 5 })
}

export function EvaluationDisclosure({title,children}:{title:string;children:ReactNode}){
  return <details className="min-w-0 rounded-md border border-gray-700 bg-gray-900/35">
    <summary className="cursor-pointer rounded-md px-3 py-2.5 text-sm font-medium text-gray-200 hover:bg-gray-800/60 focus-visible:ring-2 focus-visible:ring-blue-400">{title}</summary>
    <div className="min-w-0 space-y-3 border-t border-gray-700 p-3">{children}</div>
  </details>
}

function curveLabels(name:string){
  const [target,measure]=name.split('_')
  const vertical=measure==='f1'?'F1':measure==='precision'?'Precision':'Recall'
  const horizontal=name.endsWith('precision_recall')?'Recall':'Confidence'
  return {vertical,horizontal,title:`${target==='mask'?'Mask':'Box'} · ${vertical} by ${horizontal.toLowerCase()}`}
}

function EvidenceCurve({ name, points }: { name: string; points: [number, number][] }) {
  const frame=useRef<HTMLDivElement>(null)
  const [width,setWidth]=useState(640)
  useEffect(()=>{
    if(!frame.current)return
    const observer=new ResizeObserver(([entry])=>{
      if(entry.contentRect.width>0)setWidth(Math.max(240,Math.floor(entry.contentRect.width)))
    })
    observer.observe(frame.current)
    return()=>observer.disconnect()
  },[])
  const {title,vertical,horizontal}=curveLabels(name)
  const height=280,left=43,right=14,top=24,bottom=height-45
  const x=(value:number)=>left+value*(width-right-left)
  const y=(value:number)=>bottom-value*(bottom-top)
  const ticks=[0,.25,.5,.75,1]
  return <>
    <figure className="min-w-0 rounded-md border border-gray-700 bg-gray-900/45 p-2 sm:p-3">
      <div className="flex flex-wrap items-baseline justify-between gap-2 px-1 pb-2">
        <figcaption className="text-sm font-medium text-gray-200">{title}</figcaption>
        <span className="text-xs text-gray-400">{points.length} retained observations</span>
      </div>
      <div ref={frame} className="min-w-0">
        <svg viewBox={`0 0 ${width} ${height}`} className="block h-[280px] w-full" role="img" aria-label={title}>
          <text x={left} y="14" className="fill-gray-400 text-[11px]">{vertical}</text>
          {ticks.map(value=><g key={value}>
            <line x1={left} x2={width-right} y1={y(value)} y2={y(value)} className="stroke-gray-700" strokeWidth="1"/>
            <text x={left-8} y={y(value)+4} textAnchor="end" className="fill-gray-400 text-[11px]">{value}</text>
            <line x1={x(value)} x2={x(value)} y1={top} y2={bottom} className="stroke-gray-700" strokeWidth="1"/>
            <text x={x(value)} y={bottom+17} textAnchor="middle" className="fill-gray-400 text-[11px]">{value}</text>
          </g>)}
          <path d={`M ${left} ${top} V ${bottom} H ${width-right}`} className="stroke-gray-500" strokeWidth="1" fill="none"/>
          <polyline points={points.map(([a,b])=>`${x(a)},${y(b)}`).join(' ')} className="stroke-emerald-400" fill="none" strokeWidth="2" strokeLinejoin="round" strokeLinecap="round"/>
          <text x={(left+width-right)/2} y={height-7} textAnchor="middle" className="fill-gray-400 text-[11px]">{horizontal}</text>
        </svg>
      </div>
    </figure>
    <EvaluationDisclosure title="Curve observations">
      <div className="max-h-64 overflow-auto">
        <table aria-label="Curve observations" className="w-full text-right text-sm tabular-nums">
          <thead className="sticky top-0 bg-gray-800 text-gray-300"><tr><th scope="col" className="px-3 py-2">{horizontal}</th>
            <th scope="col" className="px-3 py-2">{vertical}</th></tr></thead>
          <tbody>{points.map(([a,b])=><tr key={a} className="border-t border-gray-700"><td className="px-3 py-2">{metric(a)}</td><td className="px-3 py-2">{metric(b)}</td></tr>)}</tbody>
        </table>
      </div>
    </EvaluationDisclosure>
  </>
}

function VerifiedCharts({ charts, labels }: { charts: TrainerEvaluationCharts; labels: string[] }) {
  const names = Object.keys(charts.curves)
  const [curve, setCurve] = useState(names[0] ?? '')
  const selected=names.includes(curve)?curve:names[0]
  const [normalize, setNormalize] = useState(false)
  const classes = [...labels, 'Background']
  const totals = classes.map((_, column) => charts.confusion_counts?.reduce((sum, row) => sum + row[column], 0) ?? 0)
  return <section className="min-w-0 space-y-3 rounded-lg border border-gray-700 bg-gray-900/35 p-3 sm:p-4" aria-label="Verified evaluation charts">
    <div className="flex flex-wrap items-end justify-between gap-3">
      <div><h3 className="text-sm font-semibold">Verified evaluation charts</h3>
        <p className="mt-1 text-xs text-gray-400">Retained curve observations on the original 0–1 score scale.</p></div>
      {selected&&<label className="flex w-full min-w-0 flex-col gap-1 text-xs text-gray-400 sm:w-64">Curve
        <select className="input" aria-label="Evaluation curve" value={selected}
          onChange={event => setCurve(event.target.value)}>{names.map(name =>
            <option value={name} key={name}>{curveLabels(name).title}</option>)}</select></label>}
    </div>
    {selected?<EvidenceCurve name={selected} points={charts.curves[selected]}/>:<p className="text-sm text-gray-400">Confidence and precision-recall curves are unavailable for this result.</p>}
    {charts.confusion_counts && <EvaluationDisclosure title="Confusion matrix">
      <div className="flex flex-wrap items-center justify-between gap-3 text-xs text-gray-400">
        <p>Rows: predicted class · columns: true class</p>
        <label className="inline-flex items-center gap-2 text-sm text-gray-200"><input type="checkbox" checked={normalize}
          onChange={event => setNormalize(event.target.checked)} />Normalize by true class</label>
      </div>
      <div className="max-h-[28rem] overflow-auto">
        <table aria-label="Confusion matrix" className="w-full text-right text-sm tabular-nums">
          <thead className="sticky top-0 bg-gray-800 text-gray-300"><tr><th scope="col" className="px-3 py-2 text-left">Predicted / true</th>
            {classes.map((name,index)=><th className="min-w-20 break-words px-3 py-2" scope="col" key={index}>{name}</th>)}</tr></thead>
          <tbody>{charts.confusion_counts.map((row,i)=><tr key={i} className="border-t border-gray-700">
            <th className="break-words px-3 py-2 text-left font-medium" scope="row">{classes[i]}</th>{row.map((count,j)=>
              <td className="px-3 py-2" key={j}>{normalize?metric(totals[j]?count/totals[j]:null):count}</td>)}
          </tr>)}</tbody>
        </table>
      </div>
    </EvaluationDisclosure>}
  </section>
}


function MacroPrecisionRecall({ stats }: { stats: TrainerPixelMacro }) {
  return <span>precision {metric(stats.mean_precision)} ({stats.precision_image_count}/{stats.image_count} images),
    recall {metric(stats.mean_recall)} ({stats.recall_image_count}/{stats.image_count} images)</span>
}

function OverlapHistogram({ rows, field, title }: {
  rows: TrainerPixelClass['per_image']; field: 'iou' | 'dice'; title: string
}) {
  const values = rows.map(row => row[field]).filter(value =>
    typeof value === 'number' && Number.isFinite(value) && value >= 0 && value <= 1)
  const bins = Array.from({length:10},()=>0)
  values.forEach(value=>bins[Math.min(9,Math.floor(value*10))]++)
  const peak=Math.max(1,...bins)
  return <figure className="min-w-0 rounded-md border border-gray-700 bg-gray-900/35 p-3">
    <figcaption className="font-medium">{title}</figcaption>
    <p className="mt-1 text-xs text-gray-400">{values.length} / {rows.length} images defined</p>
    {values.length ? <svg viewBox="0 0 340 174" role="img" aria-label={`${title} distribution`} className="mt-2 h-auto w-full max-w-lg">
      {[0,peak].map(count=><g key={count}>
        <line x1="32" x2="328" y1={142-count/peak*112} y2={142-count/peak*112} className="stroke-gray-700"/>
        <text x="26" y={146-count/peak*112} textAnchor="end" className="fill-gray-400 text-[11px]">{count}</text>
      </g>)}
      {bins.map((count,i)=><rect key={i} x={33+i*29.5} y={142-count/peak*112}
        width="25" height={count/peak*112} className={field==='iou'?'fill-blue-400':'fill-emerald-400'}>
        <title>{(i/10).toFixed(1)} to {((i+1)/10).toFixed(1)}: {count} images</title>
      </rect>)}
      {[0,.2,.4,.6,.8,1].map(value=><text key={value} x={32+296*value} y="160" textAnchor={value===0?'start':value===1?'end':'middle'}
        className="fill-gray-400 text-[11px]">{value.toFixed(1)}</text>)}
    </svg>:<p className="mt-2 text-sm text-gray-400">No defined overlap observations.</p>}
    <details className="mt-2 text-xs">
      <summary className="cursor-pointer">Bin counts</summary>
      <table className="mt-2 w-full text-left tabular-nums">
        <thead><tr><th scope="col">Score range</th><th scope="col" className="text-right">Images</th></tr></thead>
        <tbody>{bins.map((count,i)=><tr className="border-t border-gray-700" key={i}>
          <th scope="row" className="py-1 font-normal">{(i/10).toFixed(1)} ≤ score {i===9?'≤':'<'} {((i+1)/10).toFixed(1)}</th>
          <td className="text-right">{count}</td>
        </tr>)}</tbody>
      </table>
    </details>
  </figure>
}

function OverlapDistributions({rows}:{rows:TrainerPixelClass['per_image']}) {
  const [subset,setSubset]=useState<'foreground_positive'|'all_images'|'background_only'>('foreground_positive')
  const selected=rows.filter(row=>subset==='all_images'||(subset==='foreground_positive'?row.truth>0:row.truth===0))
  return <section className="space-y-3 min-w-0" aria-label="Per-image overlap distributions">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <h4 className="font-medium">Per-image overlap distributions</h4>
      <label className="flex w-full min-w-0 flex-col gap-1 text-xs text-gray-400 sm:w-56">Subset <select className="input" aria-label="Distribution subset"
        value={subset} onChange={event=>setSubset(event.target.value as typeof subset)}>
        <option value="foreground_positive">Foreground-positive</option>
        <option value="all_images">All images</option>
        <option value="background_only">Background-only</option>
      </select></label>
    </div>
    <p className="text-xs text-gray-400">Counts of retained image-level scores for the selected class. Background-only images are separated by default.</p>
    <div className="grid min-w-0 gap-3 lg:grid-cols-2">
      <OverlapHistogram rows={selected} field="iou" title="IoU"/>
      <OverlapHistogram rows={selected} field="dice" title="Dice"/>
    </div>
  </section>
}

function PixelResults({ classes }: { classes: TrainerPixelClass[] }) {
  const [classId, setClassId] = useState(classes[0].class_id)
  const selected = classes.find(item => item.class_id === classId) ?? classes[0]
  return <section className="min-w-0 space-y-3 rounded-lg border border-gray-700 bg-gray-900/35 p-3 sm:p-4">
    <div className="flex flex-wrap items-end justify-between gap-3">
      <h3 className="text-sm font-semibold">Native-resolution pixel metrics</h3>
      <label className="flex w-full min-w-0 flex-col gap-1 text-xs text-gray-400 sm:w-64">Class
        <select className="input" aria-label="Pixel evaluation class" value={classId}
          onChange={event => setClassId(Number(event.target.value))}>
          {classes.map(item => <option value={item.class_id} key={item.class_id}>{item.label} (ID {item.class_id})</option>)}
        </select></label>
    </div>
    <div className="grid min-w-0 gap-3 sm:grid-cols-2">
      {[
        {name:'IoU',mean:selected.mean_iou,median:selected.median_iou,global:selected.global_iou},
        {name:'Dice',mean:selected.mean_dice,median:selected.median_dice,global:selected.global_dice},
      ].map(row=><div key={row.name} className="min-w-0 rounded-md bg-gray-800/60 p-3">
        <h4 className="text-sm font-medium">{row.name}</h4>
        <dl className="mt-2 grid grid-cols-3 gap-2 text-sm tabular-nums">
          {(['mean','median','global'] as const).map(key=><div key={key} className="min-w-0">
            <dt className="text-xs capitalize text-gray-400">{key}</dt>
            <dd className="mt-1 break-words font-semibold">{metric(row[key])}</dd>
          </div>)}
        </dl>
      </div>)}
    </div>
    <div className="space-y-2 text-sm text-gray-300">
      <p>Macro (mean across images) · <MacroPrecisionRecall stats={selected} /></p>
      <p>Micro (pooled pixels) · precision {metric(selected.global_precision)}, recall {metric(selected.global_recall)}</p>
      <div className="space-y-1 rounded-md bg-gray-800/40 p-3 text-xs text-gray-400">
        <p>{selected.zero_prediction_count} images with zero prediction pixels</p>
        <p>{selected.foreground_positive.image_count} foreground-positive images with mean IoU {metric(selected.foreground_positive.mean_iou)}</p>
        <p>{selected.background_only.image_count} background-only images with mean IoU {metric(selected.background_only.mean_iou)}</p>
      </div>
    </div>
    <EvaluationDisclosure title="Macro precision and recall by subset">
      <p className="text-sm">Foreground-positive · <MacroPrecisionRecall stats={selected.foreground_positive} /></p>
      <p className="text-sm">Background-only · <MacroPrecisionRecall stats={selected.background_only} /></p>
    </EvaluationDisclosure>
    {selected.per_image.length>0 && <OverlapDistributions rows={selected.per_image}/>}
    <EvaluationDisclosure title="Per-image pixel metrics">
      <div className="max-h-96 overflow-auto"><table className="w-full text-sm tabular-nums">
        <thead><tr>{['Member ID', 'Dimensions', 'Truth', 'Predicted', 'Intersection', 'Union', 'IoU', 'Dice',
          'Precision', 'Recall'].map(name => <th scope="col" className="px-2" key={name}>{name}</th>)}</tr></thead>
        <tbody>{selected.per_image.map(row => <tr className="border-t border-gray-700" key={row.member_id}>
          <th scope="row"><code title={row.member_id}>{row.member_id.slice(0, 12)}</code></th>
          <td>{row.shape[1]}×{row.shape[0]}</td>
          {[row.truth, row.predicted, row.intersection, row.union, row.iou, row.dice, row.precision, row.recall]
            .map((value, i) => <td className="px-2 text-right" key={i}>{metric(value)}</td>)}
        </tr>)}</tbody>
      </table></div>
    </EvaluationDisclosure>
  </section>
}

const shapeMetricLabel = (key: TrainerShapeMetric, profile: TrainerShapeProfile) => ({
  cldice: 'clDice', boundary_fscore: `Boundary F @ ${profile.boundary_tolerance_pixels} px`,
  boundary_fscore_sensitivity: `Boundary F @ ${2 * profile.boundary_tolerance_pixels} px`,
  assd_pixels: 'ASSD (px) ↓', hd95_pixels: 'HD95 (px) ↓',
})[key]
const shapeKeys: TrainerShapeMetric[] = ['cldice', 'boundary_fscore', 'boundary_fscore_sensitivity', 'assd_pixels', 'hd95_pixels']

function MaskPreview({ preview }: { preview: {width: number; height: number; bits: string} }) {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const ctx = ref.current?.getContext('2d')
    if (!ctx) return
    const {width, height, bits} = preview
    try {
      const data = atob(bits)
      const plane = Math.ceil(width * height / 8)
      if (data.length !== 2 * plane) return
      const image = ctx.createImageData(width, height)
      for (let i=0;i<width*height;i++) {
        const bit=7-i%8
        const truth=(data.charCodeAt(Math.floor(i/8))>>bit)&1
        const pred=(data.charCodeAt(plane+Math.floor(i/8))>>bit)&1
        const color=truth && pred ? [52,211,153] : truth ? [56,189,248] : pred ? [251,146,60] : [15,23,42]
        image.data.set([...color,255],i*4)
      }
      ctx.putImageData(image,0,0)
    } catch { ctx.clearRect(0,0,preview.width,preview.height) }
  }, [preview])
  return <canvas ref={ref} width={preview.width} height={preview.height} role="img"
    aria-label="Pooled truth and predicted mask overlay" className="w-full border border-gray-700 rounded"
    style={{ imageRendering: 'pixelated' }} />
}

export function MaskShapeResults({ classes, profile }: { classes: TrainerPixelClass[]; profile: TrainerShapeProfile }) {
  const [classId, setClassId] = useState(classes[0]?.class_id ?? 0)
  const [subset, setSubset] = useState<'foreground_positive' | 'all_images' | 'background_only'>('foreground_positive')
  const [sort, setSort] = useState<TrainerShapeMetric | 'dice'>('cldice')
  const cls = classes.find(row => row.class_id === classId) ?? classes[0]
  if (!cls?.shape_metrics) return null
  const summary = cls.shape_metrics[subset]
  const rows = [...cls.per_image].filter(row => subset === 'all_images' || (subset === 'foreground_positive' ? !!row.truth : !row.truth))
    .sort((a,b) => {
      const first = sort === 'dice' ? a.dice : a.shape_metrics?.[sort]?.value
      const second = sort === 'dice' ? b.dice : b.shape_metrics?.[sort]?.value
      if (first == null || second == null) return first == null ? (second == null ? 0 : 1) : -1
      return sort === 'assd_pixels' || sort === 'hd95_pixels' ? second-first : first-second
    })
  return <section className="space-y-3" aria-label="Mask shape quality">
    <h3 className="font-semibold text-blue-300">Crack-shape metrics</h3>
    <p className="text-xs text-gray-400">Native-resolution, class-wise merged masks · profile v{profile.schema_version} · undefined distances excluded from means, with coverage shown.</p>
    <div className="flex flex-wrap gap-3 text-sm">
      <label>Class <select className="input ml-1" aria-label="Shape evaluation class" value={classId} onChange={event => setClassId(Number(event.target.value))}>
        {classes.map(row => <option key={row.class_id} value={row.class_id}>{row.label}</option>)}
      </select></label>
      <label>Aggregation <select className="input ml-1" value={subset} onChange={event => setSubset(event.target.value as typeof subset)}>
        <option value="foreground_positive">Foreground-positive</option><option value="all_images">All images</option>
        <option value="background_only">Background-only</option>
      </select></label>
    </div>
    <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-5">
      {shapeKeys.map(key => <div key={key} className="rounded border border-gray-700 bg-gray-900/40 p-3">
        <p className="text-xs text-gray-400">{shapeMetricLabel(key, profile)}</p>
        <p className="text-lg font-semibold tabular-nums">{metric(summary[key].mean)}</p>
        <p className="text-xs text-gray-400">{summary[key].defined_count}/{summary[key].image_count} defined</p>
        <p className="text-xs text-gray-500">Median {metric(summary[key].median)}</p>
      </div>)}
    </div>
    <details><summary>Metric coverage and normalized distances</summary>
      {shapeKeys.map(key => <p key={key} className="text-xs">{shapeMetricLabel(key, profile)}: {Object.entries(summary[key].status_counts).map(([status,count]) => `${label(status)} ${count}`).join(', ') || 'No images'}
        {summary[key].mean_normalized !== undefined && ` · mean / image diagonal ${metric(summary[key].mean_normalized)}`}</p>)}
    </details>
    {cls.per_image.some(row => row.shape_preview) && <details><summary>Retained mask-error previews</summary>
      <p className="text-xs text-gray-400 my-2">Up to 12 lowest-Dice image/class pairs are retained per evaluation. Occupancy-pooled masks (maximum 96 pixels per side) preserve thin cracks for inspection; these are not the native metric rasters or source photographs.</p>
      <div className="flex flex-wrap gap-3 text-xs mb-3"><span className="text-sky-300">Truth only</span><span className="text-orange-300">Prediction only</span><span className="text-emerald-300">Both</span></div>
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
        {[...cls.per_image].filter(row=>row.shape_preview).sort((a,b)=>a.dice-b.dice).map(row=><div key={row.member_id} className="text-xs space-y-1">
          <MaskPreview preview={row.shape_preview!}/>
          <p title={row.member_id}>{row.member_id.slice(0,12)} - Dice {metric(row.dice)}</p>
        </div>)}
      </div>
    </details>}
    <details><summary>Per-image mask error analysis</summary>
      <label className="block my-2 text-sm">Worst first by <select className="input ml-1" value={sort} onChange={event => setSort(event.target.value as typeof sort)}>
        <option value="dice">Dice</option>{shapeKeys.map(key => <option key={key} value={key}>{shapeMetricLabel(key, profile)}</option>)}
      </select></label>
      <div className="overflow-auto max-h-80"><table className="w-full text-xs text-left">
        <thead className="sticky top-0 bg-gray-800"><tr><th>Member</th><th>Dice</th>{shapeKeys.map(key => <th key={key} className="px-2">{shapeMetricLabel(key, profile)}</th>)}</tr></thead>
        <tbody>{rows.map(row => <tr key={row.member_id} className="border-t border-gray-700">
          <th className="font-mono font-normal py-2" title={row.member_id}>{row.member_id.slice(0,12)}</th><td>{metric(row.dice)}</td>
          {shapeKeys.map(key => <td key={key} className="px-2" title={row.shape_metrics?.[key]?.status}>{metric(row.shape_metrics?.[key]?.value ?? null)}</td>)}
        </tr>)}</tbody>
      </table></div>
    </details>
  </section>
}

export default function TrainerEvaluationEvidence({ charts, labels, pixels, shapeProfile }: {
  charts?: TrainerEvaluationCharts; labels: string[]; pixels?: TrainerPixelClass[]; shapeProfile?: TrainerShapeProfile;
}) {
  return <>
    {charts ? <VerifiedCharts charts={charts} labels={labels} /> : <p>Verified charts unavailable for this evaluation.</p>}
    {pixels?.length ? <PixelResults classes={pixels} /> : null}
    {pixels?.length && shapeProfile && <div className="min-w-0 rounded-lg border border-gray-700 bg-gray-900/35 p-3 sm:p-4"><MaskShapeResults classes={pixels} profile={shapeProfile} /></div>}
  </>
}
