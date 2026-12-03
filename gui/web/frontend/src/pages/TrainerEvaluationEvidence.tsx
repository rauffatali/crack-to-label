import { useEffect, useRef, useState } from 'react'
import type { TrainerEvaluationCharts, TrainerPixelClass, TrainerPixelMacro } from '../api/client'

function label(value: string) {
  return value.replace(/_/g, ' ')
}

function metric(value: number | null) {
  return value === null ? 'Unavailable' : value.toLocaleString(undefined, { maximumSignificantDigits: 5 })
}

function EvidenceCurve({ title, points }: { title: string; points: [number, number][] }) {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const canvas = ref.current
    const context = canvas?.getContext('2d')
    if (!canvas || !context) return
    const right = canvas.width - 30, bottom = canvas.height - 42
    context.clearRect(0, 0, canvas.width, canvas.height)
    context.strokeStyle = '#64748b'
    context.strokeRect(48, 18, right - 48, bottom - 18)
    context.fillStyle = '#cbd5e1'
    context.font = '16px system-ui'
    context.fillText('1', 18, 30)
    context.fillText('0', 18, bottom)
    context.fillText('0', 48, bottom + 24)
    context.fillText('1', right - 10, bottom + 24)
    context.strokeStyle = '#56d6c9'
    context.lineWidth = 3
    context.beginPath()
    points.forEach(([x, y], index) => {
      const px = 48 + x * (right - 48)
      const py = bottom - y * (bottom - 18)
      if (index === 0) context.moveTo(px, py)
      else context.lineTo(px, py)
    })
    context.stroke()
  }, [points])
  const isPr = title.endsWith('precision_recall')
  const vertical = isPr ? 'Precision' : title.split('_')[1]
  return <>
    <p>{vertical} by {isPr ? 'recall' : 'confidence'}</p>
    <canvas ref={ref} width={760} height={260} className="h-auto w-full max-w-3xl" role="img"
      aria-label={label(title)} />
    <details><summary>Curve observations</summary>
      <table className="text-sm"><thead><tr><th scope="col">{isPr ? 'Recall' : 'Confidence'}</th>
        <th scope="col">{vertical}</th></tr></thead>
        <tbody>{points.map(([x, y]) => <tr key={x}><td>{metric(x)}</td><td>{metric(y)}</td></tr>)}</tbody>
      </table>
    </details>
  </>
}

function VerifiedCharts({ charts, labels }: { charts: TrainerEvaluationCharts; labels: string[] }) {
  const names = Object.keys(charts.curves)
  const [curve, setCurve] = useState(names[0] ?? '')
  const [normalize, setNormalize] = useState(false)
  const classes = [...labels, 'Background']
  const totals = classes.map((_, column) => charts.confusion_counts?.reduce((sum, row) => sum + row[column], 0) ?? 0)
  return <section className="space-y-3">
    <h3 className="font-semibold">Verified evaluation charts</h3>
    {curve ? <>
      <label>Curve <select className="input ml-2" aria-label="Evaluation curve" value={curve}
        onChange={event => setCurve(event.target.value)}>{names.map(name =>
          <option value={name} key={name}>{label(name)}</option>)}</select></label>
      <EvidenceCurve title={curve} points={charts.curves[curve]} />
    </> : <p>Confidence and precision-recall curves are unavailable for this result.</p>}
    {charts.confusion_counts && <details><summary>Confusion matrix</summary>
      <label><input type="checkbox" className="mr-2" checked={normalize}
        onChange={event => setNormalize(event.target.checked)} />Normalize by true class</label>
      <div className="overflow-auto"><table className="text-sm">
        <thead><tr><th scope="col">Predicted / true</th>
          {classes.map((name, index) => <th className="px-2" scope="col" key={index}>{name}</th>)}</tr></thead>
        <tbody>{charts.confusion_counts.map((row, i) => <tr key={i} className="border-t border-gray-700">
          <th className="text-left" scope="row">{classes[i]}</th>{row.map((count, j) =>
            <td className="px-2 text-right" key={j}>{normalize ? metric(totals[j] ? count / totals[j] : null) : count}</td>)}
        </tr>)}</tbody>
      </table></div>
    </details>}
  </section>
}

function MacroPrecisionRecall({ stats }: { stats: TrainerPixelMacro }) {
  return <span>precision {metric(stats.mean_precision)} ({stats.precision_image_count}/{stats.image_count} images),
    recall {metric(stats.mean_recall)} ({stats.recall_image_count}/{stats.image_count} images)</span>
}

function PixelResults({ classes }: { classes: TrainerPixelClass[] }) {
  const [classId, setClassId] = useState(classes[0].class_id)
  const selected = classes.find(item => item.class_id === classId) ?? classes[0]
  return <section className="space-y-2">
    <h3 className="font-semibold">Native-resolution pixel metrics</h3>
    <label>Class <select className="input ml-2" aria-label="Pixel evaluation class" value={classId}
      onChange={event => setClassId(Number(event.target.value))}>
      {classes.map(item => <option value={item.class_id} key={item.class_id}>{item.label} (ID {item.class_id})</option>)}
    </select></label>
    <p>IoU mean {metric(selected.mean_iou)}, median {metric(selected.median_iou)}, global {metric(selected.global_iou)}</p>
    <p>Dice mean {metric(selected.mean_dice)}, median {metric(selected.median_dice)}, global {metric(selected.global_dice)}</p>
    <p>Macro (mean across images) · <MacroPrecisionRecall stats={selected} /></p>
    <p>Micro (pooled pixels) · precision {metric(selected.global_precision)}, recall {metric(selected.global_recall)}</p>
    <p>{selected.zero_prediction_count} images with zero prediction pixels</p>
    <p>{selected.foreground_positive.image_count} foreground-positive images with mean IoU {metric(selected.foreground_positive.mean_iou)}</p>
    <p>{selected.background_only.image_count} background-only images with mean IoU {metric(selected.background_only.mean_iou)}</p>
    <details><summary>Macro precision and recall by subset</summary>
      <p>Foreground-positive · <MacroPrecisionRecall stats={selected.foreground_positive} /></p>
      <p>Background-only · <MacroPrecisionRecall stats={selected.background_only} /></p>
    </details>
    <details><summary>Per-image pixel metrics</summary>
      <div className="overflow-auto"><table className="text-sm">
        <thead><tr>{['Member ID', 'Dimensions', 'Truth', 'Predicted', 'Intersection', 'Union', 'IoU', 'Dice',
          'Precision', 'Recall'].map(name => <th scope="col" className="px-2" key={name}>{name}</th>)}</tr></thead>
        <tbody>{selected.per_image.map(row => <tr className="border-t border-gray-700" key={row.member_id}>
          <th scope="row"><code title={row.member_id}>{row.member_id.slice(0, 12)}</code></th>
          <td>{row.shape[1]}×{row.shape[0]}</td>
          {[row.truth, row.predicted, row.intersection, row.union, row.iou, row.dice, row.precision, row.recall]
            .map((value, i) => <td className="px-2 text-right" key={i}>{metric(value)}</td>)}
        </tr>)}</tbody>
      </table></div>
    </details>
  </section>
}

export default function TrainerEvaluationEvidence({ charts, labels, pixels }: {
  charts?: TrainerEvaluationCharts; labels: string[]; pixels?: TrainerPixelClass[];
}) {
  return <>
    {charts ? <VerifiedCharts charts={charts} labels={labels} /> : <p>Verified charts unavailable for this evaluation.</p>}
    {pixels?.length ? <PixelResults classes={pixels} /> : null}
  </>
}
