import { useMemo } from 'react'
import type { TrainerMetricRow } from '../../api/client'
import TrainingLineChart, { chartSeries, type EpochPoint, type ChartSeries } from './TrainingLineChart'
import {AP_DEFINITION,epochMetricLabel} from './trainerMetricLabels'

const lossNames = [['box_loss','Box loss'], ['cls_loss','Classification loss'], ['dfl_loss','DFL loss'],
  ['seg_loss','Segmentation loss'], ['sem_loss','Semantic loss']] as const
const scoreNames = [['precision','Precision'], ['recall','Recall'], ['mAP50','AP50'], ['mAP50-95','AP']] as const

type Group = {title: string; series: ChartSeries[]; fixedRange?: [number, number]}
const groups: Group[] = [
  {title: 'Training losses', series: chartSeries(lossNames.map(([key,label])=>[`train/${key}`,label]))},
  {title: 'Validation losses', series: chartSeries(lossNames.map(([key,label])=>[`val/${key}`,label]))},
  {title: 'Box validation', series: chartSeries(scoreNames.map(([key,label])=>[`metrics/${key}(B)`,label])), fixedRange:[0,1]},
  {title: 'Mask validation', series: chartSeries(scoreNames.map(([key,label])=>[`metrics/${key}(M)`,label])), fixedRange:[0,1]},
  {title: 'Learning rate', series: chartSeries([['lr/pg0','Parameter group 0'],['lr/pg1','Parameter group 1'],['lr/pg2','Parameter group 2']])},
  {title: 'Epoch duration', series: chartSeries([['epoch_duration_seconds','Duration (s)']])},
]

export function metricValue(value: number | null | undefined): string {
  return typeof value === 'number' && Number.isFinite(value)
    ? value.toLocaleString(undefined,{maximumSignificantDigits:6}) : 'Unavailable'
}

export default function TrainerTrainingTrends({rows,bestEpoch,epochOffset=0}: {rows:TrainerMetricRow[]; bestEpoch?:number|null;epochOffset?:number}) {
  const points = useMemo(() => rows.flatMap((row,index) => {
    if (typeof row.epoch !== 'number' || !Number.isInteger(row.epoch) || row.epoch < 1) return []
    const point:EpochPoint = {epoch:row.epoch}
    for (const [key,value] of Object.entries(row)) {
      if (typeof value === 'number' && Number.isFinite(value)) point[key] = value
    }
    const previous = index === 0 && row.epoch === 1 ? 0 :
      rows[index-1]?.epoch === row.epoch-1 ? rows[index-1].time : null
    // The retained time column is cumulative. Derive a duration only when
    // both adjacent observations exist and the difference is nonnegative.
    if (typeof previous === 'number' && typeof row.time === 'number' &&
        Number.isFinite(row.time) && Number.isFinite(previous) && row.time >= previous)
      point.epoch_duration_seconds = row.time - previous
    point.epoch+=epochOffset
    return [point]
  }),[rows,epochOffset])
  const available = groups.map(group => ({...group,series:group.series.filter(item=>points.some(point=>point[item.key]!==undefined))}))
    .filter(group=>group.series.length)
  const knownKeys = new Set(groups.flatMap(group=>group.series.map(item=>item.key)))
  const keys = [...new Set(rows.flatMap(row=>Object.keys(row)))].filter(key=>key!=='epoch')
  const extra = keys.filter(key=>key!=='time'&&!knownKeys.has(key))
  const tableKeys = [...keys,...(points.some(point=>point.epoch_duration_seconds!==undefined)?['epoch_duration_seconds']:[])]
  return <section className="space-y-4 min-w-0" aria-label="Verified training trends">
    <div className="flex flex-wrap items-start justify-between gap-2">
      <div><h3 className="text-lg font-semibold">Training trends</h3>
        <p className="mt-1 text-sm text-gray-400">Retained epoch observations. Missing values are not interpolated; opening results does not rerun training or validation. {AP_DEFINITION}</p></div>
      {bestEpoch!=null && <p className="text-sm text-gray-300">Best checkpoint: epoch {bestEpoch+epochOffset}</p>}
    </div>
    {!points.length ? <p className="panel p-4 text-sm text-gray-400">Detailed epoch metrics unavailable.</p> :
      <div className="grid min-w-0 gap-3 lg:grid-cols-2">
        {available.map(group=><TrainingLineChart key={group.title} title={group.title}
          description="Verified epoch observations" points={points} series={group.series}
          fixedRange={group.fixedRange && group.series.every(item=>points.every(point=>point[item.key]===undefined||
            (point[item.key]!>=0&&point[item.key]!<=1))) ? group.fixedRange:undefined}
          bestEpoch={bestEpoch==null?undefined:bestEpoch+epochOffset} emptyMessage="No retained observations." />)}
        {extra.filter(key=>points.some(point=>point[key]!==undefined)).map(key=><TrainingLineChart key={key}
          title={key} description="Additional retained metric" points={points} series={chartSeries([[key,key]])}
          bestEpoch={bestEpoch==null?undefined:bestEpoch+epochOffset} emptyMessage="No retained observations." />)}
        {!available.length&&!extra.some(key=>points.some(point=>point[key]!==undefined))&&
          <p className="panel p-4 text-sm text-gray-400">No numeric epoch metrics were retained.</p>}
      </div>}
    {!!rows.length&&<details className="rounded-md border border-gray-700 p-3">
      <summary className="cursor-pointer font-medium">Epoch values</summary>
      <div className="mt-3 overflow-x-auto max-h-96">
        <table className="w-full text-left text-sm">
          <thead className="sticky top-0 bg-gray-800"><tr><th scope="col" className="p-2">Epoch</th>
            {tableKeys.map(key=><th scope="col" key={key} className="whitespace-nowrap p-2">{key==='time'?'Cumulative time (s)':key==='epoch_duration_seconds'?'Epoch duration (s)':epochMetricLabel(key)}</th>)}
          </tr></thead>
          <tbody>{points.map(row=><tr key={row.epoch} className="border-t border-gray-700">
            <th scope="row" className="p-2 font-normal tabular-nums">{row.epoch}</th>
            {tableKeys.map(key=><td className="p-2 tabular-nums" key={key}>{metricValue(row[key])}</td>)}
          </tr>)}</tbody>
        </table>
      </div>
    </details>}
  </section>
}
