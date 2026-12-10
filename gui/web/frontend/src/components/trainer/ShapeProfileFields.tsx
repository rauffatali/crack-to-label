import type { TrainerShapeProfile } from '../../api/client'

export const crackLabels = (labels: string[]) => labels.filter(label => /crack/i.test(label)).sort()
export const defaultShapeProfile = (labels: string[]): TrainerShapeProfile =>
  ({ schema_version: 1, boundary_tolerance_pixels: 1, cldice_labels: crackLabels(labels) })

export default function ShapeProfileFields({ value, onChange, labels, disabled }: {
  value: TrainerShapeProfile | undefined; onChange: (profile: TrainerShapeProfile | undefined) => void;
  labels: string[]; disabled?: boolean
}) {
  return <fieldset className="rounded-md border border-gray-700 p-3 space-y-2" disabled={disabled}>
    <legend className="px-1 text-sm font-medium">Native-resolution mask quality</legend>
    <label className="block text-sm"><input type="checkbox" className="mr-2" checked={!!value}
      onChange={event => onChange(event.target.checked ? defaultShapeProfile(labels) : undefined)} />Compute crack-shape metrics</label>
    {value && <>
      <p className="text-xs text-gray-400">Dice and IoU remain available. Shape metrics use the merged mask for each class. Boundary F-score uses the primary tolerance and twice that tolerance as sensitivity analysis.</p>
      <label className="block text-sm">Boundary tolerance (pixels)
        <input aria-label="Boundary tolerance (pixels)" className="input ml-2 w-24" type="number" min={1} max={10} step={1} required
          value={Number.isFinite(value.boundary_tolerance_pixels) ? value.boundary_tolerance_pixels : ''}
          onChange={event => onChange({ ...value, boundary_tolerance_pixels: event.target.valueAsNumber })} />
      </label>
      <div className="flex flex-wrap gap-3 text-xs">
        <span className="text-gray-300">Tubular classes for clDice:</span>
        {labels.map(label => <label key={label}><input type="checkbox" className="mr-1"
          checked={value.cldice_labels.includes(label)}
          onChange={event => onChange({ ...value, cldice_labels: (event.target.checked
            ? [...value.cldice_labels, label] : value.cldice_labels.filter(item => item !== label)).sort() })} />{label}</label>)}
      </div>
      <p className="text-xs text-gray-400">clDice is not applied to non-tubular classes. Undefined surface distances are reported as unavailable, not zero.</p>
    </>}
  </fieldset>
}
