import { advancedSettings, effectiveImageSize, type AdvancedKey, type ResearchRecipe } from '../../api/trainerResearchSettings'

type Field = { label: string; value: string | number }
function Fields({ fields }: { fields: Field[] }) {
  return <dl className="grid grid-cols-2 gap-x-4 gap-y-3 sm:grid-cols-3">
    {fields.map(field => <div key={field.label} className="min-w-0">
      <dt className="text-xs text-gray-400">{field.label}</dt>
      <dd className="mt-0.5 break-words font-medium tabular-nums text-gray-100">{field.value}</dd>
    </div>)}
  </dl>
}
function Group({ title, fields }: { title: string; fields: Field[] }) {
  if (!fields.length) return null
  return <section className="min-w-0 rounded-md border border-gray-700/80 bg-gray-900/35 p-3">
    <h4 className="mb-3 text-xs font-semibold text-blue-200">{title}</h4>
    <Fields fields={fields}/>
  </section>
}
export default function TrainingReviewDetails({ checkpoint, snapshot, seed, settings, checkpointLabel='Checkpoint' }: {
  checkpoint: string; snapshot: string; seed: number; settings?: ResearchRecipe; checkpointLabel?: string
}) {
  const fields = (keys: AdvancedKey[]): Field[] => !settings || settings.schema_version < 2 ? [] :
    advancedSettings.filter(field => keys.includes(field.key) && typeof settings[field.key] === 'number')
      .map(field=>({label:field.label,value:Number(settings[field.key])/1000000}))
  return <details className="border-t border-gray-700 pt-2 text-sm">
    <summary className="cursor-pointer font-medium text-gray-300">Initialization and dataset details</summary>
    <div className="mt-3 space-y-3">
      <dl className="grid gap-3 rounded-md border border-gray-700/80 bg-gray-900/35 p-3 md:grid-cols-2">
        <div className="min-w-0"><dt className="text-xs text-gray-400">{checkpointLabel}</dt>
          <dd className="mt-1 break-all font-mono text-xs text-gray-200">{checkpoint}</dd></div>
        <div className="min-w-0"><dt className="text-xs text-gray-400">Snapshot</dt>
          <dd className="mt-1 break-all text-xs text-gray-200">{snapshot}</dd></div>
      </dl>
      {settings ? <section aria-label="Training parameter details" className="space-y-3">
        <Group title="Run settings" fields={[
          {label:'Image size',value:settings.image_size+' px'},
          ...(effectiveImageSize(settings.image_size)!==settings.image_size ?
            [{label:'Effective size',value:effectiveImageSize(settings.image_size)+' px'}] : []),
          {label:'Seed',value:seed}]}/>
        <div className="grid gap-3 lg:grid-cols-2">
          <Group title="Optimization" fields={[
            {label:'Optimizer',value:settings.optimizer},{label:'Learning rate',value:settings.learning_rate_ppm/1000000},
            ...fields(['momentum_ppm','weight_decay_ppm'])]}/>
          <Group title="Geometric transformations" fields={[
            {label:'Horizontal flip probability',value:settings.horizontal_flip_ppm/1000000},
            ...fields(['vertical_flip_ppm','degrees_ppm','translate_ppm','scale_ppm'])]}/>
          <Group title="Colour transformations" fields={fields(['hsv_h_ppm','hsv_s_ppm','hsv_v_ppm'])}/>
          <Group title="Image mixing" fields={fields(['mosaic_ppm','mixup_ppm'])}/>
        </div>
      </section> : <Fields fields={[{label:'Seed',value:seed}]}/>}
    </div>
  </details>
}
