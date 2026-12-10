export const researchImageSizes = [96, 128, 160, 320, 640, 720, 960, 1080, 1280] as const
export const advancedSettings = [
  { key: 'momentum_ppm', label: 'Momentum', max: 0.999, step: 0.001, defaultValue: 937000 },
  { key: 'weight_decay_ppm', label: 'Weight decay', max: 0.1, step: 0.0001, defaultValue: 500 },
  { key: 'vertical_flip_ppm', label: 'Vertical flip probability', max: 1, step: 0.05, defaultValue: 0 },
  { key: 'degrees_ppm', label: 'Rotation (degrees)', max: 180, step: 1, defaultValue: 0 },
  { key: 'translate_ppm', label: 'Translation', max: 1, step: 0.05, defaultValue: 100000 },
  { key: 'scale_ppm', label: 'Scale variation', max: 1, step: 0.05, defaultValue: 500000 },
  { key: 'mosaic_ppm', label: 'Mosaic probability', max: 1, step: 0.05, defaultValue: 1000000 },
  { key: 'mixup_ppm', label: 'Mixup probability', max: 1, step: 0.05, defaultValue: 0 },
  { key: 'hsv_h_ppm', label: 'Hue variation', max: 1, step: 0.005, defaultValue: 15000 },
  { key: 'hsv_s_ppm', label: 'Saturation variation', max: 1, step: 0.05, defaultValue: 700000 },
  { key: 'hsv_v_ppm', label: 'Brightness variation', max: 1, step: 0.05, defaultValue: 400000 },
] as const
export type AdvancedKey = typeof advancedSettings[number]['key']
export type AdvancedRecipe = Record<AdvancedKey, number>
export type ResearchRecipe = {
  schema_version: number; image_size: number; optimizer: string;
  learning_rate_ppm: number; horizontal_flip_ppm: number; amp?: boolean;
} & Partial<AdvancedRecipe>
export const defaultAdvancedRecipe = Object.fromEntries(advancedSettings.map(
  field => [field.key, field.defaultValue])) as AdvancedRecipe
export const effectiveImageSize = (size: number) => Math.ceil(size / 32) * 32
export const validAdvancedRecipe = (value: Partial<AdvancedRecipe>) => advancedSettings.every(
  field => Number.isInteger(value[field.key]) && Number(value[field.key]) >= 0 &&
    Number(value[field.key]) <= Math.round(field.max * 1000000))
