const EXPORT_FORMAT_LABELS: Record<string, string> = {
  yolo: 'YOLO',
  yolo_bbox: 'YOLO Bbox',
  yolo_seg: 'YOLO Seg',
  coco: 'COCO',
  voc: 'VOC',
  voc_bbox: 'VOC Bbox',
  voc_seg: 'VOC Seg',
  mask_binary: 'Mask Binary',
  mask_multiclass: 'Mask Multiclass',
  mask_instance: 'Mask Instance',
  mask_rgb: 'Mask RGB',
  mask_instance_rgb: 'Mask Instance RGB',
  metadata_json: 'Metadata JSON',
}

const TOKEN_LABELS: Record<string, string> = {
  yolo: 'YOLO',
  coco: 'COCO',
  voc: 'VOC',
  rgb: 'RGB',
  bbox: 'Bbox',
  seg: 'Seg',
}

export function formatExportLabel(formatKey: string): string {
  const normalized = (formatKey ?? '').toString().trim().toLowerCase()
  if (!normalized) return ''

  const direct = EXPORT_FORMAT_LABELS[normalized]
  if (direct) return direct

  return normalized
    .split(/[_\s-]+/g)
    .filter(Boolean)
    .map((token) => {
      const known = TOKEN_LABELS[token]
      if (known) return known
      return token.charAt(0).toUpperCase() + token.slice(1)
    })
    .join(' ')
}
