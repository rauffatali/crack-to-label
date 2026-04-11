export {}

declare global {
  interface Window {
    ctl?: {
      apiBase?: string
      browseDatasetPath?: () => Promise<string | null>
      browseWeightsPath?: () => Promise<string | null>
      launchCollector?: (
        datasetPath: string,
      ) => Promise<{ ok: boolean; pid?: number; error?: string }>
      getCollectorStatus?: (pid: number) => Promise<{ ok: boolean; running?: boolean; error?: string }>
      onCollectorEvent?: (
        handler: (payload: any) => void,
      ) => () => void
    }
  }
}

