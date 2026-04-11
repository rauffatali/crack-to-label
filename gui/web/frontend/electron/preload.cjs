const { contextBridge, ipcRenderer } = require('electron')

contextBridge.exposeInMainWorld('ctl', {
  /** Backend API base URL for axios (absolute, no Vite proxy needed). */
  apiBase: process.env.CTL_API_BASE || 'http://127.0.0.1:7878/api',
  /** Open a native folder picker and return the chosen dataset path, or null. */
  browseDatasetPath: async () => {
    return ipcRenderer.invoke('browse-dataset-folder')
  },
  /** Open a native file picker for custom weights (.pt/.pth). */
  browseWeightsPath: async () => {
    return ipcRenderer.invoke('browse-weights-file')
  },
})

