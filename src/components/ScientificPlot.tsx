import { useEffect, useRef } from 'react'
import type { Config, Data, Layout, PlotMouseEvent, PlotlyHTMLElement } from 'plotly.js'

interface ScientificPlotProps {
  data: Data[]
  layout: Partial<Layout>
  className?: string
  onPointSelect?: (point: { x: number; y: number }) => void
}

const plotConfig: Partial<Config> = {
  responsive: true,
  displaylogo: false,
  scrollZoom: true,
  modeBarButtonsToRemove: ['lasso2d', 'select2d', 'autoScale2d'],
}

export default function ScientificPlot({ data, layout, className = '', onPointSelect }: ScientificPlotProps) {
  const plotRef = useRef<HTMLDivElement>(null)
  const graphRef = useRef<PlotlyHTMLElement | null>(null)
  const readyRef = useRef<Promise<PlotlyHTMLElement> | null>(null)
  const plotlyRef = useRef<typeof import('../lib/plotly').default | null>(null)
  const callbackRef = useRef(onPointSelect)
  callbackRef.current = onPointSelect

  useEffect(() => {
    const element = plotRef.current
    if (!element) return
    let active = true
    let plotly: typeof import('../lib/plotly').default | null = null
    let graph: PlotlyHTMLElement | null = null
    const handleClick = (event: PlotMouseEvent) => {
      const point = event.points[0]
      if (typeof point?.x === 'number' && typeof point.y === 'number') {
        callbackRef.current?.({ x: point.x, y: point.y })
      }
    }
    const resizeObserver = new ResizeObserver(() => {
      if (plotly && graph) plotly.Plots.resize(graph)
    })
    const resetZoom = () => {
      if (plotly && graph) void plotly.relayout(graph, { 'xaxis.autorange': true, 'yaxis.autorange': true })
    }
    resizeObserver.observe(element)
    window.addEventListener('neuroviz-reset-zoom', resetZoom)
    const ready = import('../lib/plotly').then(({ default: plotlyModule }) => {
      plotly = plotlyModule
      return plotlyModule.newPlot(element, [], layout, plotConfig)
    }).then((createdGraph) => {
      if (!active) {
        plotly?.purge(createdGraph)
        return createdGraph
      }
      if (!plotly) throw new Error('Plotly did not initialize.')
      graph = createdGraph
      graphRef.current = createdGraph
      plotlyRef.current = plotly
      createdGraph.on('plotly_click', handleClick)
      return createdGraph
    }).catch((error: unknown) => {
      if (active) console.error('Unable to initialize scientific plot.', error)
      throw error
    })
    readyRef.current = ready

    return () => {
      active = false
      resizeObserver.disconnect()
      window.removeEventListener('neuroviz-reset-zoom', resetZoom)
      if (plotly && graph) plotly.purge(graph)
      graphRef.current = null
      plotlyRef.current = null
      readyRef.current = null
    }
  }, [])

  useEffect(() => {
    const element = plotRef.current
    const ready = readyRef.current
    if (!element || !ready) return
    let active = true
    void ready.then((graph) => {
      if (!active || !plotlyRef.current) return
      return plotlyRef.current.react(graph, data, layout, plotConfig)
    })
      .catch((error: unknown) => {
        if (active) console.error('Unable to update scientific plot.', error)
      })
    return () => { active = false }
  }, [data, layout])

  return <div ref={plotRef} className={`scientific-plot ${className}`} />
}
