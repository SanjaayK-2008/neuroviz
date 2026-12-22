import { useEffect, useMemo, useRef, useState } from 'react'
import type { ReactNode } from 'react'
import { AnimatePresence, motion } from 'framer-motion'
import {
  Activity, ArrowDownToLine, BookOpen, BrainCircuit, Check, ChevronDown,
  CircleHelp, Cpu, Database, FlaskConical, Gauge, Menu, Play, Plus,
  RefreshCw, Save, Settings2, Square, StepForward, Trash2, X,
} from 'lucide-react'
import type { Data, Layout } from 'plotly.js'
import ScientificPlot from './components/ScientificPlot'
import { generateDataset } from './lib/datasets'
import { loadExperiments, loadSettings, saveExperiments, saveSettings } from './lib/persistence'
import type {
  Activation, DatasetConfig, DatasetKind, EpochMetrics, Evaluation, GeneratedDataset,
  ModelConfig, OptimizerName, PlotMode, SavedExperiment, Sample,
} from './lib/types'
import { DATASET_LABELS, DEFAULT_DATASET, DEFAULT_MODEL } from './lib/types'
import type { NeuralModel, WeightLayer } from './lib/neuralNetwork'

type AppPage = 'Playground' | 'Experiments' | 'Datasets' | 'Learning guide' | 'Settings'
type Surface = { x: number[]; y: number[]; probability: number[][]; classes: number[][]; uncertainty: number[][] }

const navigation: Array<{ label: AppPage; icon: typeof Gauge }> = [
  { label: 'Playground', icon: Gauge },
  { label: 'Experiments', icon: FlaskConical },
  { label: 'Datasets', icon: Database },
  { label: 'Learning guide', icon: BookOpen },
]

const activationLabels: Record<Activation, string> = {
  relu: 'ReLU',
  sigmoid: 'Sigmoid',
  tanh: 'Tanh',
  leakyRelu: 'Leaky ReLU',
}

const plotModes: Array<{ id: PlotMode; label: string }> = [
  { id: 'dataset', label: 'Dataset' },
  { id: 'boundary', label: 'Boundary' },
  { id: 'probability', label: 'Probability' },
  { id: 'uncertainty', label: 'Uncertainty' },
  { id: 'test', label: 'Test predictions' },
]

function formatNumber(value: number | null | undefined, digits = 3): string {
  return value == null || !Number.isFinite(value) ? '—' : value.toFixed(digits)
}

function makeSurface(model: NeuralModel, bounds: GeneratedDataset['bounds'], resolution = 42): Promise<Surface> {
  const x = Array.from({ length: resolution }, (_, index) =>
    bounds.x[0] + (bounds.x[1] - bounds.x[0]) * index / (resolution - 1),
  )
  const y = Array.from({ length: resolution }, (_, index) =>
    bounds.y[0] + (bounds.y[1] - bounds.y[0]) * index / (resolution - 1),
  )
  const points = y.flatMap((yValue) => x.map((xValue) => ({ x: xValue, y: yValue })))
  return import('./lib/neuralNetwork').then(({ predictProbabilities }) => predictProbabilities(model, points)).then((values) => {
    const probability = Array.from({ length: resolution }, (_, row) =>
      values.slice(row * resolution, (row + 1) * resolution),
    )
    return {
      x,
      y,
      probability,
      classes: probability.map((row) => row.map((value) => Number(value >= 0.5))),
      uncertainty: probability.map((row) => row.map((value) => 1 - Math.abs(value - 0.5) * 2)),
    }
  })
}

function App() {
  const initialSettings = useRef(loadSettings()).current
  const initialDataset = useRef(generateDataset(initialSettings.dataset)).current
  const [page, setPage] = useState<AppPage>('Playground')
  const [datasetConfig, setDatasetConfig] = useState<DatasetConfig>(initialSettings.dataset)
  const [modelConfig, setModelConfig] = useState<ModelConfig>(initialSettings.model)
  const [dataset, setDataset] = useState<GeneratedDataset>(initialDataset)
  const [sidebarCollapsed, setSidebarCollapsed] = useState(initialSettings.sidebarCollapsed)
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false)
  const [plotMode, setPlotMode] = useState<PlotMode>('dataset')
  const [showTestPoints, setShowTestPoints] = useState(true)
  const [training, setTraining] = useState(false)
  const [comparing, setComparing] = useState(false)
  const [status, setStatus] = useState('Ready')
  const [history, setHistory] = useState<EpochMetrics[]>([])
  const [evaluation, setEvaluation] = useState<Evaluation | null>(null)
  const [surface, setSurface] = useState<Surface | null>(null)
  const [weights, setWeights] = useState<WeightLayer[]>([])
  const [connectionsVisible, setConnectionsVisible] = useState(true)
  const [model, setModel] = useState<NeuralModel | null>(null)
  const [memory, setMemory] = useState({ numTensors: 0, numBytes: 0 })
  const [selectedId, setSelectedId] = useState<number | null>(initialDataset.test[0]?.id ?? null)
  const [activations, setActivations] = useState<number[][]>([])
  const [inspectedConnection, setInspectedConnection] = useState<{ layer: number; from: number; to: number; value: number } | null>(null)
  const [experiments, setExperiments] = useState<SavedExperiment[]>(() => loadExperiments())
  const [experimentName, setExperimentName] = useState('XOR · tanh / Adam')
  const [compareIds, setCompareIds] = useState<string[]>([])
  const [comparison, setComparison] = useState<Array<{
    optimizer: OptimizerName
    loss: number
    accuracy: number
    trainLoss: number
    validationLoss: number
    validationAccuracy: number
    durationMs: number
  }> | null>(null)
  const [error, setError] = useState('')
  const [toast, setToast] = useState('')
  const stopRequested = useRef(false)
  const trainingLock = useRef(false)
  const modelRef = useRef<NeuralModel | null>(null)
  const testCounts = useMemo(() => ({
    train: dataset.train.length,
    validation: dataset.validation.length,
    test: dataset.test.length,
    zero: dataset.samples.filter((sample) => sample.label === 0).length,
    one: dataset.samples.filter((sample) => sample.label === 1).length,
  }), [dataset])
  const selectedSample = useMemo(
    () => selectedId == null ? null : dataset.samples.find((sample) => sample.id === selectedId) ?? null,
    [dataset.samples, selectedId],
  )
  const latest = history[history.length - 1] ?? null
  const progress = latest ? Math.min(100, latest.epoch / modelConfig.epochs * 100) : 0
  const busy = training || comparing

  const notify = (message: string) => {
    setToast(message)
    window.setTimeout(() => setToast(''), 2600)
  }

  const clearModel = () => {
    stopRequested.current = true
    if (modelRef.current) {
      modelRef.current.dispose()
      modelRef.current.optimizer.dispose()
      void import('./lib/neuralNetwork').then(({ tensorMemory }) => setMemory(tensorMemory()))
    }
    modelRef.current = null
    setModel(null)
    setWeights([])
    setInspectedConnection(null)
    setActivations([])
    setSurface(null)
    setHistory([])
    setEvaluation(null)
    setStatus('Ready')
  }

  useEffect(() => {
    saveSettings({ dataset: datasetConfig, model: modelConfig, sidebarCollapsed })
  }, [datasetConfig, modelConfig, sidebarCollapsed])

  useEffect(() => {
    saveExperiments(experiments)
  }, [experiments])

  useEffect(() => {
    if (!model || !selectedSample) {
      setActivations([])
      return
    }
    let active = true
    void import('./lib/neuralNetwork').then(({ inspectActivations }) => inspectActivations(model, selectedSample)).then((result) => {
      if (active) setActivations(result)
    }).catch((cause: unknown) => {
      if (active) setError(cause instanceof Error ? cause.message : 'Unable to inspect this sample.')
    })
    return () => { active = false }
  }, [model, selectedSample])

  useEffect(() => () => {
    stopRequested.current = true
    if (modelRef.current) {
      modelRef.current.dispose()
      modelRef.current.optimizer.dispose()
    }
  }, [])

  const updateDataset = (update: Partial<DatasetConfig>) => {
    if (busy) return
    const next = { ...datasetConfig, ...update }
    const regenerated = generateDataset(next)
    clearModel()
    setDatasetConfig(next)
    setDataset(regenerated)
    setSelectedId(regenerated.test[0]?.id ?? null)
    setComparison(null)
  }

  const updateModel = (update: Partial<ModelConfig>) => {
    if (busy) return
    clearModel()
    setModelConfig((current) => ({ ...current, ...update }))
    setComparison(null)
  }

  const onTrain = async () => {
    if (trainingLock.current || comparing) return
    trainingLock.current = true
    stopRequested.current = false
    setTraining(true)
    setError('')
    setHistory([])
    setEvaluation(null)
    setSurface(null)
    setInspectedConnection(null)
    setStatus('Initializing model')
    let nextModel: NeuralModel | null = null
    try {
      const engine = await import('./lib/neuralNetwork')
      const trainingModel = await engine.createModel(modelConfig, datasetConfig.seed)
      nextModel = trainingModel
      if (stopRequested.current) {
        engine.disposeModel(trainingModel)
        setStatus('Stopped')
        return
      }
      engine.disposeModel(modelRef.current)
      modelRef.current = trainingModel
      setModel(trainingModel)
      setWeights(engine.inspectWeights(trainingModel))
      setStatus('Training')
      setSurface(await makeSurface(trainingModel, dataset.bounds))
      await engine.trainModel({
        model: trainingModel,
        train: dataset.train,
        validation: dataset.validation,
        config: modelConfig,
        shouldStop: () => stopRequested.current,
        onEpoch: async (metrics) => {
          setHistory((current) => [...current, metrics])
          setStatus(`Training · epoch ${metrics.epoch} / ${modelConfig.epochs}`)
          if (metrics.epoch % 2 === 0 || metrics.epoch === modelConfig.epochs) {
            setWeights(engine.inspectWeights(trainingModel))
            setSurface(await makeSurface(trainingModel, dataset.bounds))
          }
        },
      })
      if (stopRequested.current) {
        setStatus('Stopped')
        return
      }
      const score = await engine.evaluateTestSet(trainingModel, dataset.test)
      setEvaluation(score)
      setStatus('Complete')
    } catch (cause) {
      if (nextModel) {
        nextModel.dispose()
        nextModel.optimizer.dispose()
      }
      if (modelRef.current === nextModel) modelRef.current = null
      setModel(null)
      setWeights([])
      setInspectedConnection(null)
      setSurface(null)
      setStatus('Error')
      setError(cause instanceof Error ? cause.message : 'Training failed unexpectedly.')
    } finally {
      setTraining(false)
      trainingLock.current = false
      stopRequested.current = false
      void import('./lib/neuralNetwork').then(({ tensorMemory }) => setMemory(tensorMemory()))
    }
  }

  const onStep = async () => {
    if (trainingLock.current || comparing || history.length >= modelConfig.epochs) return
    trainingLock.current = true
    stopRequested.current = false
    setTraining(true)
    setError('')
    setEvaluation(null)
    setInspectedConnection(null)
    setStatus('Stepping one epoch')
    let createdModel: NeuralModel | null = null
    try {
      const engine = await import('./lib/neuralNetwork')
      let stepModel = modelRef.current
      if (!stepModel) {
        stepModel = await engine.createModel(modelConfig, datasetConfig.seed)
        createdModel = stepModel
        if (stopRequested.current) {
          engine.disposeModel(stepModel)
          setStatus('Stopped')
          return
        }
        modelRef.current = stepModel
        setModel(stepModel)
        setWeights(engine.inspectWeights(stepModel))
      }
      const epochOffset = history.length
      await engine.trainModel({
        model: stepModel,
        train: dataset.train,
        validation: dataset.validation,
        config: { ...modelConfig, epochs: 1 },
        epochOffset,
        shouldStop: () => stopRequested.current,
        onEpoch: async (metrics) => {
          setHistory((current) => [...current, metrics])
          setStatus(`Stepping · epoch ${metrics.epoch} / ${modelConfig.epochs}`)
          setWeights(engine.inspectWeights(stepModel))
          setSurface(await makeSurface(stepModel, dataset.bounds))
        },
      })
      if (stopRequested.current) {
        setStatus('Stopped')
        return
      }
      setEvaluation(await engine.evaluateTestSet(stepModel, dataset.test))
      setStatus(`Step complete · epoch ${epochOffset + 1} / ${modelConfig.epochs}`)
    } catch (cause) {
      if (createdModel) {
        createdModel.dispose()
        createdModel.optimizer.dispose()
        if (modelRef.current === createdModel) modelRef.current = null
        setModel(null)
        setWeights([])
        setSurface(null)
      }
      setStatus('Error')
      setError(cause instanceof Error ? cause.message : 'Single-epoch training failed unexpectedly.')
    } finally {
      setTraining(false)
      trainingLock.current = false
      stopRequested.current = false
      void import('./lib/neuralNetwork').then(({ tensorMemory }) => setMemory(tensorMemory()))
    }
  }

  const stopTraining = () => {
    if (!trainingLock.current) return
    stopRequested.current = true
    setStatus('Stopping after current batch')
  }

  const resetExperiment = () => {
    if (busy) return
    if (!window.confirm('Reset this experiment? Current model weights and training metrics will be cleared.')) return
    clearModel()
    setPlotMode('dataset')
    setSelectedId(null)
    setComparison(null)
    setError('')
  }

  const selectPoint = (point: { x: number; y: number }) => {
    let closest: Sample | null = null
    let distance = Number.POSITIVE_INFINITY
    for (const sample of dataset.samples) {
      const nextDistance = (sample.x - point.x) ** 2 + (sample.y - point.y) ** 2
      if (nextDistance < distance) {
        closest = sample
        distance = nextDistance
      }
    }
    setSelectedId(closest?.id ?? null)
  }

  const plotData = useMemo<Data[]>(() => {
    const traces: Data[] = []
    if (surface && plotMode !== 'dataset' && plotMode !== 'test') {
      const z = plotMode === 'boundary' ? surface.classes : plotMode === 'uncertainty' ? surface.uncertainty : surface.probability
      traces.push({
        type: 'heatmap',
        x: surface.x,
        y: surface.y,
        z,
        zmin: 0,
        zmax: plotMode === 'uncertainty' ? 1 : 1,
        colorscale: plotMode === 'uncertainty'
          ? [[0, '#243449'], [0.5, '#567c95'], [1, '#e1a56b']]
          : [[0, '#285a80'], [0.49, '#4b849e'], [0.5, '#8e759e'], [1, '#c78d57']],
        opacity: 0.68,
        showscale: plotMode !== 'boundary',
        colorbar: {
          title: { text: plotMode === 'uncertainty' ? 'Uncertainty' : 'P(class 1)' },
          thickness: 9,
          len: 0.68,
          tickfont: { color: '#91a0ad', size: 9 },
          outlinecolor: '#303b47',
        },
        hovertemplate: 'x₁=%{x:.3f}<br>x₂=%{y:.3f}<br>score=%{z:.3f}<extra></extra>',
      })
      if (plotMode === 'boundary') {
        traces.push({
          type: 'contour',
          x: surface.x,
          y: surface.y,
          z: surface.probability,
          contours: { start: 0.5, end: 0.5, size: 1, coloring: 'none' },
          line: { color: '#e5e9ef', width: 1.5 },
          showscale: false,
          hoverinfo: 'skip',
        })
      }
    }
    const points = plotMode === 'test'
      ? dataset.test
      : plotMode === 'dataset' && !showTestPoints
        ? dataset.train
        : dataset.samples
    for (const label of [0, 1] as const) {
      const subset = points.filter((sample) => sample.label === label)
      traces.push({
        type: 'scattergl',
        mode: 'markers',
        name: `Class ${label}`,
        x: subset.map(({ x }) => x),
        y: subset.map(({ y }) => y),
        customdata: subset.map(({ id }) => id),
        marker: {
          color: label === 0 ? '#65cee0' : '#c69af0',
          size: subset.map(({ id }) => id === selectedId ? 10 : 6),
          symbol: subset.map(({ split }) => split === 'test' && plotMode !== 'test' ? 'circle-open' : split === 'validation' ? 'diamond' : 'circle'),
          line: { color: label === 0 ? '#65cee0' : '#c69af0', width: 1 },
          opacity: 0.88,
        },
        hovertemplate: `Class ${label}<br>x₁=%{x:.3f}<br>x₂=%{y:.3f}<extra></extra>`,
      })
    }
    return traces
  }, [dataset, plotMode, selectedId, showTestPoints, surface])

  const plotLayout = useMemo<Partial<Layout>>(() => ({
    autosize: true,
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(10,14,20,0.65)',
    margin: { l: 43, r: 14, t: 10, b: 38 },
    xaxis: {
      title: { text: 'Feature x₁' },
      range: dataset.bounds.x,
      gridcolor: '#26313b',
      zerolinecolor: '#384550',
      linecolor: '#303b46',
      tickfont: { color: '#8695a3', size: 9 },
      titlefont: { color: '#9aa8b5', size: 10 },
      ticks: 'outside',
    },
    yaxis: {
      title: { text: 'Feature x₂' },
      range: dataset.bounds.y,
      scaleanchor: 'x',
      scaleratio: 1,
      gridcolor: '#26313b',
      zerolinecolor: '#384550',
      linecolor: '#303b46',
      tickfont: { color: '#8695a3', size: 9 },
      titlefont: { color: '#9aa8b5', size: 10 },
      ticks: 'outside',
    },
    legend: {
      orientation: 'h',
      x: 0,
      y: 1.12,
      font: { color: '#aab6c1', size: 9 },
      bgcolor: 'rgba(0,0,0,0)',
    },
    hoverlabel: { bgcolor: '#17212b', bordercolor: '#40505d', font: { color: '#e1e8ed', size: 10 } },
    uirevision: `${datasetConfig.kind}-${datasetConfig.seed}`,
    showlegend: true,
  }), [dataset.bounds, datasetConfig.kind, datasetConfig.seed])

  const currentPrediction = useMemo(() => {
    if (!selectedSample || !activations.length) return null
    const probability = activations[activations.length - 1]?.[0]
    return probability == null ? null : {
      probability,
      predicted: Number(probability >= 0.5),
      correct: Number(probability >= 0.5) === selectedSample.label,
    }
  }, [activations, selectedSample])

  const saveSnapshot = () => {
    if (history.length === 0) return
    const snapshot: SavedExperiment = {
      id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
      name: experimentName.trim() || `${DATASET_LABELS[datasetConfig.kind]} experiment`,
      createdAt: new Date().toISOString(),
      dataset: datasetConfig,
      model: modelConfig,
      history,
      evaluation,
    }
    setExperiments((current) => [snapshot, ...current])
    notify('Experiment snapshot saved locally')
  }

  const loadSnapshot = (snapshot: SavedExperiment) => {
    if (busy) return
    const regenerated = generateDataset(snapshot.dataset)
    clearModel()
    setDatasetConfig(snapshot.dataset)
    setModelConfig(snapshot.model)
    setDataset(regenerated)
    setSelectedId(regenerated.test[0]?.id ?? null)
    setPage('Playground')
    notify('Configuration loaded. Retrain to recreate model weights.')
  }

  const deleteSnapshot = (id: string) => {
    if (!window.confirm('Delete this saved experiment snapshot?')) return
    setExperiments((current) => current.filter((snapshot) => snapshot.id !== id))
    setCompareIds((current) => current.filter((snapshotId) => snapshotId !== id))
  }

  const runOptimizerComparison = async () => {
    if (busy || trainingLock.current) return
    setComparing(true)
    setError('')
    const results: Array<{ optimizer: OptimizerName; loss: number; accuracy: number; trainLoss: number; validationLoss: number; validationAccuracy: number; durationMs: number }> = []
    try {
      for (const optimizer of ['sgd', 'adam'] as const) {
        const engine = await import('./lib/neuralNetwork')
        const runConfig = { ...modelConfig, optimizer, epochs: Math.min(modelConfig.epochs, 25) }
        const candidate = await engine.createModel(runConfig, datasetConfig.seed + (optimizer === 'sgd' ? 1001 : 2003))
        const start = performance.now()
        const epochMetrics: EpochMetrics[] = []
        try {
          await engine.trainModel({
            model: candidate,
            train: dataset.train,
            validation: dataset.validation,
            config: runConfig,
            shouldStop: () => false,
            onEpoch: (metrics) => { epochMetrics.push(metrics) },
          })
          const metrics = await engine.evaluateTestSet(candidate, dataset.test)
          const testProbabilities = await engine.predictProbabilities(candidate, dataset.test)
          const loss = dataset.test.reduce((sum, sample, index) => {
            const p = Math.min(1 - 1e-7, Math.max(1e-7, testProbabilities[index]))
            return sum - (sample.label * Math.log(p) + (1 - sample.label) * Math.log(1 - p))
          }, 0) / dataset.test.length
          const finalEpoch = epochMetrics[epochMetrics.length - 1]
          results.push({
            optimizer,
            loss,
            accuracy: metrics.accuracy,
            trainLoss: finalEpoch?.trainLoss ?? Number.NaN,
            validationLoss: finalEpoch?.validationLoss ?? Number.NaN,
            validationAccuracy: finalEpoch?.validationAccuracy ?? Number.NaN,
            durationMs: performance.now() - start,
          })
        } finally {
          engine.disposeModel(candidate)
        }
      }
      setComparison(results)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Optimizer comparison failed.')
    } finally {
      setComparing(false)
    }
  }

  const resetDefaults = () => {
    if (busy) return
    if (!window.confirm('Restore all default settings and regenerate the starter dataset?')) return
    const regenerated = generateDataset(DEFAULT_DATASET)
    clearModel()
    setDatasetConfig(DEFAULT_DATASET)
    setModelConfig(DEFAULT_MODEL)
    setDataset(regenerated)
    setSelectedId(regenerated.test[0]?.id ?? null)
    setSidebarCollapsed(false)
    setPage('Playground')
    setError('')
  }

  const updatePage = (nextPage: AppPage) => {
    setPage(nextPage)
    setMobileMenuOpen(false)
  }

  const paramsCount = weights.reduce((sum, layer) => sum + layer.weights.length * (layer.weights[0]?.length ?? 0) + layer.biases.length, 0)

  return (
    <div className={`app-shell lab-shell ${sidebarCollapsed ? 'sidebar-collapsed' : ''}`}>
      {mobileMenuOpen && <button className="mobile-backdrop" aria-label="Close navigation" onClick={() => setMobileMenuOpen(false)} />}
      <aside className={`sidebar ${mobileMenuOpen ? 'sidebar-open' : ''}`}>
        <div className="sidebar-top">
          <button className="brand-lockup brand-button" onClick={() => updatePage('Playground')} aria-label="NeuroViz home">
            <span className="brand-mark"><BrainCircuit size={19} strokeWidth={1.7} /></span>
            <span className="brand-name">neuro<span>viz</span></span><span className="brand-edition">LAB</span>
          </button>
          <button className="icon-button mobile-close" aria-label="Close navigation" onClick={() => setMobileMenuOpen(false)}><X size={17} /></button>
          <button className="icon-button collapse-button" aria-label={sidebarCollapsed ? 'Expand sidebar' : 'Collapse sidebar'} onClick={() => setSidebarCollapsed((value) => !value)}><ChevronDown size={15} /></button>
        </div>
        {(busy || latest) && <div className="training-progress" role="progressbar" aria-label="Training progress" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(progress)}><span style={{ width: `${progress}%` }} /></div>}
        <div className="workspace-switcher">
          <div className="workspace-avatar"><BrainCircuit size={15} /></div>
          <div className="workspace-copy"><span>WORKSPACE</span><strong>Neural lab <ChevronDown size={13} /></strong></div>
          <span className="workspace-more"><span className="status-dot" /></span>
        </div>
        <nav className="nav-section" aria-label="Main navigation">
          <span className="nav-caption">LABORATORY</span>
          {navigation.map(({ label, icon: Icon }) => (
            <button key={label} className={`nav-item ${page === label ? 'active' : ''}`} onClick={() => updatePage(label)} title={sidebarCollapsed ? label : undefined}>
              <Icon size={16} strokeWidth={1.7} /><span>{label}</span>
              {label === 'Experiments' && experiments.length > 0 && <span className="nav-count">{String(experiments.length).padStart(2, '0')}</span>}
            </button>
          ))}
        </nav>
        <div className="sidebar-bottom">
          <div className="compute-card">
            <div className="compute-heading"><span className="status-dot" /> RUNTIME <span className="compute-live">{training ? 'ACTIVE' : 'READY'}</span></div>
            <div className="compute-metric"><Cpu size={14} /><span>TensorFlow.js</span><strong>{model ? 'MODEL' : 'IDLE'}</strong></div>
            <div className="compute-foot"><span>{memory.numTensors} tensors</span><span>{model ? `${paramsCount.toLocaleString()} params` : 'client-side'}</span></div>
          </div>
          <button className={`nav-item bottom-nav ${page === 'Settings' ? 'active' : ''}`} onClick={() => updatePage('Settings')} title={sidebarCollapsed ? 'Settings' : undefined}><Settings2 size={16} /><span>Settings</span></button>
          <button className="nav-item bottom-nav" onClick={() => updatePage('Learning guide')} title={sidebarCollapsed ? 'Learning guide' : undefined}><CircleHelp size={16} /><span>Help & guide</span></button>
          <div className="user-profile"><div className="user-avatar">NV</div><div className="user-copy"><strong>Local session</strong><span>Private · in browser</span></div></div>
        </div>
      </aside>

      <main className="main-shell">
        <header className="topbar">
          <div className="topbar-left">
            <button className="icon-button mobile-menu" aria-label="Open navigation" onClick={() => setMobileMenuOpen(true)}><Menu size={18} /></button>
            <div className="breadcrumbs"><span>NeuroViz</span><span className="crumb-slash">/</span><strong>{page}</strong></div>
            <span className="topbar-divider" />
            <div className="project-select"><span className={`project-status ${busy ? 'running' : ''}`} />{experimentName}<ChevronDown size={13} /></div>
          </div>
          <div className="topbar-actions">
            <span className="toolbar-dataset"><Database size={13} /> {DATASET_LABELS[datasetConfig.kind]}</span>
            <span className="top-status"><span className={`status-pulse ${training ? '' : 'paused'}`} />{status}</span>
            <button className="icon-button toolbar-reset" aria-label="Reset experiment" title="Reset experiment" onClick={resetExperiment} disabled={busy}><RefreshCw size={15} /></button>
          </div>
        </header>

        <div className="content-scroll">
          <div className="content-container">
            {page === 'Playground' && (
              <>
                <div className="page-title-row">
                  <div>
                    <div className="page-kicker"><span className="kicker-line" /> INTERACTIVE LAB <span className="kicker-separator">/</span> BINARY CLASSIFICATION</div>
                    <h1>Neural network playground</h1>
                    <p className="page-subtitle">Configure, train, and inspect a real model against synthetic data.</p>
                  </div>
                  <div className="page-actions">
                    <input className="experiment-name-input" aria-label="Experiment name" value={experimentName} onChange={(event) => setExperimentName(event.target.value)} />
                    {training
                      ? <button className="button button-secondary" onClick={stopTraining}><Square size={13} fill="currentColor" /> Stop</button>
                      : <>
                        <button className="button button-secondary" onClick={() => void onStep()} disabled={comparing || history.length >= modelConfig.epochs}><StepForward size={14} /> Step 1 epoch</button>
                        <button className="button button-primary" onClick={() => void onTrain()} disabled={comparing}><Play size={14} fill="currentColor" /> {history.length ? 'Train again' : 'Train model'}</button>
                      </>}
                    <button className="icon-button save-button" aria-label="Save experiment" title="Save experiment snapshot" onClick={saveSnapshot} disabled={!history.length || busy}><Save size={15} /></button>
                  </div>
                </div>

                <div className="status-strip">
                  <div className="status-main"><span className={`status-pulse ${training ? '' : 'paused'}`} />{status}<span className="status-divider">·</span><span className="status-detail">{latest ? `Epoch ${latest.epoch} / ${modelConfig.epochs}` : `${testCounts.train} training samples`}</span></div>
                  <div className="status-meta"><span>{model ? 'Model initialized' : 'No trained weights yet'}</span><span className="status-divider">·</span><span>{model ? `${paramsCount.toLocaleString()} parameters` : 'TensorFlow.js · local runtime'}</span></div>
                </div>

                {error && <div className="error-banner" role="alert"><span>{error}</span><button aria-label="Dismiss error" onClick={() => setError('')}><X size={14} /></button></div>}

                <div className="lab-workspace">
                  <ConfigurationPanel
                    datasetConfig={datasetConfig}
                    modelConfig={modelConfig}
                    disabled={busy}
                    counts={testCounts}
                    onDatasetChange={updateDataset}
                    onModelChange={updateModel}
                    onReset={resetExperiment}
                  />
                  <section className="panel visualization-panel">
                    <div className="visual-panel-head">
                      <div><div className="eyebrow">FEATURE SPACE</div><h2>Decision landscape</h2></div>
                      <div className="plot-actions">
                        <label className="test-toggle"><input type="checkbox" checked={showTestPoints} onChange={(event) => setShowTestPoints(event.target.checked)} /> test</label>
                        <button className="subtle-select plot-reset" onClick={() => window.dispatchEvent(new CustomEvent('neuroviz-reset-zoom'))}>Reset zoom</button>
                      </div>
                    </div>
                    <div className="plot-mode-tabs" role="tablist" aria-label="Visualization mode">
                      {plotModes.map((mode) => (
                        <button key={mode.id} role="tab" aria-selected={plotMode === mode.id} className={plotMode === mode.id ? 'selected' : ''} onClick={() => setPlotMode(mode.id)}>
                          {mode.label}
                          {mode.id !== 'dataset' && mode.id !== 'test' && !surface && <span className="mode-indicator">·</span>}
                        </button>
                      ))}
                    </div>
                    <ScientificPlot data={plotData} layout={plotLayout} onPointSelect={selectPoint} className="decision-plot" />
                    <div className="plot-legend">
                      <span><i className="legend-dot input-dot" /> Class 0</span><span><i className="legend-dot hidden-dot" /> Class 1</span>
                      {plotMode !== 'dataset' && !surface && <span className="plot-hint">Train a model to compute this surface</span>}
                      <span className="plot-hint">{dataset.samples.length} points · click to inspect</span>
                    </div>
                  </section>
                  <InspectorPanel
                    modelConfig={modelConfig}
                    weights={weights}
                    activations={activations}
                    selectedSample={selectedSample}
                    prediction={currentPrediction}
                    evaluation={evaluation}
                    selectedConnection={inspectedConnection}
                    onConnectionSelect={setInspectedConnection}
                    connectionsVisible={connectionsVisible}
                    onConnectionsVisibleChange={setConnectionsVisible}
                    onSampleSelect={(id) => setSelectedId(id)}
                    testSamples={dataset.test}
                  />
                </div>

                <div className="analysis-grid">
                  <Panel title="Loss by epoch" eyebrow="TRAINING DYNAMICS" suffix={latest ? `epoch ${latest.epoch}` : 'awaiting training'}>
                    <MetricChart history={history} fieldA="trainLoss" fieldB="validationLoss" labelA="Training" labelB="Validation" colorA="#65cee0" colorB="#a18bed" yTitle="Binary cross-entropy" />
                  </Panel>
                  <Panel title="Accuracy by epoch" eyebrow="MODEL PERFORMANCE" suffix={evaluation ? 'held-out test set' : 'training / validation'}>
                    <MetricChart history={history} fieldA="trainAccuracy" fieldB="validationAccuracy" labelA="Training" labelB="Validation" colorA="#65cee0" colorB="#a18bed" yTitle="Accuracy" percentage />
                  </Panel>
                </div>

                <div className="analysis-grid secondary-analysis">
                  <ConfusionPanel evaluation={evaluation} />
                  <section className="panel optimization-panel">
                    <PanelHeading eyebrow="OPTIMIZATION LAB" title="Compare optimizers" right={<span className="test-set-label">same split · same architecture</span>} />
                    <p className="panel-description">Run matched SGD and Adam trials on the current training/test split. Each run trains a fresh model.</p>
                    <button className="button button-secondary compare-button" disabled={busy} onClick={() => void runOptimizerComparison()}>
                      {comparing ? <RefreshCw className="spin-icon" size={14} /> : <Activity size={14} />}
                      {comparing ? 'Running 2 trials…' : 'Run SGD vs Adam'}
                    </button>
                    {comparison && <div className="comparison-results">{comparison.map((result) => (
                      <div key={result.optimizer} className="comparison-row"><strong>{result.optimizer.toUpperCase()}</strong><span>test loss <b>{formatNumber(result.loss, 4)}</b></span><span>test acc <b>{(result.accuracy * 100).toFixed(1)}%</b></span><span>val acc <b>{(result.validationAccuracy * 100).toFixed(1)}%</b></span><span>loss gap <b>{formatNumber(result.validationLoss - result.trainLoss, 3)}</b></span><span>{(result.durationMs / 1000).toFixed(1)} s</span></div>
                    ))}</div>}
                    {comparison && <div className="observation"><span className="observation-mark">i</span>{comparison[0].loss < comparison[1].loss
                      ? 'SGD reached lower test cross-entropy in this matched run; one trial is evidence for this seed, not a general optimizer ranking.'
                      : comparison[1].loss < comparison[0].loss
                        ? 'Adam reached lower test cross-entropy in this matched run; one trial is evidence for this seed, not a general optimizer ranking.'
                        : 'The optimizers reached similar held-out loss in this matched run.'}</div>}
                    {!comparison && <div className="empty-note">Observations will be computed from the measured test-set results.</div>}
                  </section>
                </div>

                <div className="activity-row">
                  <div className="activity-copy"><span className="eyebrow">GENERALIZATION</span><strong>{generalizationObservation(history, evaluation)}</strong></div>
                  <span className="generalization-meta">{evaluation ? `Test accuracy ${(evaluation.accuracy * 100).toFixed(1)}% · ${dataset.test.length} unseen samples` : 'Test metrics appear when training completes'}</span>
                </div>
              </>
            )}

            {page === 'Datasets' && (
              <DatasetPage config={datasetConfig} dataset={dataset} counts={testCounts} onChange={updateDataset} plotData={plotData} layout={plotLayout} onPointSelect={selectPoint} />
            )}
            {page === 'Experiments' && (
              <ExperimentsPage
                experiments={experiments}
                compareIds={compareIds}
                onCompareToggle={(id) => setCompareIds((ids) => ids.includes(id) ? ids.filter((item) => item !== id) : [...ids, id].slice(-3))}
                onLoad={loadSnapshot}
                onDelete={deleteSnapshot}
              />
            )}
            {page === 'Learning guide' && <LearningGuide />}
            {page === 'Settings' && (
              <SettingsPage sidebarCollapsed={sidebarCollapsed} onCollapsedChange={setSidebarCollapsed} onReset={resetDefaults} memory={memory} />
            )}
            <footer className="app-footer"><span>NEUROVIZ <i>·</i> CLIENT-SIDE SCIENTIFIC LAB</span><span><span className="footer-connection" /> {status} <span className="footer-version">TensorFlow.js · Plotly.js</span></span></footer>
          </div>
        </div>
      </main>
      <AnimatePresence>{toast && <motion.div className="toast" initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: 8 }}><Check size={15} />{toast}</motion.div>}</AnimatePresence>
    </div>
  )
}

function ConfigurationPanel({
  datasetConfig, modelConfig, disabled, counts, onDatasetChange, onModelChange, onReset,
}: {
  datasetConfig: DatasetConfig
  modelConfig: ModelConfig
  disabled: boolean
  counts: { train: number; validation: number; test: number; zero: number; one: number }
  onDatasetChange: (update: Partial<DatasetConfig>) => void
  onModelChange: (update: Partial<ModelConfig>) => void
  onReset: () => void
}) {
  return (
    <aside className="panel config-panel">
      <PanelHeading eyebrow="EXPERIMENT SETUP" title="Configuration" right={<button className="icon-button panel-menu" aria-label="Reset experiment" title="Reset experiment" disabled={disabled} onClick={onReset}><RefreshCw size={14} /></button>} />
      <div className="config-scroll">
        <fieldset disabled={disabled}>
          <div className="config-group">
            <label htmlFor="dataset-kind">Dataset <InfoTooltip text="Generated deterministically from the configured random seed." /></label>
            <select id="dataset-kind" value={datasetConfig.kind} onChange={(event) => onDatasetChange({ kind: event.target.value as DatasetKind })}>
              {Object.entries(DATASET_LABELS).map(([kind, label]) => <option key={kind} value={kind}>{label}</option>)}
            </select>
            <div className="config-control-row"><span>Samples</span><b>{datasetConfig.samples}</b></div>
            <input aria-label="Sample count" type="range" min="100" max="2000" step="100" value={datasetConfig.samples} onChange={(event) => onDatasetChange({ samples: Number(event.target.value) })} />
            <div className="range-limits"><span>100</span><span>2,000</span></div>
          </div>
          <div className="config-group">
            <div className="config-control-row"><label htmlFor="noise-level">Noise level <InfoTooltip text="Controls the geometric spread or jitter for this generator. The linear generator uses it to jitter its decision rule." /></label><b>{datasetConfig.noise.toFixed(2)}</b></div>
            <input id="noise-level" type="range" min="0" max="0.8" step="0.01" value={datasetConfig.noise} onChange={(event) => onDatasetChange({ noise: Number(event.target.value) })} />
            <div className="range-limits"><span>Clean</span><span>Noisy</span></div>
          </div>
          <div className="config-group">
            <label htmlFor="split-ratio">Training split <InfoTooltip text="The held-out test partition is never used for gradient updates." /></label>
            <select id="split-ratio" value={datasetConfig.trainSplit} onChange={(event) => onDatasetChange({ trainSplit: Number(event.target.value) })}>
              {[0.6, 0.7, 0.75, 0.8, 0.85, 0.9].map((split) => <option key={split} value={split}>{Math.round(split * 100)}% train · {100 - Math.round(split * 100)}% test</option>)}
            </select>
          </div>
          <div className="config-group">
            <label htmlFor="random-seed">Random seed <InfoTooltip text="The same seed regenerates identical coordinates and split membership." /></label>
            <input id="random-seed" type="number" min="0" max="2147483647" value={datasetConfig.seed} onChange={(event) => onDatasetChange({ seed: Math.max(0, Number(event.target.value) || 0) })} />
          </div>
          <div className="data-summary">
            <div className="eyebrow">GENERATED DATA</div>
            <div><span>Train / val / test</span><b>{counts.train} / {counts.validation} / {counts.test}</b></div>
            <div><span>Class 0 / 1</span><b>{counts.zero} / {counts.one}</b></div>
          </div>
          <div className="config-divider" />
          <div className="config-group">
            <div className="config-section-title"><span>NETWORK</span><span>{2 + modelConfig.hiddenLayers.length} layers</span></div>
            <label className="layer-label">Hidden layers <InfoTooltip text="Use one to four dense hidden layers. Large networks are visually compressed in the inspector." /></label>
            {modelConfig.hiddenLayers.map((units, index) => (
              <div className="layer-input-row" key={`layer-${index}`}>
                <span className="layer-index">H{index + 1}</span>
                <input aria-label={`Hidden layer ${index + 1} neuron count`} type="number" min="1" max="64" value={units} onChange={(event) => {
                  const nextUnits = Math.max(1, Math.min(64, Number(event.target.value) || 1))
                  onModelChange({ hiddenLayers: modelConfig.hiddenLayers.map((value, layerIndex) => layerIndex === index ? nextUnits : value) })
                }} />
                <span className="layer-units">neurons</span>
                {modelConfig.hiddenLayers.length > 1 && <button className="icon-button remove-layer" aria-label={`Remove hidden layer ${index + 1}`} onClick={() => onModelChange({ hiddenLayers: modelConfig.hiddenLayers.filter((_, layerIndex) => layerIndex !== index) })}><X size={13} /></button>}
              </div>
            ))}
            <button className="add-layer-button" disabled={modelConfig.hiddenLayers.length >= 4} onClick={() => onModelChange({ hiddenLayers: [...modelConfig.hiddenLayers, 8] })}><Plus size={13} /> Add hidden layer</button>
          </div>
          <div className="config-group">
            <label htmlFor="activation">Activation function</label>
            <select id="activation" value={modelConfig.activation} onChange={(event) => onModelChange({ activation: event.target.value as Activation })}>
              {Object.entries(activationLabels).map(([value, label]) => <option key={value} value={value}>{label}</option>)}
            </select>
          </div>
          <div className="config-group">
            <label htmlFor="optimizer">Optimizer</label>
            <select id="optimizer" value={modelConfig.optimizer} onChange={(event) => onModelChange({ optimizer: event.target.value as OptimizerName })}>
              <option value="adam">Adam</option><option value="sgd">SGD</option>
            </select>
          </div>
          <div className="config-group config-two-col">
            <div><label htmlFor="learning-rate">Learning rate</label><select id="learning-rate" value={modelConfig.learningRate} onChange={(event) => onModelChange({ learningRate: Number(event.target.value) })}>{[0.0001, 0.001, 0.01, 0.1].map((value) => <option key={value} value={value}>{value.toExponential(0)}</option>)}</select></div>
            <div><label htmlFor="batch-size">Batch size</label><select id="batch-size" value={modelConfig.batchSize} onChange={(event) => onModelChange({ batchSize: Number(event.target.value) })}>{[16, 32, 64, 128].map((value) => <option key={value} value={value}>{value}</option>)}</select></div>
          </div>
          <div className="config-group">
            <div className="config-control-row"><label htmlFor="epoch-count">Epochs</label><b>{modelConfig.epochs}</b></div>
            <input id="epoch-count" type="range" min="10" max="200" step="10" value={modelConfig.epochs} onChange={(event) => onModelChange({ epochs: Number(event.target.value) })} />
            <div className="range-limits"><span>10</span><span>200</span></div>
          </div>
        </fieldset>
      </div>
      <div className="config-foot"><span><span className="status-dot" /> BINARY CROSS-ENTROPY</span><span>2 → 1</span></div>
    </aside>
  )
}

function InfoTooltip({ text }: { text: string }) {
  return <span className="tooltip-trigger" tabIndex={0} aria-label={text} data-tooltip={text}>i</span>
}

function PanelHeading({ eyebrow, title, right }: { eyebrow?: string; title: string; right?: ReactNode }) {
  return <div className="panel-heading"><div>{eyebrow && <div className="eyebrow">{eyebrow}</div>}<h2>{title}</h2></div>{right}</div>
}

function Panel({ title, eyebrow, suffix, children }: { title: string; eyebrow: string; suffix?: string; children: ReactNode }) {
  return <section className="panel chart-panel"><PanelHeading eyebrow={eyebrow} title={title} right={<span className="chart-suffix">{suffix}</span>} />{children}</section>
}

function MetricChart({
  history, fieldA, fieldB, labelA, labelB, colorA, colorB, yTitle, percentage = false,
}: {
  history: EpochMetrics[]
  fieldA: 'trainLoss' | 'trainAccuracy'
  fieldB: 'validationLoss' | 'validationAccuracy'
  labelA: string
  labelB: string
  colorA: string
  colorB: string
  yTitle: string
  percentage?: boolean
}) {
  const data = useMemo<Data[]>(() => [
    { type: 'scatter', mode: 'lines+markers', name: labelA, x: history.map(({ epoch }) => epoch), y: history.map((metric) => metric[fieldA]), line: { color: colorA, width: 2 }, marker: { size: 4 }, hovertemplate: 'Epoch %{x}<br>%{y:.4f}<extra>Training</extra>' },
    { type: 'scatter', mode: 'lines+markers', name: labelB, x: history.map(({ epoch }) => epoch), y: history.map((metric) => metric[fieldB]), line: { color: colorB, width: 1.8, dash: 'dot' }, marker: { size: 4 }, hovertemplate: 'Epoch %{x}<br>%{y:.4f}<extra>Validation</extra>' },
  ], [colorA, colorB, fieldA, fieldB, history, labelA, labelB])
  const layout = useMemo<Partial<Layout>>(() => ({
    autosize: true,
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(10,14,20,0.55)',
    margin: { l: 45, r: 12, t: 10, b: 37 },
    xaxis: { title: { text: 'Epoch' }, gridcolor: '#26313b', tickfont: { color: '#8695a3', size: 9 }, titlefont: { color: '#9aa8b5', size: 9 }, zeroline: false },
    yaxis: { title: { text: yTitle }, range: percentage ? [0, 1] : undefined, gridcolor: '#26313b', tickfont: { color: '#8695a3', size: 9 }, titlefont: { color: '#9aa8b5', size: 9 }, zeroline: false, tickformat: percentage ? '.0%' : '.2f' },
    legend: { orientation: 'h', x: 0, y: 1.16, font: { color: '#aab6c1', size: 9 } },
    hoverlabel: { bgcolor: '#17212b', bordercolor: '#40505d', font: { color: '#e1e8ed', size: 10 } },
  }), [percentage, yTitle])
  if (!history.length) return <div className="chart-empty"><Activity size={18} /><span>Train a model to populate this chart with measured epoch metrics.</span></div>
  return <ScientificPlot data={data} layout={layout} className="metric-plot" />
}

function InspectorPanel({
  modelConfig, weights, activations, selectedSample, prediction, evaluation, selectedConnection, onConnectionSelect, connectionsVisible, onConnectionsVisibleChange, onSampleSelect, testSamples,
}: {
  modelConfig: ModelConfig
  weights: WeightLayer[]
  activations: number[][]
  selectedSample: Sample | null
  prediction: { probability: number; predicted: number; correct: boolean } | null
  evaluation: Evaluation | null
  selectedConnection: { layer: number; from: number; to: number; value: number } | null
  onConnectionSelect: (connection: { layer: number; from: number; to: number; value: number }) => void
  connectionsVisible: boolean
  onConnectionsVisibleChange: (visible: boolean) => void
  onSampleSelect: (id: number) => void
  testSamples: Sample[]
}) {
  const architecture = [2, ...modelConfig.hiddenLayers, 1]
  return (
    <aside className="panel inspector-panel">
      <PanelHeading eyebrow="MODEL INSPECTOR" title="Network graph" right={<div className="inspector-head-actions"><button className="connection-toggle" onClick={() => onConnectionsVisibleChange(!connectionsVisible)} aria-pressed={connectionsVisible}>{connectionsVisible ? 'Hide' : 'Show'} links</button><span className={`model-badge ${weights.length ? 'trained' : ''}`}>{weights.length ? 'WEIGHTS LIVE' : 'UNTRAINED'}</span></div>} />
      <div className="network-meta">{architecture.map((size, index) => <span key={index}>{size}{index < architecture.length - 1 && <i>→</i>}</span>)}<b>{paramsCountFor(architecture).toLocaleString()} params</b></div>
      <NetworkGraph architecture={architecture} weights={weights} activations={activations} showConnections={connectionsVisible} onConnectionSelect={onConnectionSelect} />
      <div className="weight-legend"><span><i className="positive-weight-line" /> positive</span><span><i className="negative-weight-line" /> negative</span><span>width ∝ |weight|</span></div>
      {selectedConnection && <div className="weight-inspection"><span>W{selectedConnection.layer + 1}[{selectedConnection.from},{selectedConnection.to}]</span><b className={selectedConnection.value >= 0 ? 'positive-weight' : 'negative-weight'}>{selectedConnection.value >= 0 ? '+' : ''}{selectedConnection.value.toFixed(4)}</b></div>}
      <div className="inspector-divider" />
      <div className="inspector-section-title"><span>ACTIVATION INSPECTION</span><span>TEST SAMPLE</span></div>
      <select className="sample-select" aria-label="Select test sample" value={selectedSample?.id ?? ''} onChange={(event) => onSampleSelect(Number(event.target.value))}>
        {testSamples.map((sample) => <option key={sample.id} value={sample.id}>Sample {sample.id} · class {sample.label}</option>)}
      </select>
      {selectedSample ? (
        <>
          <div className="sample-coordinates"><span>x₁ <b>{selectedSample.x.toFixed(3)}</b></span><span>x₂ <b>{selectedSample.y.toFixed(3)}</b></span><span>truth <b>{selectedSample.label}</b></span></div>
          {prediction ? <div className={`prediction-result ${prediction.correct ? 'correct' : 'incorrect'}`}>
            <span>{prediction.correct ? 'Correct prediction' : 'Misclassified sample'}</span>
            <strong>class {prediction.predicted}<small> · P(1) {prediction.probability.toFixed(3)}</small></strong>
          </div> : <div className="inspection-prompt">Train the network to inspect its forward-pass activations.</div>}
          {activations.length > 0 && <div className="activation-bars">{activations.map((values, layer) => (
            <div className="activation-row" key={layer}>
              <span>{layer === 0 ? 'Input' : layer === activations.length - 1 ? 'Output' : `Hidden ${layer}`}</span>
              <div className="activation-track">{values.slice(0, 12).map((value, index) => <i key={index} title={`Neuron ${index}: ${value.toFixed(4)}`} style={{ height: `${Math.max(3, Math.abs(value) * 100)}%`, background: value >= 0 ? '#68cedd' : '#b494e9' }} />)}</div>
              <b>{values.length}</b>
            </div>
          ))}</div>}
        </>
      ) : <div className="inspection-prompt">Generate a dataset to select a sample.</div>}
      {evaluation && <div className="test-summary">
        <div className="inspector-section-title"><span>HELD-OUT TEST METRICS</span><span>n={evaluation.truePositive + evaluation.trueNegative + evaluation.falsePositive + evaluation.falseNegative}</span></div>
        <div className="test-metric-grid"><span>Accuracy <b>{(evaluation.accuracy * 100).toFixed(1)}%</b></span><span>Precision <b>{evaluation.precision.toFixed(3)}</b></span><span>Recall <b>{evaluation.recall.toFixed(3)}</b></span><span>F₁ <b>{evaluation.f1.toFixed(3)}</b></span></div>
      </div>}
    </aside>
  )
}

function paramsCountFor(architecture: number[]): number {
  return architecture.slice(0, -1).reduce((sum, input, index) => sum + input * architecture[index + 1] + architecture[index + 1], 0)
}

function visibleIndices(count: number, limit = 8): number[] {
  if (count <= limit) return Array.from({ length: count }, (_, index) => index)
  return Array.from({ length: limit }, (_, index) => Math.round(index * (count - 1) / (limit - 1)))
}

function NetworkGraph({
  architecture, weights, activations, showConnections, onConnectionSelect,
}: {
  architecture: number[]
  weights: WeightLayer[]
  activations: number[][]
  showConnections: boolean
  onConnectionSelect: (connection: { layer: number; from: number; to: number; value: number }) => void
}) {
  const width = 270
  const height = 190
  const xFor = (layer: number) => 20 + layer * (width - 40) / Math.max(architecture.length - 1, 1)
  const nodesFor = (layer: number) => visibleIndices(architecture[layer])
  const yFor = (index: number, shown: number) => shown <= 1 ? height / 2 : 18 + index * (height - 36) / (shown - 1)
  const maxWeight = Math.max(0.01, ...weights.flatMap((layer) => layer.weights.flat().map(Math.abs)))
  return (
    <svg className="inspector-network-svg" viewBox={`0 0 ${width} ${height}`} role="img" aria-label={`Neural network ${architecture.join(' to ')}`}>
      {showConnections && architecture.slice(0, -1).flatMap((_, layerIndex) => {
        const source = nodesFor(layerIndex)
        const target = nodesFor(layerIndex + 1)
        return source.flatMap((from, visibleFrom) => target.map((to, visibleTo) => {
          const weight = weights[layerIndex]?.weights[from]?.[to] ?? 0
          return <line
            key={`${layerIndex}-${from}-${to}`}
            x1={xFor(layerIndex) + 8}
            y1={yFor(visibleFrom, source.length)}
            x2={xFor(layerIndex + 1) - 8}
            y2={yFor(visibleTo, target.length)}
            stroke={weight >= 0 ? '#62c7d8' : '#a185dd'}
            strokeOpacity={weights.length ? Math.max(0.16, Math.abs(weight) / maxWeight * 0.78) : 0.16}
            strokeWidth={weights.length ? 0.55 + Math.abs(weight) / maxWeight * 1.9 : 0.7}
            onClick={weights.length ? () => onConnectionSelect({ layer: layerIndex, from, to, value: weight }) : undefined}
            className={`network-connection ${weights.length ? 'initialized' : ''}`}
          ><title>{weights.length ? `Layer ${layerIndex + 1}: neuron ${from} → ${to} · weight ${weight.toFixed(5)}` : `Layer ${layerIndex + 1}: uninitialized connection`}</title></line>
        }))
      })}
      {architecture.map((size, layerIndex) => {
        const indices = nodesFor(layerIndex)
        return <g key={layerIndex}>
          {indices.map((neuron, visibleIndex) => {
            const activation = activations[layerIndex]?.[neuron]
            const normalized = activation == null ? 0 : Math.min(1, Math.abs(activation))
            return <g key={neuron} className="network-neuron">
              <circle cx={xFor(layerIndex)} cy={yFor(visibleIndex, indices.length)} r="5.2" fill={activation == null ? '#465a68' : activation >= 0 ? `rgba(102,217,232,${0.35 + normalized * 0.65})` : `rgba(161,133,221,${0.35 + normalized * 0.65})`} stroke="#10151c" strokeWidth="1.5" />
              <title>{`Layer ${layerIndex} · neuron ${neuron}${activation == null ? '' : ` · activation ${activation.toFixed(5)}`}`}</title>
            </g>
          })}
          <text x={xFor(layerIndex)} y="181" textAnchor="middle" className="network-layer-label">{layerIndex === 0 ? 'INPUT' : layerIndex === architecture.length - 1 ? 'OUTPUT' : `HIDDEN ${layerIndex}`}</text>
          <text x={xFor(layerIndex)} y="169" textAnchor="middle" className="network-layer-count">{size > 8 ? `${indices.length} / ${size}` : String(size)}</text>
        </g>
      })}
    </svg>
  )
}

function ConfusionPanel({ evaluation }: { evaluation: Evaluation | null }) {
  return <section className="panel confusion-panel">
    <PanelHeading eyebrow="GENERALIZATION · TEST SET ONLY" title="Confusion matrix" right={<span className="test-set-label">{evaluation ? 'held-out samples' : 'awaiting model'}</span>} />
    {evaluation ? <div className="confusion-content">
      <div className="confusion-matrix">
        <span className="matrix-axis">PREDICTED</span><span className="matrix-col">0</span><span className="matrix-col">1</span>
        <span className="matrix-row">0</span><b className="tn-cell">{evaluation.trueNegative}<small>TN</small></b><b className="fp-cell">{evaluation.falsePositive}<small>FP</small></b>
        <span className="matrix-row">1</span><b className="fn-cell">{evaluation.falseNegative}<small>FN</small></b><b className="tp-cell">{evaluation.truePositive}<small>TP</small></b>
      </div>
      <div className="classification-metrics">
        <span>Accuracy <b>{(evaluation.accuracy * 100).toFixed(1)}%</b></span>
        <span>Precision <b>{evaluation.precision.toFixed(3)}</b></span>
        <span>Recall <b>{evaluation.recall.toFixed(3)}</b></span>
        <span>F₁ score <b>{evaluation.f1.toFixed(3)}</b></span>
        <span>Test N <b>{evaluation.truePositive + evaluation.trueNegative + evaluation.falsePositive + evaluation.falseNegative}</b></span>
      </div>
    </div> : <div className="chart-empty compact"><Activity size={17} /><span>Train a model to evaluate predictions on samples excluded from optimization.</span></div>}
  </section>
}

function generalizationObservation(history: EpochMetrics[], evaluation: Evaluation | null): string {
  if (!history.length || !evaluation) return 'Train a model to evaluate generalization on held-out samples.'
  const last = history[history.length - 1]
  const gap = last.trainAccuracy - last.validationAccuracy
  const lossGap = last.validationLoss - last.trainLoss
  if (gap > 0.15 && lossGap > 0.12) return `Training exceeds validation accuracy by ${(gap * 100).toFixed(1)} points, with validation loss ${lossGap.toFixed(3)} higher. This is a generalization gap to investigate, not proof of overfitting.`
  if (last.trainLoss > history[0].trainLoss * 0.9) return 'Training loss has changed little from its initial value; inspect the learning rate, activation, and architecture before drawing conclusions.'
  return `Held-out accuracy is ${(evaluation.accuracy * 100).toFixed(1)}%; train/validation accuracy differs by ${Math.abs(gap * 100).toFixed(1)} points. Assess this alongside the dataset size and repeated seeds.`
}

function DatasetPage({
  config, dataset, counts, onChange, plotData, layout, onPointSelect,
}: {
  config: DatasetConfig
  dataset: GeneratedDataset
  counts: { train: number; validation: number; test: number; zero: number; one: number }
  onChange: (update: Partial<DatasetConfig>) => void
  plotData: Data[]
  layout: Partial<Layout>
  onPointSelect: (point: { x: number; y: number }) => void
}) {
  return <div className="secondary-page">
    <div className="page-title-row"><div><div className="page-kicker"><span className="kicker-line" /> DATA GENERATION</div><h1>Dataset explorer</h1><p className="page-subtitle">Deterministic synthetic datasets with explicit train and held-out partitions.</p></div></div>
    <div className="dataset-page-grid">
      <section className="panel dataset-controls">
        <PanelHeading eyebrow="SYNTHETIC DATA" title={DATASET_LABELS[config.kind]} />
        <label htmlFor="dataset-page-kind">Generator</label>
        <select id="dataset-page-kind" value={config.kind} onChange={(event) => onChange({ kind: event.target.value as DatasetKind })}>{Object.entries(DATASET_LABELS).map(([key, label]) => <option key={key} value={key}>{label}</option>)}</select>
        <div className="config-control-row"><label htmlFor="dataset-page-samples">Samples</label><b>{config.samples}</b></div>
        <input id="dataset-page-samples" type="range" min="100" max="2000" step="100" value={config.samples} onChange={(event) => onChange({ samples: Number(event.target.value) })} />
        <div className="config-control-row"><label htmlFor="dataset-page-noise">Noise</label><b>{config.noise.toFixed(2)}</b></div>
        <input id="dataset-page-noise" type="range" min="0" max="0.8" step="0.01" value={config.noise} onChange={(event) => onChange({ noise: Number(event.target.value) })} />
        <div className="dataset-stat-list"><span>Train / validation / test <b>{counts.train} / {counts.validation} / {counts.test}</b></span><span>Class 0 <b>{counts.zero}</b></span><span>Class 1 <b>{counts.one}</b></span><span>Seed <b>{config.seed}</b></span></div>
      </section>
      <section className="panel dataset-plot-panel">
        <PanelHeading eyebrow="FEATURE DISTRIBUTION" title="2D feature space" right={<span className="test-set-label">click a sample to inspect</span>} />
        <ScientificPlot data={plotData.filter((trace) => trace.type !== 'heatmap' && trace.type !== 'contour')} layout={layout} onPointSelect={onPointSelect} className="dataset-plot" />
        <div className="range-summary"><span>x₁ range <b>[{formatNumber(dataset.bounds.x[0], 2)}, {formatNumber(dataset.bounds.x[1], 2)}]</b></span><span>x₂ range <b>[{formatNumber(dataset.bounds.y[0], 2)}, {formatNumber(dataset.bounds.y[1], 2)}]</b></span></div>
      </section>
      <FeatureHistograms dataset={dataset} />
    </div>
  </div>
}

function FeatureHistograms({ dataset }: { dataset: GeneratedDataset }) {
  const binCount = 16
  const features = [
    { key: 'x' as const, label: 'Feature x₁', bounds: dataset.bounds.x },
    { key: 'y' as const, label: 'Feature x₂', bounds: dataset.bounds.y },
  ]
  return <section className="panel feature-histograms">
    <PanelHeading eyebrow="MARGINAL DISTRIBUTIONS" title="Feature histograms" right={<div className="histogram-legend"><span><i className="class-zero" /> class 0</span><span><i className="class-one" /> class 1</span></div>} />
    <div className="histogram-grid">
      {features.map(({ key, label, bounds }) => {
        const counts = Array.from({ length: binCount }, () => [0, 0])
        for (const sample of dataset.samples) {
          const position = (sample[key] - bounds[0]) / (bounds[1] - bounds[0])
          const bin = Math.max(0, Math.min(binCount - 1, Math.floor(position * binCount)))
          counts[bin][sample.label] += 1
        }
        const maxCount = Math.max(1, ...counts.flat())
        const width = 560 / binCount
        return <div className="histogram" key={key}>
          <div className="histogram-title">{label}<span>{formatNumber(bounds[0], 2)} — {formatNumber(bounds[1], 2)}</span></div>
          <svg viewBox="0 0 580 104" role="img" aria-label={`${label} class frequency histogram`}>
            <line x1="10" x2="570" y1="82" y2="82" className="histogram-axis" />
            {counts.map((bin, index) => {
              const x = 10 + index * width
              return bin.map((count, labelIndex) => {
                const height = count / maxCount * 68
                return <rect key={`${index}-${labelIndex}`} x={x + 3 + labelIndex * 12} y={82 - height} width="10" height={height} rx="1" className={labelIndex === 0 ? 'histogram-bar-zero' : 'histogram-bar-one'}>
                  <title>{`${label} bin ${index + 1}, class ${labelIndex}: ${count} samples`}</title>
                </rect>
              })
            })}
            <text x="10" y="98" className="histogram-tick">{formatNumber(bounds[0], 2)}</text>
            <text x="570" y="98" textAnchor="end" className="histogram-tick">{formatNumber(bounds[1], 2)}</text>
          </svg>
        </div>
      })}
    </div>
  </section>
}

function ExperimentsPage({
  experiments, compareIds, onCompareToggle, onLoad, onDelete,
}: {
  experiments: SavedExperiment[]
  compareIds: string[]
  onCompareToggle: (id: string) => void
  onLoad: (experiment: SavedExperiment) => void
  onDelete: (id: string) => void
}) {
  const selected = experiments.filter((experiment) => compareIds.includes(experiment.id))
  return <div className="secondary-page">
    <div className="page-title-row"><div><div className="page-kicker"><span className="kicker-line" /> LOCAL SNAPSHOTS</div><h1>Experiment archive</h1><p className="page-subtitle">Saved configurations and measured metrics stay on this device.</p></div><span className="archive-count">{experiments.length} snapshots</span></div>
    {experiments.length === 0 ? <div className="panel empty-archive"><Save size={21} /><strong>No saved experiments yet</strong><span>Train a model in the Playground, then save a snapshot to compare it here.</span></div> : <>
      <div className="experiment-list">{experiments.map((experiment) => {
        const final = experiment.history[experiment.history.length - 1]
        return <article className="experiment-card" key={experiment.id}>
          <label className="compare-check"><input type="checkbox" checked={compareIds.includes(experiment.id)} onChange={() => onCompareToggle(experiment.id)} aria-label={`Select ${experiment.name} to compare`} /></label>
          <div className="experiment-card-main"><div className="experiment-card-title">{experiment.name}</div><div className="experiment-card-meta">{DATASET_LABELS[experiment.dataset.kind]} · {experiment.model.hiddenLayers.join('–')} hidden · {experiment.model.optimizer.toUpperCase()} · {new Date(experiment.createdAt).toLocaleString()}</div>
            <div className="snapshot-metrics"><span>epochs <b>{final?.epoch ?? 0}</b></span><span>train loss <b>{formatNumber(final?.trainLoss, 4)}</b></span><span>validation loss <b>{formatNumber(final?.validationLoss, 4)}</b></span><span>validation acc <b>{final ? `${(final.validationAccuracy * 100).toFixed(1)}%` : '—'}</b></span><span>test acc <b>{experiment.evaluation ? `${(experiment.evaluation.accuracy * 100).toFixed(1)}%` : '—'}</b></span></div>
          </div>
          <button className="button button-secondary" onClick={() => onLoad(experiment)}><ArrowDownToLine size={13} /> Load config</button>
          <button className="icon-button delete-snapshot" aria-label={`Delete ${experiment.name}`} onClick={() => onDelete(experiment.id)}><Trash2 size={15} /></button>
        </article>
      })}</div>
      {selected.length > 1 && <section className="panel compare-snapshots"><PanelHeading eyebrow="SIDE-BY-SIDE" title={`Comparing ${selected.length} snapshots`} /><div className="comparison-table">
        <div className="comparison-table-row comparison-table-head"><span>Metric</span>{selected.map((item) => <strong key={item.id}>{item.name}</strong>)}</div>
        {[
          ['Dataset', (item: SavedExperiment) => DATASET_LABELS[item.dataset.kind]],
          ['Architecture', (item: SavedExperiment) => `2 → ${item.model.hiddenLayers.join(' → ')} → 1`],
          ['Optimizer', (item: SavedExperiment) => `${item.model.optimizer.toUpperCase()} · ${item.model.learningRate}`],
          ['Final train loss', (item: SavedExperiment) => formatNumber(item.history[item.history.length - 1]?.trainLoss, 4)],
          ['Final validation accuracy', (item: SavedExperiment) => item.history.length ? `${(item.history[item.history.length - 1].validationAccuracy * 100).toFixed(1)}%` : '—'],
          ['Test F₁', (item: SavedExperiment) => item.evaluation?.f1.toFixed(3) ?? '—'],
        ].map(([label, getter]) => <div className="comparison-table-row" key={label as string}><span>{label as string}</span>{selected.map((item) => <span key={item.id}>{(getter as (snapshot: SavedExperiment) => string)(item)}</span>)}</div>)}
      </div></section>}
    </>}
  </div>
}

function LearningGuide() {
  const concepts = [
    ['Network and neurons', 'A feed-forward network composes affine transformations with nonlinear functions. Each neuron receives weighted inputs, adds a bias, and passes the result through an activation.', 'z = W·x + b  →  a = φ(z)'],
    ['Weights and biases', 'Weights determine how strongly input signals influence a neuron. Biases shift its threshold. NeuroViz visualizes the trained dense-layer kernel values; line width shows relative magnitude.', 'W ∈ ℝⁿˣᵐ,  b ∈ ℝᵐ'],
    ['Forward propagation', 'Features move from the two input nodes through each hidden layer to a sigmoid output. That output is the model-estimated probability for class 1.', 'p(y=1|x) = σ(zₖ)'],
    ['Activations', 'ReLU clips negative values, sigmoid maps to (0,1), tanh maps to (−1,1), and Leaky ReLU retains a small negative slope. Nonlinear activations let the model learn curved boundaries.', 'ReLU(z) = max(0,z)'],
    ['Binary cross-entropy', 'Training minimizes the average negative log-likelihood of the observed binary labels. Lower loss means predictions assign more probability to the correct labels.', 'L = −[y log p + (1−y) log(1−p)]'],
    ['Gradient descent and SGD', 'Gradient descent adjusts weights opposite the loss gradient. Stochastic gradient descent estimates that gradient from mini-batches; its updates can be noisy but inexpensive.', 'θₜ₊₁ = θₜ − η∇θL'],
    ['Adam and learning rate', 'Adam scales updates using moving averages of gradients and squared gradients. The learning rate η controls step size: too small can slow progress; too large can make optimization unstable.', 'mₜ = β₁mₜ₋₁ + (1−β₁)gₜ'],
    ['Epochs and batches', 'One epoch is a complete pass over training samples. A mini-batch is the subset used for one parameter update. The test partition is held out from these updates.', 'updates / epoch ≈ ⌈Ntrain / batch⌉'],
    ['Generalization and overfitting', 'Generalization is performance on unseen samples. A persistent train–validation gap can be a warning sign, but it is not proof by itself; consider sample size, noise, and repeated seeds.', 'Δaccuracy = accuracytrain − accuracyvalidation'],
    ['Decision boundaries', 'The boundary is the model’s p=0.5 contour in feature space. The uncertainty map highlights predictions near 0.5; uncertainty here refers to model decisiveness, not calibrated statistical confidence.', 'boundary: f(x₁,x₂) = 0.5'],
  ]
  return <div className="secondary-page">
    <div className="page-title-row"><div><div className="page-kicker"><span className="kicker-line" /> SCIENTIFIC NOTES</div><h1>Neural networks, explained</h1><p className="page-subtitle">A compact guide to the operations used by this playground.</p></div></div>
    <div className="guide-grid">{concepts.map(([title, description, equation], index) => <motion.article className="panel guide-card" key={title} initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: index * 0.025 }}>
      <div className="guide-index">{String(index + 1).padStart(2, '0')}</div><div><h2>{title}</h2><p>{description}</p><code>{equation}</code></div>
    </motion.article>)}</div>
  </div>
}

function SettingsPage({
  sidebarCollapsed, onCollapsedChange, onReset, memory,
}: {
  sidebarCollapsed: boolean
  onCollapsedChange: (collapsed: boolean) => void
  onReset: () => void
  memory: { numTensors: number; numBytes: number }
}) {
  return <div className="secondary-page">
    <div className="page-title-row"><div><div className="page-kicker"><span className="kicker-line" /> PREFERENCES</div><h1>Laboratory settings</h1><p className="page-subtitle">Local interface and runtime information.</p></div></div>
    <section className="panel settings-panel"><PanelHeading eyebrow="INTERFACE" title="Workspace preferences" />
      <label className="settings-toggle"><span><strong>Compact sidebar</strong><small>Use an icon-only navigation rail on wide screens.</small></span><input type="checkbox" checked={sidebarCollapsed} onChange={(event) => onCollapsedChange(event.target.checked)} /></label>
      <div className="settings-row"><span><strong>Persistence</strong><small>Dataset and model settings, and experiment snapshots, are stored in this browser.</small></span><b>LOCAL STORAGE</b></div>
      <div className="settings-row"><span><strong>TensorFlow.js memory</strong><small>Live tensor count from the current browser runtime.</small></span><b>{memory.numTensors} tensors · {(memory.numBytes / 1024 / 1024).toFixed(2)} MiB</b></div>
      <div className="settings-danger"><div><strong>Restore defaults</strong><small>Regenerate the starter XOR data and reset model settings.</small></div><button className="button button-danger" onClick={onReset}><RefreshCw size={13} /> Reset defaults</button></div>
    </section>
  </div>
}

export default App
