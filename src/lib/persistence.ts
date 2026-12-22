import { DATASET_LABELS, DEFAULT_DATASET, DEFAULT_MODEL } from './types'
import type { Activation, DatasetConfig, DatasetKind, ModelConfig, OptimizerName, SavedExperiment } from './types'

const SETTINGS_KEY = 'neuroviz-settings-v1'
const EXPERIMENTS_KEY = 'neuroviz-experiments-v1'

interface PersistedSettings {
  dataset: DatasetConfig
  model: ModelConfig
  sidebarCollapsed: boolean
}

function readJSON<T>(key: string, fallback: T): T {
  try {
    const serialized = localStorage.getItem(key)
    return serialized ? JSON.parse(serialized) as T : fallback
  } catch {
    return fallback
  }
}

function record(value: unknown): Record<string, unknown> {
  return typeof value === 'object' && value !== null ? value as Record<string, unknown> : {}
}

function boundedNumber(value: unknown, fallback: number, min: number, max: number): number {
  return typeof value === 'number' && Number.isFinite(value)
    ? Math.max(min, Math.min(max, value))
    : fallback
}

function parseDataset(value: unknown): DatasetConfig {
  const saved = record(value)
  const kind = typeof saved.kind === 'string' && saved.kind in DATASET_LABELS
    ? saved.kind as DatasetKind
    : DEFAULT_DATASET.kind
  const split = boundedNumber(saved.trainSplit, DEFAULT_DATASET.trainSplit, 0.6, 0.9)
  return {
    kind,
    samples: Math.round(boundedNumber(saved.samples, DEFAULT_DATASET.samples, 100, 2000) / 100) * 100,
    noise: boundedNumber(saved.noise, DEFAULT_DATASET.noise, 0, 0.8),
    seed: Math.trunc(boundedNumber(saved.seed, DEFAULT_DATASET.seed, 0, 2147483647)),
    trainSplit: Math.round(split * 20) / 20,
  }
}

function parseModel(value: unknown): ModelConfig {
  const saved = record(value)
  const layers = Array.isArray(saved.hiddenLayers)
    ? saved.hiddenLayers.slice(0, 4).map((units) => Math.round(boundedNumber(units, 8, 1, 64)))
    : []
  const activation: Activation = ['relu', 'sigmoid', 'tanh', 'leakyRelu'].includes(String(saved.activation))
    ? saved.activation as Activation
    : DEFAULT_MODEL.activation
  const optimizer: OptimizerName = saved.optimizer === 'sgd' || saved.optimizer === 'adam'
    ? saved.optimizer
    : DEFAULT_MODEL.optimizer
  const learningRate = [0.0001, 0.001, 0.01, 0.1].includes(Number(saved.learningRate))
    ? Number(saved.learningRate)
    : DEFAULT_MODEL.learningRate
  const batchSize = [16, 32, 64, 128].includes(Number(saved.batchSize))
    ? Number(saved.batchSize)
    : DEFAULT_MODEL.batchSize
  return {
    hiddenLayers: layers.length ? layers : [...DEFAULT_MODEL.hiddenLayers],
    activation,
    optimizer,
    learningRate,
    batchSize,
    epochs: Math.round(boundedNumber(saved.epochs, DEFAULT_MODEL.epochs, 10, 200) / 10) * 10,
  }
}

export function loadSettings(): PersistedSettings {
  const persisted = readJSON<Partial<PersistedSettings>>(SETTINGS_KEY, {})
  return {
    dataset: parseDataset(persisted.dataset),
    model: parseModel(persisted.model),
    sidebarCollapsed: typeof persisted.sidebarCollapsed === 'boolean' ? persisted.sidebarCollapsed : false,
  }
}

export function saveSettings(settings: PersistedSettings): void {
  try {
    localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings))
  } catch (error) {
    console.error('Unable to persist NeuroViz settings.', error)
  }
}

export function loadExperiments(): SavedExperiment[] {
  const saved = readJSON<unknown>(EXPERIMENTS_KEY, [])
  if (!Array.isArray(saved)) return []
  return saved.flatMap((item): SavedExperiment[] => {
    const snapshot = record(item)
    if (typeof snapshot.id !== 'string' || typeof snapshot.name !== 'string' || !Array.isArray(snapshot.history)) return []
    const history = snapshot.history.filter((metric): metric is SavedExperiment['history'][number] => {
      const entry = record(metric)
      return ['epoch', 'trainLoss', 'validationLoss', 'trainAccuracy', 'validationAccuracy', 'durationMs', 'elapsedMs']
        .every((field) => typeof entry[field] === 'number' && Number.isFinite(entry[field]))
    })
    const score = record(snapshot.evaluation)
    const hasEvaluation = ['truePositive', 'trueNegative', 'falsePositive', 'falseNegative', 'accuracy', 'precision', 'recall', 'f1']
      .every((field) => typeof score[field] === 'number' && Number.isFinite(score[field]))
    const evaluation = hasEvaluation ? {
      truePositive: score.truePositive as number,
      trueNegative: score.trueNegative as number,
      falsePositive: score.falsePositive as number,
      falseNegative: score.falseNegative as number,
      accuracy: score.accuracy as number,
      precision: score.precision as number,
      recall: score.recall as number,
      f1: score.f1 as number,
    } : null
    return [{
      id: snapshot.id,
      name: snapshot.name,
      createdAt: typeof snapshot.createdAt === 'string' ? snapshot.createdAt : new Date(0).toISOString(),
      dataset: parseDataset(snapshot.dataset),
      model: parseModel(snapshot.model),
      history,
      evaluation,
    }]
  })
}

export function saveExperiments(experiments: SavedExperiment[]): void {
  try {
    localStorage.setItem(EXPERIMENTS_KEY, JSON.stringify(experiments))
  } catch (error) {
    console.error('Unable to persist NeuroViz experiments.', error)
  }
}
