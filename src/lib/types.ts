export type DatasetKind = 'blobs' | 'xor' | 'circles' | 'moons' | 'spiral' | 'linear'
export type Activation = 'relu' | 'sigmoid' | 'tanh' | 'leakyRelu'
export type OptimizerName = 'adam' | 'sgd'
export type PlotMode = 'dataset' | 'boundary' | 'probability' | 'uncertainty' | 'test'
export type Split = 'train' | 'validation' | 'test'

export interface DatasetConfig {
  kind: DatasetKind
  samples: number
  noise: number
  seed: number
  trainSplit: number
}

export interface ModelConfig {
  hiddenLayers: number[]
  activation: Activation
  optimizer: OptimizerName
  learningRate: number
  batchSize: number
  epochs: number
}

export interface Sample {
  id: number
  x: number
  y: number
  label: 0 | 1
  split: Split
}

export interface GeneratedDataset {
  samples: Sample[]
  train: Sample[]
  validation: Sample[]
  test: Sample[]
  bounds: { x: [number, number]; y: [number, number] }
}

export interface EpochMetrics {
  epoch: number
  trainLoss: number
  validationLoss: number
  trainAccuracy: number
  validationAccuracy: number
  durationMs: number
  elapsedMs: number
}

export interface Evaluation {
  truePositive: number
  trueNegative: number
  falsePositive: number
  falseNegative: number
  accuracy: number
  precision: number
  recall: number
  f1: number
}

export interface SavedExperiment {
  id: string
  name: string
  createdAt: string
  dataset: DatasetConfig
  model: ModelConfig
  history: EpochMetrics[]
  evaluation: Evaluation | null
}

export const DEFAULT_DATASET: DatasetConfig = {
  kind: 'xor',
  samples: 600,
  noise: 0.12,
  seed: 42,
  trainSplit: 0.8,
}

export const DEFAULT_MODEL: ModelConfig = {
  hiddenLayers: [8, 8],
  activation: 'tanh',
  optimizer: 'adam',
  learningRate: 0.01,
  batchSize: 32,
  epochs: 80,
}

export const DATASET_LABELS: Record<DatasetKind, string> = {
  blobs: 'Gaussian blobs',
  xor: 'XOR',
  circles: 'Concentric circles',
  moons: 'Interleaving moons',
  spiral: 'Spiral',
  linear: 'Linear boundary',
}
