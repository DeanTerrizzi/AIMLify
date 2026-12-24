/**
 * A toy CLIP for the image–text lab. Every "image" shows one shape in one colour, and its caption names both.
 * Two linear encoders map images and captions to unit vectors in a shared space, and are trained to match each
 * image to its own caption: with CLIP's softmax loss, or with SigLIP's sigmoid loss.
 */
import { Random } from '../random';

export const COLOURS = ['red', 'blue', 'green', 'yellow'] as const;
export const SHAPES = ['circle', 'square', 'triangle', 'star'] as const;
export const CONCEPT_COUNT = COLOURS.length * SHAPES.length;

/** Concepts are numbered colour by colour: 0 is a red circle, 1 a red square, 4 a blue circle. */
export const colourOf = (concept: number) => Math.floor(concept / SHAPES.length);
export const shapeOf = (concept: number) => concept % SHAPES.length;
export const captionOf = (concept: number) => `${COLOURS[colourOf(concept)]} ${SHAPES[shapeOf(concept)]}`;

/** Combinations that never appear in training. Every colour and every shape is still seen with three others. */
export const HELD_OUT: readonly number[] = [3, 5, 8, 14];
export const TRAINED: readonly number[] = Array.from({ length: CONCEPT_COUNT }, (_, i) => i).filter((i) => !HELD_OUT.includes(i));

/** Numbers that describe an image: its colour and shape mixed with irrelevant details, plus noise. */
export const IMAGE_DIM = 20;
/** Details that vary between images but that captions never mention: size, tilt, position and background. */
const NUISANCES = 4;
const EMBED_DIM = 8;
const WORDS = COLOURS.length + SHAPES.length;

export type ClipLoss = 'softmax' | 'sigmoid';

export interface Picture {
  concept: number;
  /** What the image encoder sees. */
  features: number[];
  /** The irrelevant details, for drawing the picture. */
  details: number[];
}

/** The fixed "camera": how colour, shape and details turn into the features an image encoder receives. */
export interface World {
  mix: number[][];
  noise: number;
}

export function makeWorld(r: Random, noise = 0.35): World {
  return { mix: Array.from({ length: WORDS + NUISANCES }, () => Array.from({ length: IMAGE_DIM }, () => r.normal(0, 1 / Math.sqrt(IMAGE_DIM)))), noise };
}

export function takePicture(world: World, concept: number, r: Random): Picture {
  const details = Array.from({ length: NUISANCES }, () => r.normal());
  const colour = world.mix[colourOf(concept)];
  const shape = world.mix[COLOURS.length + shapeOf(concept)];
  const features = colour.map((c, j) => {
    let x = c + shape[j] + r.normal(0, world.noise / Math.sqrt(IMAGE_DIM));
    for (let k = 0; k < NUISANCES; k++) x += details[k] * world.mix[WORDS + k][j];
    return x;
  });
  return { concept, features, details };
}

export interface ClipModel {
  /** Image encoder, EMBED_DIM × IMAGE_DIM, and one embedding per word. */
  image: Float64Array;
  text: Float64Array;
  /** Log of the scale (1 / temperature), and the sigmoid loss's bias. */
  logScale: number;
  bias: number;
  adam: { t: number; m: Float64Array; v: Float64Array };
}

const IMAGE_SIZE = EMBED_DIM * IMAGE_DIM;
const TEXT_SIZE = EMBED_DIM * WORDS;
const PARAMS = IMAGE_SIZE + TEXT_SIZE + 2;

export function makeClip(r: Random, scale = 1 / 0.07, bias = 0): ClipModel {
  return {
    image: Float64Array.from({ length: IMAGE_SIZE }, () => r.normal(0, 0.5)),
    text: Float64Array.from({ length: TEXT_SIZE }, () => r.normal(0, 0.5)),
    logScale: Math.log(scale),
    bias,
    adam: { t: 0, m: new Float64Array(PARAMS), v: new Float64Array(PARAMS) },
  };
}

function unit(v: number[]): { z: number[]; norm: number } {
  const norm = Math.hypot(...v) || 1e-12;
  return { z: v.map((x) => x / norm), norm };
}

function projectImage(m: ClipModel, x: readonly number[]): number[] {
  return Array.from({ length: EMBED_DIM }, (_, e) => {
    let s = 0;
    for (let j = 0; j < IMAGE_DIM; j++) s += m.image[e * IMAGE_DIM + j] * x[j];
    return s;
  });
}

function projectText(m: ClipModel, concept: number): number[] {
  return Array.from({ length: EMBED_DIM }, (_, e) => m.text[e * WORDS + colourOf(concept)] + m.text[e * WORDS + COLOURS.length + shapeOf(concept)]);
}

export const embedImage = (m: ClipModel, x: readonly number[]) => unit(projectImage(m, x)).z;
export const embedCaption = (m: ClipModel, concept: number) => unit(projectText(m, concept)).z;

const dot = (a: readonly number[], b: readonly number[]) => a.reduce((s, x, i) => s + x * b[i], 0);

/** Cosine similarity of every image (rows) with every caption (columns). */
export function similarities(m: ClipModel, images: readonly Picture[], captions: readonly number[]): number[][] {
  const texts = captions.map((c) => embedCaption(m, c));
  return images.map((p) => {
    const z = embedImage(m, p.features);
    return texts.map((t) => dot(z, t));
  });
}

export function softmax(logits: readonly number[]): number[] {
  const max = Math.max(...logits);
  const ex = logits.map((l) => Math.exp(l - max));
  const sum = ex.reduce((s, e) => s + e, 0);
  return ex.map((e) => e / sum);
}
export const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));
/** log(1 + e^x) without overflow. */
const softplus = (x: number) => Math.max(x, 0) + Math.log1p(Math.exp(-Math.abs(x)));

/** The loss of an N × N similarity matrix whose matching pairs are on the diagonal, and its gradients. */
export function matchingLoss(sim: readonly (readonly number[])[], loss: ClipLoss, scale: number, bias = 0): { loss: number; dSim: number[][]; dLogScale: number; dBias: number } {
  const n = sim.length;
  const dLogit = sim.map((row) => row.map(() => 0));
  let total = 0;
  if (loss === 'softmax') {
    for (let i = 0; i < n; i++) {
      const row = softmax(sim[i].map((s) => scale * s));
      const col = softmax(sim.map((r) => scale * r[i]));
      total -= (Math.log(Math.max(row[i], 1e-300)) + Math.log(Math.max(col[i], 1e-300))) / (2 * n);
      for (let k = 0; k < n; k++) {
        dLogit[i][k] += (row[k] - (k === i ? 1 : 0)) / (2 * n);
        dLogit[k][i] += (col[k] - (k === i ? 1 : 0)) / (2 * n);
      }
    }
  } else {
    for (let i = 0; i < n; i++)
      for (let j = 0; j < n; j++) {
        const y = i === j ? 1 : -1;
        const x = y * (scale * sim[i][j] + bias);
        total += softplus(-x) / n;
        dLogit[i][j] = (-y * sigmoid(-x)) / n;
      }
  }
  let dLogScale = 0;
  let dBias = 0;
  const dSim = dLogit.map((row, i) =>
    row.map((g, j) => {
      dLogScale += g * scale * sim[i][j];
      dBias += g;
      return g * scale;
    }),
  );
  return { loss: total, dSim, dLogScale, dBias };
}

export interface ClipConfig {
  loss: ClipLoss;
  batch: number;
  /** Share of images that come with some other picture's caption. */
  mismatched: number;
  /** Whether training also sets the scale. */
  learnScale: boolean;
  lr: number;
}

/** CLIP's cap on the learned scale. */
export const MAX_SCALE = 100;

/** One Adam step on a fresh batch of distinct combinations. Returns the batch's loss. */
export function clipStep(m: ClipModel, world: World, cfg: ClipConfig, r: Random): number {
  const concepts = r.shuffle(TRAINED).slice(0, cfg.batch);
  const images = concepts.map((c) => takePicture(world, r.next() < cfg.mismatched ? r.choice(TRAINED.filter((o) => o !== c)) : c, r));
  const n = concepts.length;
  const im = images.map((p) => unit(projectImage(m, p.features)));
  const tx = concepts.map((c) => unit(projectText(m, c)));
  const sim = im.map((a) => tx.map((b) => dot(a.z, b.z)));
  const { loss, dSim, dLogScale, dBias } = matchingLoss(sim, cfg.loss, Math.exp(m.logScale), m.bias);
  const g = new Float64Array(PARAMS);
  /** Back through a normalisation: drop the part along z, then divide by the length. */
  const back = (dz: number[], z: number[], norm: number) => {
    const along = dot(dz, z);
    return dz.map((d, e) => (d - along * z[e]) / norm);
  };
  for (let i = 0; i < n; i++) {
    const dImage = im[i].z.map((_, e) => dSim[i].reduce((s, d, j) => s + d * tx[j].z[e], 0));
    back(dImage, im[i].z, im[i].norm).forEach((d, e) => {
      for (let j = 0; j < IMAGE_DIM; j++) g[e * IMAGE_DIM + j] += d * images[i].features[j];
    });
    const dText = tx[i].z.map((_, e) => dSim.reduce((s, row, j) => s + row[i] * im[j].z[e], 0));
    back(dText, tx[i].z, tx[i].norm).forEach((d, e) => {
      g[IMAGE_SIZE + e * WORDS + colourOf(concepts[i])] += d;
      g[IMAGE_SIZE + e * WORDS + COLOURS.length + shapeOf(concepts[i])] += d;
    });
  }
  if (cfg.learnScale) g[PARAMS - 2] = dLogScale;
  if (cfg.loss === 'sigmoid') g[PARAMS - 1] = dBias;
  const a = m.adam;
  a.t += 1;
  const step = (i: number, extra = 1) => {
    a.m[i] = 0.9 * a.m[i] + 0.1 * g[i];
    a.v[i] = 0.999 * a.v[i] + 0.001 * g[i] * g[i];
    return (extra * cfg.lr * (a.m[i] / (1 - 0.9 ** a.t))) / (Math.sqrt(a.v[i] / (1 - 0.999 ** a.t)) + 1e-8);
  };
  for (let i = 0; i < IMAGE_SIZE; i++) m.image[i] -= step(i);
  for (let i = 0; i < TEXT_SIZE; i++) m.text[i] -= step(IMAGE_SIZE + i);
  if (cfg.learnScale) m.logScale = Math.min(Math.log(MAX_SCALE), m.logScale - step(PARAMS - 2));
  if (cfg.loss === 'sigmoid') m.bias -= step(PARAMS - 1, 5);
  return loss;
}

/** Fresh pictures of every concept, held-out combinations included, for measuring accuracy. */
export const takeAlbum = (world: World, each: number, r: Random): Picture[][] => Array.from({ length: CONCEPT_COUNT }, (_, c) => Array.from({ length: each }, () => takePicture(world, c, r)));

/** Zero-shot accuracy on each concept's pictures: how often its own caption is the most similar of all of them. */
export function zeroShot(m: ClipModel, album: readonly (readonly Picture[])[]): number[] {
  const captions = album.map((_, c) => embedCaption(m, c));
  return album.map((pictures, concept) => {
    const right = pictures.filter((p) => {
      const z = embedImage(m, p.features);
      const own = dot(z, captions[concept]);
      return captions.every((t, c) => c === concept || dot(z, t) < own);
    });
    return right.length / pictures.length;
  });
}

/** What each caption scores for one picture: probabilities that add up to 1 (softmax), or one yes-or-no judgement per caption (sigmoid). */
export function captionScores(m: ClipModel, loss: ClipLoss, p: Picture, captions: readonly number[]): number[] {
  const scale = Math.exp(m.logScale);
  const [sims] = similarities(m, [p], captions);
  return loss === 'softmax' ? softmax(sims.map((s) => scale * s)) : sims.map((s) => sigmoid(scale * s + m.bias));
}
