// Preprocess state flag images: compute average RGB, k-means clustering, and generate thumbnails
// Run: node preprocess.js

import fs from 'fs';
import path from 'path';
import sharp from 'sharp';
import kmeans from 'ml-kmeans';

import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const FLAGS_DIR = path.join(__dirname, 'state_flags_png_1024/state_flags_png');
const OUTPUT_JSON = path.join(__dirname, 'flags_data.json');
const THUMB_SIZE = 64;
const CLUSTERS = 4;

async function getFlagFiles() {
  return fs.readdirSync(FLAGS_DIR).filter(f => f.endsWith('.png'));
}

async function getAvgRGB(filePath) {
  const image = sharp(filePath);
  const { data, info } = await image.raw().toBuffer({ resolveWithObject: true });
  let r = 0, g = 0, b = 0;
  for (let i = 0; i < data.length; i += 3) {
    r += data[i];
    g += data[i + 1];
    b += data[i + 2];
  }
  const pixels = data.length / 3;
  return [r / pixels / 255, g / pixels / 255, b / pixels / 255];
}

async function getThumbnailBase64(filePath) {
  const buffer = await sharp(filePath).resize(THUMB_SIZE, THUMB_SIZE).png().toBuffer();
  return 'data:image/png;base64,' + buffer.toString('base64');
}

async function main() {
  const files = await getFlagFiles();
  const flags = [];
  for (const file of files) {
    const name = file.replace('.png', '').replace(/_/g, ' ');
    const filePath = path.join(FLAGS_DIR, file);
    const avgRGB = await getAvgRGB(filePath);
    const thumbnail = await getThumbnailBase64(filePath);
    flags.push({ name, file, avgRGB, thumbnail });
  }
  // K-means clustering
  const data = flags.map(f => f.avgRGB);
  const km = kmeans(data, CLUSTERS);
  flags.forEach((f, i) => { f.cluster = km.clusters[i]; });
  // Save JSON
  fs.writeFileSync(OUTPUT_JSON, JSON.stringify({ flags, centroids: km.centroids.map(c => c.centroid) }, null, 2));
  console.log('Preprocessing complete. Data saved to', OUTPUT_JSON);
}

main();
