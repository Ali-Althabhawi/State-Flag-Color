import os
import json
import base64
from PIL import Image
import numpy as np
from sklearn.cluster import KMeans

FLAGS_DIR = 'state_flags_png_1024/state_flags_png'
OUTPUT_JSON = 'flags_data.json'
THUMB_SIZE = (64, 64)
CLUSTERS = 4

def get_flag_files():
    return [f for f in os.listdir(FLAGS_DIR) if f.endswith('.png')]

def get_avg_rgb(img_path):
    img = Image.open(img_path).convert('RGB')
    arr = np.array(img) / 255.0
    avg = arr.mean(axis=(0, 1))
    return avg.tolist()

def get_thumbnail_base64(img_path):
    img = Image.open(img_path).convert('RGB')
    img.thumbnail(THUMB_SIZE)
    buffer = io.BytesIO()
    img.save(buffer, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode()

import io

def main():
    files = get_flag_files()
    flags = []
    for file in files:
        name = file.replace('.png', '').replace('_', ' ')
        path = os.path.join(FLAGS_DIR, file)
        avg_rgb = get_avg_rgb(path)
        thumbnail = get_thumbnail_base64(path)
        flags.append({'name': name, 'file': file, 'avgRGB': avg_rgb, 'thumbnail': thumbnail})
    data = np.array([f['avgRGB'] for f in flags])
    kmeans = KMeans(n_clusters=CLUSTERS, random_state=42).fit(data)
    for i, f in enumerate(flags):
        f['cluster'] = int(kmeans.labels_[i])
    centroids = kmeans.cluster_centers_.tolist()
    with open(OUTPUT_JSON, 'w') as f:
        json.dump({'flags': flags, 'centroids': centroids}, f, indent=2)
    print('Preprocessing complete. Data saved to', OUTPUT_JSON)

if __name__ == '__main__':
    main()
