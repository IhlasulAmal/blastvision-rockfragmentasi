from pathlib import Path
import zipfile, csv, json
import cv2
import numpy as np

ROOT = Path(r'E:\01_Projects\Bom\CV')
ZIP = ROOT / 'z78ghz96bn-1.zip'
OUT = ROOT / 'baseline_masks_10'
RAW = OUT / 'images'
OUT.mkdir(exist_ok=True)
RAW.mkdir(exist_ok=True)
SELECTED = ['A23.jpg','A26.jpg','A27.jpg','rock/A35.jpg','rock/1.jpg','rock/10.JPG','rock/18.JPG','rock/36.JPG','rock/100.JPG','rock/197.JPG']

def extract():
    with zipfile.ZipFile(ZIP) as z:
        for n in SELECTED:
            p = RAW / Path(n).name
            p.write_bytes(z.read(n))

def make_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # Red circles are scale markers, exclude them from rock foreground.
    red1 = cv2.inRange(hsv, np.array([0, 130, 70]), np.array([10, 255, 255]))
    red2 = cv2.inRange(hsv, np.array([170, 130, 70]), np.array([179, 255, 255]))
    red = cv2.bitwise_or(red1, red2)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Conservative foreground proposal: pixels brighter than Otsu threshold.
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask[red > 0] = 0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
    # Keep components above a conservative image-scaled area.
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    min_area = max(150, int(img.shape[0] * img.shape[1] * 0.00003))
    clean = np.zeros_like(mask)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            clean[labels == i] = 255
    return clean, red

def watershed_instances(img, mask):
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    if dist.max() <= 0:
        return np.zeros(mask.shape, np.int32), dist
    # Local maxima markers; threshold tuned only as a starting baseline.
    dil = cv2.dilate(dist, np.ones((21, 21), np.uint8))
    peaks = ((dist >= dil - 1e-6) & (dist > 0.08 * dist.max())).astype(np.uint8) * 255
    peaks = cv2.morphologyEx(peaks, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
    count, markers = cv2.connectedComponents(peaks)
    markers = markers + 1
    markers[mask == 0] = 0
    ws = cv2.watershed(img.copy(), markers)
    instances = np.zeros(mask.shape, np.int32)
    for lab in np.unique(ws):
        if lab > 1:
            area = int((ws == lab).sum())
            if area >= 150:
                instances[ws == lab] = lab
    return instances, dist

def save_one(p):
    img = cv2.imread(str(p))
    if img is None:
        raise RuntimeError(f'cannot read {p}')
    mask, red = make_mask(img)
    instances, dist = watershed_instances(img, mask)
    stem = p.stem
    cv2.imwrite(str(OUT / f'{stem}_01_mask.png'), mask)
    cv2.imwrite(str(OUT / f'{stem}_02_marker_excluded.png'), red)
    norm = cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    cv2.imwrite(str(OUT / f'{stem}_03_distance.png'), norm)
    inst_vis = np.zeros((*mask.shape, 3), np.uint8)
    rng = np.random.default_rng(42)
    colors = {int(l): rng.integers(40, 240, 3, dtype=np.uint8) for l in np.unique(instances) if l > 0}
    for l, c in colors.items(): inst_vis[instances == l] = c
    cv2.imwrite(str(OUT / f'{stem}_04_instances.png'), inst_vis)
    overlay = img.copy()
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (0, 255, 0), 2)
    overlay[red > 0] = (255, 0, 255)
    cv2.imwrite(str(OUT / f'{stem}_05_overlay.jpg'), overlay)
    rows=[]
    for l in sorted(colors):
        area = int((instances == l).sum())
        ys, xs = np.where(instances == l)
        if len(xs):
            rows.append({'image_id': stem, 'fragment_id': l, 'area_px': area, 'bbox_w_px': int(xs.max()-xs.min()+1), 'bbox_h_px': int(ys.max()-ys.min()+1)})
    with (OUT / f'{stem}_measurements.csv').open('w', newline='') as f:
        w=csv.DictWriter(f, fieldnames=['image_id','fragment_id','area_px','bbox_w_px','bbox_h_px']); w.writeheader(); w.writerows(rows)
    return {'image_id': stem, 'shape': [int(x) for x in img.shape[:2]], 'otsu_mask_fraction': float((mask>0).mean()), 'marker_fraction': float((red>0).mean()), 'instances': len(rows)}

def main():
    extract()
    report=[]
    for p in sorted(RAW.iterdir()):
        report.append(save_one(p))
    (OUT/'run_metadata.json').write_text(json.dumps({'method':'OpenCV Otsu + morphology + watershed','images':report}, indent=2), encoding='utf-8')
    print(json.dumps({'output':str(OUT), 'images':len(report), 'report':report}, indent=2))
if __name__ == '__main__': main()
