import os
import glob
import numpy as np
import cv2                      # only to read and resize
import matplotlib.pyplot as plt

TEAM = 16                    # change to your team number
PROBLEM = 2
DATA = "photos"
SETTINGS = [0, 8, 16, 32, 64]   # quadtree thresholds
TILE = 64


# ---------- write_bits / read_bits ----------

def write_bits(bits, path):
    bits = bits + '0' * (-len(bits) % 8) # padding
    data = int(bits, 2).to_bytes(len(bits) // 8, 'big') if bits else b''
    with open(path, 'wb') as f:
        f.write(data)
    return 8 * len(data)  # store bytes but return the bits to calc the CR

def read_bits(path):
    with open(path, 'rb') as f:
        data = f.read()
    return bin(int.from_bytes(data, 'big'))[2:].zfill(8 * len(data)) if data else ''


# ---------- pad_image ----------

def pad_image(img, tile):
    H, W = img.shape
    return np.pad(img, ((0, -H % tile), (0, -W % tile)), mode='edge')
#من غير سالب بنحسب باقي القسمه لكن بالسالب بتحسب العدد اللي محتاج تضيفه عشان توصل لاقرب مضاعف اكبر من او يساويه


# ---------- encode_block / decode_block ----------

def encode_block(block, threshold):
    size = block.shape[0]
    if size == 1: #1*1
        return format(int(block[0, 0]), '08b')
    b = block.astype(np.int64)
    if b.max() - b.min() <= threshold:
        n = b.size
        v = (2 * int(b.sum()) + n) // (2 * n) #الفانكشن اللي مطلوبه في ال PDF بعد توحيد المقام
        return '0' + format(v, '08b') # 0 اللي في الاول معناها leaf flag
    h = size // 2
    return '1' + (encode_block(block[:h, :h], threshold) +
                  encode_block(block[:h, h:], threshold) +
                  encode_block(block[h:, :h], threshold) +
                  encode_block(block[h:, h:], threshold))

def decode_block(bits, pos, size): # pos like a pointer that track un read bits
    if size == 1: # 1*1 so stored without flag
        return np.array([[int(bits[pos:pos + 8], 2)]], dtype=np.uint8), pos + 8
    flag = bits[pos]
    pos += 1
    if flag == '0':
        return np.full((size, size), int(bits[pos:pos + 8], 2), np.uint8), pos + 8
    h = size // 2
    out = np.empty((size, size), np.uint8)
    for r0, c0 in ((0, 0), (0, h), (h, 0), (h, h)):
        out[r0:r0 + h, c0:c0 + h], pos = decode_block(bits, pos, h)
    return out, pos


# ---------- encode_image / decode_image ----------
# File: width (16 bits), height (16 bits), then the 64x64 tiles in reading order.

def encode_image(img, path, setting):
    H, W = img.shape
    p = pad_image(img, TILE)
    parts = [format(W, '016b'), format(H, '016b')]
    for r in range(0, p.shape[0], TILE):
        for c in range(0, p.shape[1], TILE):
            parts.append(encode_block(p[r:r + TILE, c:c + TILE], setting))
    return write_bits(''.join(parts), path)

def decode_image(path):
    bits = read_bits(path)
    W, H = int(bits[0:16], 2), int(bits[16:32], 2)
    pos = 32
    Hp, Wp = H + (-H % TILE), W + (-W % TILE)
    out = np.empty((Hp, Wp), np.uint8)
    for r in range(0, Hp, TILE):
        for c in range(0, Wp, TILE):
            out[r:r + TILE, c:c + TILE], pos = decode_block(bits, pos, TILE)
    return out[:H, :W]


# ---------- baseline: uniform quantizer (k = 1..7) ----------

def baseline_encode(img, path, k):
    H, W = img.shape
    q = (img // (256 >> k)).astype(np.uint8).reshape(-1, 1)
    px = np.unpackbits(q, axis=1)[:, 8 - k:].ravel()
    bits = format(W, '016b') + format(H, '016b') + format(k, '03b') + \
           (px + 48).astype(np.uint8).tobytes().decode()
    return write_bits(bits, path)

def baseline_decode(path):
    bits = read_bits(path)
    W, H, k = int(bits[0:16], 2), int(bits[16:32], 2), int(bits[32:35], 2)
    a = np.frombuffer(bits[35:35 + H * W * k].encode(), np.uint8) - 48
    q = (a.reshape(-1, k).astype(np.int64) * (1 << np.arange(k - 1, -1, -1))).sum(1)
    step = 256 >> k
    return np.clip(q * step + step // 2, 0, 255).astype(np.uint8).reshape(H, W)


# ---------- dataset, measurement, R-D plot ----------

def load_dataset(folder):
    images = {}

    for p in sorted(glob.glob(os.path.join(folder, '**', '*'),
                              recursive=True)):

        if not os.path.isfile(p):
            continue

        im = cv2.imread(p, cv2.IMREAD_GRAYSCALE)

        if im is None:
            continue

        h, w = im.shape
        s = 512 / max(h, w)

        if s < 1:
            im = cv2.resize(
                im,
                (max(1, round(w * s)), max(1, round(h * s))),
                interpolation=cv2.INTER_AREA
            )

        images[os.path.relpath(p, folder)] = im

    return images

def evaluate(images, encode, decode, settings, tmp='tmp.bin'):
    rows = []
    for s in settings:
        orig = fbits = npx = 0
        se = 0.0
        worst = (None, np.inf)
        for name, img in images.items():
            fb = encode(img, tmp, s)
            rec = decode(tmp)
            assert rec.shape == img.shape
            se += float(((img.astype(np.float64) - rec) ** 2).sum())
            orig += 8 * img.size; fbits += fb; npx += img.size
            cr = 8 * img.size / fb
            if cr < worst[1]:
                worst = (name, cr)
        rows.append(dict(setting=s, CR=orig / fbits, RMSE=(se / npx) ** 0.5, worst=worst))
    return rows

def plot_rd(quad, base):
    plt.plot([r['CR'] for r in base], [r['RMSE'] for r in base], 'o-', label='uniform quantizer')
    plt.plot([r['CR'] for r in quad], [r['RMSE'] for r in quad], 's-', label='quadtree')
    plt.xlabel('CR'); plt.ylabel('RMSE'); plt.legend(); plt.grid(True); plt.show()


# ---------- report helpers: split/leaf share and block outlines ----------

def leaf_boxes(block, threshold, r=0, c=0):
    size = block.shape[0]
    if size == 1 or int(block.max()) - int(block.min()) <= threshold:
        return [(r, c, size)]
    h = size // 2
    return (leaf_boxes(block[:h, :h], threshold, r, c) +
            leaf_boxes(block[:h, h:], threshold, r, c + h) +
            leaf_boxes(block[h:, :h], threshold, r + h, c) +
            leaf_boxes(block[h:, h:], threshold, r + h, c + h))

def all_boxes(img, threshold):  
    p = pad_image(img, TILE)
    return [(r + br, c + bc, s)
            for r in range(0, p.shape[0], TILE) for c in range(0, p.shape[1], TILE)
            for br, bc, s in leaf_boxes(p[r:r + TILE, c:c + TILE], threshold)]

def flag_share(img, threshold):# the fraction of flag bits
    p = pad_image(img, TILE)
    total = values = 0  # counters flag bits and file bits (before byte padding)
    for r in range(0, p.shape[0], TILE):
        for c in range(0, p.shape[1], TILE):
            t = p[r:r + TILE, c:c + TILE]
            total += len(encode_block(t, threshold))
            values += 8 * len(leaf_boxes(t, threshold))
    return (total - values) / (total + 32)      # flag bits / file bits (before byte padding)

def show_outlines(img, threshold):
    plt.imshow(img, cmap='gray', vmin=0, vmax=255)
    for r, c, s in all_boxes(img, threshold):
        plt.gca().add_patch(plt.Rectangle((c - .5, r - .5), s, s, fill=False, ec='r', lw=.4))
    plt.xlim(-.5, img.shape[1] - .5); plt.ylim(img.shape[0] - .5, -.5); plt.axis('off'); plt.show()


# ---------- usage ----------
# imgs = load_dataset('photos/')
# quad = evaluate(imgs, encode_image, decode_image, SETTINGS)
# base = evaluate(imgs, baseline_encode, baseline_decode, [1, 2, 3, 4, 5, 6, 7])
# plot_rd(quad, base)ds