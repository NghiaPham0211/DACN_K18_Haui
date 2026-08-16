import numpy as np
import matplotlib.pyplot as plt
import maxflow
import os
import time
import cv2
from collections import deque

# ============================================================
# CÁC HÀM MORPHOLOGY / TIỆN ÍCH (giữ nguyên từ code gốc)
# ============================================================

def tao_kernel_elip(size):
    if size % 2 == 0:
        size += 1
    r = size // 2
    kernel = np.zeros((size, size), dtype=np.uint8)
    yy, xx = np.mgrid[-r:r+1, -r:r+1]
    kernel[(xx**2 + yy**2) <= r**2 + 1e-6] = 1
    return kernel

def gian_no(mask, kernel, iterations=1):
    m = (mask > 0).astype(np.uint8)
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    offsets = [(i, j) for i in range(kh) for j in range(kw) if kernel[i, j]]
    for _ in range(iterations):
        padded = np.pad(m, ((ph, ph), (pw, pw)), constant_values=0)
        out = np.zeros_like(m)
        for i, j in offsets:
            out |= padded[i:i + m.shape[0], j:j + m.shape[1]]
        m = out
    return m

def co_lai(mask, kernel, iterations=1):
    m = (mask > 0).astype(np.uint8)
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    offsets = [(i, j) for i in range(kh) for j in range(kw) if kernel[i, j]]
    for _ in range(iterations):
        padded = np.pad(m, ((ph, ph), (pw, pw)), constant_values=0)
        out = np.ones_like(m)
        for i, j in offsets:
            out &= padded[i:i + m.shape[0], j:j + m.shape[1]]
        m = out
    return m

def dong_hinh(mask, kernel, iterations=1):
    return co_lai(gian_no(mask, kernel, iterations), kernel, iterations)

def nguong_anh(image, thresh, maxval=255):
    return np.where(image > thresh, maxval, 0).astype(np.uint8)

def gan_nhan_lien_thong(binary):
    b = (binary > 0).astype(np.uint8)
    H, W = b.shape
    labels = np.zeros((H, W), dtype=np.int32)
    visited = b.copy()
    stats = {}
    current_label = 0
    for i in range(H):
        for j in range(W):
            if visited[i, j]:
                current_label += 1
                visited[i, j] = 0
                q = deque([(i, j)])
                labels[i, j] = current_label
                y0 = y1 = i
                x0 = x1 = j
                area = 0
                while q:
                    y, x = q.popleft()
                    area += 1
                    y0 = min(y0, y); y1 = max(y1, y)
                    x0 = min(x0, x); x1 = max(x1, x)
                    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < H and 0 <= nx < W and visited[ny, nx]:
                            visited[ny, nx] = 0
                            labels[ny, nx] = current_label
                            q.append((ny, nx))
                stats[current_label] = {'area': area, 'y0': y0, 'y1': y1, 'x0': x0, 'x1': x1}
    return current_label, labels, stats

# ============================================================
# K-MEANS (giữ nguyên từ code gốc)
# ============================================================

def khoi_tao_tam(X, k):
    n_samples = X.shape[0]
    centroids = np.zeros((k, 1))
    initial_idx = np.random.choice(n_samples)
    centroids[0] = X[initial_idx]
    for i in range(1, k):
        distances = np.sqrt((X - centroids[:i].T) ** 2)
        min_distances = np.min(distances, axis=1)
        squared_distances = min_distances ** 2
        total = np.sum(squared_distances)
        if total == 0:
            probabilities = np.ones(n_samples) / n_samples
        else:
            probabilities = squared_distances / total
        next_idx = np.random.choice(n_samples, p=probabilities)
        centroids[i] = X[next_idx]
    return centroids

def khoang_cach_euclid(X, centroids):
    return np.sqrt((X - centroids.T) ** 2)

def gan_nhan(distances):
    return np.argmin(distances, axis=1)

def cap_nhat_tam(X, labels, k):
    new_centroids = np.zeros((k, 1))
    for i in range(k):
        points_in_cluster = X[labels == i]
        if len(points_in_cluster) > 0:
            new_centroids[i] = np.mean(points_in_cluster)
        else:
            new_centroids[i] = X[np.random.choice(X.shape[0])]
    return new_centroids

def kmeans(X, k, max_iters=100, tolerance=1e-4):
    np.random.seed(42)
    centroids = khoi_tao_tam(X, k)
    for _ in range(max_iters):
        previous_centroids = centroids.copy()
        distances = khoang_cach_euclid(X, centroids)
        labels = gan_nhan(distances)
        centroids = cap_nhat_tam(X, labels, k)
        if np.all(np.abs(centroids - previous_centroids) < tolerance):
            break
    return centroids, labels

# ============================================================
# METRICS (giữ nguyên từ code gốc)
# ============================================================

def compute_metrics(pred_mask, gt_mask):
    pred = pred_mask.flatten().astype(bool)
    gt   = gt_mask.flatten().astype(bool)
    tp = np.sum(pred & gt)
    fp = np.sum(pred & ~gt)
    fn = np.sum(~pred & gt)
    tn = np.sum(~pred & ~gt)
    dsc = (2 * tp) / (2 * tp + fp + fn + 1e-8)
    iou = tp / (tp + fp + fn + 1e-8)
    sensitivity = tp / (tp + fn + 1e-8)
    specificity = tn / (tn + fp + 1e-8)
    return dsc, iou, sensitivity, specificity

def measure_tumor_size(pred_mask, pixel_spacing=0.26):
    num_labels, labels, stats = gan_nhan_lien_thong(pred_mask)
    if num_labels == 0:
        return None, 0, 0
    best_lbl = max(stats, key=lambda l: stats[l]['area'])
    s = stats[best_lbl]
    x, y = s['x0'], s['y0']
    w, h = s['x1'] - s['x0'] + 1, s['y1'] - s['y0'] + 1
    return (x, y, w, h), w * pixel_spacing, h * pixel_spacing

def mo_hinh(mask, kernel, iterations=1):
    """Mở hình (Opening) = co rồi giãn: cắt đứt các cầu nối mỏng và
    loại nhiễu nhỏ. Dùng TRƯỚC Closing để tránh Closing "hàn nhầm"
    nhiễu/artifact ở xa vào vùng não (xem giải thích ở get_brain_roi)."""
    return gian_no(co_lai(mask, kernel, iterations), kernel, iterations)

def tinh_nguong_otsu(image):
    """Ngưỡng Otsu tự động - thích nghi với từng ảnh, robust hơn
    ngưỡng cố định (vì độ sáng nền/tương phản khác nhau giữa các ảnh)."""
    hist = np.bincount(image.flatten().astype(np.int64), minlength=256).astype(np.float64)
    total = image.size
    sum_all = np.dot(np.arange(256), hist)
    sum_b, w_b, max_var, threshold = 0.0, 0.0, 0.0, 0
    for t in range(256):
        w_b += hist[t]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += t * hist[t]
        m_b = sum_b / w_b
        m_f = (sum_all - sum_b) / w_f
        var_between = w_b * w_f * (m_b - m_f) ** 2
        if var_between > max_var:
            max_var = var_between
            threshold = t
    return threshold

def get_brain_roi(image, verbose=False):
    """
    LỖI CŨ: threshold cố định=15 + Closing kernel=11 iterations=8
    giãn nở tích lũy tới ~40px trước khi co lại -> hàn dính vùng não
    với nhiễu/artifact cách xa tới ~80px thành 1 khối liên thông ->
    "vùng lớn nhất" chọn nhầm cả khối dính đó (hình "có đuôi") thay
    vì chỉ riêng não -> K-Means/GraphCut/Active Contour phía sau đều
    làm việc trên vùng SAI, kết quả DSC/IoU về 0.

    SỬA: Otsu threshold tự động + Opening trước Closing (cắt cầu nối
    mỏng) + giảm iterations Closing (8 -> 3) để giảm khoảng cách hàn
    dính tối đa, cộng cảnh báo nếu diện tích bất thường.
    """
    nguong = max(tinh_nguong_otsu(image), 10)
    binary = nguong_anh(image, nguong, 255)

    kernel_open = tao_kernel_elip(5)
    opened = mo_hinh(binary, kernel_open, iterations=1)

    kernel = tao_kernel_elip(11)
    closed = dong_hinh(opened, kernel, iterations=3)

    num_labels, labels, stats = gan_nhan_lien_thong(closed)
    if num_labels < 1:
        return np.zeros_like(image)
    best_lbl = max(stats, key=lambda l: stats[l]['area'])

    if verbose:
        H, W = image.shape
        area_ratio = stats[best_lbl]['area'] / (H * W)
        if not (0.08 <= area_ratio <= 0.65):
            print(f"[Canh bao] get_brain_roi: ti le dien tich bat thuong "
                  f"= {area_ratio:.2%} (ky vong ~10%-60%). Anh nay co the "
                  f"bi loi tach vung nao.")

    brain_roi = (labels == best_lbl).astype(np.uint8) * 255
    return brain_roi

def get_largest_component(mask, H, W, min_ratio=0.003, max_ratio=0.25):
    num_labels, labels, stats = gan_nhan_lien_thong(mask)
    best_area = 0
    best_component = None
    for lbl in range(1, num_labels + 1):
        s = stats[lbl]
        touches_border = (s['y0'] == 0 or s['y1'] == H - 1 or s['x0'] == 0 or s['x1'] == W - 1)
        if touches_border:
            continue
        area_ratio = s['area'] / (H * W)
        if area_ratio < min_ratio or area_ratio > max_ratio:
            continue
        if s['area'] > best_area:
            best_area = s['area']
            best_component = (labels == lbl).astype(np.uint8)
    return best_component

def graphcut_segment(image, fg_mask, bg_mask, fg_component):
    H, W = image.shape
    img_float = image.astype(np.float32) / 255.0
    fg_area = np.sum(fg_mask > 0)
    fg_radius = int(np.sqrt(fg_area / np.pi))
    dilate_size = max(10, int(fg_radius * 1.2))
    if dilate_size % 2 == 0:
        dilate_size += 1
    kernel_roi = tao_kernel_elip(dilate_size)
    search_roi = gian_no(fg_mask, kernel_roi, iterations=2)
    g = maxflow.Graph[float](H * W, H * W * 8)
    nodes = g.add_nodes(H * W)
    for i in range(H):
        for j in range(W):
            idx = i * W + j
            intensity = img_float[i, j]
            if search_roi[i, j] == 0:
                g.add_tedge(idx, 0, 1e9)
                continue
            if fg_mask[i, j] > 0:
                source_w = 1e9
            else:
                source_w = intensity
            if bg_mask[i, j] > 0:
                sink_w = 1e9
            else:
                sink_w = 1.0 - intensity
            g.add_tedge(idx, source_w, sink_w)
    for i in range(H):
        for j in range(W):
            idx = i * W + j
            if j + 1 < W:
                nidx = i * W + (j + 1)
                diff = abs(img_float[i, j] - img_float[i, j + 1])
                w = np.exp(-diff * 5)
                g.add_edge(idx, nidx, w, w)
            if i + 1 < H:
                nidx = (i + 1) * W + j
                diff = abs(img_float[i, j] - img_float[i + 1, j])
                w = np.exp(-diff * 5)
                g.add_edge(idx, nidx, w, w)
    g.maxflow()
    segments = g.get_grid_segments(nodes).reshape(H, W)
    gc_result = (~segments).astype(np.uint8)
    result = (gc_result | (fg_component > 0).astype(np.uint8))
    return result


# ============================================================
# GEOMETRIC ACTIVE CONTOUR (CHAN-VESE, LEVEL SET) — PHẦN MỚI
# ============================================================
#
# Ý tưởng: biểu diễn contour ngầm định qua hàm level set phi(x,y),
# với contour = {phi = 0}. Thay vì bám theo gradient biên (dễ rò rỉ
# ở biên mờ như MRI), Chan-Vese tối thiểu hóa sai khác cường độ
# trung bình trong/ngoài vùng:
#
#   F = mu*Length(C) + nu*Area(inside) 
#       + lambda1 * sum_inside (I - c1)^2
#       + lambda2 * sum_outside(I - c2)^2
#
# với c1, c2 là cường độ trung bình trong/ngoài contour hiện tại.
# Phương trình tiến hóa (Euler-Lagrange):
#
#   d(phi)/dt = delta_eps(phi) * [ mu*kappa - nu
#                                   - lambda1*(I-c1)^2
#                                   + lambda2*(I-c2)^2 ]
#
# Dùng làm bước "làm mượt + tinh chỉnh" sau GraphCut: khởi tạo phi
# từ mask GraphCut, cho tiến hóa vài chục vòng lặp để bám sát biên
# thật của khối u dựa trên thống kê vùng thay vì chỉ dựa
# gradient cục bộ như GraphCut (unary term theo pixel).

def khoang_cach_bfs(binary):
    """Distance transform (Euclidean) dùng cv2.distanceTransform - nhanh
    hơn rất nhiều so với BFS thuần Python, cần thiết vì hàm này bị gọi
    lặp lại nhiều lần trong geometric_active_contour (mỗi lần reinit).
    Trả về khoảng cách từ mỗi pixel tới biên gần nhất (không dấu)."""
    b = (binary > 0).astype(np.uint8)
    dist_in = cv2.distanceTransform(b, cv2.DIST_L2, 5)
    dist_out = cv2.distanceTransform(1 - b, cv2.DIST_L2, 5)
    # dist_in > 0 bên trong vùng (0 ở nền), dist_out > 0 bên ngoài vùng
    dist = np.where(b > 0, dist_in, dist_out)
    return dist.astype(np.float64)

def tao_phi_tu_mask(mask):
    """Khởi tạo level set phi từ mask nhị phân:
    phi > 0 bên trong vùng, phi < 0 bên ngoài."""
    b = (mask > 0).astype(np.uint8)
    dist = khoang_cach_bfs(b)
    dau = np.where(b > 0, 1.0, -1.0)
    return dau * dist

def tinh_do_cong(phi):
    """Độ cong trung bình của đường mức (mean curvature),
    dùng padding kiểu 'edge' để tránh hiệu ứng bọc vòng ở biên ảnh."""
    p = np.pad(phi, 1, mode='edge')
    phi_x = (p[1:-1, 2:] - p[1:-1, :-2]) / 2.0
    phi_y = (p[2:, 1:-1] - p[:-2, 1:-1]) / 2.0
    phi_xx = p[1:-1, 2:] - 2 * phi + p[1:-1, :-2]
    phi_yy = p[2:, 1:-1] - 2 * phi + p[:-2, 1:-1]
    phi_xy = (p[2:, 2:] - p[2:, :-2] - p[:-2, 2:] + p[:-2, :-2]) / 4.0
    eps = 1e-8
    denom = (phi_x ** 2 + phi_y ** 2 + eps) ** 1.5
    kappa = (phi_xx * phi_y ** 2 - 2 * phi_x * phi_y * phi_xy
             + phi_yy * phi_x ** 2) / denom
    return kappa

def _chan_vese_evolve(img01, init_mask, mu, nu, lambda1, lambda2,
                       dt, max_iter, eps, reinit_every):
    """Vòng lặp Chan-Vese thuần túy, chạy trên 1 mảng (ảnh đã chuẩn hóa
    [0,1] + mask khởi tạo) có kích thước bất kỳ. Được gọi bên trong
    một cửa sổ (crop) cục bộ bởi geometric_active_contour, KHÔNG gọi
    trực tiếp trên toàn ảnh để tránh rò rỉ (xem giải thích bên dưới)."""
    H, W = img01.shape
    phi = tao_phi_tu_mask(init_mask)

    for it in range(max_iter):
        inside = phi > 0
        outside = ~inside
        if inside.sum() < 5 or outside.sum() < 5:
            break

        c1 = img01[inside].mean()
        c2 = img01[outside].mean()

        kappa = tinh_do_cong(phi)
        delta = (eps / np.pi) / (eps ** 2 + phi ** 2)  # Dirac xấp xỉ

        force = (mu * kappa - nu
                 - lambda1 * (img01 - c1) ** 2
                 + lambda2 * (img01 - c2) ** 2)

        d_phi = dt * delta * force
        d_phi = np.clip(d_phi, -1.0, 1.0)  # tránh phân kỳ số học
        phi = phi + d_phi

        if (it + 1) % reinit_every == 0:
            cur_mask = (phi > 0).astype(np.uint8)
            s = cur_mask.sum()
            if s == 0 or s == H * W:
                break
            phi = tao_phi_tu_mask(cur_mask)

    return (phi > 0).astype(np.uint8)


def geometric_active_contour(image, init_mask, mu=0.15, nu=0.0,
                              lambda1=1.0, lambda2=1.0, dt=1.0,
                              max_iter=200, eps=1.0, reinit_every=30,
                              roi_margin_ratio=1.8, max_growth_ratio=2.5):
    """
    Tinh chỉnh mask (thường là kết quả GraphCut) bằng mô hình
    Geometric Active Contour dạng Chan-Vese (level set).

    QUAN TRỌNG - vì sao chạy trên 1 CỬA SỔ CỤC BỘ thay vì toàn ảnh:
    Chan-Vese giả định ảnh chỉ có 2 lớp cường độ (trong/ngoài). Ảnh
    não thực tế có 3 lớp: nền đen, mô não xám, khối u sáng. Nếu tính
    c2 (cường độ trung bình "ngoài") trên TOÀN ảnh, nó sẽ bị nền đen
    (chiếm diện tích áp đảo) kéo xuống rất thấp -> mô não xám (không
    phải khối u) hóa ra lại "gần c1 (khối u) hơn gần c2" -> contour
    phình ra nuốt luôn mô não xám xung quanh (leaking).
    Cách khắc phục: chỉ chạy Chan-Vese trong 1 cửa sổ nhỏ quanh mask
    GraphCut (bounding box + margin), để c1/c2 chỉ phản ánh khối u
    và mô xung quanh nó, không lẫn phần ảnh ở xa.

    Tham số:
        mu        : trọng số phạt độ dài biên (làm mượt contour)
        nu        : trọng số phạt diện tích (âm/dương để co/giãn thêm)
        lambda1   : trọng số khớp cường độ vùng TRONG
        lambda2   : trọng số khớp cường độ vùng NGOÀI
        dt        : bước thời gian tiến hóa
        max_iter  : số vòng lặp tối đa
        eps       : độ rộng dải xấp xỉ Heaviside/Dirac
        reinit_every     : số vòng lặp giữa các lần chuẩn hóa lại phi
        roi_margin_ratio : độ rộng cửa sổ cục bộ = kích thước mask ban
                            đầu * tỉ lệ này (càng lớn càng "thoáng"
                            nhưng càng dễ lặp lại lỗi rò rỉ)
        max_growth_ratio : chốt an toàn - nếu diện tích kết quả vượt
                            quá tỉ lệ này so với mask ban đầu, coi như
                            contour bị rò rỉ và trả về mask ban đầu

    Trả về: mask nhị phân (uint8, kích thước bằng ảnh gốc).
    """
    H, W = image.shape
    full_result = np.zeros((H, W), dtype=np.uint8)

    area_init = int(np.sum(init_mask > 0))
    if area_init == 0:
        return full_result

    # --- xác định cửa sổ cục bộ quanh mask ban đầu ---
    ys, xs = np.where(init_mask > 0)
    y0, y1 = ys.min(), ys.max()
    x0, x1 = xs.min(), xs.max()
    box_h, box_w = (y1 - y0 + 1), (x1 - x0 + 1)
    margin = int(max(box_h, box_w) * roi_margin_ratio)

    cy0, cy1 = max(0, y0 - margin), min(H, y1 + margin + 1)
    cx0, cx1 = max(0, x0 - margin), min(W, x1 + margin + 1)

    crop_img = image[cy0:cy1, cx0:cx1].astype(np.float64) / 255.0
    crop_init = init_mask[cy0:cy1, cx0:cx1]

    crop_result = _chan_vese_evolve(
        crop_img, crop_init, mu=mu, nu=nu,
        lambda1=lambda1, lambda2=lambda2, dt=dt,
        max_iter=max_iter, eps=eps, reinit_every=reinit_every
    )

    full_result[cy0:cy1, cx0:cx1] = crop_result

    # --- chốt an toàn: nếu phình quá đà thì coi như rò rỉ, giữ mask cũ ---
    area_result = int(np.sum(full_result > 0))
    if area_result > max_growth_ratio * area_init or area_result == 0:
        return init_mask.astype(np.uint8)

    return full_result


# ============================================================
# PIPELINE TỔNG HỢP: K-MEANS -> GRAPH CUT -> ACTIVE CONTOUR
# ============================================================

def segment_one_image(image, k=5, gac_params=None, verbose=False):
    """
    Trả về 3 mask theo từng giai đoạn:
      kmeans_only_mask : chỉ K-Means
      gc_mask           : K-Means + GraphCut
      gac_mask          : K-Means + GraphCut + Geometric Active Contour
    """
    H, W = image.shape
    brain_roi = get_brain_roi(image, verbose=verbose)
    brain_pixels_idx = np.where(brain_roi.flatten() > 0)[0]
    if len(brain_pixels_idx) == 0:
        empty = np.zeros((H, W), dtype=np.uint8)
        return empty, empty, empty

    pixels_all = (image / 255.0).reshape(-1, 1)
    pixels_brain = pixels_all[brain_pixels_idx]
    centroids, labels_brain = kmeans(pixels_brain, k)
    labels_full = np.full(H * W, -1, dtype=int)
    labels_full[brain_pixels_idx] = labels_brain
    labels_img = labels_full.reshape(H, W)
    brightness_order = np.argsort([centroids[i][0] for i in range(k)])[::-1]
    total_pixels = H * W
    brain_roi_bin = (brain_roi // 255).astype(np.uint8)

    fg_component = None
    for cluster_idx in brightness_order:
        candidate = (labels_img == cluster_idx).astype(np.uint8) & brain_roi_bin
        area_ratio = np.sum(candidate) / total_pixels
        if area_ratio < 0.003 or area_ratio > 0.12:
            continue
        component = get_largest_component(candidate, H, W, min_ratio=0.003, max_ratio=0.12)
        if component is not None:
            fg_component = component
            break

    if fg_component is None:
        empty = np.zeros((H, W), dtype=np.uint8)
        return empty, empty, empty

    kmeans_only_mask = fg_component.copy()

    kernel_close = tao_kernel_elip(15)
    fg_component_closed = dong_hinh(fg_component, kernel_close, iterations=3)
    fg_seed = fg_component_closed * 255
    bg_seed = 255 - brain_roi

    pred_mask = graphcut_segment(image, fg_seed, bg_seed, fg_component_closed)
    pred_mask = pred_mask & brain_roi_bin
    gc_mask = get_largest_component(pred_mask, H, W)
    if gc_mask is None:
        gc_mask = np.zeros((H, W), dtype=np.uint8)

    # --- Giai đoạn mới: Geometric Active Contour tinh chỉnh biên ---
    params = gac_params or {}
    gac_raw = geometric_active_contour(image, gc_mask, **params)
    gac_raw = gac_raw & brain_roi_bin
    gac_mask = get_largest_component(gac_raw, H, W, min_ratio=0.001, max_ratio=0.15)
    if gac_mask is None:
        # nếu active contour co biến mất vùng, fallback về kết quả GraphCut
        gac_mask = gc_mask

    return kmeans_only_mask, gc_mask, gac_mask


def visualize_result(image, gt_mask, kmeans_mask, gc_mask, gac_mask,
                      dsc_km, iou_km, dsc_gc, iou_gc, dsc_ac, iou_ac, idx=0):
    bbox, width_mm, height_mm = measure_tumor_size(gac_mask)

    final_overlay = np.stack([image] * 3, axis=-1).astype(np.uint8).copy()
    final_overlay[gac_mask == 1] = [255, 0, 0]

    fig, axes = plt.subplots(1, 6, figsize=(24, 4))
    fig.suptitle(f'So sánh KMeans vs GraphCut vs Active Contour - Ảnh #{idx}',
                 fontsize=13, fontweight='bold')

    axes[0].imshow(image, cmap='gray')
    axes[0].set_title('Ảnh gốc')
    axes[0].axis('off')

    axes[1].imshow(gt_mask, cmap='gray')
    axes[1].set_title('Ground Truth')
    axes[1].axis('off')

    axes[2].imshow(kmeans_mask, cmap='gray')
    axes[2].set_title(f'KMeans\nDSC={dsc_km:.4f} | IoU={iou_km:.4f}')
    axes[2].axis('off')

    axes[3].imshow(gc_mask, cmap='gray')
    axes[3].set_title(f'+ GraphCut\nDSC={dsc_gc:.4f} | IoU={iou_gc:.4f}')
    axes[3].axis('off')

    axes[4].imshow(gac_mask, cmap='gray')
    if bbox is not None:
        x, y, w, h = bbox
        axes[4].add_patch(plt.Rectangle((x, y), w, h, fill=False, edgecolor='white', linewidth=1))
        axes[4].text(x, max(y - 8, 0), f'{width_mm:.1f}mm x {height_mm:.1f}mm', color='white', fontsize=7)
    axes[4].set_title(f'+ Active Contour\nDSC={dsc_ac:.4f} | IoU={iou_ac:.4f}')
    axes[4].axis('off')

    axes[5].imshow(final_overlay)
    axes[5].set_title('Overlay kết quả cuối\n(đỏ = dự đoán)')
    axes[5].axis('off')

    plt.tight_layout()
    os.makedirs('results', exist_ok=True)
    plt.savefig(f'results/kmeans_graphcut_gac_compare_{idx}.png', dpi=150, bbox_inches='tight')
    plt.show()


def run_pipeline(images, masks, k=5, visualize_idx=0, gac_params=None, verbose=False):
    km_dsc, km_iou, km_sens, km_spec = [], [], [], []
    gc_dsc, gc_iou, gc_sens, gc_spec = [], [], [], []
    ac_dsc, ac_iou, ac_sens, ac_spec = [], [], [], []

    t_start = time.time()
    for image, gt_mask in zip(images, masks):
        kmeans_mask, gc_mask, gac_mask = segment_one_image(image, k=k, gac_params=gac_params, verbose=verbose)

        d, i, se, sp = compute_metrics(kmeans_mask, gt_mask)
        km_dsc.append(d); km_iou.append(i); km_sens.append(se); km_spec.append(sp)

        d, i, se, sp = compute_metrics(gc_mask, gt_mask)
        gc_dsc.append(d); gc_iou.append(i); gc_sens.append(se); gc_spec.append(sp)

        d, i, se, sp = compute_metrics(gac_mask, gt_mask)
        ac_dsc.append(d); ac_iou.append(i); ac_sens.append(se); ac_spec.append(sp)
    t_end = time.time()
    t_total = t_end - t_start
    t_avg = t_total / len(images)

    km_s, gc_s, ac_s = segment_one_image(images[visualize_idx], k=k, gac_params=gac_params)
    dsc_km_s, iou_km_s, _, _ = compute_metrics(km_s, masks[visualize_idx])
    dsc_gc_s, iou_gc_s, _, _ = compute_metrics(gc_s, masks[visualize_idx])
    dsc_ac_s, iou_ac_s, _, _ = compute_metrics(ac_s, masks[visualize_idx])
    visualize_result(images[visualize_idx], masks[visualize_idx], km_s, gc_s, ac_s,
                      dsc_km_s, iou_km_s, dsc_gc_s, iou_gc_s, dsc_ac_s, iou_ac_s,
                      idx=visualize_idx)

    print("\nChỉ số đánh giá KMeans:")
    print(f"DSC trung bình: {np.mean(km_dsc):.4f}  | IoU: {np.mean(km_iou):.4f}"
          f"  | Sens: {np.mean(km_sens):.4f}  | Spec: {np.mean(km_spec):.4f}")

    print("\nChỉ số đánh giá KMeans + GraphCut:")
    print(f"DSC trung bình: {np.mean(gc_dsc):.4f}  | IoU: {np.mean(gc_iou):.4f}"
          f"  | Sens: {np.mean(gc_sens):.4f}  | Spec: {np.mean(gc_spec):.4f}")

    print("\nChỉ số đánh giá KMeans + GraphCut + Active Contour:")
    print(f"DSC trung bình: {np.mean(ac_dsc):.4f}  | IoU: {np.mean(ac_iou):.4f}"
          f"  | Sens: {np.mean(ac_sens):.4f}  | Spec: {np.mean(ac_spec):.4f}")

    print("\nChênh lệch (Active Contour so với GraphCut):")
    print(f"ΔDSC: {np.mean(ac_dsc) - np.mean(gc_dsc):+.4f}")
    print(f"ΔIoU: {np.mean(ac_iou) - np.mean(gc_iou):+.4f}")

    print("\nThời gian chạy:")
    print(f"Tổng thời gian: {t_total:.2f} giây")
    print(f"Trung bình/ảnh: {t_avg:.3f} giây")


# Alias tương thích ngược, phòng khi code cũ còn import tên này
run_kmeans_graphcut = run_pipeline