import numpy as np
import matplotlib.pyplot as plt
import os
import cv2
import random
from collections import deque


# ============================================================
# 1. TẠO KERNEL HÌNH ELIP
# ============================================================

def tao_kernel_elip(size):
    if size % 2 == 0:
        size += 1

    r = size // 2

    kernel = np.zeros((size, size), dtype=np.uint8)

    yy, xx = np.mgrid[-r:r+1, -r:r+1]

    kernel[(xx**2 + yy**2) <= r**2 + 1e-6] = 1

    return kernel


# ============================================================
# 2. GIÃN NỞ - DILATION
# ============================================================

def gian_no(mask, kernel, iterations=1):

    m = (mask > 0).astype(np.uint8)

    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2

    offsets = [
        (i, j)
        for i in range(kh)
        for j in range(kw)
        if kernel[i, j]
    ]

    for _ in range(iterations):

        padded = np.pad(
            m,
            ((ph, ph), (pw, pw)),
            constant_values=0
        )

        out = np.zeros_like(m)

        for i, j in offsets:

            out |= padded[
                i:i + m.shape[0],
                j:j + m.shape[1]
            ]

        m = out

    return m


# ============================================================
# 3. CO LẠI - EROSION
# ============================================================

def co_lai(mask, kernel, iterations=1):

    m = (mask > 0).astype(np.uint8)

    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2

    offsets = [
        (i, j)
        for i in range(kh)
        for j in range(kw)
        if kernel[i, j]
    ]

    for _ in range(iterations):

        padded = np.pad(
            m,
            ((ph, ph), (pw, pw)),
            constant_values=0
        )

        out = np.ones_like(m)

        for i, j in offsets:

            out &= padded[
                i:i + m.shape[0],
                j:j + m.shape[1]
            ]

        m = out

    return m


# ============================================================
# 4. ĐÓNG HÌNH - CLOSING (giãn rồi co: hàn liền các khe hở nhỏ)
# ============================================================

def dong_hinh(mask, kernel, iterations=1):

    return co_lai(
        gian_no(mask, kernel, iterations),
        kernel,
        iterations
    )


# ============================================================
# 4b. MỞ HÌNH - OPENING (co rồi giãn: cắt đứt cầu nối mỏng,
#      loại bỏ nhiễu nhỏ) — DÙNG TRƯỚC CLOSING ĐỂ TRÁNH
#      CLOSING "HÀN NHẦM" NHIỄU/ARTIFACT VÀO VÙNG NÃO
# ============================================================

def mo_hinh(mask, kernel, iterations=1):

    return gian_no(
        co_lai(mask, kernel, iterations),
        kernel,
        iterations
    )


# ============================================================
# 5. PHÂN NGƯỠNG
# ============================================================

def nguong_anh(image, thresh, maxval=255):

    return np.where(
        image > thresh,
        maxval,
        0
    ).astype(np.uint8)


# ============================================================
# 5b. NGƯỠNG OTSU TỰ ĐỘNG
# ============================================================
#
# Vì sao cần: ngưỡng CỐ ĐỊNH = 15 không robust — các ảnh MRI khác
# nhau có độ sáng nền/độ tương phản khác nhau (do khác máy chụp,
# khác cách normalize). Có ảnh ngưỡng 15 vừa đủ tách nền, có ảnh
# lại bắt luôn cả nhiễu/artifact ở nền. Otsu tự tính ngưỡng tối ưu
# dựa trên chính histogram của từng ảnh, nên thích nghi tốt hơn.

def tinh_nguong_otsu(image):
    hist = np.bincount(image.flatten().astype(np.int64), minlength=256).astype(np.float64)
    total = image.size
    sum_all = np.dot(np.arange(256), hist)

    sum_b = 0.0
    w_b = 0.0
    max_var = 0.0
    threshold = 0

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


# ============================================================
# 6. CONNECTED COMPONENT - GÁN NHÃN LIÊN THÔNG
# ============================================================

def gan_nhan_lien_thong(binary):

    b = (binary > 0).astype(np.uint8)

    H, W = b.shape

    labels = np.zeros(
        (H, W),
        dtype=np.int32
    )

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

                area = 0

                while q:

                    y, x = q.popleft()

                    area += 1

                    # 4 hướng liên thông
                    for dy, dx in (
                        (-1, 0),
                        (1, 0),
                        (0, -1),
                        (0, 1)
                    ):

                        ny = y + dy
                        nx = x + dx

                        if (
                            0 <= ny < H
                            and
                            0 <= nx < W
                            and
                            visited[ny, nx]
                        ):

                            visited[ny, nx] = 0

                            labels[
                                ny,
                                nx
                            ] = current_label

                            q.append((ny, nx))

                stats[current_label] = area

    return current_label, labels, stats


# ============================================================
# 7. REMOVE SKULL / TẠO BRAIN MASK  (ĐÃ SỬA LỖI DÍNH ARTIFACT)
# ============================================================
#
# LỖI CŨ: threshold cố định=15 + Closing kernel=11, iterations=5
# giãn nở tích lũy tới ~25px trước khi co lại -> hàn dính vùng não
# với nhiễu/artifact nằm CÁCH XA tới ~50px thành 1 khối liên thông
# duy nhất -> "vùng lớn nhất" chọn nhầm cả khối dính đó (hình dạng
# kỳ dị như "bong bóng thoại có đuôi") thay vì chỉ riêng não.
#
# SỬA:
#  1) Otsu threshold tự động thay vì số 15 cố định.
#  2) Thêm Opening (kernel nhỏ) TRƯỚC Closing để cắt đứt các cầu
#     nối mỏng / loại nhiễu lốm đốm trước khi Closing kịp "hàn"
#     chúng dính vào não.
#  3) Giảm iterations của Closing (5 -> 2) để giảm khoảng cách hàn
#     dính tối đa (vẫn đủ lấp khe hở nhỏ trong viền đầu, nhưng
#     không đủ để bắc cầu tới artifact ở xa).
#  4) Cảnh báo (verbose) nếu diện tích vùng não tách được bất
#     thường, để dễ phát hiện ảnh lỗi thay vì âm thầm sai.

def remove_skull(image, verbose=False):

    # --------------------------------------------------------
    # BƯỚC 1: Threshold tự động (Otsu), có sàn tối thiểu để
    # tránh chọn ngưỡng quá thấp do nhiễu nền
    # --------------------------------------------------------

    nguong = max(tinh_nguong_otsu(image), 10)

    binary = nguong_anh(
        image,
        nguong,
        255
    )

    # --------------------------------------------------------
    # BƯỚC 2: Opening (loại nhiễu nhỏ / cắt cầu nối mỏng)
    # --------------------------------------------------------

    kernel_open = tao_kernel_elip(5)

    opened = mo_hinh(
        binary,
        kernel_open,
        iterations=1
    )

    # --------------------------------------------------------
    # BƯỚC 3: Closing (hàn khe hở nhỏ trong viền đầu, iterations
    # đã giảm để bớt "hàn nhầm" artifact ở xa)
    # --------------------------------------------------------

    kernel_close = tao_kernel_elip(11)

    closed = dong_hinh(
        opened,
        kernel_close,
        iterations=2
    )

    # --------------------------------------------------------
    # BƯỚC 4: Connected Components
    # --------------------------------------------------------

    num_labels, labeled, stats = gan_nhan_lien_thong(
        closed
    )

    if num_labels < 1:
        return image

    # --------------------------------------------------------
    # BƯỚC 5: Lấy vùng lớn nhất + cảnh báo nếu bất thường
    # --------------------------------------------------------

    largest_label = max(
        stats,
        key=stats.get
    )

    H, W = image.shape
    area_ratio = stats[largest_label] / (H * W)

    if verbose and not (0.08 <= area_ratio <= 0.65):
        print(
            f"[Canh bao] Vung nao tach duoc bat thuong: "
            f"ti le dien tich = {area_ratio:.2%} "
            f"(ky vong ~10%-60%). Anh nay co the bi loi tach so."
        )

    brain_mask = (
        labeled == largest_label
    ).astype(np.uint8) * 255

    # --------------------------------------------------------
    # BƯỚC 6: Erosion
    # --------------------------------------------------------

    kernel_erode = tao_kernel_elip(20)

    brain_mask = co_lai(
        brain_mask,
        kernel_erode,
        iterations=2
    )

    # --------------------------------------------------------
    # BƯỚC 7: Áp dụng mask vào ảnh MRI
    # --------------------------------------------------------

    result = np.where(
        brain_mask > 0,
        image,
        0
    ).astype(np.uint8)

    return result


# ============================================================
# 8. PREPROCESS ẢNH MRI
# ============================================================

def preprocess_image(img_path, verbose=False):

    img = cv2.imread(
        img_path,
        cv2.IMREAD_GRAYSCALE
    )

    if img is None:
        raise ValueError(
            f"Khong doc duoc anh: {img_path}"
        )

    # Chuyển sang float
    img = img.astype(np.float32)

    # --------------------------------------------------------
    # Normalize về [0,255]
    # --------------------------------------------------------

    igmin = img.min()
    igmax = img.max()

    if igmax - igmin > 1e-8:

        img = (
            (img - igmin)
            /
            (igmax - igmin)
            * 255.0
        ).astype(np.uint8)

    else:

        img = img.astype(np.uint8)

    # --------------------------------------------------------
    # Resize
    # --------------------------------------------------------

    if img.shape != (256, 256):

        img = cv2.resize(
            img,
            (256, 256)
        )

    # --------------------------------------------------------
    # Remove background / tạo brain mask
    # --------------------------------------------------------

    img = remove_skull(img, verbose=verbose)

    return img


# ============================================================
# 9. PREPROCESS MASK
# ============================================================

def preprocess_mask(mask_path):

    mask = cv2.imread(
        mask_path,
        cv2.IMREAD_GRAYSCALE
    )

    if mask is None:
        raise ValueError(
            f"Khong doc duoc mask: {mask_path}"
        )

    if mask.shape != (256, 256):

        mask = cv2.resize(
            mask,
            (256, 256)
        )

    mask = nguong_anh(
        mask,
        127,
        255
    )

    return mask


# ============================================================
# 10. LOAD DATASET
# ============================================================

def load_dataset(
    dataset_dir=r"D:\DACN\DuLieu\combined_dataset\combined_dataset",
    num_samples=100,
    seed=42,
    verbose=False
):

    images_dir = os.path.join(
        dataset_dir,
        "images"
    )

    masks_dir = os.path.join(
        dataset_dir,
        "masks"
    )

    all_files = sorted([
        f
        for f in os.listdir(images_dir)
        if f.endswith(".png")
    ])

    random.seed(seed)

    selected = random.sample(
        all_files,
        min(
            num_samples,
            len(all_files)
        )
    )

    images = []
    masks = []
    names = []

    skipped = 0

    for fname in selected:

        img_path = os.path.join(
            images_dir,
            fname
        )

        mask_path = os.path.join(
            masks_dir,
            fname
        )

        if not os.path.exists(mask_path):

            skipped += 1

            continue

        try:

            img = preprocess_image(
                img_path,
                verbose=verbose
            )

            mask = preprocess_mask(
                mask_path
            )

            images.append(img)
            masks.append(mask)
            names.append(fname)

        except Exception as e:

            print(
                f"Loi {fname}: {e}"
            )

            skipped += 1

    print(
        f"Da load {len(images)} anh "
        f"(bo qua: {skipped})"
    )

    n_fig = sum(
        1
        for n in names
        if n.startswith("figshare")
    )

    n_lgg = sum(
        1
        for n in names
        if n.startswith("lgg")
    )

    print(
        f"  Figshare: {n_fig} | LGG: {n_lgg}"
    )

    return (
        np.array(images),
        np.array(masks),
        names
    )


# ============================================================
# 11. VISUALIZE CÁC BƯỚC REMOVE SKULL (đã cập nhật theo logic mới)
# ============================================================

def visualize_preprocess_steps(
    img_path
):

    # ========================================================
    # STEP 1: ĐỌC ẢNH GỐC
    # ========================================================

    raw = cv2.imread(
        img_path,
        cv2.IMREAD_GRAYSCALE
    )

    if raw is None:

        raise ValueError(
            f"Khong doc duoc anh: {img_path}"
        )

    # ========================================================
    # STEP 2: NORMALIZE
    # ========================================================

    img = raw.astype(
        np.float32
    )

    igmin = img.min()
    igmax = img.max()

    if igmax - igmin > 1e-8:

        normalized = (
            (img - igmin)
            /
            (igmax - igmin)
            * 255.0
        ).astype(np.uint8)

    else:

        normalized = img.astype(
            np.uint8
        )

    # ========================================================
    # STEP 3: RESIZE
    # ========================================================

    if normalized.shape != (256, 256):

        normalized = cv2.resize(
            normalized,
            (256, 256)
        )

    # ========================================================
    # STEP 4: THRESHOLD (Otsu tự động)
    # ========================================================

    nguong = max(tinh_nguong_otsu(normalized), 10)

    binary = nguong_anh(
        normalized,
        nguong,
        255
    )

    # ========================================================
    # STEP 5: OPENING (loại nhiễu / cắt cầu nối mỏng)
    # ========================================================

    kernel_open = tao_kernel_elip(5)

    opened = mo_hinh(
        binary,
        kernel_open,
        iterations=1
    )

    # ========================================================
    # STEP 6: CLOSING (iterations đã giảm)
    # ========================================================

    kernel_close = tao_kernel_elip(11)

    closed = dong_hinh(
        opened,
        kernel_close,
        iterations=2
    )

    # ========================================================
    # STEP 7: CONNECTED COMPONENT
    # ========================================================

    num_labels, labeled, stats = (
        gan_nhan_lien_thong(closed)
    )

    if num_labels > 0:

        largest_label = max(
            stats,
            key=stats.get
        )

        largest_component = (
            labeled == largest_label
        ).astype(np.uint8) * 255

    else:

        largest_component = np.zeros_like(
            closed
        )

    # ========================================================
    # STEP 8: EROSION
    # ========================================================

    kernel_erode = tao_kernel_elip(20)

    eroded_mask = co_lai(
        largest_component,
        kernel_erode,
        iterations=2
    )

    eroded_mask = (
        eroded_mask * 255
    ).astype(np.uint8)

    # ========================================================
    # STEP 9: FINAL RESULT
    # ========================================================

    result = np.where(
        eroded_mask > 0,
        normalized,
        0
    ).astype(np.uint8)

    # ========================================================
    # IN THÔNG TIN
    # ========================================================

    print("\n========== PREPROCESS ==========")

    print(
        f"Anh goc      : {raw.shape}"
    )

    print(
        f"Anh sau resize: {normalized.shape}"
    )

    print(
        f"Pixel min    : {normalized.min()}"
    )

    print(
        f"Pixel max    : {normalized.max()}"
    )

    print(
        f"Nguong Otsu su dung : {nguong}"
    )

    print(
        f"So connected components: {num_labels}"
    )

    if num_labels > 0:

        area_ratio = stats[largest_label] / (normalized.shape[0] * normalized.shape[1])

        print(
            f"Label lon nhat: {largest_label}"
        )

        print(
            f"Dien tich lon nhat: "
            f"{stats[largest_label]} pixels ({area_ratio:.2%} anh)"
        )

        if not (0.08 <= area_ratio <= 0.65):
            print(
                "  -> [CANH BAO] Ti le dien tich bat thuong, "
                "co the tach so bi loi (dinh artifact/nhieu)!"
            )

    # ========================================================
    # HIỂN THỊ
    # ========================================================

    fig, axes = plt.subplots(
        2,
        4,
        figsize=(16, 8)
    )

    axes[0, 0].imshow(raw, cmap="gray")
    axes[0, 0].set_title("1. Anh MRI goc")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(normalized, cmap="gray")
    axes[0, 1].set_title("2. Normalize [0,255]")
    axes[0, 1].axis("off")

    axes[0, 2].imshow(binary, cmap="gray")
    axes[0, 2].set_title(f"3. Threshold Otsu={nguong}")
    axes[0, 2].axis("off")

    axes[0, 3].imshow(opened, cmap="gray")
    axes[0, 3].set_title("4. Opening (loc nhieu)")
    axes[0, 3].axis("off")

    axes[1, 0].imshow(closed, cmap="gray")
    axes[1, 0].set_title("5. Closing")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(largest_component, cmap="gray")
    axes[1, 1].set_title("6. Vung lon nhat")
    axes[1, 1].axis("off")

    axes[1, 2].imshow(eroded_mask, cmap="gray")
    axes[1, 2].set_title("7. Brain mask (sau erosion)")
    axes[1, 2].axis("off")

    axes[1, 3].imshow(result, cmap="gray")
    axes[1, 3].set_title("8. Anh sau preprocess")
    axes[1, 3].axis("off")

    plt.tight_layout()

    plt.show()


# ============================================================
# 12. VISUALIZE SAMPLE + GROUND TRUTH
# ============================================================

def visualize_samples(
    images,
    masks,
    names,
    n=3
):

    fig, axes = plt.subplots(
        n,
        3,
        figsize=(12, 4 * n),
        squeeze=False
    )

    indices = random.sample(
        range(len(images)),
        min(n, len(images))
    )

    for row, idx in enumerate(indices):

        axes[row, 0].imshow(images[idx], cmap="gray")
        axes[row, 0].set_title(f"Anh sau xu ly\n{names[idx]}")
        axes[row, 0].axis("off")

        axes[row, 1].imshow(masks[idx], cmap="gray")
        axes[row, 1].set_title("Ground Truth Mask")
        axes[row, 1].axis("off")

        overlay = np.stack([images[idx]] * 3, axis=-1).astype(np.uint8).copy()
        overlay[masks[idx] > 0] = [200, 0, 0]

        axes[row, 2].imshow(overlay)
        axes[row, 2].set_title("Tumor Overlay")
        axes[row, 2].axis("off")

    plt.tight_layout()

    plt.show()


# ============================================================
# 13. MAIN
# ============================================================

if __name__ == "__main__":

    images_dir = (
        r"D:\DACN\DuLieu"
        r"\combined_dataset"
        r"\combined_dataset"
        r"\images"
    )

    all_files = sorted([
        f
        for f in os.listdir(images_dir)
        if f.endswith(".png")
    ])

    if len(all_files) == 0:

        print(
            "Khong tim thay anh trong dataset!"
        )

    else:

        selected_file = all_files[3]

        img_path = os.path.join(
            images_dir,
            selected_file
        )

        print(
            f"\nDang xem anh: {selected_file}"
        )

        visualize_preprocess_steps(
            img_path
        )

    # --------------------------------------------------------
    # Nếu muốn chạy toàn bộ dataset thì bỏ comment
    # (verbose=True để in cảnh báo cho các ảnh tách sọ bất thường)
    # --------------------------------------------------------

    # images, masks, names = load_dataset(verbose=True)
    #
    # print(f"\nKich thuoc anh: {images.shape}")
    # print(f"Kich thuoc nhan: {masks.shape}")
    #
    # visualize_samples(images, masks, names, n=3)