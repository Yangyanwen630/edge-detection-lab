"""实验三：图像边缘检测。运行 python experiment.py 生成图像与统计数据。"""
from pathlib import Path
import csv
import json
import platform
import numpy as np
import PIL
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
RESULT = ROOT / "results"

# 用幅度检测边缘时，整体改变核的符号不会改变结果。
SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=float) / 4
PREWITT_X = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=float) / 3
ROBERTS_X = np.array([[1, 0], [0, -1]], dtype=float) / np.sqrt(2)
ROBERTS_Y = np.array([[0, 1], [-1, 0]], dtype=float) / np.sqrt(2)
LAPLACE = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=float)
GRADIENT_THRESHOLD = 30.0
ZERO_CROSSING_THRESHOLD = 15.0


def conv2_same(image, kernel):
    """二维卷积：翻转卷积核，复制边界，输出大小不变。"""
    image = np.asarray(image, dtype=np.float64)
    kernel = np.asarray(kernel, dtype=np.float64)
    kh, kw = kernel.shape
    padded = np.pad(image, ((kh//2, (kh-1)//2), (kw//2, (kw-1)//2)), mode="edge")
    flipped = kernel[::-1, ::-1]
    output = np.zeros_like(image)
    for y in range(kh):
        for x in range(kw):
            output += flipped[y, x] * padded[y:y+image.shape[0], x:x+image.shape[1]]
    return output


def gradient_edges(image, kx, ky, threshold=GRADIENT_THRESHOLD):
    gx = conv2_same(image, kx)
    gy = conv2_same(image, ky)
    magnitude = np.hypot(gx, gy)
    return magnitude, magnitude > threshold


def gaussian_kernel(sigma=1.0, size=7):
    axis = np.arange(size) - size//2
    y, x = np.meshgrid(axis, axis, indexing="ij")
    kernel = np.exp(-(x*x+y*y)/(2*sigma*sigma))
    return kernel / kernel.sum()


def zero_crossings(response, threshold=ZERO_CROSSING_THRESHOLD):
    """中心与四邻居异号且响应差超过阈值；零点用其相邻正负号辅助判断。"""
    padded = np.pad(response, 1, mode="edge")
    neighbors = [padded[:-2, 1:-1], padded[2:, 1:-1],
                 padded[1:-1, :-2], padded[1:-1, 2:]]
    edge = np.zeros(response.shape, dtype=bool)
    for neighbor in neighbors:
        edge |= (response * neighbor < 0) & (np.abs(response-neighbor) > threshold)
    low = np.minimum.reduce(neighbors)
    high = np.maximum.reduce(neighbors)
    edge |= (np.abs(response) < 1e-10) & (low < 0) & (high > 0) & ((high-low) > threshold)
    edge[[0, -1], :] = False
    edge[:, [0, -1]] = False
    return edge


def detect_all(image):
    answers = {}
    for name, kx, ky in [("Roberts", ROBERTS_X, ROBERTS_Y),
                         ("Prewitt", PREWITT_X, PREWITT_X.T),
                         ("Sobel", SOBEL_X, SOBEL_X.T)]:
        response, edge = gradient_edges(image, kx, ky)
        answers[name] = (response, edge)
    laplace = conv2_same(image, LAPLACE)
    smooth = conv2_same(image, gaussian_kernel())
    log_response = conv2_same(smooth, LAPLACE)
    answers["Laplace"] = (laplace, zero_crossings(laplace))
    answers["LoG"] = (log_response, zero_crossings(log_response))
    return answers


def to_u8(array):
    return np.clip(np.rint(array), 0, 255).astype(np.uint8)


def save_gray(name, array):
    Image.fromarray(to_u8(array)).save(RESULT/name)


def font(size):
    for path in ["C:/Windows/Fonts/simsun.ttc", "C:/Windows/Fonts/msyh.ttc",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


def panel(name, arrays, labels, columns=3):
    size, gap, label_height = 256, 24, 46
    rows = (len(arrays)+columns-1)//columns
    canvas = Image.new("RGB", (gap+columns*(size+gap), gap+rows*(size+label_height)), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (array, label) in enumerate(zip(arrays, labels)):
        x, y = gap+(i % columns)*(size+gap), gap+(i//columns)*(size+label_height)
        image = array if isinstance(array, Image.Image) else Image.fromarray(to_u8(array))
        canvas.paste(image.convert("RGB").resize((size, size), Image.Resampling.NEAREST), (x, y))
        draw.text((x+size/2, y+size+12), label, fill="black", font=font(21), anchor="mt")
    canvas.save(RESULT/name)


def bimodal_threshold(image):
    """双峰法：平滑直方图，选相隔至少40灰度级的两峰，再取峰间谷底。"""
    histogram = np.bincount(image.ravel(), minlength=256)
    smooth = np.convolve(histogram, np.array([1, 2, 3, 2, 1])/9, mode="same")
    first = int(np.argmax(smooth))
    candidates = np.where(np.abs(np.arange(256)-first) >= 40, smooth, -1)
    second = int(np.argmax(candidates))
    left, right = sorted([first, second])
    valley = smooth[left+1:right]
    if len(valley) == 0:
        raise ValueError("两个峰之间没有可选阈值")
    minima = np.flatnonzero(np.isclose(valley, valley.min(), rtol=0, atol=1e-12)) + left+1
    # 谷底有多个相同最小值时，取中间位置，避免任意偏向某一峰。
    threshold = int(minima[len(minima)//2])
    return threshold, left, right, histogram, smooth


def histogram_plot(histogram, threshold, left, right):
    image = Image.new("RGB", (512, 512), "white")
    draw = ImageDraw.Draw(image)
    x0, x1, y0, y1 = 65, 485, 435, 65
    ymax = float(histogram.max())
    draw.line((x0, y1, x0, y0, x1, y0), fill="black", width=2)
    for level, count in enumerate(histogram):
        x = x0+(x1-x0)*level/255
        draw.line((x, y0, x, y0-(y0-y1)*float(count)/ymax), fill="gray", width=2)
    for level, color in [(left, "blue"), (right, "blue"), (threshold, "red")]:
        x = x0+(x1-x0)*level/255
        draw.line((x, y1, x, y0), fill=color, width=2)
    draw.text((256, 14), f"双峰 {left}、{right}；T={threshold}", font=font(36), fill="black", anchor="mt")
    for level in [0, 64, 128, 192, 255]:
        draw.text((x0+(x1-x0)*level/255, y0+8), str(level), font=font(30), fill="black", anchor="mt")
    draw.text((275, 490), "灰度级", font=font(32), fill="black", anchor="mm")
    draw.text((5, 45), "像素数", font=font(28), fill="black")
    draw.text((x0-8, y1+35), str(int(ymax)), font=font(25), fill="black", anchor="rt")
    return image


def write_csv(name, rows):
    with (RESULT/name).open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    RESULT.mkdir(exist_ok=True)
    image = np.asarray(Image.open(ROOT/"data/nature_gray.png").convert("L"), dtype=float)
    noisy = to_u8(image+np.random.default_rng(2030).normal(0, 15, image.shape)).astype(float)
    clean_edges, noisy_edges = detect_all(image), detect_all(noisy)
    order = ["Roberts", "Prewitt", "Sobel", "Laplace", "LoG"]
    edge_rows = []
    for condition, results in [("clean", clean_edges), ("gaussian_sigma15", noisy_edges)]:
        for name in order:
            response, edge = results[name]
            inner = edge[4:-4, 4:-4]  # 统一排除最大核影响到的边界范围。
            edge_rows.append({"input": condition, "operator": name, "edge_pixels": int(inner.sum()),
                              "valid_pixels": inner.size, "edge_percent": float(inner.mean()*100)})
            save_gray(f"{condition}_{name.lower()}.png", edge*255)
    save_gray("nature_noisy_sigma15.png", noisy)
    panel("01_clean_comparison.png", [image]+[clean_edges[n][1]*255 for n in order],
          ["原始灰度图"]+order)
    panel("02_noisy_comparison.png", [noisy]+[noisy_edges[n][1]*255 for n in ["Roberts", "Prewitt", "Sobel"]],
          ["高斯噪声 σ=15", "Roberts", "Prewitt", "Sobel"], columns=4)
    panel("03_laplace_log_noise.png", [noisy, noisy_edges["Laplace"][1]*255, noisy_edges["LoG"][1]*255],
          ["相同含噪图", "Laplace零交叉", "LoG零交叉"])

    flat = to_u8(128+np.random.default_rng(2031).normal(0, 15, image.shape)).astype(float)
    flat_edges = detect_all(flat)
    flat_rows = []
    for name in ["Roberts", "Prewitt", "Sobel"]:
        mask = flat_edges[name][1][1:-1, 1:-1]
        flat_rows.append({"operator": name, "false_edge_pixels": int(mask.sum()),
                          "valid_pixels": mask.size, "false_edge_percent": float(mask.mean()*100)})
    panel("04_flat_noise.png", [flat]+[flat_edges[n][1]*255 for n in ["Roberts", "Prewitt", "Sobel"]],
          ["均匀背景叠加噪声", "Roberts伪边缘", "Prewitt伪边缘", "Sobel伪边缘"], columns=4)

    # 当前讲义没有提供图像文件；自行构造简单双峰图，明确区分于真实照片。
    yy, xx = np.ogrid[:256, :256]
    objects = ((xx-73)**2+(yy-105)**2 <= 44**2) | ((xx >= 145)&(xx < 220)&(yy >= 70)&(yy < 195))
    bimodal = to_u8(np.where(objects, 180, 50)+np.random.default_rng(2032).normal(0, 8, image.shape))
    Image.fromarray(bimodal).save(ROOT/"data/bimodal_gray.png")
    threshold, left, right, histogram, smooth_histogram = bimodal_threshold(bimodal)
    segmented = bimodal > threshold
    save_gray("bimodal_mask.png", segmented*255)
    chart = histogram_plot(histogram, threshold, left, right)
    chart.save(RESULT/"bimodal_histogram.png")
    panel("05_bimodal_segmentation.png", [bimodal, chart, segmented*255],
          ["构造的双峰灰度图", "直方图与阈值", "分割结果（亮目标）"])
    histogram_rows = [{"gray_level": i, "count": int(histogram[i]), "smoothed_count": float(smooth_histogram[i])}
                      for i in range(256)]
    write_csv("histogram.csv", histogram_rows)
    write_csv("edge_counts.csv", edge_rows)
    write_csv("flat_noise_counts.csv", flat_rows)
    kernels = {"sobel_x": SOBEL_X.tolist(), "prewitt_x": PREWITT_X.tolist(),
               "roberts_x": ROBERTS_X.tolist(), "roberts_y": ROBERTS_Y.tolist(),
               "laplace": LAPLACE.tolist(), "gaussian": gaussian_kernel().tolist()}
    summary = {"environment": {"python": platform.python_version(), "numpy": np.__version__, "Pillow": PIL.__version__},
        "gradient_threshold": GRADIENT_THRESHOLD, "zero_crossing_threshold": ZERO_CROSSING_THRESHOLD,
        "gaussian_sigma": 1.0, "gaussian_size": 7, "edge_counts": edge_rows, "flat_noise_counts": flat_rows,
        "bimodal": {"peak_left": left, "peak_right": right, "threshold": threshold,
                    "foreground_pixels": int(segmented.sum()), "total_pixels": segmented.size,
                    "foreground_percent": float(segmented.mean()*100), "seed": 2032},
        "kernels": kernels, "seeds": {"natural_noise": 2030, "flat_noise": 2031}}
    # 功能检查：常量图不能产生边缘，清晰阶跃应在中心附近产生响应。
    constant = np.full((32, 32), 128.0)
    assert all(not edge.any() for _, edge in detect_all(constant).values())
    step = np.zeros((32, 32)); step[:, 16:] = 255
    for _, edge in detect_all(step).values():
        assert edge[8:24, 14:18].any()
        assert not edge[8:24, 3:10].any()
    assert left < threshold < right
    assert int(histogram.sum()) == bimodal.size
    (RESULT/"summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "kernels"}, ensure_ascii=False, indent=2))
    print("Results saved to:", RESULT)


if __name__ == "__main__":
    main()
