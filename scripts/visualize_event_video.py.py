import os
import numpy as np
import pandas as pd
import cv2


# ==========================================================
# 函数1：读取 CSV（自动检测表头 + 类型修复 + 时间归一化）
# ==========================================================
def load_event_csv(path, width=346, height=260, normalize_time=True):
    print(f"[读取中] {path}")

    if not os.path.exists(path):
        raise FileNotFoundError(f"CSV 文件不存在: {path}")

    # 先读取第一行判断是否有表头
    with open(path, 'r', encoding='utf-8') as f:
        first_line = f.readline().strip().split(',')

    first_line_lower = [c.strip().lower() for c in first_line]

    has_header = set(first_line_lower) >= {'x', 'y', 'p', 't'}

    if has_header:
        df = pd.read_csv(path, header=0, low_memory=False)
        df.columns = [c.strip().lower() for c in df.columns]
    else:
        df = pd.read_csv(path, header=None, low_memory=False)
        df.columns = ['x', 'y', 'p', 't']

    # 只保留 x,y,p,t 四列
    df = df[['x', 'y', 'p', 't']]

    # 类型修复
    df = df.apply(pd.to_numeric, errors='coerce')
    df = df.dropna(subset=['x', 'y', 'p', 't'])

    if df.empty:
        print(f"[警告] {path} 读取后为空")
        return df

    # 坐标范围修复
    df['x'] = np.clip(df['x'].astype(np.int32), 0, width - 1)
    df['y'] = np.clip(df['y'].astype(np.int32), 0, height - 1)

    # 极性统一：0 -> -1，1 -> 1
    df['p'] = df['p'].replace(0, -1)
    df['p'] = df['p'].astype(np.int8)

    # 时间戳转 float64，避免大时间戳精度问题
    df['t'] = df['t'].astype(np.float64)

    # 排序
    df = df.sort_values('t').reset_index(drop=True)

    raw_min = df['t'].min()
    raw_max = df['t'].max()
    raw_span = raw_max - raw_min

    # ======================================================
    # 关键修改：每个 CSV 单独时间归一化
    # 解决 PFD 绝对时间戳导致视频循环过长的问题
    # ======================================================
    if normalize_time:
        df['t'] = df['t'] - raw_min

    norm_min = df['t'].min()
    norm_max = df['t'].max()
    norm_span = norm_max - norm_min

    print(f"  事件数: {len(df)}")
    print(f"  原始时间: min={raw_min:.0f}, max={raw_max:.0f}, span={raw_span:.0f}")
    print(f"  归一化后: min={norm_min:.0f}, max={norm_max:.0f}, span={norm_span:.0f}")

    return df


# ==========================================================
# 函数2：渲染单帧
# 输入 events_array: shape = [N, 4], columns = x,y,p,t
# ==========================================================
def render_event_frame(events_array, width, height, border_thickness=1):
    img = np.ones((height, width, 3), dtype=np.uint8) * 255

    if events_array is not None and len(events_array) > 0:
        xs = events_array[:, 0].astype(np.int32)
        ys = events_array[:, 1].astype(np.int32)
        ps = events_array[:, 2]

        xs = np.clip(xs, 0, width - 1)
        ys = np.clip(ys, 0, height - 1)

        mask_pos = ps > 0
        mask_neg = ps < 0

        # OpenCV 是 BGR 格式
        img[ys[mask_pos], xs[mask_pos]] = (0, 0, 255)    # 正极性：红色
        img[ys[mask_neg], xs[mask_neg]] = (255, 0, 0)    # 负极性：蓝色

    # 添加黑色边框
    img = cv2.copyMakeBorder(
        img,
        border_thickness,
        border_thickness,
        border_thickness,
        border_thickness,
        cv2.BORDER_CONSTANT,
        value=(0, 0, 0)
    )

    return img


# ==========================================================
# 函数3：创建拼接视频
# ==========================================================
def create_video(event_csv_list, labels, output_path='output.mp4',
                 width=346, height=260, fps=60, time_window=20000,
                 gap_size=5, row_gap=10, border_thickness=1, scale=2.0,
                 n_rows=5, n_cols=4,
                 normalize_time=True,
                 show_preview=False):

    assert len(event_csv_list) == n_rows * n_cols, f"必须提供 {n_rows * n_cols} 个 CSV 文件"
    assert len(labels) == n_rows * n_cols, f"必须提供 {n_rows * n_cols} 个标签"

    # ======================================================
    # 读取 CSV，并转成 numpy 数组
    # ======================================================
    event_arrays = []
    time_arrays = []

    for path in event_csv_list:
        df = load_event_csv(
            path,
            width=width,
            height=height,
            normalize_time=normalize_time
        )

        arr = df[['x', 'y', 'p', 't']].to_numpy(dtype=np.float64)
        event_arrays.append(arr)

        if len(arr) > 0:
            time_arrays.append(arr[:, 3])
        else:
            time_arrays.append(np.array([], dtype=np.float64))

    # 所有 CSV 已经单独归一化，所以从 0 开始
    min_time = 0.0

    valid_max_times = [ts.max() for ts in time_arrays if len(ts) > 0]

    if len(valid_max_times) == 0:
        raise RuntimeError("所有 CSV 都为空，无法生成视频。")

    max_time = max(valid_max_times)

    total_frames = int(np.ceil((max_time - min_time) / time_window))

    print("\n========== 视频时间信息 ==========")
    print(f"min_time     = {min_time:.0f}")
    print(f"max_time     = {max_time:.0f}")
    print(f"time_window  = {time_window}")
    print(f"预计总帧数   = {total_frames}")
    print(f"fps          = {fps}")
    print(f"预计视频时长 = {total_frames / fps:.2f} 秒")
    print("=================================\n")

    # ======================================================
    # 视频画布尺寸
    # ======================================================
    single_width = width + 2 * border_thickness
    single_height = height + 2 * border_thickness

    total_width = single_width * n_cols + gap_size * (n_cols - 1)
    total_height = single_height * n_rows + row_gap * (n_rows - 1)

    video_size = (int(total_width * scale), int(total_height * scale))

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, video_size)

    if not out.isOpened():
        raise RuntimeError(f"无法创建视频文件: {output_path}")

    current_time = min_time
    frame_idx = 0

    # ======================================================
    # 逐帧生成
    # ======================================================
    while current_time < max_time:
        row_imgs = []

        for row in range(n_rows):
            frames = []

            for col in range(n_cols):
                idx = row * n_cols + col

                arr = event_arrays[idx]
                ts = time_arrays[idx]

                if len(arr) == 0:
                    window_events = np.empty((0, 4), dtype=np.float64)
                else:
                    # ==================================================
                    # 关键优化：
                    # 用 searchsorted 找时间窗口，避免每帧 DataFrame 布尔筛选
                    # ==================================================
                    left = np.searchsorted(ts, current_time, side='left')
                    right = np.searchsorted(ts, current_time + time_window, side='left')
                    window_events = arr[left:right]

                frame = render_event_frame(
                    window_events,
                    width,
                    height,
                    border_thickness
                )

                # 标签写在每个小图左上角
                label = labels[idx]
                cv2.putText(
                    frame,
                    label,
                    (5, 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 0, 0),
                    1,
                    cv2.LINE_AA
                )

                frames.append(frame)

            # 拼接当前行
            row_img = frames[0]
            for i in range(1, n_cols):
                gap = np.zeros((single_height, gap_size, 3), dtype=np.uint8)
                row_img = cv2.hconcat([row_img, gap, frames[i]])

            row_imgs.append(row_img)

        # 拼接所有行
        combined = row_imgs[0]
        for i in range(1, n_rows):
            gap_row = np.zeros((row_gap, total_width, 3), dtype=np.uint8)
            combined = cv2.vconcat([combined, gap_row, row_imgs[i]])

        # 放大
        combined_resized = cv2.resize(
            combined,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_LINEAR
        )

        out.write(combined_resized)

        frame_idx += 1

        if frame_idx % 10 == 0 or frame_idx == 1:
            print(f"已渲染 {frame_idx}/{total_frames} 帧，当前时间窗口: {current_time:.0f}")

        # 默认关闭预览，预览会明显拖慢视频生成
        if show_preview:
            cv2.imshow('Event Stream Comparison', combined_resized)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("手动中断播放")
                break

        current_time += time_window

    out.release()

    if show_preview:
        cv2.destroyAllWindows()

    print(f"\n[完成] 视频保存成功: {output_path}")


# ==========================================================
# 主程序
# ==========================================================
if __name__ == '__main__':

    csv_list = [
        'v2e_driving.csv', 'v2e_driving_15.csv', 'v2e_driving_30.csv', 'v2e_driving_50.csv',

        'v2e_driving.csv', 'filter_v2e_driving_15.csv',
        'filter_v2e_driving_30.csv', 'filter_v2e_driving_50.csv',

        'v2e_driving.csv', 'ED3_v2e_driving_15.csv',
        'ED3_v2e_driving_30.csv', 'ED3_v2e_driving_50.csv',

        'v2e_driving.csv', 'ED5_v2e_driving_15.csv',
        'ED5_v2e_driving_30.csv', 'ED5_v2e_driving_50.csv',


        'v2e_driving.csv', 'PFD_v2e_driving_15.csv',
        'PFD_v2e_driving_30.csv', 'PFD_v2e_driving_50.csv'
    ]

    labels = [
        "Clean", "Noisy 15%", "Noisy 30%", "Noisy 50%",

        "Ours Clean", "Ours 15%", "Ours 30%", "Ours 50%",

        "DWF Clean", "DWF 15%", "DWF 30%", "DWF 50%",

        "IETS Clean", "IETS 15%", "IETS 30%", "IETS 50%",

        "YNoise Clean", "YNoise 15%", "YNoise 30%", "YNoise 50%"

    ]

    create_video(
        csv_list,
        labels,
        output_path='output.mp4',
        width=346,
        height=260,
        fps=60,
        time_window=20000,      # 20000 us = 20 ms
        gap_size=5,
        row_gap=10,
        border_thickness=1,
        scale=2.0,
        n_rows=5,
        n_cols=4,
        normalize_time=True,    # 关键：每个 CSV 单独 t = t - t.min()
        show_preview=False      # 关键：关闭实时预览，加快生成
    )