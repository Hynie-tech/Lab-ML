"""
=============================================================================
MODULE: PHÂN CỤM DỰA TRÊN MẬT ĐỘ DBSCAN (DBSCAN TỰ XÂY DỰNG TỪ ĐẦU)
=============================================================================
Mục đích (Đáp ứng Bước 3 trong đề bài Practice Exercise 3):
- Cài đặt thuật toán DBSCAN thuần túy từ đầu (from scratch) bằng NumPy và SciPy,
  loại bỏ hoàn toàn phụ thuộc vào sklearn.cluster.DBSCAN và sklearn.neighbors.NearestNeighbors.
- Tự động xác định điểm lõi (Core points), điểm biên (Border points) và điểm nhiễu (Noise points = -1)
  qua ma trận khoảng cách vector hóa.
- Lan truyền vùng mật độ liên thông bằng hàng đợi duyệt theo chiều rộng (BFS).
- Tự tính toán đồ thị k-distance (khoảng cách tới láng giềng thứ k) để hỗ trợ tìm bán kính eps.
=============================================================================
"""

from typing import List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from src.evaluation.metrics import evaluate_clustering


class CustomDBSCAN:
    """
    Thuật toán phân cụm mật độ DBSCAN tự xây dựng từ đầu bằng NumPy và SciPy.
    """

    def __init__(
        self,
        eps: float = 0.5,
        min_samples: int = 5,
        metric: str = "euclidean",
    ):
        """Khởi tạo bán kính lân cận eps, ngưỡng số mẫu tối thiểu và thước đo khoảng cách."""
        if eps <= 0:
            raise ValueError(f"Bán kính eps={eps} phải > 0.")
        if min_samples < 1:
            raise ValueError(f"Số mẫu min_samples={min_samples} phải >= 1.")

        self.eps = float(eps)
        self.min_samples = int(min_samples)
        self.metric = metric

        self.labels_: Optional[np.ndarray] = None
        self.core_sample_indices_: Optional[np.ndarray] = None
        self.components_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> "CustomDBSCAN":
        """
        Huấn luyện DBSCAN trên ma trận dữ liệu X bằng tìm kiếm lân cận và lan truyền cụm BFS.
        """
        matrix = np.asarray(X, dtype=np.float64)
        if matrix.ndim != 2:
            raise ValueError(f"Ma trận đầu vào phải là 2 chiều, nhận được {matrix.ndim} chiều.")
        if not np.all(np.isfinite(matrix)):
            raise ValueError("Dữ liệu đầu vào chứa giá trị không hữu hạn (NaN hoặc Inf).")

        n_samples = len(matrix)
        if n_samples == 0:
            self.labels_ = np.array([], dtype=np.int64)
            self.core_sample_indices_ = np.array([], dtype=np.int64)
            self.components_ = np.empty((0, matrix.shape[1]), dtype=np.float64)
            return self

        # Tính ma trận khoảng cách pairwise
        dist_matrix = cdist(matrix, matrix, metric=self.metric)
        neighbors_mask = dist_matrix <= self.eps
        neighbor_counts = np.sum(neighbors_mask, axis=1)

        is_core = neighbor_counts >= self.min_samples
        self.core_sample_indices_ = np.where(is_core)[0]
        self.components_ = matrix[self.core_sample_indices_].copy()

        labels = np.full(n_samples, -1, dtype=np.int64)
        visited = np.zeros(n_samples, dtype=bool)
        current_cluster_id = 0

        for i in range(n_samples):
            if visited[i]:
                continue
            visited[i] = True

            if not is_core[i]:
                # Điểm không phải điểm lõi: tạm thời đánh dấu nhiễu (-1)
                continue

            # Điểm lõi mới: bắt đầu cụm mới và mở rộng bằng BFS
            labels[i] = current_cluster_id
            queue: List[int] = list(np.where(neighbors_mask[i])[0])
            head = 0

            while head < len(queue):
                neighbor_idx = queue[head]
                head += 1

                if not visited[neighbor_idx]:
                    visited[neighbor_idx] = True
                    if is_core[neighbor_idx]:
                        # Chỉ mở rộng thêm các láng giềng chưa duyệt của điểm lõi này
                        new_neighbors = np.where(neighbors_mask[neighbor_idx])[0]
                        for candidate_idx in new_neighbors:
                            if not visited[candidate_idx]:
                                queue.append(int(candidate_idx))

                # Gán nhãn cụm nếu điểm này chưa thuộc cụm nào (hoặc từng bị gán nhãn nhiễu)
                if labels[neighbor_idx] == -1:
                    labels[neighbor_idx] = current_cluster_id

            current_cluster_id += 1

        self.labels_ = labels
        return self

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """Huấn luyện mô hình và trả về mảng nhãn cụm."""
        return self.fit(X).labels_


# Định nghĩa alias tương thích
DBSCAN = CustomDBSCAN


class DBSCANTrainer:
    """
    Lớp quản lý phân cụm mật độ DBSCAN tự xây và dò tìm siêu tham số (eps, min_samples).
    """

    def __init__(self):
        """Khởi tạo các thuộc tính lưu trữ mô hình và kết quả tìm kiếm tham số."""
        self.model: Optional[CustomDBSCAN] = None
        self.labels_: Optional[np.ndarray] = None
        self.grid_results_: Optional[pd.DataFrame] = None
        self.best_params_: Optional[Tuple[float, int]] = None

    def compute_k_distances(self, feature_matrix: np.ndarray, k: int = 4) -> np.ndarray:
        """
        Tính khoảng cách từ mỗi điểm đến láng giềng thứ k gần nhất (không tính chính nó)
        bằng pure NumPy/SciPy thay cho NearestNeighbors của scikit-learn.
        """
        matrix = np.asarray(feature_matrix, dtype=np.float64)
        if k < 1 or (k + 1) > len(matrix):
            raise ValueError(f"Giá trị k={k} yêu cầu ít nhất {k + 1} mẫu, hiện có {len(matrix)}.")
        if not np.all(np.isfinite(matrix)):
            raise ValueError("Dữ liệu đầu vào chứa giá trị NaN hoặc Inf.")

        # Tính khoảng cách giữa mọi cặp điểm và sắp xếp tăng dần theo từng hàng
        distances = cdist(matrix, matrix, metric="euclidean")
        sorted_distances = np.sort(distances, axis=1)

        # Cột 0 là khoảng cách tới chính điểm đó (= 0), cột k là láng giềng thứ k thực sự
        k_distances = np.sort(sorted_distances[:, k])
        return k_distances

    def grid_search_params(
        self,
        feature_matrix: np.ndarray,
        eps_values: List[float],
        min_samples_values: List[int],
    ) -> pd.DataFrame:
        """
        Quét lưới cặp tham số (eps, min_samples), thống kê số cụm, tỷ lệ nhiễu và Silhouette (trên điểm không nhiễu).
        """
        self.best_params_ = None
        self.grid_results_ = None
        matrix = np.asarray(feature_matrix, dtype=np.float64)
        grid_rows = []

        for eps in eps_values:
            if eps <= 0:
                continue
            for min_samples in min_samples_values:
                if min_samples < 1:
                    continue
                model = CustomDBSCAN(eps=float(eps), min_samples=int(min_samples))
                labels = model.fit_predict(matrix)
                metrics = evaluate_clustering(
                    matrix,
                    labels,
                    model_name=f"DBSCAN_eps{eps}_ms{min_samples}",
                    compute_dunn=False,
                )
                grid_rows.append(
                    {
                        "eps": float(eps),
                        "min_samples": int(min_samples),
                        "Số cụm": metrics["n_clusters"],
                        "Số điểm nhiễu": metrics["noise_count"],
                        "Tỷ lệ nhiễu %": metrics["noise_ratio_pct"],
                        "Silhouette": metrics["silhouette"],
                    }
                )

        if not grid_rows:
            raise ValueError("Không có cặp tham số (eps, min_samples) hợp lệ nào được truyền vào.")

        self.grid_results_ = pd.DataFrame(grid_rows)
        valid_rows = self.grid_results_.dropna(subset=["Silhouette"])
        if not valid_rows.empty:
            best_row = valid_rows.loc[valid_rows["Silhouette"].idxmax()]
            self.best_params_ = (float(best_row["eps"]), int(best_row["min_samples"]))
            print(
                f" [LƯỚI THAM SỐ DBSCAN] Gợi ý tốt nhất: eps={self.best_params_[0]}, "
                f"min_samples={self.best_params_[1]} | Cụm={int(best_row['Số cụm'])} | "
                f"Nhiễu={best_row['Tỷ lệ nhiễu %']:.2f}% | Silhouette={best_row['Silhouette']:.4f}"
            )
        else:
            print(" [CẢNH BÁO DBSCAN] Không có cấu hình nào trong lưới sinh từ 2 cụm hợp lệ trở lên.")
        return self.grid_results_

    def fit_model(self, feature_matrix: np.ndarray, eps: float = 0.5, min_samples: int = 5) -> CustomDBSCAN:
        """
        Huấn luyện mô hình DBSCAN tự xây với cặp tham số (eps, min_samples).
        """
        if eps <= 0 or min_samples < 1:
            raise ValueError(f"Tham số DBSCAN không hợp lệ: eps={eps}, min_samples={min_samples}.")

        matrix = np.asarray(feature_matrix, dtype=np.float64)
        self.model = CustomDBSCAN(eps=float(eps), min_samples=int(min_samples))
        self.labels_ = self.model.fit_predict(matrix)
        n_clusters = len(set(self.labels_) - {-1})
        n_noise = int(np.sum(self.labels_ == -1))
        print(
            f" [HUẤN LUYỆN DBSCAN] Hoàn tất (eps={eps}, min_samples={min_samples}) -> "
            f"{n_clusters} cụm, {n_noise} điểm nhiễu ({n_noise / max(len(matrix), 1) * 100:.2f}%)."
        )
        return self.model
