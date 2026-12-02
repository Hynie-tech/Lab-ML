"""
=============================================================================
MODULE: PHÂN CỤM BẰNG K-MEANS (K-MEANS CLUSTERING TỰ XÂY DỰNG TỪ ĐẦU)
=============================================================================
Mục đích (Đáp ứng Bước 3 trong đề bài Practice Exercise 3):
- Cài đặt thuật toán K-Means thuần túy từ đầu (from scratch) bằng NumPy và SciPy
  thay thế việc bọc thư viện có sẵn scikit-learn.
- Hỗ trợ cả hai cơ chế khởi tạo tâm: "k-means++" (lấy mẫu theo xác suất D(x)^2)
  và "random" (chọn ngẫu nhiên không hoàn lại).
- Thực thi vòng lặp Lloyd vector hóa, xử lý ngoại lệ cụm rỗng (empty cluster fallback)
  và chạy đa khởi tạo (n_init) để chọn nghiệm có WCSS (Inertia) nhỏ nhất.
- Cung cấp đầy đủ giao diện fit, predict, fit_predict, cluster_centers_, labels_,
  inertia_ và n_iter_ phục vụ huấn luyện, lưu trữ joblib và suy luận CLI.
=============================================================================
"""

from typing import Iterable, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from src.config import K_SEARCH_RANGE, RANDOM_SEED
from src.evaluation.metrics import evaluate_clustering


class CustomKMeans:
    """
    Mô hình phân cụm K-Means tự xây dựng từ đầu bằng NumPy và SciPy.
    """

    def __init__(
        self,
        n_clusters: int = 2,
        init: str = "k-means++",
        n_init: int = 10,
        max_iter: int = 300,
        tol: float = 1e-4,
        random_state: Optional[int] = RANDOM_SEED,
    ):
        """Khởi tạo siêu tham số số cụm K, phương pháp khởi tạo, số lần lặp và seed."""
        if n_clusters < 1:
            raise ValueError(f"Số cụm n_clusters={n_clusters} phải >= 1.")
        normalized_init = init.lower().strip()
        if normalized_init not in ("k-means++", "random"):
            raise ValueError(f"Phương pháp khởi tạo '{init}' không hợp lệ. Chọn 'k-means++' hoặc 'random'.")
        if n_init < 1:
            raise ValueError(f"Số lần thử nghiệm n_init={n_init} phải >= 1.")
        if max_iter < 1:
            raise ValueError(f"Số vòng lặp tối đa max_iter={max_iter} phải >= 1.")
        if tol < 0:
            raise ValueError(f"Ngưỡng hội tụ tol={tol} không được âm.")

        self.n_clusters = int(n_clusters)
        self.init = normalized_init
        self.n_init = int(n_init)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.random_state = random_state

        self.cluster_centers_: Optional[np.ndarray] = None
        self.labels_: Optional[np.ndarray] = None
        self.inertia_: Optional[float] = None
        self.n_iter_: int = 0

    def _init_centroids(self, matrix: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Khởi tạo tọa độ K tâm cụm theo chiến lược random hoặc k-means++."""
        n_samples = len(matrix)
        if self.init == "random":
            chosen_indices = rng.choice(n_samples, size=self.n_clusters, replace=False)
            return matrix[chosen_indices].copy()

        # Chiến lược k-means++: chọn tâm đầu ngẫu nhiên, các tâm sau lấy theo xác suất P ~ D(x)^2
        first_idx = int(rng.integers(0, n_samples))
        centers: List[np.ndarray] = [matrix[first_idx].copy()]

        for _ in range(1, self.n_clusters):
            current_centers = np.asarray(centers)
            sq_dists = np.min(cdist(matrix, current_centers, metric="sqeuclidean"), axis=1)
            total_sq_dist = float(np.sum(sq_dists))

            if total_sq_dist == 0.0 or not np.isfinite(total_sq_dist):
                remaining_indices = [idx for idx in range(n_samples) if idx not in centers]
                fallback_idx = int(rng.choice(remaining_indices if remaining_indices else n_samples))
                centers.append(matrix[fallback_idx].copy())
            else:
                probs = sq_dists / total_sq_dist
                next_idx = int(rng.choice(n_samples, p=probs))
                centers.append(matrix[next_idx].copy())

        return np.asarray(centers, dtype=np.float64)

    def _run_lloyd_iteration(
        self,
        matrix: np.ndarray,
        initial_centers: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, float, int]:
        """Thực hiện một chu trình lặp Lloyd cho đến khi hội tụ hoặc đạt max_iter."""
        centers = initial_centers.copy()
        n_samples = len(matrix)
        labels = np.zeros(n_samples, dtype=np.int64)
        n_iter = 0

        for iter_idx in range(1, self.max_iter + 1):
            n_iter = iter_idx
            sq_dists = cdist(matrix, centers, metric="sqeuclidean")
            labels = np.argmin(sq_dists, axis=1)

            new_centers = np.empty_like(centers)
            for cluster_idx in range(self.n_clusters):
                cluster_mask = labels == cluster_idx
                if np.any(cluster_mask):
                    new_centers[cluster_idx] = np.mean(matrix[cluster_mask], axis=0)
                else:
                    # Xử lý cụm rỗng: tái gán vào điểm có khoảng cách xa nhất tới tâm hiện tại của nó
                    current_point_sq_dists = sq_dists[np.arange(n_samples), labels]
                    furthest_sample_idx = int(np.argmax(current_point_sq_dists))
                    new_centers[cluster_idx] = matrix[furthest_sample_idx].copy()

            center_shift = float(np.sum((new_centers - centers) ** 2))
            centers = new_centers
            if center_shift <= self.tol:
                break

        final_sq_dists = cdist(matrix, centers, metric="sqeuclidean")
        inertia = float(np.sum(np.min(final_sq_dists, axis=1)))
        return centers, labels, inertia, n_iter

    def fit(self, X: np.ndarray) -> "CustomKMeans":
        """
        Huấn luyện K-Means bằng cách chạy n_init lần khởi tạo độc lập và chọn nghiệm có Inertia nhỏ nhất.
        """
        matrix = np.asarray(X, dtype=np.float64)
        if matrix.ndim != 2:
            raise ValueError(f"Ma trận đầu vào phải là 2 chiều, nhận được {matrix.ndim} chiều.")
        if len(matrix) < self.n_clusters:
            raise ValueError(
                f"K-Means yêu cầu số mẫu ({len(matrix)}) >= số cụm K={self.n_clusters}."
            )
        if not np.all(np.isfinite(matrix)):
            raise ValueError("Ma trận đầu vào chứa giá trị NaN hoặc Inf.")

        unique_points_count = len(np.unique(matrix, axis=0))
        if self.n_clusters > unique_points_count:
            raise ValueError(
                f"Số cụm K={self.n_clusters} lớn hơn số điểm phân biệt ({unique_points_count})."
            )

        best_inertia = float("inf")
        best_centers: Optional[np.ndarray] = None
        best_labels: Optional[np.ndarray] = None
        best_n_iter = 0

        base_seed = self.random_state if self.random_state is not None else 42
        for run_idx in range(self.n_init):
            run_rng = np.random.default_rng(base_seed + run_idx * 31)
            initial_centers = self._init_centroids(matrix, run_rng)
            centers, labels, inertia, n_iter = self._run_lloyd_iteration(matrix, initial_centers)

            if inertia < best_inertia:
                best_inertia = inertia
                best_centers = centers
                best_labels = labels
                best_n_iter = n_iter

        self.cluster_centers_ = best_centers
        self.labels_ = best_labels
        self.inertia_ = best_inertia
        self.n_iter_ = best_n_iter
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Dự đoán chỉ số cụm cho các mẫu mới bằng cách gán vào tâm gần nhất (Euclidean).
        """
        if self.cluster_centers_ is None:
            raise RuntimeError("Mô hình chưa được huấn luyện, hãy gọi fit() trước khi predict().")
        matrix = np.asarray(X, dtype=np.float64)
        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)
        if not np.all(np.isfinite(matrix)):
            raise ValueError("Dữ liệu đầu vào chứa giá trị không hữu hạn (NaN hoặc Inf).")
        if matrix.shape[1] != self.cluster_centers_.shape[1]:
            raise ValueError(
                f"Số đặc trưng đầu vào ({matrix.shape[1]}) không khớp với số đặc trưng mô hình ({self.cluster_centers_.shape[1]})."
            )

        sq_dists = cdist(matrix, self.cluster_centers_, metric="sqeuclidean")
        return np.argmin(sq_dists, axis=1)

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """Huấn luyện mô hình và trả về nhãn cụm trên chính tập huấn luyện."""
        return self.fit(X).labels_


# Định nghĩa alias để duy trì tính tương thích với các module gọi đến
KMeans = CustomKMeans


class KMeansTrainer:
    """
    Lớp quản lý huấn luyện, dò tìm số cụm K và thử nghiệm tham số cho K-Means tự xây.
    """

    def __init__(self, random_state: int = RANDOM_SEED):
        """Khởi tạo seed ngẫu nhiên để đảm bảo tính tái lập khi khởi tạo tâm cụm."""
        self.random_state = random_state
        self.model: Optional[CustomKMeans] = None
        self.labels_: Optional[np.ndarray] = None
        self.cluster_centers_: Optional[np.ndarray] = None
        self.search_results_: Optional[pd.DataFrame] = None

    @staticmethod
    def _validate_input_matrix(feature_matrix: np.ndarray) -> np.ndarray:
        """Kiểm tra ma trận đầu vào đủ số lượng mẫu (>= 3) và số điểm phân biệt (>= 2)."""
        matrix = np.asarray(feature_matrix, dtype=np.float64)
        if matrix.ndim != 2:
            raise ValueError(f"Ma trận đầu vào phải là 2 chiều, nhận được {matrix.ndim} chiều.")
        if len(matrix) < 3:
            raise ValueError(f"K-Means yêu cầu ít nhất 3 mẫu dữ liệu để phân cụm, nhận được {len(matrix)}.")
        if not np.all(np.isfinite(matrix)):
            raise ValueError("Ma trận đầu vào chứa giá trị NaN hoặc Inf.")
        if len(np.unique(matrix, axis=0)) < 2:
            raise ValueError("Dữ liệu chỉ có ít hơn 2 điểm phân biệt, không thể chia cụm.")
        return matrix

    def search_optimal_k(
        self,
        feature_matrix: np.ndarray,
        k_range: Iterable[int] = K_SEARCH_RANGE,
    ) -> pd.DataFrame:
        """
        Quét giá trị K trong k_range để tính WCSS (Inertia), Silhouette, Davies-Bouldin và Calinski-Harabasz.
        """
        matrix = self._validate_input_matrix(feature_matrix)
        unique_points_count = len(np.unique(matrix, axis=0))
        search_rows = []

        for k in k_range:
            if k < 2 or k >= len(matrix) or k > unique_points_count:
                print(f" [BỎ QUA K={k}] Không thỏa mãn 2 <= K < số mẫu ({len(matrix)}) và <= số điểm duy nhất ({unique_points_count}).")
                continue

            model = CustomKMeans(
                n_clusters=k,
                init="k-means++",
                n_init=10,
                max_iter=300,
                random_state=self.random_state,
            )
            labels = model.fit_predict(matrix)
            metrics = evaluate_clustering(matrix, labels, model_name=f"KMeans_K{k}", compute_dunn=False)

            search_rows.append(
                {
                    "K": int(k),
                    "Inertia": round(float(model.inertia_), 4),
                    "Silhouette": metrics["silhouette"],
                    "Davies_Bouldin": metrics["davies_bouldin"],
                    "Calinski_Harabasz": metrics["calinski_harabasz"],
                }
            )

        if not search_rows:
            raise ValueError("Không có giá trị K hợp lệ nào trong k_range để thử nghiệm.")

        self.search_results_ = pd.DataFrame(search_rows)
        best_row = self.search_results_.loc[self.search_results_["Silhouette"].idxmax()]
        print(
            f" [QUÉT K-MEANS] K tối ưu theo Silhouette Score = {int(best_row['K'])} "
            f"(Silhouette = {best_row['Silhouette']:.4f}, Inertia = {best_row['Inertia']:,.2f})"
        )
        return self.search_results_

    def experiment_hyperparameters(
        self,
        feature_matrix: np.ndarray,
        n_clusters: int,
        init_methods: tuple[str, ...] = ("k-means++", "random"),
        n_init_values: tuple[int, ...] = (10, 20),
        max_iter_values: tuple[int, ...] = (100, 300),
    ) -> pd.DataFrame:
        """
        Thử nghiệm các tổ hợp siêu tham số (init, n_init, max_iter) tại số cụm K đã chọn.
        """
        matrix = self._validate_input_matrix(feature_matrix)
        experiment_rows = []
        for init_method in init_methods:
            for n_init in n_init_values:
                for max_iter in max_iter_values:
                    model = CustomKMeans(
                        n_clusters=n_clusters,
                        init=init_method,
                        n_init=n_init,
                        max_iter=max_iter,
                        random_state=self.random_state,
                    )
                    labels = model.fit_predict(matrix)
                    metrics = evaluate_clustering(
                        matrix,
                        labels,
                        model_name=f"KMeans_{init_method}_n{n_init}_it{max_iter}",
                        compute_dunn=False,
                    )
                    experiment_rows.append(
                        {
                            "init": init_method,
                            "n_init": n_init,
                            "max_iter": max_iter,
                            "Inertia": round(float(model.inertia_), 4),
                            "Silhouette": metrics["silhouette"],
                            "Davies_Bouldin": metrics["davies_bouldin"],
                            "n_iter_actual": int(model.n_iter_),
                        }
                    )
        return pd.DataFrame(experiment_rows)

    def fit_final_model(
        self,
        feature_matrix: np.ndarray,
        optimal_k: Optional[int] = None,
        init: str = "k-means++",
        n_init: int = 20,
        max_iter: int = 300,
    ) -> CustomKMeans:
        """
        Huấn luyện mô hình K-Means cuối cùng. Nếu optimal_k=None, tự chọn K theo Silhouette cao nhất.
        """
        matrix = self._validate_input_matrix(feature_matrix)
        if optimal_k is None:
            k_search_df = self.search_optimal_k(matrix)
            optimal_k = int(k_search_df.loc[k_search_df["Silhouette"].idxmax(), "K"])

        unique_points_count = len(np.unique(matrix, axis=0))
        if optimal_k < 2 or optimal_k >= len(matrix) or optimal_k > unique_points_count:
            raise ValueError(
                f"Số cụm K={optimal_k} không hợp lệ với {len(matrix)} mẫu "
                f"({unique_points_count} điểm phân biệt)."
            )

        self.model = CustomKMeans(
            n_clusters=optimal_k,
            init=init,
            n_init=n_init,
            max_iter=max_iter,
            random_state=self.random_state,
        )
        self.labels_ = self.model.fit_predict(matrix)
        self.cluster_centers_ = self.model.cluster_centers_
        print(
            f" [HUẤN LUYỆN K-MEANS] Hoàn tất với K={optimal_k}, init='{init}', "
            f"n_init={n_init}, hội tụ sau {self.model.n_iter_} vòng lặp."
        )
        return self.model
