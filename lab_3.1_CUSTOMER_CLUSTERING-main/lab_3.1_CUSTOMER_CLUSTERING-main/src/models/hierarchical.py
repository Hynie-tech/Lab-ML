"""
=============================================================================
MODULE: PHÂN CỤM PHÂN CẤP (HIERARCHICAL / AGGLOMERATIVE CLUSTERING TỰ XÂY DỰNG)
=============================================================================
Mục đích (Đáp ứng Bước 3 trong đề bài Practice Exercise 3):
- Xây dựng ma trận liên kết (Linkage Matrix) bằng SciPy theo các phương pháp
  Ward, Complete, Average và tính hệ số tương quan Cophenetic.
- Tự cài đặt thuật toán cắt cây phân cấp (Tree-cut clustering) bằng cấu trúc dữ liệu
  Disjoint-Set (Union-Find) thuần túy để gán nhãn K cụm mà không cần sklearn.cluster.AgglomerativeClustering.
- Tính toán ngưỡng cắt cây (cut threshold) hỗ trợ trực quan hóa đường cắt ngang trên Dendrogram.
=============================================================================
"""

from typing import Iterable, List, Optional
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cophenet, linkage
from scipy.spatial.distance import pdist

from src.config import K_SEARCH_RANGE
from src.evaluation.metrics import evaluate_clustering


_LINKAGE_METHODS = {"ward", "complete", "average", "single"}


class _DisjointSet:
    """Cấu trúc dữ liệu Union-Find hỗ trợ nén đường đi (Path Compression) và gộp theo hạng (Union by Rank)."""

    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, i: int) -> int:
        root = i
        while root != self.parent[root]:
            root = self.parent[root]
        curr = i
        while curr != root:
            nxt = self.parent[curr]
            self.parent[curr] = root
            curr = nxt
        return root

    def union(self, i: int, j: int) -> bool:
        root_i = self.find(i)
        root_j = self.find(j)
        if root_i == root_j:
            return False
        if self.rank[root_i] < self.rank[root_j]:
            self.parent[root_i] = root_j
        elif self.rank[root_i] > self.rank[root_j]:
            self.parent[root_j] = root_i
        else:
            self.parent[root_j] = root_i
            self.rank[root_i] += 1
        return True


class CustomHierarchical:
    """
    Mô hình phân cụm phân cấp từ dưới lên (Agglomerative Hierarchical Clustering)
    sử dụng thuật toán cắt cây Disjoint-Set tự xây dựng.
    """

    def __init__(
        self,
        n_clusters: int = 3,
        linkage_method: str = "ward",
        metric: str = "euclidean",
    ):
        """Khởi tạo số cụm K, phương pháp liên kết và thước đo khoảng cách."""
        normalized_method = linkage_method.lower().strip()
        if normalized_method not in _LINKAGE_METHODS:
            raise ValueError(
                f"Phương pháp linkage '{linkage_method}' không hợp lệ. Chọn từ {sorted(_LINKAGE_METHODS)}."
            )
        if normalized_method == "ward" and metric != "euclidean":
            raise ValueError("Phương pháp 'ward' bắt buộc sử dụng khoảng cách 'euclidean'.")

        self.n_clusters = int(n_clusters)
        self.linkage_method = normalized_method
        self.metric = metric
        self.labels_: Optional[np.ndarray] = None
        self.linkage_matrix_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, linkage_matrix: Optional[np.ndarray] = None) -> "CustomHierarchical":
        """
        Huấn luyện mô hình: cắt cây phân cấp từ ma trận liên kết Z thành đúng n_clusters cụm.
        """
        matrix = np.asarray(X, dtype=np.float64)
        if matrix.ndim != 2:
            raise ValueError(f"Ma trận đầu vào phải là 2 chiều, nhận được {matrix.ndim} chiều.")
        n_samples = len(matrix)
        if self.n_clusters < 1 or self.n_clusters > n_samples:
            raise ValueError(
                f"Số cụm K={self.n_clusters} không hợp lệ với {n_samples} mẫu."
            )

        if self.n_clusters == n_samples:
            self.labels_ = np.arange(n_samples, dtype=np.int64)
            return self
        if self.n_clusters == 1:
            self.labels_ = np.zeros(n_samples, dtype=np.int64)
            return self

        # Tính ma trận liên kết nếu chưa được truyền vào
        if linkage_matrix is not None:
            z = np.asarray(linkage_matrix, dtype=np.float64)
            if z.shape != (n_samples - 1, 4):
                raise ValueError(
                    f"Ma trận liên kết có kích thước {z.shape}, yêu cầu ({n_samples - 1}, 4)."
                )
        else:
            z = linkage(matrix, method=self.linkage_method, metric=self.metric)

        self.linkage_matrix_ = z

        # Thực hiện đúng (n_samples - n_clusters) bước gộp đầu tiên trên cây
        uf = _DisjointSet(n_samples)
        leaf_rep = {i: i for i in range(n_samples)}
        n_merges_to_apply = n_samples - self.n_clusters

        for step in range(n_merges_to_apply):
            c1 = int(z[step, 0])
            c2 = int(z[step, 1])
            new_cluster_id = n_samples + step
            rep1 = leaf_rep[c1]
            rep2 = leaf_rep[c2]
            uf.union(rep1, rep2)
            leaf_rep[new_cluster_id] = rep1

        # Gán nhãn cụm 0..K-1 theo thứ tự xuất hiện của các thành phần liên thông
        unique_roots: List[int] = []
        seen = set()
        for i in range(n_samples):
            root = uf.find(i)
            if root not in seen:
                seen.add(root)
                unique_roots.append(root)

        root_to_label = {root: label_idx for label_idx, root in enumerate(unique_roots)}
        self.labels_ = np.array([root_to_label[uf.find(i)] for i in range(n_samples)], dtype=np.int64)
        return self

    def fit_predict(self, X: np.ndarray, linkage_matrix: Optional[np.ndarray] = None) -> np.ndarray:
        """Huấn luyện mô hình và trả về mảng nhãn cụm."""
        return self.fit(X, linkage_matrix=linkage_matrix).labels_


# Định nghĩa alias tương thích
AgglomerativeClustering = CustomHierarchical


class HierarchicalTrainer:
    """
    Lớp quản lý phân cụm phân cấp từ dưới lên (Agglomerative Hierarchical Clustering).
    """

    def __init__(self, linkage_method: str = "ward", metric: str = "euclidean"):
        """
        Khởi tạo phương pháp liên kết ('ward', 'complete', 'average', 'single') và khoảng cách.
        """
        normalized_method = linkage_method.lower().strip()
        if normalized_method not in _LINKAGE_METHODS:
            raise ValueError(f"Phương pháp linkage '{linkage_method}' không hợp lệ. Chọn từ {sorted(_LINKAGE_METHODS)}.")
        if normalized_method == "ward" and metric != "euclidean":
            raise ValueError("Phương pháp 'ward' bắt buộc sử dụng khoảng cách 'euclidean'.")

        self.linkage_method = normalized_method
        self.metric = metric
        self.linkage_matrix_: Optional[np.ndarray] = None
        self.cophenetic_corr_: Optional[float] = None
        self.model: Optional[CustomHierarchical] = None
        self.labels_: Optional[np.ndarray] = None

    def compute_linkage_matrix(self, feature_matrix: np.ndarray) -> np.ndarray:
        """
        Tính ma trận liên kết phân cấp bằng SciPy và đo hệ số tương quan Cophenetic.
        """
        matrix = np.asarray(feature_matrix, dtype=np.float64)
        if len(matrix) < 2:
            raise ValueError("Cần ít nhất 2 mẫu dữ liệu để dựng cây phân cấp.")

        linkage_matrix = linkage(matrix, method=self.linkage_method, metric=self.metric)
        cophenetic_corr, _ = cophenet(linkage_matrix, pdist(matrix, metric=self.metric))

        self.linkage_matrix_ = linkage_matrix
        self.cophenetic_corr_ = float(cophenetic_corr)
        print(
            f" [CÂY PHÂN CẤP - {self.linkage_method.upper()}] "
            f"Hệ số tương quan Cophenetic = {self.cophenetic_corr_:.4f}"
        )
        return linkage_matrix

    def compute_cut_threshold(self, n_clusters: int) -> float:
        """
        Tính ngưỡng cắt trên ma trận liên kết sao cho thu được đúng n_clusters cụm.
        """
        if self.linkage_matrix_ is None:
            raise RuntimeError("Cần gọi compute_linkage_matrix() trước khi tính ngưỡng cắt.")
        n_merges = len(self.linkage_matrix_)
        if n_clusters < 2 or n_clusters > n_merges:
            raise ValueError(f"Số cụm n_clusters={n_clusters} không hợp lệ cho ma trận liên kết.")
        return float((self.linkage_matrix_[-n_clusters, 2] + self.linkage_matrix_[-(n_clusters - 1), 2]) / 2.0)

    def search_optimal_k(
        self,
        feature_matrix: np.ndarray,
        k_range: Iterable[int] = K_SEARCH_RANGE,
    ) -> pd.DataFrame:
        """
        Quét số cụm K với mô hình phân cấp tự xây để đối chiếu chất lượng phân tách.
        """
        matrix = np.asarray(feature_matrix, dtype=np.float64)
        if self.linkage_matrix_ is None:
            self.compute_linkage_matrix(matrix)

        search_rows = []
        for k in k_range:
            if k < 2 or k >= len(matrix):
                continue
            model = self.fit_model(matrix, n_clusters=k)
            metrics = evaluate_clustering(
                matrix,
                model.labels_,
                model_name=f"Hierarchical_{self.linkage_method}_K{k}",
                compute_dunn=False,
            )
            search_rows.append(
                {
                    "K": int(k),
                    "Silhouette": metrics["silhouette"],
                    "Davies_Bouldin": metrics["davies_bouldin"],
                    "Calinski_Harabasz": metrics["calinski_harabasz"],
                }
            )
        return pd.DataFrame(search_rows)

    def fit_model(self, feature_matrix: np.ndarray, n_clusters: int = 3) -> CustomHierarchical:
        """
        Huấn luyện mô hình phân cấp tự xây với số cụm n_clusters chỉ định (tái sử dụng linkage nếu có).
        """
        matrix = np.asarray(feature_matrix, dtype=np.float64)
        if n_clusters < 2 or n_clusters >= len(matrix):
            raise ValueError(f"Số cụm K={n_clusters} không hợp lệ với tập có {len(matrix)} mẫu.")

        # Tái sử dụng linkage matrix đã tính để tối ưu tốc độ
        cached_linkage = None
        if self.linkage_matrix_ is not None and len(self.linkage_matrix_) == len(matrix) - 1:
            cached_linkage = self.linkage_matrix_

        self.model = CustomHierarchical(
            n_clusters=n_clusters,
            linkage_method=self.linkage_method,
            metric=self.metric,
        )
        self.labels_ = self.model.fit_predict(matrix, linkage_matrix=cached_linkage)
        if self.linkage_matrix_ is None:
            self.linkage_matrix_ = self.model.linkage_matrix_

        print(
            f" [PHÂN CỤM PHÂN CẤP] Hoàn tất Agglomerative (linkage='{self.linkage_method}', K={n_clusters})."
        )
        return self.model
