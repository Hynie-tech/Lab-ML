📖 1. Giới Thiệu Tổng Quan
Machine Learning Labs là repository tổng hợp 5 bài thực hành môn Học máy (Machine Learning), gồm phân loại văn bản, dự báo doanh thu, phân cụm khách hàng, phân đoạn ảnh bằng K-Means và dự đoán giá nhà.

Mỗi bài Lab là một dự án độc lập, có đầy đủ:
- main.py: chạy toàn bộ pipeline từ dữ liệu thô đến kết quả.
- src/: mã nguồn chia theo module (dữ liệu, đặc trưng, mô hình, đánh giá).
- README.md: báo cáo chi tiết của riêng bài Lab (bài toán, phương pháp, kết quả, hạn chế).
- requirements.txt: danh sách thư viện riêng của bài.
- docs/: đề bài, tài liệu thiết kế thuật toán và báo cáo.
Quy trình chung ở các bài: khám phá dữ liệu (EDA) → tiền xử lý → xây dựng đặc trưng → huấn luyện mô hình → đánh giá trên tập Test độc lập. Ở các bài có tập Validation, mô hình được chọn bằng Validation, không chọn lại theo Test.
Lưu ý: Số liệu trong bảng dưới đây lấy từ README của từng bài Lab, thuộc phạm vi dữ liệu học tập, không phải đánh giá trên hệ thống thực tế. Chi tiết và điều kiện chạy xem trong README của từng bài.

🎯 2. Tổng Hợp 5 Bài Lab
    Lab	Bài toán	Dữ liệu	Phương pháp chính	Kết quả nổi bật
  - Lab 1 – Spam Classifier	Phân loại email Spam / Ham	Spam Mails Dataset (Kaggle), 5.171 mẫu	Logistic Regression, Linear SVM, Complement Naive Bayes, Voting Ensemble tự cài đặt bằng NumPy/SciPy	Linear SVM: Accuracy 96,52%, Recall 95,21%, F1 94,24%, ROC-AUC 99,46% (Test, 489 mẫu)
  - Lab 2 – Sales Predictor	Dự báo doanh thu tuần kế tiếp cho từng sản phẩm (chuỗi thời gian)	Olist Brazilian E-Commerce (Kaggle), ~1,2 triệu dòng sản phẩm–tuần	Linear Regression, Decision Tree, Random Forest, Gradient Boosting, Two-Stage Hurdle (tự cài đặt bằng NumPy)	Two-Stage Hurdle: RMSE 49,23 BRL, R² 0,1148 trên Test, nhỉnh hơn baseline trung bình (RMSE 52,48)
   - Lab 3.1 – Customer Clustering	Phân cụm khách hàng bán lẻ (học không giám sát)	marketing_campaign.csv, 2.236 khách hàng sau làm sạch	K-Means, K-Medoids, Hierarchical (Ward), DBSCAN	K-Means K=2: Silhouette 0,4119 (Train), 0,4453 (Holdout Test)
    - Lab 3.2 – K-Means Image Segmentation	Phân đoạn ảnh và lượng tử hóa màu	Ảnh image-liquid.jpg (3264×3264)	K-Means tự cài đặt, so sánh với scikit-learn, OpenCV, MiniBatchKMeans	Elbow chọn K=5, Silhouette 0,4249 (RGB) / 0,4552 (CIE LAB), tái tạo 10.653.696 pixel
    - Lab 4 – Predicting House Prices	Dự đoán giá trị nhà trung vị (hồi quy)	California Housing 1990, 20.640 dòng	MLP (PyTorch) so với Linear Regression, Decision Tree, Random Forest (scikit-learn)	Random Forest: RMSE 47.929,97 USD, R² 0,8255; MLP: RMSE 51.403,48 USD, R² 0,7993 (Test)


🔬 3. Chi Tiết Các Bài Lab
📩 Lab 1: Spam Classifier – Phân Loại Thư Rác
- Mục tiêu: phân loại email thành spam hoặc ham.
- Nội dung chính: làm sạch văn bản, trích xuất đặc trưng và chọn Top-K đặc trưng (500), huấn luyện bốn nhóm mô hình tự cài đặt, chọn mô hình và ngưỡng phân loại trên Validation, phân tích các mẫu bị phân loại sai.
- Mô hình được chọn: Linear SVM (chọn trên Validation, không chọn lại theo Test).
- Lưu ý: Logistic Regression (Tuned) có Accuracy và F1 Test nhỉnh hơn một chút (96,73% và 94,67%), nhưng mô hình cuối vẫn là Linear SVM theo quy tắc chọn trên Validation.
📊 Lab 2: Sales Predictor – Dự Báo Doanh Thu Theo Tuần
- Mục tiêu: dự báo tổng doanh thu (BRL) trong tuần tiếp theo của từng sản phẩm trên bảng dữ liệu sản phẩm–tuần.
- Nội dung chính: tổng hợp chuỗi thời gian theo tuần, chia 80/10/10 theo thời gian, 89 đặc trưng (16 biến số và 73 cột one-hot), huấn luyện trên thang log rồi quy đổi ngược về BRL, tinh chỉnh siêu tham số bằng GridSearch tự cài đặt, phân tích phần dư và sai số.
- Có thêm: mô hình cho sản phẩm mới (7 ngày sau lần bán đầu) và ứng dụng web Streamlit (app.py) gồm 5 tab dự báo và mô phỏng.
- Lưu ý: R² của mô hình tốt nhất còn thấp (0,1148), phần lớn mô hình chỉ ngang baseline đơn giản. Bài ghi rõ điều này trong phần hạn chế.
👥 Lab 3.1: Customer Clustering – Phân Cụm Khách Hàng
- Mục tiêu: phân nhóm khách hàng theo tuổi, thu nhập và tổng chi tiêu.
- Điều chỉnh dữ liệu: dữ liệu thực tế không có sẵn tuổi, giới tính và điểm chi tiêu như đề gốc, nên tuổi được quy đổi từ năm sinh và tổng chi tiêu được cộng từ 6 nhóm sản phẩm (xem README của bài).
- Nội dung chính: làm sạch (loại 4 bản ghi bất thường), chia 80/20 Train/Holdout, so sánh StandardScaler, MinMaxScaler, RobustScaler, so sánh 4 thuật toán phân cụm, mô tả chân dung từng cụm.
- Kết quả: K=2 cho Silhouette cao nhất ở K-Means, K-Medoids và Hierarchical Ward. Đây là kết quả của thử nghiệm này, chưa khẳng định dữ liệu chỉ có hai nhóm khách hàng.
- Có thêm: công cụ dòng lệnh src/deployment/predictor.py để gán nhóm cho khách hàng mới.
🎨 Lab 3.2: K-Means Image Segmentation – Phân Đoạn Ảnh
- Mục tiêu: gom cụm màu sắc của ảnh bằng K-Means và tái tạo ảnh phân đoạn ở độ phân giải gốc.
- Nội dung chính: KMeansFromScratch bằng NumPy hội tụ ở vòng lặp 26 với K=4, WCSS lệch dưới 0,003% so với scikit-learn. Quét K từ 2 đến 12 bằng Elbow (Kneedle chọn K=5), kiểm chứng chéo với OpenCV, khảo sát MiniBatchKMeans, so sánh không gian màu RGB và CIE LAB.
- Lưu ý: đây là lượng tử hóa màu, chưa phải phân đoạn ngữ nghĩa theo từng đối tượng.
🏠 Lab 4: Predicting House Prices – Dự Đoán Giá Nhà
- Mục tiêu: dự đoán median_house_value (USD) của một khu dân cư.
- Nội dung chính: chia tập Train/Validation/Test độc lập, tiền xử lý bằng pipeline (điền khuyết, chuẩn hóa, one-hot), huấn luyện MLP bằng PyTorch (100 epochs) và ba baseline scikit-learn, đánh giá sai số, lưu và nạp lại mô hình để suy luận.
- Kết quả: Random Forest có RMSE thấp nhất trên cả Validation và Test trong lần chạy tham chiếu, MLP đứng thứ hai.
- Lưu ý: đây không phải bài tự cài đặt mọi thuật toán từ đầu. Mục tiêu là giá trị trung vị theo khu vực (dữ liệu điều tra năm 1990), không phải giá giao dịch hiện tại của từng căn nhà.
